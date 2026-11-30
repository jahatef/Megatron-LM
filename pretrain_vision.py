# Copyright (c) 2024, NVIDIA CORPORATION.
"""Pretrain Vision Transformer using Megatron Core."""
import os
import math
import torch
import torch.nn.functional as F
import numpy as np
from torch import Tensor

from megatron.core import tensor_parallel, parallel_state
from megatron.core.enums import ModelType
from megatron.core.transformer.transformer_block import TransformerBlock
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.module import GraphableMegatronModule, MegatronModule
from megatron.core.models.vision.vit_layer_specs import (
    get_vit_layer_with_local_spec,
    get_vit_layer_with_transformer_engine_spec,
)
from megatron.core.models.common.embeddings import RotaryEmbeddingViT

from megatron.training import (
    get_args,
    get_timers,
    pretrain,
    print_rank_0,
)
from megatron.training.arguments import core_transformer_config_from_args

from megatron.core.datasets.blended_megatron_dataset_builder import (
    BlendedMegatronDatasetBuilder
    )
from megatron.core.datasets.blended_megatron_dataset_config import (
    BlendedMegatronDatasetConfig,
)
from megatron.core.datasets.vision_dataset import (
    MegatronVisionDataset,
)
from megatron.core.datasets.utils import Split

from megatron.core.datasets.mixup import MixupCutmix



# -----------------------
# ViT Model
# -----------------------

class MegatronViT(GraphableMegatronModule, MegatronModule):
    def __init__(self, config: TransformerConfig):
        super().__init__(config=config)
        args = get_args()
        config.num_prefix_tokens = 1
        self.config = config
        self.pos_embed_type = args.position_embedding_type


        self.hidden_size = config.hidden_size
        self.patch_size = args.patch_dim
        self.img_h = args.img_size
        self.img_w = args.img_size
        self.rotary_base = args.vit_rotary_base
        self.rope_impl = args.vit_rope_impl
        self.rope_fraction = args.vit_rotary_fraction
        self.num_patches = (self.img_h // self.patch_size) * (self.img_w // self.patch_size)
        self.dropout = args.hidden_dropout

        # Patch embedding
        self.patch_embed = torch.nn.Conv2d(
            in_channels=3,
            out_channels=self.hidden_size,
            kernel_size=self.patch_size,
            stride=self.patch_size,
            bias=True,
        )

        # CLS token
        self.cls_token = torch.nn.Parameter(torch.zeros(1, 1, self.hidden_size))
        self.num_prefix_tokens = 1
        self.reduce_include_prefix = False

        # Position embedding
        if self.pos_embed_type == "learned_absolute":
            self.pos_embed = torch.nn.Parameter(
                torch.zeros(1, self.num_patches + 1, self.hidden_size)
            )
        else:
            self.pos_embed = None

        # Transformer encoder
        config.apply_residual_connection_post_layernorm = True
        self.encoder = TransformerBlock(
            config=config,
            spec=config.layer_spec,
            pre_process=True,
            post_process=True,
        )

        # Classification head (optional; can be removed for MAE-style pretrain)
        self.head = torch.nn.Linear(self.hidden_size, args.num_classes)
        self.head_drop = torch.nn.Dropout(self.dropout)
        self.pool_type = "token"

        self._init_weights()
        
        # Precompute RoPE cache
        if self.pos_embed_type == "rope":
            self.rotary_emb = RotaryEmbeddingViT(
                dim=self.hidden_size // config.num_attention_heads,
                num_heads=config.num_attention_heads,
                rotary_base = self.rotary_base,
                rope_impl = self.rope_impl,
                rope_fraction = self.rope_fraction,
            )
        else:
            self.rotary_emb = None

    def pool(
            self,
            x: torch.Tensor,
    ):
        """Apply global pooling to tensor in NLC format.

        Args:
            x: Input tensor in (batch, length, channels) format.

        Returns:
            Pooled tensor.
        """
        if not self.pool_type:
            return x
        if self.pool_type == 'token':
            x = x[0, :]  # class token
        else:
            x = x if self.reduce_include_prefix else x[:, self.num_prefix_tokens:]
            if self.pool_type == 'avg':
                x = x.mean(dim=0)
            elif self.pool_type == 'avgmax':
                x = 0.5 * (x.amax(dim=0) + x.mean(dim=0))
            elif self.pool_type == 'max':
                x = x.amax(dim=0)
            else:
                assert not self.pool_type, f'Unknown pool type {self.pool_type}'

        return x
            
    def _init_weights(self):
        if self.pos_embed is not None:
            torch.nn.init.trunc_normal_(self.pos_embed, std=0.02)
        # cls_token exists for every pos-embed type (incl. rope), so init it unconditionally.
        torch.nn.init.trunc_normal_(self.cls_token, std=0.02)

    def set_input_tensor(self, input_tensor: Tensor):
        """Set input tensor to be used instead of forward()'s input.

        When doing pipeline parallelism the input from the previous
        stage comes from communication, not from the input, so the
        model's forward_step_func won't have it. This function is thus
        used by internal code to bypass the input provided by the
        forward_step_func"""
        self.input_tensor = input_tensor
    
    def forward_head(self, x):
        x = self.pool(x)
        x = self.head_drop(x)
        x = self.head(x)
        return x
    
    def forward(self, images, labels=None):
        B = images.shape[0]

        # Patchify
        x = self.patch_embed(images)               # [B, C, H', W']
        x = x.flatten(2).transpose(1, 2)           # [B, N, D]
        
        # Add CLS token
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)      # [B, N+1, D]
        # Add positional embeddings
        if self.pos_embed is not None:
            x = x + self.pos_embed

        # Megatron expects [seq, batch, hidden]
        x = x.transpose(0, 1)

        rotary_pos_emb = None

        if self.rotary_emb is not None:
            rotary_pos_emb = self.rotary_emb(
                H=self.img_h // self.patch_size,
                W=self.img_w // self.patch_size,
                device=x.device,
            )

        attention_mask = None
        #print(f"DEBUG: rotary_pos_emb size: {rot.size()}, rotary_pos_emb: {rot}")
        #print(f"DEBUG: x before attention size: {x.size()}, x: {x}")
        x = self.encoder(
            x,
            attention_mask=attention_mask,
            rotary_pos_emb=rotary_pos_emb,
        )
        #print(f"DEBUG: x before head size: {x.size()}, x: {x}")
        logits = self.forward_head(x)
        #print(f"DEBUG: logits after head size: {logits.size()}, logits: {logits}")
        if labels is None:
            return logits
        loss = F.cross_entropy(logits, labels)
        return  loss

# -----------------------
# Model provider
# -----------------------

def model_provider(pre_process=True, post_process=True,config=None,pg_collection=None,wrap_with_ddp=False):
    args = get_args()
    print_rank_0("Building ViT model ...")

    if not config:
        config = core_transformer_config_from_args(args)
        config.num_layers = args.num_layers

        if args.transformer_impl == "transformer_engine":
            config.layer_spec = get_vit_layer_with_transformer_engine_spec()
        else:
            config.layer_spec = get_vit_layer_with_local_spec()

    model = MegatronViT(config)
    return model

# -----------------------
# Dataset (dummy ImageNet-style)
# -----------------------

'''def train_valid_test_datasets_provider(train_val_test_num_samples):
    args = get_args()
    print(f"DEBUG: train_val_test_num_samples: {train_val_test_num_samples}\n split: {args.split}")
    print_rank_0("Building ViT datasets with BlendedMegatronDatasetBuilder ...")

    dataset_config = BlendedMegatronDatasetConfig(
        random_seed=args.seed,
        sequence_length=0,
        split=args.split,   # IMPORTANT
        tokenizer=None,
        image_size=args.img_size,
        batch_size=args.global_batch_size,
        blend=None,  # single dataset root
    )

    sizes = [
        train_val_test_num_samples[0],
        train_val_test_num_samples[1],
        train_val_test_num_samples[2],
    ]

    def is_built_on_rank():
        return (
            not torch.distributed.is_initialized()
            or torch.distributed.get_rank() == 0
        )

    builder = BlendedMegatronDatasetBuilder(
        cls=MegatronVisionDataset,
        sizes=sizes,
        is_built_on_rank=is_built_on_rank,
        config=dataset_config,
    )
    print(f"DEBUG: sizes: {sizes}, ")

    train_ds, valid_ds, test_ds = builder.build()

    print_rank_0(
        f"Dataset sizes: train={len(train_ds)}, "
        f"valid={len(valid_ds)}, test={len(test_ds)}"
    )

    return train_ds, valid_ds, test_ds'''

def train_valid_test_datasets_provider(_):
    args = get_args()

    print_rank_0("Building SIMPLE ViT datasets (no Megatron builder)")

    root = args.data_path[0]

    dataset_config = BlendedMegatronDatasetConfig(
        random_seed=args.seed,
        sequence_length=0,
        split=None,
        image_size=args.img_size,
        tokenizer=None,
        batch_size=args.global_batch_size,
        blend=None,
        allow_ambiguous_pad_tokens=True,
    )

    # ---- build actual dataset (important fix) ----
    low_level_dataset = MegatronVisionDataset.build_low_level_dataset(
        root,
        dataset_config,
    )
    print_rank_0(
        f"Total Dataset size: {len(low_level_dataset)}"
    )

    # correct indices (over samples, NOT directories)
    indices = np.arange(len(low_level_dataset), dtype=np.int32)
    rng = np.random.default_rng(args.seed)
    rng.shuffle(indices)   

    n = len(indices)
    train_end = int(0.8 * n)
    val_end = int(0.9 * n)

    train_idx = indices[:train_end]
    valid_idx = indices[train_end:val_end]
    test_idx  = indices[val_end:]

    pad = lambda x: np.pad(
        x,
        (0, (-len(x)) % args.global_batch_size),
        mode="wrap"
    )

    train_idx = pad(train_idx)
    valid_idx = pad(valid_idx)
    test_idx  = pad(test_idx)

    train_ds = MegatronVisionDataset(
        low_level_dataset, root, train_idx, None, Split.train, dataset_config
    )

    valid_ds = MegatronVisionDataset(
        low_level_dataset, root, valid_idx, None, Split.valid, dataset_config
    )

    test_ds = MegatronVisionDataset(
        low_level_dataset, root, test_idx, None, Split.test, dataset_config
    )
    print_rank_0(
        f"Dataset sizes: train={len(train_ds)}, "
        f"valid={len(valid_ds)}, test={len(test_ds)}"
    )

    return train_ds, valid_ds, test_ds
# -----------------------
# Batch
# -----------------------

def get_batch(data_iterator):
    if data_iterator is not None:
        data = next(data_iterator)
    else:
        data = None
    #print(f"DEBUG: data: {data}")
    '''data = tensor_parallel.broadcast_data(
        ["images", "labels"],
        data,
        datatype=torch.float32,
    )'''
    #print(f"DEBUG: data: {data}")
    images = data["images"].to("cuda")
    labels = data["labels"].long().to("cuda")
    paths = data["class_path"]
    class_name = data["class_name"]
    idx = data["idx"]

    return images, labels, paths, class_name, idx

# -----------------------
# MixUp / CutMix
# -----------------------

_mixer = None

def get_mixer():
    """Built lazily so parallel_state is initialized. One RNG stream per
    data-parallel rank; tensor-parallel ranks in the same group draw identically."""
    global _mixer
    if _mixer is None:
        args = get_args()
        _mixer = MixupCutmix(
            num_classes=args.num_classes,
            image_size=args.img_size,
            mixup_alpha=args.mixup_alpha,
            cutmix_alpha=args.cutmix_alpha,
            prob=args.mix_prob,
            switch_prob=args.mix_switch_prob,
            seed=args.seed,
            dp_rank=parallel_state.get_data_parallel_rank(),
        )
    return _mixer

# -----------------------
# Forward step
# -----------------------

def forward_step(data_iterator, model):
    args = get_args()
    timers = get_timers()
    timers("batch").start()
    images, labels, paths, class_name, idx = get_batch(data_iterator)

    # Training: mix images and build soft targets [B, num_classes].
    # Eval (model.eval() is set by Megatron's evaluate loop): clean images, hard labels.
    is_training = model.training
    use_mix = is_training and args.mix_prob > 0 and (args.mixup_alpha > 0 or args.cutmix_alpha > 0)
    if use_mix:
        images, targets = get_mixer()(images, labels)
    else:
        targets = labels

    timers("batch").stop()
    #for info in zip(paths, labels, class_name):
    #    print(f"DEBUG: paths and labels: {info}")

    '''for name, param in model.named_parameters():
        if param is None:
            print(f"{name} is none")
        flat = param.data.view(-1)  # flatten tensor
        print(f"{name}: {flat[:5]}")'''

    logits = model(images)

    def loss_func(output_tensor):
        #assert False
        logits = output_tensor.float()
        if is_training:
            # Works with both soft (mixed) and hard targets.
            loss = F.cross_entropy(logits, targets, label_smoothing=args.label_smoothing)
        else:
            # Plain CE on eval so val loss stays comparable across runs.
            loss = F.cross_entropy(logits, labels)

        # Accuracy against the dominant label. With mixing on, training
        # accuracy is only a rough signal; val accuracy is what counts.
        acc_labels = targets.argmax(dim=-1) if targets.dim() == 2 else labels

        with torch.no_grad():
            # ---- Top-1 accuracy ----
            _, preds = torch.max(logits, dim=-1)

            top1_acc = (preds == acc_labels).float().mean()

            # ---- Top-5 accuracy ----
            top5_preds = logits.topk(min(logits.size()[-1],5), dim=-1).indices
            top5_acc = (
                top5_preds.eq(acc_labels.unsqueeze(-1))
                .any(dim=-1)
                .float()
                .mean())
        loss_dict = {
            "loss": loss,
            "top1_acc": top1_acc,
            "top5_acc": top5_acc,
        }

        return loss, loss_dict

    return logits, loss_func

# -----------------------
# Extra args
# -----------------------

def add_vit_args(parser):
    group = parser.add_argument_group("ViT")

    # Regularization (defaults follow DeiT). Set --mix-prob 0 to disable mixing.
    group.add_argument("--mixup-alpha", type=float, default=0.8,
                       help="MixUp Beta(alpha, alpha); 0 disables MixUp.")
    group.add_argument("--cutmix-alpha", type=float, default=1.0,
                       help="CutMix Beta(alpha, alpha); 0 disables CutMix.")
    group.add_argument("--mix-prob", type=float, default=1.0,
                       help="Probability of applying MixUp/CutMix to a batch.")
    group.add_argument("--mix-switch-prob", type=float, default=0.5,
                       help="Probability of CutMix (vs MixUp) when both are enabled.")
    group.add_argument("--label-smoothing", type=float, default=0.1,
                       help="Label smoothing for the training loss.")

    return parser

# -----------------------
# Main
# -----------------------

if __name__ == "__main__":
    pretrain(
        train_valid_test_datasets_provider,
        model_provider,
        ModelType.encoder_or_decoder,
        forward_step,
        extra_args_provider=add_vit_args,
    )