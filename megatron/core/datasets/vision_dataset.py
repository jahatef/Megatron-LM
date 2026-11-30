import os
import json
import hashlib
import numpy as np
import torch
from typing import Dict, Optional, Union, List, Tuple
from collections import OrderedDict
from abc import ABC
from PIL import Image
from megatron.core.datasets.megatron_dataset import MegatronDataset
from torchvision import transforms
from megatron.core.datasets.utils import Split
import traceback

class VisionLowLevelDataset:
    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]

    def pad_to_multiple(self, multiple: int):
        n = len(self.samples)
        if n % multiple == 0:
            return

        target = ((n // multiple) + 1) * multiple
        deficit = target - n

        # deterministic padding (no randomness)
        pad = self.samples[:deficit]
        self.samples = self.samples + pad
        #print(f"DEBUG: padded!")

import json
import hashlib
import numpy as np
import torch
from typing import Dict, Optional, Union, List
from collections import OrderedDict
from abc import ABC
from PIL import Image

class MegatronVisionDataset(MegatronDataset):
    """Megatron-compatible vision dataset.

    Returns:
        {
            "images": FloatTensor [C, H, W],
            "labels": LongTensor []
        }
    """

    def __init__(
        self,
        dataset,
        dataset_path: Optional[str],
        indices: np.ndarray,
        num_samples: Optional[int],
        index_split,
        config,
        transform=None,
    ):
        super().__init__(
            dataset=dataset,
            dataset_path=dataset_path,
            indices=indices,
            num_samples=num_samples,
            index_split=index_split,
            config=config,
        )
        self.batch_size = config.batch_size
        image_size = config.image_size
        if index_split == Split.train:
            self.transform = transforms.Compose([
                #transforms.CenterCrop(image_size),
                transforms.RandomResizedCrop(image_size, interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.RandomHorizontalFlip(),
                #transforms.ColorJitter(0.4, 0.4, 0.4, 0.1),
                transforms.RandAugment(num_ops=2, magnitude=9),
                transforms.ToTensor(),
                transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
                transforms.RandomErasing(p=0.25),
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize(image_size, interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.CenterCrop(image_size),
                transforms.ToTensor(),
                transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
            ])

    # ------------------------
    # Required static methods
    # ------------------------

    @staticmethod
    def numel_low_level_dataset(low_level_dataset) -> int:
        return len(low_level_dataset)

    @staticmethod
    def build_low_level_dataset(dataset_path: str, config):
        """Builds a low-level dataset from a directory structure:

        dataset_path/
            class0/
                img1.jpg
            class1/
                img2.jpg
        """
        samples = []
        rng = np.random.default_rng(config.random_seed)
        class_to_idx = {}  
        #print(f"DEBUG: dataset path: {dataset_path}")
        for class_idx, class_name in enumerate(sorted(os.listdir(dataset_path))):
            class_dir = os.path.join(dataset_path, class_name)
            #print(f"DEBUG: class_name: {class_name}")
            if not os.path.isdir(class_dir):
                continue
            class_to_idx[class_name] = class_idx
            for fname in os.listdir(class_dir):
                if fname.lower().endswith((".jpg", ".png", ".jpeg", ".bmp", ".tif")):
                    samples.append(
                        (os.path.join(class_dir, fname), class_idx, class_dir, class_name)
                    )
        #print(f"DEBUG: samples: {samples[:5]}")
        #rng.shuffle(samples)
        #print(f"DEBUG: samples: {samples[:5]}")
        dataset = VisionLowLevelDataset(samples)
        #print(f"DEBUG: pre-padded len: {len(dataset)}")
        dataset.pad_to_multiple(config.batch_size)
        #print(f"DEBUG: post-padded len: {len(dataset)}")

        return dataset

    @staticmethod
    def _key_config_attributes() -> List[str]:
        # Vision-specific knobs that should invalidate cache
        return [
            "random_seed",
            "image_size",
            "split",
            "split_matrix",
        ]

    # ------------------------
    # Dataset interface
    # ------------------------
    def __len__(self):
        if self.num_samples is not None:
            return min(self.num_samples, len(self.indices))
        return len(self.indices)

    def __getitem__(self, idx: int) -> Dict[str, Union[torch.Tensor, np.ndarray]]:
        real_idx = self.indices[idx]
        image_path, label, class_path, class_name = self.dataset[real_idx]
        # Load image
        image = Image.open(image_path).convert("RGB")

        if self.transform is not None:
            image = self.transform(image)
        else:
            # Default: convert to tensor
            image = torch.from_numpy(
                np.array(image)
            )#.permute(2, 0, 1).float() / 255.0
        #print(f"DEBUG: label: {label}, path: {image_path}, class_name: {class_name }")
        #print(f"DEBUG: labels after cast: {torch.tensor(label, dtype=torch.float32)}")

        #traceback.print_stack()


        return {
            "images": image,
            #"labels": torch.tensor(label, dtype=torch.long),
            "labels": torch.tensor(label, dtype=torch.float32),
            "class_path": class_path, 
            "class_name": class_name,
            "idx": torch.tensor(idx, dtype=torch.float32)
        }
