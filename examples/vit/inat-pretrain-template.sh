#!/bin/bash
# Rendered once per config, then run inside a SLURM job by batch_launch_train.sh.
# Optional env vars passed by the launcher:
#   WALLTIME_MINS  - job time limit in minutes; Megatron saves and exits cleanly before it
#   STATUS_PREFIX  - path prefix for <prefix>.iter / <prefix>.done status files

export GPUS_PER_NODE=2
export CUDA_DEVICE_MAX_CONNECTIONS=1
export NUM_NODES=$SLURM_JOB_NUM_NODES
export NODE_RANK=$SLURM_NODEID
export WORLD_SIZE=$(($GPUS_PER_NODE * $NUM_NODES))

IMG_SIZE={{IMG_SIZE}}
ROPE_TYPE="{{ROPE_TYPE}}"
ROPE_BASE_TAG="{{ROPE_BASE_TAG}}"
ROPE_FRACTION="{{ROPE_FRACTION}}"

TRAIN_ITERS=$((79 * 200))
EXIT_MARGIN_MINS=15   # time reserved for the final checkpoint save + startup

# One deterministic name/dir per config, shared by save, load and wandb
RUN_NAME="$ROPE_TYPE-$ROPE_BASE_TAG-$IMG_SIZE-$ROPE_FRACTION-200epochs-pretrain"
CKPT_DIR="/home/hatef.4/megatron/Megatron-LM/pretrain/checkpoints-$ROPE_TYPE-$ROPE_BASE_TAG-$IMG_SIZE-$ROPE_FRACTION-10epochs"
mkdir -p "$CKPT_DIR"

# Resume the same W&B run across restarts. The ID is generated once per training run
# and stored with the checkpoints, so deleting CKPT_DIR (a fresh restart) also gives a
# fresh W&B ID. W&B refuses to reuse the ID of a deleted run, so IDs must not be derived
# from RUN_NAME alone.
WANDB_ID_FILE="$CKPT_DIR/wandb_run_id"
if [ ! -s "$WANDB_ID_FILE" ]; then
  echo "$(printf '%s' "$RUN_NAME" | tr -c 'A-Za-z0-9_-' '_' | cut -c1-100)-${SLURM_JOB_ID:-$(date +%s)}" > "$WANDB_ID_FILE"
fi
export WANDB_RUN_ID=$(cat "$WANDB_ID_FILE")
export WANDB_RESUME=allow

latest_iter() {
  local it
  it=$(cat "$CKPT_DIR/latest_checkpointed_iteration.txt" 2>/dev/null)
  [[ "$it" =~ ^[0-9]+$ ]] && echo "$it" || echo 0
}

record_status() {
  [ -n "$STATUS_PREFIX" ] || return 0
  local it
  it=$(latest_iter)
  echo "$it" > "$STATUS_PREFIX.iter"
  [ "$it" -ge "$TRAIN_ITERS" ] && touch "$STATUS_PREFIX.done"
  return 0
}

# Already finished? Don't burn a job on it.
if [ "$(latest_iter)" -ge "$TRAIN_ITERS" ]; then
  echo "Run already complete at iteration $(latest_iter); nothing to do."
  record_status
  exit 0
fi

# Save a checkpoint and exit cleanly before SLURM's time limit kills the job
EXIT_ARGS=()
if [ -n "$WALLTIME_MINS" ]; then
  EXIT_ARGS=(--exit-duration-in-mins $((WALLTIME_MINS - EXIT_MARGIN_MINS)))
fi

DISTRIBUTED_ARGS=(
    --nproc_per_node $GPUS_PER_NODE
    --nnodes $NUM_NODES
    --master_addr $MASTER_ADDR
    --master_port $MASTER_PORT
    --node_rank $NODE_RANK
)

GPT_MODEL_ARGS=(
    --num-layers 12
    --hidden-size 384
    --num-attention-heads 6
    --seq-length 196
    --max-position-embeddings 196
    --position-embedding-type rope
    --vit-rope-impl {{ROPE_TYPE}}
    #--vit-rotary-base "10,20,30,40,50,60,70,80,90,100,110,120"
    {{ROPE_BASE_LINE}}
    --vit-rotary-fraction {{ROPE_FRACTION}}
    --img-size $IMG_SIZE
    --patch-dim 16
    --attention-backend flash # Can use (flash/fused/unfused/local)
    --transformer-impl transformer_engine
)

TRAINING_ARGS=(
    --micro-batch-size {{MICRO_BATCH}}
    --global-batch-size {{GLOBAL_BATCH}}
    --train-iters $TRAIN_ITERS
    --weight-decay 0.05
    --adam-beta1 0.9
    --adam-beta2 0.95
    --init-method-std 0.02
    --clip-grad 1.0
    --bf16
    --lr 5.0e-4
    --lr-decay-style cosine
    --min-lr 1.0e-5
    --lr-warmup-fraction .05
    --lr-decay-iters $TRAIN_ITERS
    --recompute-granularity selective
    --hidden-dropout 0.0
    --attention-dropout 0.0
    #--profile
    --profile-step-start 3
    --profile-step-end 8
    --use-pytorch-profiler
    --record-memory-history
)

MODEL_PARALLEL_ARGS=(
    --tensor-model-parallel-size 1
    --pipeline-model-parallel-size 1
)

DATA_ARGS=(
    --data-path "/home/hatef.4/datasets/inat-500"
    --dataloader-type 'cyclic'
    --vocab-file "/home/hatef.4/neox/gpt-neox/data/gpt2-vocab.json"
    --merge-file "/home/hatef.4/neox/gpt-neox/data/gpt2-merges.txt"
    --split 80,20,0
    --num-classes 500
)

EVAL_AND_LOGGING_ARGS=(
    --log-interval 20
    --save-interval 790
    --eval-interval 79
    --eval-iters 10
    --tensorboard-log-interval 20
    --tensorboard-dir "/home/hatef.4/megatron/Megatron-LM/logs"
    --ckpt-format torch
    --log-throughput
    --log-device-memory-used
    --log-num-zeros-in-grad
    --log-params-norm
    --timing-log-level 0
    --log-energy
    --wandb-project rope-pretrains-v2
    --save "$CKPT_DIR"
    --load "$CKPT_DIR"
    --save-retain-interval $((790 * 5))
    --wandb-exp-name "$RUN_NAME"
)
export NCCL_DEBUG=WARN

torchrun ${DISTRIBUTED_ARGS[@]} pretrain_vision.py \
    ${GPT_MODEL_ARGS[@]} \
    ${TRAINING_ARGS[@]} \
    ${MODEL_PARALLEL_ARGS[@]} \
    ${DATA_ARGS[@]} \
    ${EVAL_AND_LOGGING_ARGS[@]} \
    ${EXIT_ARGS[@]}
RC=$?

record_status
exit $RC