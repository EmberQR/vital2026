#!/bin/bash

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
TRAIN_SCRIPT="${SCRIPT_DIR}/curriculum.py"

MODEL_PATH="${MODEL_PATH:-/path/to/Qwen3-VL-8B-Instruct}"
DECODER_PATH="${DECODER_PATH:-/path/to/Qwen3-1.7B}"
TRAIN_JSON="${TRAIN_JSON:-/path/to/train.json}"
OUTPUT_DIR="${OUTPUT_DIR:-${SCRIPT_DIR}/output}"

TARGET_EBS=48
PER_DEVICE_BS=3
LEARNING_RATE=2e-5
LORA_R=64
LORA_ALPHA=128
EPOCHS_P1=5
EPOCHS_P2=5
EPOCHS_P3=10

MODE=${1:-debug}
GPUS=${2:-0}

COMMON_ARGS="--model_path $MODEL_PATH \
  --decoder_path $DECODER_PATH \
  --train_json $TRAIN_JSON \
  --per_device_train_batch_size $PER_DEVICE_BS \
  --learning_rate $LEARNING_RATE \
  --lora_r $LORA_R \
  --lora_alpha $LORA_ALPHA \
  --epochs_phase1 $EPOCHS_P1 \
  --epochs_phase2 $EPOCHS_P2 \
  --epochs_phase3 $EPOCHS_P3"

case $MODE in
  debug)
    echo "=========================================="
    echo " VITAL Debug Mode (GPU ${GPUS})"
    echo "=========================================="
    CUDA_VISIBLE_DEVICES=${GPUS%%,*} python $TRAIN_SCRIPT \
      $COMMON_ARGS \
      --max_samples 32 \
      --epochs_phase1 2 --epochs_phase2 2 --epochs_phase3 2 \
      --per_device_train_batch_size 4 \
      --gradient_accumulation_steps 1 \
      --logging_steps 1 \
      --save_steps 9999 \
      --lora_r 16 --lora_alpha 32 \
      --output_dir "${OUTPUT_DIR}_debug"
    ;;

  multi)
    IFS=',' read -ra GPU_ARRAY <<< "$GPUS"
    NUM_GPUS=${#GPU_ARRAY[@]}
    ACCUM=$((TARGET_EBS / (NUM_GPUS * PER_DEVICE_BS)))
    if [ $ACCUM -lt 1 ]; then ACCUM=1; fi
    EFFECTIVE_BS=$((NUM_GPUS * PER_DEVICE_BS * ACCUM))

    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

    echo "=========================================="
    echo " VITAL Curriculum Training"
    echo "=========================================="
    echo " GPUs:    ${GPUS} (${NUM_GPUS} cards)"
    echo " BS/GPU:  ${PER_DEVICE_BS}, Accum: ${ACCUM}, EBS: ${EFFECTIVE_BS}"
    echo " Phases:  P1=${EPOCHS_P1}ep, P2=${EPOCHS_P2}ep, P3=${EPOCHS_P3}ep"
    echo "=========================================="

    CUDA_VISIBLE_DEVICES=${GPUS} torchrun \
      --nproc_per_node=${NUM_GPUS} \
      --master_port=$((29500 + RANDOM % 100)) \
      $TRAIN_SCRIPT \
      $COMMON_ARGS \
      --gradient_accumulation_steps $ACCUM \
      --output_dir "${OUTPUT_DIR}"
    ;;

  *)
    echo "Usage: bash run_train.sh {debug|multi} [GPU_IDS]"
    echo ""
    echo "Environment variables:"
    echo "  MODEL_PATH   - Path to Qwen3-VL-8B-Instruct"
    echo "  DECODER_PATH - Path to Qwen3-1.7B"
    echo "  TRAIN_JSON   - Training data JSON (comma-separated for multiple)"
    echo "  OUTPUT_DIR   - Output directory"
    exit 1
    ;;
esac
