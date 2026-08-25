#!/bin/bash
# Usage:
# bash train.sh <task> <algo> <task_name> <task_config> <expert_data_num>
# bash train.sh default_task_14 MSP_RoboTwin stack_bowls_three demo_clean 50
# bash eval.sh stack_bowls_three demo_clean demo_clean 50 42 0


# bash train.sh default_task_14 DSP_RoboTwin handover_block demo_clean 50
# bash eval.sh handover_block demo_clean demo_clean 50 42 0

set -e

task="$1"                # default_task_14
algo="$2"                # MSP_RoboTwin
task_name="$3"           # stack_blocks_two
task_config="$4"         # demo_clean
expert_data_num="$5"     # 50

# ---------------------------------------------
# 0. Build data path
# ---------------------------------------------
zarr_path="data/${task_name}-${task_config}-${expert_data_num}.zarr"

echo "[INFO] Zarr path = ${zarr_path}"

if [ ! -d "${zarr_path}" ]; then
    echo "[INFO] Generating zarr dataset ..."
    bash process_data_DP.sh ${task_name} ${task_config} ${expert_data_num}
else
    echo "[INFO] Zarr exists. Skip."
fi

# ---------------------------------------------
# 1. Stage 0 training
# ---------------------------------------------
echo ""
echo "================= STAGE 0: Training VAE ================="
echo ""

python train.py \
    task=${task} \
    algo=${algo} \
    stage=0 \
    checkpoint_path=null \
    task.benchmark_name=${task_name} \
    task.dataset.zarr_path="${zarr_path}"

# ---------------------------------------------
# 2. Automatically find the latest Stage 0 checkpoint
# ---------------------------------------------
echo "[INFO] Searching latest checkpoint from Stage 0 ..."

CHECK_DIR="./experiments/RoboTwin/${task_name}/${algo}/0"
LATEST_RUN=$(ls -td ${CHECK_DIR}/*/ | head -1)

CKPT=$(find "${LATEST_RUN}" -name "multitask_model_epoch_*.pth" | sort | tail -1)

if [ -z "$CKPT" ]; then
    echo "[ERROR] No checkpoint found in Stage 0 directory!"
    exit 1
fi

echo "[INFO] Found checkpoint: $CKPT"

# ---------------------------------------------
# 3. Stage 1 training
# ---------------------------------------------
echo ""
echo "================= STAGE 1: Training MSP ================="
echo ""

python train.py \
    task=${task} \
    algo=${algo} \
    stage=1 \
    checkpoint_path="${CKPT}" \
    task.benchmark_name=${task_name} \
    task.dataset.zarr_path="${zarr_path}"

echo ""
echo "================= STAGE 1 FINISHED ================="

# ---------------------------------------------
# 4. Automatically copy the final Stage 1 checkpoint to ./checkpoints
# ---------------------------------------------
echo "[INFO] Locating Stage 1 latest checkpoint..."

# Stage 1 directory
CHECK_DIR_STAGE1="./experiments/RoboTwin/${task_name}/${algo}/1"

# Find the latest run
LATEST_RUN_STAGE1=$(ls -td ${CHECK_DIR_STAGE1}/*/ | head -1)

# Find the latest Stage 1 checkpoint
CKPT_STAGE1=$(find "${LATEST_RUN_STAGE1}" -name "multitask_model_epoch_*.pth" | sort | tail -1)

if [ -z "$CKPT_STAGE1" ]; then
    echo "[ERROR] Stage 1 checkpoint not found!"
    exit 1
fi

echo "[INFO] Stage1 checkpoint found: $CKPT_STAGE1"

# ---------------------------------------------
# 5. Create the destination folder, then copy and rename
# ---------------------------------------------
DEST_DIR="./checkpoints/${algo}/${task_name}-${task_config}"
mkdir -p "${DEST_DIR}"

# Copy
cp "${CKPT_STAGE1}" "${DEST_DIR}/"

# Extract the epoch number from the filename and strip leading zeros
epoch=$(basename "${CKPT_STAGE1}" | grep -oE '[0-9]+' | sed 's/^0*//')

# If all digits are zero, for example 000000, set it to 0
if [ -z "$epoch" ]; then epoch=0; fi

# Rename
mv "${DEST_DIR}/$(basename ${CKPT_STAGE1})" "${DEST_DIR}/${epoch}.pth"

echo "[INFO] Saved checkpoint as:"
echo "      ${DEST_DIR}/${epoch}.pth"

echo ""
echo "================= ALL DONE ================="

# bash eval.sh place_empty_cup demo_clean demo_clean 50 42 0
