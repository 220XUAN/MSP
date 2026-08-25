#!/bin/bash
# Usage:
# bash train_single.sh <task> <algo> <stage> <checkpoint_path> <task_name> <task_config> <expert_data_num>
# Example:
# bash train_single.sh default_task_14 MSP_RoboTwin 0 null stack_bowls_three demo_clean 50

set -e

### -----------------------------
### 1. Parse command-line arguments
### -----------------------------
task="$1"                # default_task_14
algo="$2"                # MSP_RoboTwin
stage="$3"               # 0 or 1
checkpoint_path="$4"     # ./checkpoints/xxx.pth or null
task_name="$5"           # stack_blocks_two
task_config="$6"         # demo_clean
expert_data_num="$7"     # e.g., 50

### -----------------------------
### 3. Build zarr data path
### -----------------------------
zarr_path="data/${task_name}-${task_config}-${expert_data_num}.zarr"
echo "[INFO] Dataset zarr path = ${zarr_path}"

### -----------------------------
### 4. Automatically build the data if it does not exist
### -----------------------------
if [ ! -d "${zarr_path}" ]; then
    echo "[INFO] Zarr data does not exist. Running process_data_DP.sh ..."
    bash process_data_DP.sh ${task_name} ${task_config} ${expert_data_num}
else
    echo "[INFO] Zarr data already exists. Skipping data processing."
fi

### -----------------------------
### 5. checkpoint_path=null check
### -----------------------------
if [ "${checkpoint_path}" = "null" ]; then
    echo "[INFO] No checkpoint will be loaded"
    ckpt_override="checkpoint_path=null"
else
    echo "[INFO] Using checkpoint_path = ${checkpoint_path}"
    ckpt_override="checkpoint_path=${checkpoint_path}"
fi

### -----------------------------
### 6. Start training
### -----------------------------
echo ""
echo "================ RUNNING TRAINING ================"
echo "task: ${task}"
echo "algo: ${algo}"
echo "stage: ${stage}"
echo "task_name: ${task_name}"
echo "task_config: ${task_config}"
echo "expert_data_num: ${expert_data_num}"
echo "zarr_path: ${zarr_path}"
echo "checkpoint_path: ${checkpoint_path}"
echo "=================================================="
echo ""

python train.py \
    task=${task} \
    algo=${algo} \
    stage=${stage} \
    ${ckpt_override} \
    task.benchmark_name=${task_name} \
    task.dataset.zarr_path="${zarr_path}"
