#!/bin/bash

# OmniFlow Policy Training Script
# Flow Matching-based Imitation Learning with SigLIP-2 Encoder
# Environment: LIBERO (similar to SmolVLA configuration)

# Activate conda environment
source ~/anaconda3/etc/profile.d/conda.sh
conda activate lerobot
# 使用CPU进行模拟环境
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export TOKENIZERS_PARALLELISM=false
export HF_HUB_DOWNLOAD_TIMEOUT=120
export HF_HUB_ETAG_TIMEOUT=120

# Physical GPU to use for training. accelerate's --gpu_ids below selects it.
GPU_ID=${GPU_ID:-0}
export CUDA_VISIBLE_DEVICES=0,1,2,3
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
THERMAL_MAX_TEMP=${THERMAL_MAX_TEMP:-75}

# 显示使用的CUDA设备
echo "当前可见CUDA设备: $CUDA_VISIBLE_DEVICES；accelerate 将使用物理 GPU ${GPU_ID}"
GPU_TEMP=$(nvidia-smi --id="${GPU_ID}" --query-gpu=temperature.gpu --format=csv,noheader,nounits | head -n 1 | tr -d ' ')
if [ -z "${GPU_TEMP}" ]; then
    echo "错误: 无法读取 GPU ${GPU_ID} 温度，停止启动训练。"
    exit 1
fi
echo "当前物理 GPU ${GPU_ID} 温度: ${GPU_TEMP}C"
if [ "${GPU_TEMP}" -ge "${THERMAL_MAX_TEMP}" ]; then
    echo "错误: GPU ${GPU_ID} 温度 ${GPU_TEMP}C >= ${THERMAL_MAX_TEMP}C，停止启动训练。"
    echo "如确认散热正常并仍要启动，可设置更高阈值: THERMAL_MAX_TEMP=90 GPU_ID=${GPU_ID} bash train_omniflow.sh"
    exit 1
fi



# Define log file
LOG_FILE="accelerate_run_omniflow_libero_multi_suite_a.log"
echo "开始新的训练，日志将写入 $LOG_FILE"

# DATASET_REPO_ID="lerobot/pusht"
# ENV_TYPE="pusht"
# # ENV_TASK="libero_spatial,libero_object,libero_goal,libero_10"
# ENV_TASK="PushT-v0"

# Dataset and environment configuration
DATASET_REPO_ID="HuggingFaceVLA/libero"
ENV_TYPE="libero"
# ENV_TASK="libero_spatial,libero_object,libero_goal,libero_10"
ENV_TASK="libero_10"
OUTPUT_DIR="outputs/train/omniflow_libero_multi_suite_a"
echo "训练输出将保存到 $OUTPUT_DIR" 

echo "准备清理之前的训练输出目录..."
rm -rf "$OUTPUT_DIR"
rm -f "$LOG_FILE"
pkill -f lerobot_train.py

# Training hyperparameters
BATCH_SIZE=32
NUM_WORKERS=12
STEPS=100000
LOG_FREQ=10
SAVE_FREQ=10000  # 减少保存频率，节省磁盘空间
EVAL_FREQ=1000  # 减少评估频率，加快训练速度
EVAL_BATCH_SIZE=1
EVAL_N_EPISODES=1  # 增加评估episode数量，更准确的评估



# Flow matching specific
NUM_INFERENCE_STEPS=20



# Optimization parameters
LEARNING_RATE=3e-4  # 1e-2 可能太激进，1e-3 更稳定
WEIGHT_DECAY=1e-6
GRADIENT_CLIP_NORM=1.0  # 梯度裁剪，防止梯度爆炸
WARMUP_STEPS=1000  # warmup 步数
# freeze_vision_backbone
FREEZE_VISION_BACKBONE=true  # 是否冻结视觉骨干网络，减少训练时间和内存占用
VISION_BACKBONE="vit_small_patch16_dinov3.lvd1689m"  # 使用 HuggingFace 模型 ID，确保与配置文件一致

# Temporal settings
HORIZON=16
N_OBS_STEPS=2 # 16帧里面有4帧历史，未来12帧需要预测
N_ACTION_STEPS=8

# Wandb logging
WANDB_PROJECT="omniflow-libero"
WANDB_NOTE="flow_libero_velocity_flow with dit_ot batch time sampling"

# Seed
SEED=1000

# Resume training (可选)
# RESUME_CHECKPOINT="${OUTPUT_DIR}/checkpoints/latest"  # 取消注释以恢复训练

# Print configuration
echo "================================"
echo "OmniFlow Training Configuration"
echo "================================"
echo "Dataset: ${DATASET_REPO_ID}"
echo "Task: ${ENV_TASK}"
echo "Output: ${OUTPUT_DIR}"
echo "Batch size: ${BATCH_SIZE}"
echo "Steps: ${STEPS}"
echo "Learning rate: ${LEARNING_RATE}"
echo "Vision backbone: ${VISION_BACKBONE}"
echo "Gradient clip: ${GRADIENT_CLIP_NORM}"
echo "================================"
echo ""

# 1. 检查文件是否存在
if [ ! -f "src/lerobot/scripts/lerobot_train.py" ]; then
    echo "❌ 错误: 找不到训练脚本，请在项目根目录运行此脚本！"
    exit 1
fi

# 2. GPU_ID selects the physical GPU through accelerate --gpu_ids.
echo "🚀 正在启动前台测试..."

# nohup accelerate launch \
#     --num_machines=1 \
#     --multi_gpu \
#     --num_processes=4 \
#     --mixed_precision=bf16 \
#     --gradient_accumulation_steps=4 \
#     --gpu_ids=0,1,2,3 \
# Run training with accelerate
echo "🚀 启动训练..."
nohup accelerate launch \
    --num_machines=1 \
    --num_processes=1 \
    --mixed_precision=bf16 \
    --gpu_ids=${GPU_ID} \
    -m lerobot.scripts.lerobot_train \
        --policy.type=omniflow \
        --policy.device=cuda \
        --policy.push_to_hub=false \
        --policy.num_inference_steps=${NUM_INFERENCE_STEPS} \
        --policy.horizon=${HORIZON} \
        --policy.n_obs_steps=${N_OBS_STEPS} \
        --policy.n_action_steps=${N_ACTION_STEPS} \
        --policy.optimizer_lr=${LEARNING_RATE} \
        --policy.scheduler_warmup_steps=${WARMUP_STEPS} \
        --policy.freeze_vision_backbone=${FREEZE_VISION_BACKBONE} \
        --policy.vision_backbone=${VISION_BACKBONE} \
        --dataset.repo_id=${DATASET_REPO_ID} \
        --env.type=${ENV_TYPE} \
        --env.task=${ENV_TASK} \
        --batch_size=${BATCH_SIZE} \
        --num_workers=${NUM_WORKERS} \
        --steps=${STEPS} \
        --log_freq=${LOG_FREQ} \
        --save_freq=${SAVE_FREQ} \
        --eval_freq=${EVAL_FREQ} \
        --eval.batch_size=${EVAL_BATCH_SIZE} \
        --eval.n_episodes=${EVAL_N_EPISODES} \
        --output_dir=${OUTPUT_DIR} \
        --job_name=omniflow_libero_training \
        --wandb.enable=true \
        --wandb.project=${WANDB_PROJECT} \
        --wandb.disable_artifact=true \
        --wandb.notes="${WANDB_NOTE}" \
        --seed=${SEED} > "$LOG_FILE" 2>&1 < /dev/null &

PID=$!
    disown "$PID"
echo ""
echo "================================"
echo "Training started with PID: $PID"
echo "Log file: $LOG_FILE"
echo "================================"
echo "Useful commands:"
echo "  Monitor log: tail -f $LOG_FILE"
echo "  Check GPU:   nvidia-smi"
echo "  Stop train:  kill $PID"
echo "  Check process: ps -p $PID"
echo "================================"
echo ""
echo "Training has been fully detached from this shell."
echo "To monitor manually, run: tail -f $LOG_FILE"
