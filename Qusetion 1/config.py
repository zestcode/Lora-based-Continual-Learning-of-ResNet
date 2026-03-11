"""
config.py
全局配置中枢 —— 所有模块均从此文件 import 常量，消除魔法数字。
"""

import os
import sys

# Windows: 禁用 torch.compile / dynamo
os.environ["TORCHDYNAMO_DISABLE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
import torch._dynamo
torch._dynamo.disable()

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# ── 路径 ───────────────────────────────────────────────────────────────────────
from pathlib import Path

BASE_DIR       = Path(__file__).parent
HF10K_CSV      = BASE_DIR / "imagenet_hf_10k.csv"     # 原始全量数据（cat + non-cat）
TRAIN_CSV      = BASE_DIR / "train_lora.csv"           # make_splits.py 生成
VAL_CSV        = BASE_DIR / "val_lora.csv"             # 1:3 平衡验证集（cat:noncat）
VAL_FULL_CSV   = BASE_DIR / "val_lora_full.csv"        # 全量 20%（报告用）
TEST_CSV       = BASE_DIR / "test.csv"                 # ILSVRC2012_img_val，不变
CHECKPOINT_DIR = BASE_DIR / "checkpoints"
RESULTS_CSV    = BASE_DIR / "results_summary.csv"

# ── 猫科标签 ───────────────────────────────────────────────────────────────────
CAT_LABELS = list(range(281, 294))      # 13 类，0-indexed（281~293）
CAT_LABEL_NAMES = {
    281: "tabby cat",
    282: "tiger cat",
    283: "Persian cat",
    284: "Siamese cat",
    285: "Egyptian cat",
    286: "cougar",
    287: "lynx",
    288: "leopard",
    289: "snow leopard",
    290: "jaguar",
    291: "lion",
    292: "tiger",
    293: "cheetah",
}
NUM_CLASSES = 1000

# ── LoRA 超参（固定，不参与网格搜索）──────────────────────────────────────────
LORA_R       = 8
LORA_ALPHA   = 16
LORA_DROPOUT = 0.05

# ResNet50 Bottleneck: conv2 是唯一的 3×3 卷积。
# layer3: 6 个 block；layer4: 3 个 block。
# 仅注入这 9 个模块，控制可训练参数量。
LORA_TARGET_MODULES = (
    [f"layer3.{b}.conv2" for b in range(6)] +
    [f"layer4.{b}.conv2" for b in range(3)]
)

# ── 训练通用常量 ───────────────────────────────────────────────────────────────
NUM_EPOCHS     = 5
NUM_WORKERS    = 4
WEIGHT_DECAY   = 1e-2
GRAD_CLIP_NORM = 1.0
RANDOM_SEED    = 42

# ── 知识蒸馏超参 ──────────────────────────────────────────────────────────────
# alpha : 蒸馏 KL 损失的权重；(1-alpha) 为硬标签 CE 损失权重
# T     : 温度系数（越高 → 软标签越平滑，暗知识迁移越充分）
DISTILL_ALPHA = 0.5
DISTILL_T     = 4.0

# ── 投影先验（训练/验证集 1:3 采样比例：猫科 25%，非猫科 75%）─────────────────
# projected_acc = 0.25 × cat_acc + 0.75 × noncat_acc
CAT_PRIOR     = 0.01
NON_CAT_PRIOR = 0.99

# ── 网格搜索空间 ───────────────────────────────────────────────────────────────
BATCH_SIZES    = [32, 64, 128]
LEARNING_RATES = [1e-4, 5e-4, 1e-3 ,5e-2,1e-2]

# ── 硬件 ──────────────────────────────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# pin_memory 仅在 CUDA 下有效
PIN_MEMORY = DEVICE.type == "cuda"
