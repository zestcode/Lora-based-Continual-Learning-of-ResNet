"""
train/distill_loss.py

DistillationLoss
----------------
复合损失 = (1 - alpha) × CrossEntropy(student, hard_labels)
         +       alpha × T² × KLDiv(student_soft ‖ teacher_soft)

原理：
  - CE 部分：直接优化猫科 hard label，拉高猫科准确率。
  - KL 部分：让 student 的输出分布贴近 teacher（原始 ResNet50）的分布。
    Temperature T 软化两侧的 softmax，使 900+ 非猫科类的相对概率关系
    也被保留下来（暗知识），防止灾难性遗忘。
  - T² 补偿因子：KL 梯度在 softmax 温度缩放后幅度缩小 T²，
    乘回 T² 使两个损失项量纲对齐。

使用示例：
    criterion = DistillationLoss(T=4.0, alpha=0.5)
    loss = criterion(student_logits, teacher_logits, labels)
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch.nn as nn
import torch.nn.functional as F


class DistillationLoss(nn.Module):
    """
    Parameters
    ----------
    T     : float
        温度系数。T=1 退化为标准 softmax；T=4 常用于图像分类蒸馏。
    alpha : float ∈ [0, 1]
        KL 损失权重。0 = 纯 CE；1 = 纯蒸馏；0.5 两者各半。
    """

    def __init__(self, T: float = 4.0, alpha: float = 0.5):
        super().__init__()
        if not (0.0 <= alpha <= 1.0):
            raise ValueError(f"alpha 需在 [0, 1] 内，当前值: {alpha}")
        if T <= 0:
            raise ValueError(f"T 需大于 0，当前值: {T}")
        self.T     = T
        self.alpha = alpha
        self._ce   = nn.CrossEntropyLoss()

    def forward(self, student_logits, teacher_logits, labels):
        """
        Parameters
        ----------
        student_logits : Tensor (B, C)  学生模型原始 logits
        teacher_logits : Tensor (B, C)  教师模型原始 logits（detach 后传入）
        labels         : Tensor (B,)    真实 hard labels

        Returns
        -------
        Tensor (scalar)  加权复合损失
        """
        # ── 硬标签 CE 损失 ────────────────────────────────────────────────────
        ce_loss = self._ce(student_logits, labels)

        # ── 软标签 KL 蒸馏损失 ────────────────────────────────────────────────
        # log_softmax(student / T)：数值稳定，供 kl_div 使用
        student_log_soft = F.log_softmax(student_logits / self.T, dim=1)
        # softmax(teacher / T)：教师软标签目标
        teacher_soft     = F.softmax(teacher_logits  / self.T, dim=1)

        # kl_div 期望 input=log_prob, target=prob, reduction='batchmean'
        # 乘 T² 补偿梯度幅度缩放
        kl_loss = (
            F.kl_div(student_log_soft, teacher_soft, reduction="batchmean")
            * (self.T ** 2)
        )

        return (1.0 - self.alpha) * ce_loss + self.alpha * kl_loss

    def extra_repr(self) -> str:
        return f"T={self.T}, alpha={self.alpha}"
