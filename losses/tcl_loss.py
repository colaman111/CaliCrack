"""
Thickness-Calibration Loss (TCL) — CaliCrack 的核心损失。

动机（来自误差分析）：
  MixerCSeg/FGOS-Net/RIFT 三篇 2026 SOTA 都用朴素 BCE+Dice，导致预测裂缝「过厚」：
  误差分解显示 66% 的 FP 是「边界膨胀」(距 GT 裂纹 <3px 的过厚预测)，
  另有 33% 是「纹理幻觉」(距 GT 裂纹 >=3px 的孤立误检)。

机制：
  对每个背景像素 x，计算 d(x) = 到 GT 裂纹边界的欧氏距离。
   - 过厚带 (0 < d <= delta)：裂缝的真实厚度外的一圈，模型常在此"多涂"→ 高权重惩罚 pred 高。
   - 幻觉区 (d > delta)：远离裂纹的孤立误检 → 按距离加权惩罚（可选，默认关闭以聚焦厚度）。

与 boundary loss (Kervadec 2019) 的区别：boundary loss 用距离解决"类别不平衡/边界定位"，
本损失用「到边界的距离带」显式建模「细结构的厚度」，惩罚的是"预测比真实裂缝厚"。
"""
import torch
import torch.nn as nn
import numpy as np
from scipy.ndimage import distance_transform_edt


def distance_to_boundary(gt_mask: np.ndarray) -> np.ndarray:
    """到 GT 裂纹边界的距离：裂纹内部=0，背景像素=到最近裂纹像素的欧氏距离。
    gt_mask: (H, W) uint8 0/1
    """
    # 裂纹内部→0；背景→到裂纹的距离
    return distance_transform_edt(1 - gt_mask)


class ThicknessCalibrationLoss(nn.Module):
    def __init__(self, delta: float = 2.0, w_dilate: float = 1.0,
                 w_hallu: float = 0.0, use_hallu: bool = False):
        """
        delta: 过厚带宽度(px)。0 < d <= delta 视为"预测过厚"区域。
        w_dilate: 过厚带惩罚权重。
        w_hallu: 幻觉区惩罚权重（默认 0，聚焦厚度校准这个 SOTA 全漏的维度）。
        """
        super().__init__()
        self.delta = delta
        self.w_dilate = w_dilate
        self.w_hallu = w_hallu
        self.use_hallu = use_hallu

    def forward(self, pred_logits: torch.Tensor, gt: torch.Tensor):
        """pred_logits: (B,1,H,W) 未过 sigmoid 的 logit；gt: (B,1,H,W) 0/1。"""
        B = pred_logits.shape[0]
        P = torch.sigmoid(pred_logits)
        losses = []
        for b in range(B):
            g = gt[b, 0].detach().cpu().numpy().astype(np.uint8)
            d = distance_to_boundary(g)                       # (H,W) float
            d_t = torch.from_numpy(d).float().to(pred_logits.device)

            bg = (gt[b, 0] == 0)                              # 背景像素
            p_bg = P[b, 0][bg]
            d_bg = d_t[bg]

            # 过厚带：0 < d <= delta
            dilate_mask = (d_bg > 0) & (d_bg <= self.delta)
            w = dilate_mask.float() * self.w_dilate

            if self.use_hallu and self.w_hallu > 0:
                hallu_mask = d_bg > self.delta
                w = w + hallu_mask.float() * self.w_hallu

            if w.sum() > 0:
                loss = (w * p_bg).sum() / w.sum()             # 加权平均惩罚
            else:
                loss = p_bg.sum() * 0.0                       # 无背景→0 (与图无关)
            losses.append(loss)
        return torch.stack(losses).mean()


if __name__ == "__main__":
    # 快速自检：构造一个 GT 细裂纹 + 一个"过厚"预测，验证损失对过厚更敏感
    torch.manual_seed(0)
    H = W = 64
    gt = np.zeros((H, W), np.uint8)
    gt[30:34, 20:44] = 1  # 一条水平细裂纹(4px 宽)

    # 预测 A：准确(与 GT 一致)
    logitA = torch.zeros(1, 1, H, W)
    logitA[0, 0, 30:34, 20:44] = 5.0
    # 预测 B：过厚(向上下各扩 2px)
    logitB = torch.zeros(1, 1, H, W)
    logitB[0, 0, 28:36, 20:44] = 5.0

    gt_t = torch.from_numpy(gt).float().unsqueeze(0).unsqueeze(0)

    for use_hallu in (False, True):
        loss_fn = ThicknessCalibrationLoss(delta=2.0, w_hallu=0.3, use_hallu=use_hallu)
        la = loss_fn(logitA, gt_t)
        lb = loss_fn(logitB, gt_t)
        print(f"[use_hallu={use_hallu}] 准确预测 TCL={la.item():.4f}  过厚预测 TCL={lb.item():.4f}  "
              f"(过厚应显著更高: {lb.item() > la.item()})")

        # 梯度回传自检
        logit = torch.zeros(1, 1, H, W, requires_grad=True)
        logit.data[0, 0, 28:36, 20:44] = 5.0
        loss = loss_fn(logit, gt_t)
        loss.backward()
        print(f"              梯度非零: {logit.grad.abs().sum().item() > 0}")
