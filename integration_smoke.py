"""CaliCrack 集成审计（Task #5）：在真实 DeepCrack 数据上复刻 train_one_epoch 路径。

审计项（paper-research §3.3 checklist）：
  1. build_MixerCSeg 完整构建（mmcv + selective_scan_cuda_oflex 导入链）
  2. create_dataset 读取真实 train 数据
  3. 模型前向输出形状 (B,1,H,W) logits
  4. TCL 复合损失：非零、TCL 分量存在
  5. 反向传播梯度流到模型参数
  6. TCL_ratio=0 时回退到纯基线（无 TCL 分量、loss 形状一致）
"""
import os
import sys
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import numpy as np

DATASET = r"F:\CV-research-2026\data\raw\DeepCrack"


def make_args(tcl_ratio=0.3):
    a = argparse.Namespace()
    a.device = 'cuda'
    a.dataset_path = DATASET
    a.phase = 'train'
    a.dataset_mode = 'crack'
    a.batch_size_train = 1
    a.batch_size_test = 1
    a.batch_size = 1             # create_dataset 用 args.batch_size（main.py 里 = batch_size_train）
    a.serial_batches = True      # 顺序取前 N 张，可复现
    a.num_threads = 0
    a.load_width = 512
    a.load_height = 512
    a.BCELoss_ratio = 0.87
    a.DiceLoss_ratio = 0.13
    a.TCL_ratio = tcl_ratio
    a.TCL_delta = 2.0
    a.TCL_w_dilate = 1.0
    a.TCL_w_hallu = 0.0
    a.TCL_use_hallu = False
    return a


def audit_step(args, tag, seed=42):
    from models import build_MixerCSeg
    from datasets import create_dataset

    torch.manual_seed(seed)
    np.random.seed(seed)
    model, criterion = build_MixerCSeg(args)
    model.train()
    criterion.train()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[{tag}] model built | params={n_params/1e6:.2f}M")

    ds = create_dataset(args)
    it = iter(ds)
    data = next(it)
    x = data['image'].to(args.device)
    t = data['label'].to(args.device)
    print(f"[{tag}] batch: x={tuple(x.shape)} {x.dtype} | t={tuple(t.shape)} {t.dtype} | gt vals={torch.unique(t).tolist()}")

    out = model(x)
    print(f"[{tag}] forward out={tuple(out.shape)} {out.dtype} (expect (1,1,512,512))")

    loss = criterion(out, t.float())
    last = criterion.last if hasattr(criterion, 'last') else None
    print(f"[{tag}] fused loss={loss.item():.6f} | components bce={last['bce'].item():.6f} dice={last['dice'].item():.6f} tcl={last['tcl']}")

    loss.backward()
    g_norm = sum(p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None)
    print(f"[{tag}] backward OK | total |grad|={g_norm:.3e}")
    return model, criterion, loss, g_norm


if __name__ == "__main__":
    print("=" * 70)
    print("AUDIT A: TCL ON (TCL_ratio=0.3)")
    m1, c1, l1, g1 = audit_step(make_args(0.3), "TCL_on ")
    assert c1.last['tcl'] is not None, "TCL component missing!"
    assert l1.item() > 0, "loss=0, dead loss!"
    assert g1 > 0, "no gradient!"

    print("=" * 70)
    print("AUDIT B: TCL OFF (TCL_ratio=0.0) baseline fallback")
    m2, c2, l2, g2 = audit_step(make_args(0.0), "TCL_off")
    assert c2.last['tcl'] is None, "TCL_ratio=0 must disable TCL!"
    assert g2 > 0, "baseline no gradient!"

    print("=" * 70)
    # Same seed + same first image -> same random-init model, so comparisons are valid.
    # A) additive structure: fused == 0.87*bce + 0.13*dice + ratio*tcl (TCL on)
    f_a = 0.87 * c1.last['bce'].item() + 0.13 * c1.last['dice'].item() + 0.3 * c1.last['tcl'].item()
    # B) TCL off: fused == 0.87*bce + 0.13*dice
    f_b = 0.87 * c2.last['bce'].item() + 0.13 * c2.last['dice'].item()
    # C) same model+image: TCL_on fused == baseline fused + 0.3*tcl
    c_check = abs(l1.item() - (l2.item() + 0.3 * c1.last['tcl'].item()))

    print(f"A) additive structure: fused={l1.item():.6f} vs 0.87bce+0.13dice+0.3tcl={f_a:.6f}")
    print(f"B) baseline structure:  fused={l2.item():.6f} vs 0.87bce+0.13dice={f_b:.6f}")
    print(f"C) same model+img: fused(TCL_on) - [baseline + 0.3*tcl] = {c_check:.6e}")
    ok = abs(f_a - l1.item()) < 1e-4 and abs(f_b - l2.item()) < 1e-4 and c_check < 1e-4
    print("\n[OK] integration audit passed" if ok else "\n[WARN] TCL structure mismatch - check integration")
