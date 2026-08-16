"""End-to-end training step benchmark: forward + TCL-loss backward + optimizer.step.

Confirm the selective_scan CUDA backend resolves the speed blocker
(torch fallback was ~4.9s/step per prior session).
"""
import os, sys, time, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch

DATASET = r"F:\CV-research-2026\data\raw\DeepCrack"


def make_args(tcl_ratio=0.3):
    a = argparse.Namespace()
    a.device = 'cuda'; a.dataset_path = DATASET; a.phase = 'train'
    a.dataset_mode = 'crack'; a.batch_size_train = 1; a.batch_size_test = 1
    a.batch_size = 1; a.serial_batches = True; a.num_threads = 0
    a.load_width = 512; a.load_height = 512
    a.BCELoss_ratio = 0.87; a.DiceLoss_ratio = 0.13
    a.TCL_ratio = tcl_ratio; a.TCL_delta = 2.0; a.TCL_w_dilate = 1.0
    a.TCL_w_hallu = 0.0; a.TCL_use_hallu = False
    return a


if __name__ == "__main__":
    args = make_args()
    torch.manual_seed(42)
    from models import build_MixerCSeg
    from datasets import create_dataset

    model, criterion = build_MixerCSeg(args)
    model.train(); criterion.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4)

    ds = create_dataset(args)
    batches = [next(iter(ds)) for _ in range(1)]  # same image, reuse for timing
    data = batches[0]
    x = data['image'].to('cuda'); t = data['label'].to('cuda')

    # warmup
    for _ in range(2):
        out = model(x); loss = criterion(out, t.float())
        optimizer.zero_grad(); loss.backward(); optimizer.step()
    torch.cuda.synchronize()

    t0 = time.time()
    n = 3
    for _ in range(n):
        out = model(x); loss = criterion(out, t.float())
        optimizer.zero_grad(); loss.backward(); optimizer.step()
    torch.cuda.synchronize()
    per = (time.time() - t0) / n
    print(f"TCL_ratio={args.TCL_ratio} | step time = {per*1000:.0f} ms  ({per:.2f}s)")
    print(f"(torch fallback was ~4.9 s/step; speedup={4900/max(per*1000,1):.0f}x)")
