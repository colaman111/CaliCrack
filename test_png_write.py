"""验证 main.py 测试循环 PNG 保存修复（root_name basename + sigmoid）。

跑 1 张真实 test 图：前向 -> sigmoid 归一 -> imwrite -> 确认文件存在、取值有效。
"""
import os, sys, argparse, tempfile
_cuda_bin = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.0\bin"
if os.path.isdir(_cuda_bin):
    os.add_dll_directory(_cuda_bin)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch

DATASET = r"F:\CV-research-2026\data\raw\DeepCrack"

a = argparse.Namespace()
a.device = 'cuda'; a.dataset_path = DATASET; a.phase = 'test'
a.dataset_mode = 'crack'; a.batch_size_train = 1; a.batch_size_test = 1
a.batch_size = 1; a.serial_batches = True; a.num_threads = 0
a.load_width = 512; a.load_height = 512
a.BCELoss_ratio = 0.87; a.DiceLoss_ratio = 0.13
a.TCL_ratio = 0.3; a.TCL_delta = 2.0; a.TCL_w_dilate = 1.0
a.TCL_w_hallu = 0.0; a.TCL_use_hallu = False

torch.manual_seed(42)
from models import build_MixerCSeg
from datasets import create_dataset

model, _ = build_MixerCSeg(a)
model.eval()

ds = create_dataset(a)
data = next(iter(ds))
x = data['image'].to('cuda')

with torch.no_grad():
    out = model(x)
    out = out[0, 0, ...].cpu().numpy()
    root_name = os.path.splitext(os.path.basename(data["A_paths"][0]))[0]  # 修复后的取法
    out = 255.0 * (1.0 / (1.0 + np.exp(-out.astype(np.float32))))
    out = out.astype(np.uint8)

print("root_name =", repr(root_name), "(should be plain name, no path separators)")
assert "\\" not in root_name and "/" not in root_name, "root_name still has path separators!"

tmp = tempfile.mkdtemp(prefix="pngchk_")
dst = os.path.join(tmp, root_name + "_pre.png")
ok = cv2_ok = None
import cv2
cv2_ok = cv2.imwrite(dst, out)
exists = os.path.exists(dst)
print(f"imwrite return={cv2_ok} | file exists={exists}")
print(f"PNG: shape={out.shape} dtype={out.dtype} min={out.min()} max={out.max()}")

if exists:
    import glob
    n = len(glob.glob(os.path.join(tmp, "*_pre.png")))
    print(f"glob found {n} _pre.png in {tmp}  -> OK" if n == 1 else "glob FAILED")
    print("\n[OK] PNG write fix verified" if (cv2_ok and exists and n == 1) else "\n[FAIL]")
else:
    print("\n[FAIL] PNG not written")
