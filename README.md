# CaliCrack: Thickness-Calibrated Pavement Crack Segmentation

**Thickness-Calibrated Pavement Crack Segmentation with a Distance-Band Boundary Loss**

CaliCrack adds a **Thickness-Calibration Loss (TCL)** to [MixerCSeg](https://github.com/spiderforest/MixerCSeg) (CVPR 2026). Error analysis shows that **~66% of the baseline's false positives come from boundary inflation** — the predicted crack is systematically too thick, inflating the predicted crack width and falsely triggering costly repair decisions. TCL penalizes predicted crack probability inside a fixed distance band `0 < d ≤ δ` around the ground-truth boundary, calibrating the cross-sectional thickness of the prediction toward the annotation without sacrificing recall on thin branches.

On DeepCrack (300/237 split) this raises **precision by +0.136** and **F1 by +0.091** at essentially unchanged mIoU (−0.002), i.e. it removes the over-estimation direction that falsely triggers repairs, at the cost of a systematic under-estimation of ~16% (discussed transparently in the paper).

```
L = α·L_BCE + (1−α)·L_Dice + λ·L_TCL(δ),   α = 0.87, λ = 0.3, δ = 4
```

## News
- Code and all ablation checkpoints (exp02–exp06) released with this repository.
- Built on MixerCSeg (CVPR 2026); see the [original repository](https://github.com/spiderforest/MixerCSeg) for the baseline paper, other datasets (CamCrack79 / Crack500 / CrackMap) and the original checkpoints.

## What is new

| Component | Purpose |
|---|---|
| `losses/tcl_loss.py` | **Thickness-Calibration Loss** — penalizes predicted probability in the over-thick band `0 < d ≤ δ` around the GT boundary (distance field from the GT skeleton). `δ=4`, `λ=0.3`. |
| `main.py` | New flags: `--TCL_ratio`, `--TCL_delta`, `--TCL_w_dilate`, `--TCL_w_hallu`, `--TCL_use_hallu`. `--TCL_ratio 0` = pure baseline. |
| `engine.py` | Logs the bce / dice / tcl loss components separately per epoch. |
| `run_ablation.sh` | One-command reproduction of the full ablation (exp02 baseline → exp06 +hallucination penalty). |

## Installation

```
conda create -n MixerCSeg python=3.10 -y
conda activate MixerCSeg

pip install torch==2.1.0+cu118 torchvision==0.16.0+cu118 torchaudio==2.1.0+cu118 -f https://download.pytorch.org/whl/torch_stable.html

pip install -U openmim
mim install mmcv-full

pip install -r requirements.txt

cd VMamba/models/kernels/selective_scan/
python setup.py install

pip install numpy==1.23
```

> **Windows note:** building the `selective_scan_cuda_oflex` kernel on Windows requires MSVC 14.38 + CUDA 12.0 (see the VMamba setup). If you are on Linux the kernel builds out of the box.

## Data

Download **DeepCrack** from the [original dataset drive](https://drive.google.com/drive/folders/1H-YwfW6gc--23bDyC92kQzTFK1a4KGmW?dmr=1&ec=wgc-drive-%5Bmodule%5D-goto) and set `DS` to the folder that contains `train_img/`, `test_img/` etc.

## Reproduce the ablation

```
bash run_ablation.sh 1
```

This runs, in order, five experiments with unique names (never overwrites a previous run):

| exp | name | TCL_ratio | TCL_delta | note |
|---|---|---|---|---|
| 1 | `exp02_baseline` | 0.0 | 2.0 | pure MixerCSeg baseline |
| 2 | `exp03_tcl03_d2` | 0.3 | 2.0 | proposed scheme |
| 3 | `exp04_tcl03_d4` | 0.3 | 4.0 | wider band (final config) |
| 4 | `exp05_tcl10_d2` | 1.0 | 2.0 | ratio trade-off |
| 5 | `exp06_tcl_hallu` | 0.3 | 2.0 | + hallucination penalty (not kept) |

Set `PY` (default `python3`) and `DS` (the DeepCrack root) before running, e.g.:

```
DS=/data/DeepCrack PY=/opt/conda/envs/MixerCSeg/bin/python bash run_ablation.sh
```

Per experiment the script writes `runlogs/<name>.log` and checkpoints into `checkpoints/<name>/`.

## Pre-trained weights

All ablation checkpoints are included via Git LFS under `checkpoints/` (best + last per config) together with the per-experiment `eval.log`:

- `checkpoints/exp02_baseline/` — baseline (best-mIoU @ epoch 30)
- `checkpoints/exp03_tcl03_d2/`
- `checkpoints/exp04_tcl03_d4/` — **final CaliCrack config** (best-mIoU @ epoch 32)
- `checkpoints/exp05_tcl10_d2/`
- `checkpoints/exp06_tcl_hallu/`

### Test

```
python test.py
```

Set the dataset path at line 17 of `test.py` and the checkpoint path at line 24.

### Evaluate

```
python eval/evaluate.py --result_path [your_results_path]
```

## Main results (DeepCrack, best-mIoU checkpoints)

| Model | P | F1 | mIoU |
|---|---|---|---|
| MixerCSeg baseline (our reproduction) | 0.5251 | 0.6808 | 0.8436 |
| **CaliCrack (ours, TCL δ=4)** | **0.6614** | **0.7720** | 0.8417 |

Precision +0.136, F1 +0.091, mIoU −0.002. Precision gains come at a slight recall cost (0.9679 → 0.9272) and a systematic width under-estimation (~16%), both discussed in the paper.

## Citation

If you find this work useful, please cite:

```bibtex
@misc{calicrack2026,
  title  = {Thickness-Calibrated Pavement Crack Segmentation with a Distance-Band Boundary Loss},
  author = {Huang, Pinchao and Cai, Xingying},
  year   = {2026},
  note   = {Under review}
}
```

And the baseline method:

```bibtex
@inproceedings{mixercseg2026,
  title   = {MixerCSeg: An Efficient Mixer Architecture for Crack Segmentation via Decoupled Mamba Attention},
  author  = {Zhao, Zilong and Ding, Zhengming and Niu, Pei and Sun, Wenhao and Guo, Feng},
  booktitle = {CVPR},
  year    = {2026}
}
```

## License

This repository is derived from [MixerCSeg](https://github.com/spiderforest/MixerCSeg), released under the [MIT License](LICENSE) (Copyright (c) 2026 spiderforest). CaliCrack's additions are equally MIT-licensed.
