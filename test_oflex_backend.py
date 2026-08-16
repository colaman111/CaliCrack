"""Correctness + speed test for the built selective_scan_cuda_oflex backend.

Compares the CUDA oflex kernel against the pure-torch reference
(selective_scan_torch, copied from VMamba/models/csms6s.py) to verify the
Windows-built .pyd produces correct results, and times it to confirm it is
fast enough for training (vs the ~4.9s/step torch fallback).
"""
import os
import time

# --- 1. Durable DLL-directory fix (cudart64_12.dll lives in CUDA v12.0/bin) ---
_cuda_bin = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.0\bin"
if os.path.isdir(_cuda_bin):
    os.add_dll_directory(_cuda_bin)

import torch

# --- 2. Import the built CUDA extension ---
import selective_scan_cuda_oflex
print("selective_scan_cuda_oflex imported OK:", selective_scan_cuda_oflex.__file__)
print("torch:", torch.__version__, "| cuda:", torch.version.cuda, "| available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))


# --- 3. Pure-torch reference (verbatim logic from csms6s.py) ---
def selective_scan_torch(u, delta, A, B, C, D=None, delta_bias=None, delta_softplus=True, oflex=True):
    dtype_in = u.dtype
    Batch, K, N, L = B.shape
    KCdim = u.shape[1]
    Cdim = int(KCdim / K)
    if delta_bias is not None:
        delta = delta + delta_bias[..., None]
    if delta_softplus:
        delta = torch.nn.functional.softplus(delta)
    u, delta, A, B, C = u.float(), delta.float(), A.float(), B.float(), C.float()
    B = B.view(Batch, K, 1, N, L).repeat(1, 1, Cdim, 1, 1).view(Batch, KCdim, N, L)
    C = C.view(Batch, K, 1, N, L).repeat(1, 1, Cdim, 1, 1).view(Batch, KCdim, N, L)
    deltaA = torch.exp(torch.einsum('bdl,dn->bdln', delta, A))
    deltaB_u = torch.einsum('bdl,bdnl,bdl->bdln', delta, B, u)
    x = A.new_zeros((Batch, KCdim, N))
    ys = []
    for i in range(L):
        x = deltaA[:, :, i, :] * x + deltaB_u[:, :, i, :]
        y = torch.einsum('bdn,bdn->bd', x, C[:, :, :, i])
        ys.append(y)
    y = torch.stack(ys, dim=2)
    out = y if D is None else y + u * D.unsqueeze(-1)
    return out if oflex else out.to(dtype=dtype_in)


def params(B, K, C, N, L, device=torch.device("cuda"), itype=torch.float):
    As = (-0.5 * torch.rand(K * C, N, device=device, dtype=torch.float32)).requires_grad_()
    Bs = torch.randn((B, K, N, L), device=device, dtype=itype).requires_grad_()
    Cs = torch.randn((B, K, N, L), device=device, dtype=itype).requires_grad_()
    Ds = torch.randn((K * C), device=device, dtype=torch.float32).requires_grad_()
    u = torch.randn((B, K * C, L), device=device, dtype=itype).requires_grad_()
    delta = (0.5 * torch.rand((B, K * C, L), device=device, dtype=itype)).requires_grad_()
    delta_bias = (0.5 * torch.rand((K * C), device=device, dtype=torch.float32)).requires_grad_()
    return u, delta, As, Bs, Cs, Ds, delta_bias


def oflex_fwd(u, delta, A, B, C, D, delta_bias):
    """Mirror csms6s.py's call: fwd(u, delta, A, B, C, D, delta_bias, delta_softplus, 1, oflex)."""
    out, x, *rest = selective_scan_cuda_oflex.fwd(u, delta, A, B, C, D, delta_bias, True, 1, True)
    return out


def oflex_fwd_bwd(u, delta, A, B, C, D, delta_bias):
    """Full forward+backward via raw fwd/bwd (no autograd wrapper)."""
    out, x, *rest = selective_scan_cuda_oflex.fwd(u, delta, A, B, C, D, delta_bias, True, 1, True)
    dout = torch.ones_like(out)
    if dout.stride(-1) != 1:
        dout = dout.contiguous()
    du, ddelta, dA, dB, dC, dD, ddelta_bias, *rest = selective_scan_cuda_oflex.bwd(
        u, delta, A, B, C, D, delta_bias, dout, x, True, 1)
    return out, [du, ddelta, dA, dB, dC, dD, ddelta_bias]


def bench(fn, args, warmup=10, ntimes=20):
    for _ in range(warmup):
        fn(*args)
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(ntimes):
        fn(*args)
    torch.cuda.synchronize()
    return (time.time() - t0) / ntimes


if __name__ == "__main__":
    print("\n=== Correctness (oflex CUDA vs torch reference, fp16 input) ===")
    u, delta, As, Bs, Cs, Ds, delta_bias = params(1, 4, 16, 8, 512, itype=torch.float16)
    ref = selective_scan_torch(u, delta, As, Bs, Cs, Ds, delta_bias, True, True)
    got = oflex_fwd(u, delta, As, Bs, Cs, Ds, delta_bias)
    diff = (ref - got).abs().max().item()
    print(f"  max |ref - oflex| = {diff:.3e}")
    print("  PASS" if diff < 1e-2 else "  FAIL (diff too large)")

    # backward correctness (raw fwd/bwd vs torch autograd)
    ref.sum().backward()
    _, grads_oflex = oflex_fwd_bwd(u, delta, As, Bs, Cs, Ds, delta_bias)
    tensors = [u, delta, As, Bs, Cs, Ds, delta_bias]   # order matches [du, ddelta, dA, dB, dC, dD, ddelta_bias]
    names = ["u", "delta", "A", "B", "C", "D", "delta_bias"]
    max_abs, max_rel = 0.0, 0.0
    print("  per-tensor  max|ref| |abs diff| |rel_err|")
    for nm, g, t in zip(names, grads_oflex, tensors):
        ref_g = t.grad.float()
        d = (ref_g - g.float()).abs()
        denom = ref_g.abs().max() + 1e-12
        rel = d.max() / denom
        max_abs = max(max_abs, d.max().item())
        max_rel = max(max_rel, rel)
        print(f"    {nm:10s} {ref_g.abs().max():9.3e} {d.max():9.3e} {rel:9.3e}")
    print(f"  max abs diff = {max_abs:.3e} | max rel err = {max_rel:.3e}")
    # fp16 accumulation noise: rel err < 1e-2 is a PASS
    print("  GRAD PASS" if max_rel < 1e-2 else "  GRAD FAIL")

    print("\n=== Speed (oflex CUDA vs torch reference) ===")
    for (B, K, C, N, L, label) in [
        (1, 4, 96, 16, 4096, "b1  L=4096 (64x64)"),
        (4, 4, 96, 16, 4096, "b4  L=4096 (64x64)"),
        (4, 4, 96, 16, 16384, "b4  L=16384 (128x128)"),
    ]:
        u, delta, As, Bs, Cs, Ds, delta_bias = params(B, K, C, N, L, itype=torch.float16)
        t_torch = bench(selective_scan_torch, (u, delta, As, Bs, Cs, Ds, delta_bias, True, True))
        t_oflex = bench(oflex_fwd, (u, delta, As, Bs, Cs, Ds, delta_bias))
        print(f"  {label:24s} torch={t_torch*1000:8.2f} ms   oflex={t_oflex*1000:8.2f} ms   speedup={t_torch/max(t_oflex,1e-9):6.1f}x")

    print("\nDONE")
