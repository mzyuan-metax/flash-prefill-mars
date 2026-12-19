#!/usr/bin/env python
"""Minimal functional verification of FlashPrefill ops on Mars X201 (HTHPCC).

The upstream repository ships no tests, so this script exercises the Triton
kernels on the real GPU against a dense PyTorch attention reference:

  1. native forward (fixed shape, BSHD layout): MHA fp16/bf16 + GQA fp16.
  2. varlen forward (packed sequences, cu_seqlens): fp16 + bf16.

Dense-equivalence check: the sparsity threshold is relaxed (alpha=0.0,
window covering the whole sequence, attention_sink=0, last_n_blocks_full >=
tile count) so that every causally-valid block is selected; the sparse
kernels must then reproduce dense causal softmax attention within dtype
tolerance.

Usage (on the GPU host):
    CUDA_VISIBLE_DEVICES=0 python tests/test_flash_prefill_mars.py
"""

import math
import sys

import torch

from flash_prefill import flash_prefill, flash_prefill_varlen_func


def dense_causal_ref(q, k, v):
    """q, k, v: (B, S, H, D) -> causal softmax attention, math in fp32."""
    B, S, Hq, D = q.shape
    Hk = k.shape[2]
    qf = q.permute(0, 2, 1, 3).float()
    kf = k.permute(0, 2, 1, 3).float()
    vf = v.permute(0, 2, 1, 3).float()
    if Hk != Hq:  # grouped-query attention
        kf = kf.repeat_interleave(Hq // Hk, dim=1)
        vf = vf.repeat_interleave(Hq // Hk, dim=1)
    causal = torch.tril(torch.ones(S, S, dtype=torch.bool, device=q.device))
    scores = qf @ kf.transpose(-1, -2) / math.sqrt(D)
    scores = scores.masked_fill(~causal, float("-inf"))
    out = scores.softmax(dim=-1) @ vf
    return out.permute(0, 2, 1, 3).to(q.dtype)


def report(name, out, ref, atol):
    finite = torch.isfinite(out.float()).all().item()
    max_d = (out.float() - ref.float()).abs().max().item()
    ok = finite and max_d <= atol
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: max|diff|={max_d:.4e} (atol={atol:g})")
    return ok


def atol_for(dtype):
    return 2e-2 if dtype == torch.float16 else 5e-2


def test_native(dtype, S=512, B=1, Hq=8, Hk=8, D=64):
    torch.manual_seed(0)
    q = torch.randn(B, S, Hq, D, device="cuda", dtype=dtype)
    k = torch.randn(B, S, Hk, D, device="cuda", dtype=dtype)
    v = torch.randn(B, S, Hk, D, device="cuda", dtype=dtype)
    out = torch.zeros_like(q)
    flash_prefill(
        q, k, v, out,
        block_size=128, attention_sink=0, window_size=S,
        alpha=0.0, last_n_block_full=16, min_budget=0,
    )
    ref = dense_causal_ref(q, k, v)
    return report(
        f"native_forward dtype={dtype} B={B} S={S} Hq={Hq} Hk={Hk} D={D}",
        out, ref, atol_for(dtype),
    )


def test_varlen(dtype, lens=(384, 256), H=8, D=64):
    torch.manual_seed(1)
    total = sum(lens)
    cu = torch.zeros(len(lens) + 1, dtype=torch.int32, device="cuda")
    cu[1:] = torch.tensor(lens, dtype=torch.int32, device="cuda").cumsum(0)
    q = torch.randn(total, H, D, device="cuda", dtype=dtype)
    k = torch.randn(total, H, D, device="cuda", dtype=dtype)
    v = torch.randn(total, H, D, device="cuda", dtype=dtype)
    o = torch.zeros_like(q)
    flash_prefill_varlen_func(
        q, k, v, o, cu, max_seq_len=max(lens),
        alpha=0.0, block_size=128, attention_sink=0,
        window_size=max(lens), last_n_block=16,
    )
    ok = True
    for i, L in enumerate(lens):
        s, e = int(cu[i]), int(cu[i + 1])
        ref = dense_causal_ref(
            q[s:e].unsqueeze(0), k[s:e].unsqueeze(0), v[s:e].unsqueeze(0)
        )[0]
        ok &= report(
            f"varlen dtype={dtype} seq{i} len={L}",
            o[s:e], ref, atol_for(dtype),
        )
    return ok


if __name__ == "__main__":
    if not torch.cuda.is_available():
        print("SKIP: no CUDA device")
        sys.exit(2)
    results = [
        test_native(torch.float16),
        test_native(torch.bfloat16),
        test_native(torch.float16, S=256, Hq=8, Hk=2, D=128),  # GQA
        test_varlen(torch.float16),
        test_varlen(torch.bfloat16),
    ]
    print("ALL PASS" if all(results) else "SOME FAILED")
    sys.exit(0 if all(results) else 1)