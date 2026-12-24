#!/usr/bin/env python
"""Operator-level functional tests for the flash_prefill block-sparse
prefill Triton kernels (native fixed-length path + varlen packed path).

Conditions (all required):
  * Real Mars GPU host; target GPU idle (check ``ht-smi`` Process section).
  * Run inside the isolated venv (~/venv-prefill) with the flash_prefill
    wheel installed from this repo's source tree (rebuild + reinstall per
    AGENTS.md "构建 / 安装与运行" before testing, so the installed artifact
    matches HEAD).
  * torch (hcPyTorch) / triton (hcTriton) are borrowed from the shared base
    env via PYTHONPATH (see run_all.sh / AGENTS.md).
  * HPCC_PATH is exported here before torch import (the Mars torch build
    gates USE_HPCC on it); run_all.sh exports the full env as well.

Method — dense equivalence:
  The sparsity thresholds are relaxed (alpha=0, window covering the whole
  sequence, attention_sink=0, last_n_block >= tile count) so that every
  causally-valid block must be selected; the block-sparse kernels must then
  reproduce dense causal softmax attention (fp32-math PyTorch reference)
  within dtype tolerance: max|diff| <= 2e-2 (fp16) / 5e-2 (bf16), outputs
  fully finite. A separate sanity group exercises the default (selective)
  threshold parameters and checks finiteness + magnitude only.

Kernel coverage exercised here (see mars/reports/ops-coverage.md):
  native: compute_mean_vector, compute_block_score, deal_output_score,
          normalize_scores, _flash_forward
  varlen: compute_mean_vector_varlen, compute_block_score_varlen,
          compute_block_sub_max_varlen, compute_block_max_varlen,
          _flash_block_sparse_varlen, get_cu_tile_seqlens

One-click run: ``bash mars/tests/run_all.sh`` (or run this file directly).
"""

import os

# Must happen BEFORE torch import: Mars torch reads HPCC_PATH at import time.
os.environ.setdefault("HPCC_PATH", "/opt/hpcc")
os.environ.setdefault("HTCC_TOOLCHAIN_PROGRAM_TIMEOUT", "1200")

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


# ---------------------------------------------------------------- native ---

def test_native_dense(name, dtype, S, B=1, Hq=8, Hk=8, D=64, block_size=128,
                      min_budget=0):
    """Relaxed-threshold native forward must reproduce dense causal attention."""
    torch.manual_seed(0)
    q = torch.randn(B, S, Hq, D, device="cuda", dtype=dtype)
    k = torch.randn(B, S, Hk, D, device="cuda", dtype=dtype)
    v = torch.randn(B, S, Hk, D, device="cuda", dtype=dtype)
    out = torch.zeros_like(q)
    flash_prefill(
        q, k, v, out,
        block_size=block_size, attention_sink=0, window_size=S,
        alpha=0.0, last_n_block_full=triton_cdiv(S, block_size),
        min_budget=min_budget,
    )
    ref = dense_causal_ref(q, k, v)
    return report(f"native_dense {name} dtype={dtype} S={S} B={B} "
                  f"Hq={Hq} Hk={Hk} D={D} block={block_size}"
                  + (f" min_budget={min_budget}" if min_budget else ""),
                  out, ref, atol_for(dtype))


def triton_cdiv(a, b):
    return (a + b - 1) // b


# ---------------------------------------------------------------- varlen ---

def test_varlen_dense(name, dtype, lens, Hq=8, Hk=8, D=64, block_size=128):
    """Relaxed-threshold varlen forward must reproduce per-sequence dense."""
    torch.manual_seed(1)
    total = sum(lens)
    cu = torch.zeros(len(lens) + 1, dtype=torch.int32, device="cuda")
    cu[1:] = torch.tensor(lens, dtype=torch.int32, device="cuda").cumsum(0)
    q = torch.randn(total, Hq, D, device="cuda", dtype=dtype)
    k = torch.randn(total, Hk, D, device="cuda", dtype=dtype)
    v = torch.randn(total, Hk, D, device="cuda", dtype=dtype)
    o = torch.zeros_like(q)
    flash_prefill_varlen_func(
        q, k, v, o, cu, max_seq_len=max(lens),
        alpha=0.0, block_size=block_size, attention_sink=0,
        window_size=max(lens), last_n_block=triton_cdiv(max(lens), block_size),
    )
    ok = True
    for i, L in enumerate(lens):
        s, e = int(cu[i]), int(cu[i + 1])
        ref = dense_causal_ref(
            q[s:e].unsqueeze(0), k[s:e].unsqueeze(0), v[s:e].unsqueeze(0)
        )[0]
        ok &= report(f"varlen_dense {name} dtype={dtype} seq{i} len={L} "
                     f"Hq={Hq} Hk={Hk} D={D} block={block_size}",
                     o[s:e], ref, atol_for(dtype))
    return ok


# ------------------------------------------------------- sparse sanity -----

def test_native_sparse_sanity(dtype, S=1024, Hq=8, Hk=8, D=64, block_size=128):
    """Default (selective) thresholds: outputs finite and sane magnitude."""
    torch.manual_seed(2)
    q = torch.randn(1, S, Hq, D, device="cuda", dtype=dtype)
    k = torch.randn(1, S, Hk, D, device="cuda", dtype=dtype)
    v = torch.randn(1, S, Hk, D, device="cuda", dtype=dtype)
    out = torch.zeros_like(q)
    flash_prefill(
        q, k, v, out,
        block_size=block_size, attention_sink=2, window_size=4,
        alpha=0.7, last_n_block_full=2, min_budget=0,
    )
    finite = torch.isfinite(out.float()).all().item()
    mx = out.float().abs().max().item()
    mn = out.float().abs().mean().item()
    ok = finite and 0.0 < mx < 20.0 and mn > 0.0
    print(f"[{'PASS' if ok else 'FAIL'}] native_sparse_sanity dtype={dtype} "
          f"S={S}: finite={finite} max|o|={mx:.3f} mean|o|={mn:.4f}")
    return ok


def test_varlen_sparse_sanity(dtype, lens=(512, 384), Hq=8, Hk=8, D=64,
                              block_size=128):
    torch.manual_seed(3)
    total = sum(lens)
    cu = torch.zeros(len(lens) + 1, dtype=torch.int32, device="cuda")
    cu[1:] = torch.tensor(lens, dtype=torch.int32, device="cuda").cumsum(0)
    q = torch.randn(total, Hq, D, device="cuda", dtype=dtype)
    k = torch.randn(total, Hk, D, device="cuda", dtype=dtype)
    v = torch.randn(total, Hk, D, device="cuda", dtype=dtype)
    o = torch.zeros_like(q)
    flash_prefill_varlen_func(
        q, k, v, o, cu, max_seq_len=max(lens),
        alpha=0.7, block_size=block_size, attention_sink=2,
        window_size=4, last_n_block=2,
    )
    finite = torch.isfinite(o.float()).all().item()
    mx = o.float().abs().max().item()
    mn = o.float().abs().mean().item()
    ok = finite and 0.0 < mx < 20.0 and mn > 0.0
    print(f"[{'PASS' if ok else 'FAIL'}] varlen_sparse_sanity dtype={dtype} "
          f"lens={lens}: finite={finite} max|o|={mx:.3f} mean|o|={mn:.4f}")
    return ok


if __name__ == "__main__":
    if not torch.cuda.is_available():
        print("SKIP: no CUDA device")
        sys.exit(2)
    results = [
        # dense equivalence, native path
        test_native_dense("mha", torch.float16, S=512),
        test_native_dense("mha", torch.bfloat16, S=512),
        test_native_dense("gqa", torch.float16, S=256, Hq=8, Hk=2, D=128),
        test_native_dense("mha", torch.float16, S=1024, block_size=64),
        test_native_dense("mha", torch.bfloat16, S=512, block_size=64),
        test_native_dense("mha", torch.float16, S=512, min_budget=4),
        # dense equivalence, varlen path
        test_varlen_dense("2seq", torch.float16, lens=(384, 256)),
        test_varlen_dense("2seq", torch.bfloat16, lens=(384, 256)),
        test_varlen_dense("3seq", torch.float16, lens=(512, 256, 128)),
        test_varlen_dense("gqa", torch.float16, lens=(256, 256),
                          Hq=8, Hk=2, D=128),
        # default-threshold sanity
        test_native_sparse_sanity(torch.float16),
        test_varlen_sparse_sanity(torch.bfloat16),
    ]
    n_pass = sum(results)
    print(f"{n_pass}/{len(results)} PASS"
          + ("" if all(results) else " -- SOME FAILED"))
    sys.exit(0 if all(results) else 1)