#!/usr/bin/env python
"""Function-API contract tests for the flash_prefill package.

Conditions (all required):
  * Real Mars GPU host; target GPU idle (check ``ht-smi`` Process section).
    The GPU smoke group is skipped gracefully when no CUDA device is present
    (host-side helper tests still run on CPU).
  * Run inside the isolated venv (~/venv-prefill) with the flash_prefill
    wheel installed from this repo's source tree (rebuild + reinstall per
    AGENTS.md before testing, so the installed artifact matches HEAD).
  * HPCC_PATH is exported here before torch import (the Mars torch build
    gates USE_HPCC on it); run_all.sh exports the full env as well.

Coverage (see mars/reports/api-coverage.md):
  * package exports and entry-point signatures (flash_prefill,
    flash_prefill_varlen_func), autograd.Function classes (forward-only);
  * host-side helpers against independent loop-based references:
    deal_output_score, normalize_scores, get_cu_tile_seqlens;
  * _compat decorators (contiguous, autocast_custom_fwd);
  * entry contract: block_size==k_stride assert, no-grad forward, output
    written into the caller-provided buffer, default-threshold smoke run.

One-click run: ``bash mars/tests/run_all.sh`` (or run this file directly).
"""

import os

# Must happen BEFORE torch import: Mars torch reads HPCC_PATH at import time.
os.environ.setdefault("HPCC_PATH", "/opt/hpcc")
os.environ.setdefault("HTCC_TOOLCHAIN_PROGRAM_TIMEOUT", "1200")

import inspect

import torch

import flash_prefill as fp_pkg
from flash_prefill import flash_prefill, flash_prefill_varlen_func
from flash_prefill._compat import autocast_custom_fwd, contiguous
from flash_prefill.flashprefill_native_forward import (
    FlashPrefill,
    deal_output_score,
    normalize_scores,
)
from flash_prefill.flashprefill_varlen_func import (
    FlashPrefill_varlen,
    get_cu_tile_seqlens,
)

RESULTS = []


def check(name, fn):
    try:
        ok = fn()
    except Exception as excs:  # noqa: BLE001 - report, keep going
        ok = False
        print(f"[FAIL] {name}: exception {type(excs).__name__}: {excs}")
    else:
        ok = bool(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    RESULTS.append(ok)
    return ok


# ------------------------------------------------------------- signatures --

def t_exports():
    return (callable(fp_pkg.flash_prefill)
            and callable(fp_pkg.flash_prefill_varlen_func)
            and set(("flash_prefill", "flash_prefill_varlen_func"))
            <= set(dir(fp_pkg)))


def t_signatures():
    p = list(inspect.signature(flash_prefill).parameters)
    want = ["q", "k", "v", "out", "block_size", "attention_sink",
            "window_size", "alpha", "last_n_block_full", "min_budget"]
    if p != want:
        print(f"  flash_prefill params mismatch: {p}")
        return False
    p2 = list(inspect.signature(flash_prefill_varlen_func).parameters)
    want2 = ["q", "k", "v", "o", "cu_seqlens", "max_seq_len", "alpha",
             "block_size", "attention_sink", "window_size", "last_n_block"]
    if p2 != want2:
        print(f"  flash_prefill_varlen_func params mismatch: {p2}")
        return False
    d = inspect.signature(flash_prefill_varlen_func).parameters
    return (d["block_size"].default == 128 and d["attention_sink"].default == 2
            and d["window_size"].default == 4 and d["last_n_block"].default == 2)


def t_autograd_classes():
    return (issubclass(FlashPrefill, torch.autograd.Function)
            and issubclass(FlashPrefill_varlen, torch.autograd.Function)
            and "forward" in vars(FlashPrefill)
            and "backward" not in vars(FlashPrefill)
            and "backward" not in vars(FlashPrefill_varlen))


# ------------------------------------------------- host helper references --

def ref_deal_output_score(score, sink, window, alpha, last_n, min_budget):
    """Independent loop reference for deal_output_score (CPU tensors)."""
    B, M, N, H = score.shape
    out_idx = torch.empty(B, M, N, H, dtype=score.dtype)
    out_cnt = torch.empty(B, M, H, dtype=torch.int32)
    k_ids = torch.arange(N)
    for b in range(B):
        for h in range(H):
            for q in range(M):
                s = score[b, q, :, h]
                if min_budget > 0:
                    topv, topi = torch.topk(s, min(min_budget, N))
                    active = s >= (topv[0] * alpha)
                    active = active.clone()
                    active[topi] = True
                else:
                    active = s >= (s.max() * alpha)
                dist = q - k_ids
                active = active | (k_ids < sink)
                active = active | ((dist >= 0) & (dist < window))
                active = active | (q >= (M - last_n))
                active = active & (dist >= 0)
                picked = k_ids[active]
                row = torch.full((N,), N, dtype=picked.dtype)
                row[: picked.numel()] = picked
                out_idx[b, q, :, h] = row
                out_cnt[b, q, h] = picked.numel()
    return out_idx, out_cnt


def t_deal_output_score():
    torch.manual_seed(0)
    B, M, N, H = 1, 4, 6, 2
    cases = [
        dict(attention_sink=0, window=0, alpha=0.0, last_n_blocks_full=0, min_budget=0),
        dict(attention_sink=2, window=4, alpha=0.7, last_n_blocks_full=2, min_budget=0),
        dict(attention_sink=1, window=2, alpha=0.3, last_n_blocks_full=1, min_budget=2),
        dict(attention_sink=0, window=N, alpha=0.0, last_n_blocks_full=M, min_budget=0),
    ]
    score = torch.randn(B, M, N, H)
    for kw in cases:
        idx, cnt = deal_output_score(score, **kw)
        ridx, rcnt = ref_deal_output_score(
            score, kw["attention_sink"], kw["window"], kw["alpha"],
            kw["last_n_blocks_full"], kw["min_budget"])
        if not torch.equal(idx.cpu(), ridx) or not torch.equal(cnt.cpu(), rcnt):
            print(f"  mismatch for kwargs={kw}")
            return False
        # counts must equal number of non-pad entries in each row
        if not torch.equal(cnt.cpu(), (idx == N).logical_not().sum(dim=2).int()):
            print(f"  count/row inconsistency for kwargs={kw}")
            return False
    return True


def ref_normalize_scores(sc, mx):
    """Independent loop reference for normalize_scores (CPU tensors)."""
    B, M, N, H = sc.shape
    out = torch.zeros(B, M, N, H, dtype=sc.dtype)
    for b in range(B):
        for m in range(M):
            for h in range(H):
                s = sc[b, m, :, h]
                x = mx[b, m, :, h]
                valid = x != float("-inf")
                if valid.any():
                    ref = x[valid].max()
                    factor = torch.exp2(x - ref)
                    factor = torch.where(valid, factor, torch.ones_like(factor))
                else:
                    factor = torch.ones_like(x)
                s = torch.where(valid, s, torch.zeros_like(s)) * factor
                out[b, m, :, h] = s / (s.sum() + 1e-9)
    return out


def t_normalize_scores():
    torch.manual_seed(1)
    B, M, N, H = 1, 3, 5, 2
    sc = torch.randn(B, M, N, H)
    mx = torch.randn(B, M, N, H) * 10
    # inject -inf (unfilled) entries and all-invalid rows
    sc[0, 0, 3:, 0] = float("-inf")
    mx[0, 0, 3:, 0] = float("-inf")
    sc[0, 1, :, 1] = 0.0
    mx[0, 1, :, 1] = float("-inf")  # fully invalid row
    got = normalize_scores(sc, mx)
    want = ref_normalize_scores(sc, mx)
    return torch.allclose(got, want, atol=1e-6, rtol=1e-5)


def t_cu_tile_seqlens():
    for BS in (64, 128):
        for lens in ([7, 128, 129], [256, 256], [1]):
            cu = torch.zeros(len(lens) + 1, dtype=torch.int32)
            cu[1:] = torch.tensor(lens).cumsum(0)
            cu_t, cu_t2 = get_cu_tile_seqlens(cu, BS)
            tiles = [(L + BS - 1) // BS for L in lens]
            want = torch.zeros(len(lens) + 1, dtype=torch.int32)
            want2 = torch.zeros(len(lens) + 1, dtype=torch.int32)
            want[1:] = torch.tensor(tiles).cumsum(0)
            want2[1:] = torch.tensor([t * t for t in tiles]).cumsum(0)
            if not (torch.equal(cu_t, want) and torch.equal(cu_t2, want2)):
                print(f"  mismatch BS={BS} lens={lens}")
                return False
    return True


def t_compat():
    # contiguous: tensor args are contiguous when the wrapped fn runs
    seen = {}

    @contiguous
    def fn(x):
        seen["isc"] = x.is_contiguous()
        return x

    x = torch.randn(4, 6).t()  # non-contiguous
    fn(x)
    if not seen["isc"]:
        return False
    # autocast_custom_fwd: wraps with torch.amp.custom_fwd(device_type='cuda')
    @autocast_custom_fwd
    def fwd(x):
        return x + 1

    y = torch.randn(3)
    return torch.equal(fwd(y), y + 1)


def t_block_stride_assert():
    # FlashPrefill.forward asserts block_size == k_stride (contract guard)
    if not torch.cuda.is_available():
        return True  # cannot materialize CUDA tensors without a device
    q = torch.randn(1, 256, 4, 64, device="cuda", dtype=torch.float16)
    k = torch.randn(1, 256, 4, 64, device="cuda", dtype=torch.float16)
    v = torch.randn(1, 256, 4, 64, device="cuda", dtype=torch.float16)
    o = torch.zeros_like(q)
    try:
        FlashPrefill.apply(q, k, v, o, 64, 128)
    except AssertionError:
        return True
    return False


# ---------------------------------------------------------- GPU smoke ------

def t_gpu_entry_smoke():
    """Entry contract on a real GPU: default thresholds, finite output,
    result written into the caller-provided buffer, no autograd graph."""
    if not torch.cuda.is_available():
        print("  (skipped: no CUDA device)")
        return True
    torch.manual_seed(4)
    S, Hq, D = 256, 8, 64
    q = torch.randn(1, S, Hq, D, device="cuda", dtype=torch.float16)
    k = torch.randn(1, S, Hq, D, device="cuda", dtype=torch.float16)
    v = torch.randn(1, S, Hq, D, device="cuda", dtype=torch.float16)
    out = torch.zeros_like(q)
    with torch.enable_grad():
        flash_prefill(q, k, v, out, block_size=128, attention_sink=2,
                      window_size=4, alpha=0.7, last_n_block_full=2,
                      min_budget=0)
    finite = torch.isfinite(out.float()).all().item()
    written = not torch.equal(out, torch.zeros_like(out))
    no_grad = not out.requires_grad
    mx = out.float().abs().max().item()
    ok = finite and written and no_grad and 0.0 < mx < 20.0
    print(f"  smoke: finite={finite} written={written} no_grad={no_grad} "
          f"max|o|={mx:.3f}")
    return ok


def t_gpu_varlen_entry_smoke():
    if not torch.cuda.is_available():
        print("  (skipped: no CUDA device)")
        return True
    torch.manual_seed(5)
    lens = (192, 128)
    total = sum(lens)
    cu = torch.zeros(3, dtype=torch.int32, device="cuda")
    cu[1:] = torch.tensor(lens, dtype=torch.int32, device="cuda").cumsum(0)
    q = torch.randn(total, 4, 64, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(total, 4, 64, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(total, 4, 64, device="cuda", dtype=torch.bfloat16)
    o = torch.zeros_like(q)
    flash_prefill_varlen_func(q, k, v, o, cu, max_seq_len=max(lens),
                              alpha=0.7, block_size=64, attention_sink=2,
                              window_size=4, last_n_block=2)
    finite = torch.isfinite(o.float()).all().item()
    written = not torch.equal(o, torch.zeros_like(o))
    print(f"  varlen smoke: finite={finite} written={written}")
    return finite and written


if __name__ == "__main__":
    check("package exports", t_exports)
    check("entry signatures", t_signatures)
    check("autograd classes (forward-only)", t_autograd_classes)
    check("deal_output_score vs loop reference", t_deal_output_score)
    check("normalize_scores vs loop reference", t_normalize_scores)
    check("get_cu_tile_seqlens vs loop reference", t_cu_tile_seqlens)
    check("_compat decorators", t_compat)
    check("block_size==k_stride contract assert", t_block_stride_assert)
    check("GPU entry smoke (native)", t_gpu_entry_smoke)
    check("GPU entry smoke (varlen)", t_gpu_varlen_entry_smoke)
    n_pass = sum(RESULTS)
    print(f"{n_pass}/{len(RESULTS)} PASS"
          + ("" if all(RESULTS) else " -- SOME FAILED"))
    raise SystemExit(0 if all(RESULTS) else 1)