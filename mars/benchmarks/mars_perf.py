#!/usr/bin/env python3
"""flash-prefill-mars perf baseline (block-sparse prefill kernel latency)."""
import statistics
import time

import torch
import torch.nn.functional as F
from flash_prefill import flash_prefill

b, h, s, d = 1, 8, 4096, 128
DT = torch.bfloat16
q = torch.randn(b, h, s, d, device="cuda", dtype=DT)
k = torch.randn(b, h, s, d, device="cuda", dtype=DT)
v = torch.randn(b, h, s, d, device="cuda", dtype=DT)
out = torch.empty_like(q)

def med(fn, iters=20):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000)
    return statistics.median(ts)

t_fp = med(lambda: flash_prefill(q, k, v, out, 64, 0, -1, 1.0, 0, 0))
t_sdpa = med(lambda: F.scaled_dot_product_attention(
    q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)))
flops = 2 * 2 * b * h * s * s * d
print(f"flash_prefill_ms={t_fp:.3f} ({flops/(t_fp/1000)/1e12:.1f} TFLOPS eff)")
print(f"sdpa_dense_ms={t_sdpa:.3f} ({flops/(t_sdpa/1000)/1e12:.1f} TFLOPS eff)")
print("FP_PERF_OK")
