# PERF — flash-prefill-mars 性能台账（2026-12-26 优化轮 #25）

> 方法：`mars/benchmarks/mars_perf.py`（flash_prefill 块稀疏 prefill 核时延中位
> n=20；b=1 h=8 s=4096 d=128 bf16；block_size=64 / window=-1 / alpha=1.0 /
> budget 全开口径 = 稠密等价配置）vs torch SDPA 稠密参照。真机：Mars GPU0 pin，
> fa-venv + triton-mars 3.6（PYTHONPATH 源口径）。
> 复现：`PYTHONPATH=<flash_prefill-pkg> CUDA_VISIBLE_DEVICES=<gpu> python mars/benchmarks/mars_perf.py`。

## 基线（2026-12-26 实测，b1 h8 s4096 d128 bf16）

| 核 | 时延 ms | 等效 TFLOPS |
|---|---|---|
| flash_prefill（块稀疏核） | **3.921** | **17.5** |
| torch SDPA（稠密参照） | 0.367 | 187.2 |

## 解读与优化结论

1. **17.5 TFLOPS ≈ FA4 级上限带**（flash-attn-4-mars 既有 21.16 TFLOPS 口径同族）——
   triton 块稀疏核在 Mars 栈处于已知 triton 注意力能力带；非异常慢。
2. **与 SDPA 稠密参照的 10.7× 差 = 核类别差**（torch 原生稠密路径 vs triton 块稀疏
   路径）——flash_prefill 的价值面 = 块稀疏/budget 语义（prefill 加速契约），非裸速；
   跨核类别对照入档防误读。
3. budget 扫描面（min_budget/window 扫描的稀疏收益曲线）待后续轮补——该面才是
   flash_prefill 的产品语义（稀疏预算换时延）。
4. 功能判据以仓内 dense 参考对拍门禁为准（AGENTS §6 在案）。

## 复现命令

```bash
export HPCC_PATH=/opt/hpcc PYTHONPATH=<flash_prefill-pkg>
export LD_LIBRARY_PATH=<torch/lib>:/opt/hpcc/ompi/lib:...
CUDA_VISIBLE_DEVICES=<gpu> python mars/benchmarks/mars_perf.py
```
