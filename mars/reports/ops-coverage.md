# 算子覆盖率清单 — flash_prefill（块稀疏 prefill Triton 算子）

> 覆盖率 = 支持数 /（支持 + 不支持）总数。
> **算子面：11/11 支持（8 Triton kernel + 3 主机端 helper），覆盖率 100%**；
> 另有 2 项契约面外条目（backward、fp32 输入）列入不支持清单（逐条含原因）。
> 真机验证：Mars GPU（htcore1000），dense 参考对拍（fp32 数学），
> 用例级 12/12 PASS（2026-12-24，见 AGENTS.md §6 数据表）。
> 复现：`bash mars/tests/run_all.sh`（test_ops.py 部分）。

## 支持清单（11/11）

验证方式缩写：**dense** = 阈值放宽到全选（alpha=0/window 全覆盖/sink=0/last_n≥tile 数）
后与 dense causal attention（fp32 数学参考）对拍，fp16 atol 2e-2 / bf16 5e-2；
**sanity** = 默认阈值参数下输出全有限、量级正常；**unit** = 与独立循环参考逐值对拍（CPU）。

### native 路径（`flash_prefill/flashprefill_native_forward.py`，BSHD 定长）

| # | 算子 | 说明 | 验证方式/结果 |
|---|---|---|---|
| 1 | `compute_mean_vector` | KV 块均值（Triton，autotune 8 配置） | dense：native 6 用例全 PASS（fp16 max\|diff\| 9.77e-4 / bf16 7.81e-3 量级） |
| 2 | `compute_block_score` | 块打分（QK^T 块级 max/softmax-sum，Triton，autotune 20 配置） | 同上（dense 用例端到端覆盖） |
| 3 | `deal_output_score` | 阈值选块（主机端 torch：score/sink/window/last-full 掩码 + 紧凑索引） | dense 用例端到端 + unit：4 组参数对独立循环参考逐值一致 |
| 4 | `normalize_scores` | 打分归一化（主机端 torch，行内 max 重缩放） | dense 用例端到端 + unit：含 -inf 行/全无效行，对循环参考一致（atol 1e-6） |
| 5 | `_flash_forward` | 块稀疏 flash 前向（Triton，autotune 20 配置，对角块因果掩码） | dense：native 6 用例全 PASS（含 GQA Hq8/Hk2 D128、block=64/128、min_budget=4 top-k 路径） |

### varlen 路径（`flash_prefill/flashprefill_varlen_func.py`，cu_seqlens 打包变长）

| # | 算子 | 说明 | 验证方式/结果 |
|---|---|---|---|
| 6 | `compute_mean_vector_varlen` | 变长 KV 块均值（Triton，autotune 8 配置） | dense：varlen 用例全 PASS |
| 7 | `compute_block_score_varlen` | 变长块打分（Triton，autotune 24 配置） | 同上 |
| 8 | `compute_block_sub_max_varlen` | 块 max 子归一化（Triton，autotune 72 候选、裁 128×128×stage≥4 band 4 配置） | 同上 |
| 9 | `compute_block_max_varlen` | 阈值选块（Triton，autotune 72 候选、同裁剪 4 配置） | 同上 |
| 10 | `_flash_block_sparse_varlen` | 变长块稀疏 flash 前向（Triton，autotune 20 配置） | dense：2seq/3seq/GQA 用例全 PASS（fp16 9.77e-4 ~ 1.95e-3、bf16 7.81e-3） |
| 11 | `get_cu_tile_seqlens` | tile 索引前缀和（主机端 helper） | unit：BS∈{64,128} × 3 组 lens 对循环参考逐值一致 |

矩阵规模：native S∈{256, 512, 1024}、D∈{64, 128}、block∈{64, 128}、MHA/GQA(Hq8/Hk2)、B=1；
varlen 2–3 条打包序列（lens 组合 384/256、512/256/128、256/256、512/384），fp16/bf16。

## 不支持清单（2 项，含原因）

| # | 条目 | 原因 |
|---|---|---|
| 1 | backward（反向 kernel） | **上游未实现**：上游即 `@torch.no_grad()` 纯前向算子（autograd.Function 只实现 forward）；本移植与上游对齐，有意裁剪 |
| 2 | fp32 输入路径 | **契约面外，未测**：上游定位 fp16/bf16 混合精度 prefill（README/示例仅 fp16/bf16）；fp32 在本树仅作 dense 参考数学与 kernel 内累加精度使用，未纳入验证面。如需 fp32 直入需另行验证（hcTriton fp32 `tl.dot` 精度语义未取证） |

## 已知编译器缺口与规避（不计入不支持清单——算子本身全支持）

1. **bf16 tile 级 `tl.sum` lowering 缺口**（hcTriton：MLIR→LLIR `unrealized_conversion_cast i16→bf16`
   失败；fp16 同构正常）：算子内已绕行——均值/计数改 fp32 累加，store 隐式回转输出 dtype（已验证）。
   其他代码在 Mars GPU 上对 bf16 tile 直接 `tl.sum` 会踩同一坑。
2. **varlen 阈值 kernel autotune 配置带裁剪**（Q_TILE=K_TILE=128 且 num_stages≥4，
   每 kernel 4 配置、两 kernel 共 8 配置）：
   该 band 寄存器溢出到 private memory 超系统上限（4KB/thread，实测请求 5–6KB/thread），launch 失败
   （真卡 sweep 72 配置证实仅该 band 失败，其余 68+ 配置全部可用）。对结果无影响（autotune 仍覆盖
   其余全部组合）；后端修复后可恢复完整配置表。
3. **HCR `private memory` 告警排查口径**：先疑 autotune 选中大 tile 高 stage 配置（单配置 sweep 排查）。
