# 函数 API 覆盖率清单 — flash_prefill（上游入口契约面）

> 覆盖率 = 支持数 /（支持 + 不支持）总数。
> **支持率 9/14 = 64%**。支持项真机验证：Mars GPU（htcore1000），
> `mars/tests/test_api.py` 10/10 PASS + `test_ops.py` 12/12 PASS（2026-12-24）。
> 复现：`bash mars/tests/run_all.sh`。
> 说明：本项目为纯算子库，无 CLI / 服务 / Web 界面，故不建 cli/service-api/web 清单。

## 支持清单（9 项）

| # | API | 说明 | 验证方式/结果 |
|---|---|---|---|
| 1 | `flash_prefill(q, k, v, out, block_size, attention_sink, window_size, alpha, last_n_block_full, min_budget)` | native 定长（BSHD）前向入口；`@torch.no_grad`；输出写入调用方 `out` | test_api 签名契约 + GPU smoke（默认阈值，有限/写入/无梯度图）+ test_ops dense 对拍 6 用例全 PASS |
| 2 | `flash_prefill_varlen_func(q, k, v, o, cu_seqlens, max_seq_len, alpha, block_size=128, attention_sink=2, window_size=4, last_n_block=2)` | varlen 打包变长前向入口；默认值与上游一致 | test_api 签名契约（含默认值）+ GPU smoke + test_ops dense 对拍 5 用例（13 条序列级比对）全 PASS |
| 3 | `FlashPrefill`（torch.autograd.Function） | native 前向实现类；仅 forward（上游即纯前向） | test_api：子类关系 + forward-only 契约；经入口 dense 用例端到端验证 |
| 4 | `FlashPrefill_varlen`（torch.autograd.Function） | varlen 前向实现类；仅 forward | 同上 |
| 5 | `deal_output_score(score, attention_sink, window, alpha, last_n_blocks_full, min_budget)` | 主机端阈值选块（返回紧凑块索引 + 每行计数） | test_api unit：4 组参数（含 min_budget>0 top-k、全阈值、全 window）对独立循环参考逐值一致（索引 + 计数） |
| 6 | `normalize_scores(output_score, output_max)` | 主机端打分归一化（行内 max 重缩放） | test_api unit：随机 + -inf 注入 + 全无效行，对独立循环参考一致（atol 1e-6） |
| 7 | `get_cu_tile_seqlens(cu_seqlens, BLOCK_SIZE)` | varlen tile 索引前缀和（返回 cu_tile / cu_tile² 两级） | test_api unit：BS∈{64,128} × 3 组 lens 对循环参考逐值一致 |
| 8 | `_compat.autocast_custom_fwd` | fla.utils 内联替身（= `torch.amp.custom_fwd(device_type='cuda')`） | test_api unit：装饰后函数可调用、语义不变；经两入口 dense 用例（autocast 装饰路径）端到端验证 |
| 9 | `_compat.contiguous` | fla.utils 内联替身（张量位置参数 contiguous 化） | test_api unit：非连续输入在 wrapped fn 内已 contiguous；两入口对非连续输入行为正确 |

附加契约验证（计入 #1–#4 证据，不单列）：`block_size == k_stride` 断言
（`FlashPrefill.apply(..., 64, 128)` 触发 AssertionError）；包级导出面
（`flash_prefill` / `flash_prefill_varlen_func` 可从包顶层导入）；前向无梯度图
（`enable_grad` 下调用后 `out.requires_grad == False`）。

## 不支持清单（5 项，含原因）

| # | 条目 | 原因 |
|---|---|---|
| 1 | `FlashPrefill` / `FlashPrefill_varlen` 的 backward | **上游未实现**：上游为 `@torch.no_grad()` 纯前向算子（autograd.Function 只实现 forward）；本移植与上游对齐，有意裁剪 |
| 2 | `deal_output_score` / `normalize_scores` 的 `torch.compile` 融合变体 | **编译器/栈缺口**：Mars torch inductor 不完整（编译期 `ImportError: cannot import name 'hpcc' from 'torch._inductor.config'`），移植时**有意裁剪**装饰器、回退 eager——数值语义与上游完全一致，仅损失主机端融合加速 |
| 3 | `patches/patch_loader_vllm_0_10_0.py` / `patch_loader_vllm_0_12_0.py`（vLLM loader 集成面） | **离线依赖缺失**：vllm / flash_attn 与真实模型权重离线环境未提供；导入已适配 `flash_prefill` 包名，但未做集成验证（有意裁剪出本次验证范围） |
| 4 | `patches/patch_qwen2_5_vl.py` / `patch_qwen3_moe_vl.py`（Qwen-VL 模型集成面） | **离线依赖缺失**：transformers 与真实模型权重未提供；同上，未验证 |
| 5 | `ruler/`（长上下文评测）与 `mllm/`（Video-MME 评测）入口面 | **离线依赖缺失**：依赖 transformers / vllm / flash_attn 与真实模型权重，离线环境未提供；导入已适配包名，未验证（有意裁剪出本次算子级验证范围） |