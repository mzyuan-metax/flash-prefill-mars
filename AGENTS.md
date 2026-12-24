# AGENTS.md — flash-prefill-mars

FlashPrefill 1.0 在 **Mars GPU / HTHPCC（hpcc/mars）栈** 上的移植树。

- **上游源**：`https://github.com/qhfan/flashprefill.git`（实际解析为 `qhfan/FlashPrefill`，
  论文 "FlashPrefill: Instantaneous Pattern Discovery and Thresholding for Ultra-Fast
  Long-Context Prefilling" 的官方实现）。仓库无 `1.0` tag，取 `main` 分支
  （移植基线 commit `baa6120`，"add cite"）。
- **栈定位**：纯 Python + Triton 包（`flash_prefill/` 两个模块、4 类 Triton kernel：
  块均值 / 块打分 / 阈值选块 / 块稀疏 flash 前向）。**无 CUDA C++/csrc、无 native
  extension**，因此不需要 cu-bridge 编译链，wheel 为 `py3-none-any`。
- **验证环境**：Mars GPU（htcore1000，64-lane warp）真卡，HTHPCC SDK 3.10.2.6，
  torch 2.13.0+mars3.10.2.6，triton 3.6.0+mars3.10.2.6（hcTriton），Python 3.12。
  真卡功能验证全部通过（见下文「验证数据」）。


> **Mars 版本**：`flash-prefill1.0.0-hpcc3.10.2.6`。

## 构建（wheel）

无需 GPU、无需 cu-bridge，任何有 setuptools 的机器可构建：

```bash
cd <tree-root>
python3 setup.py bdist_wheel -d dist
# 产物: dist/flash_prefill-1.0.0+mars3.10.2.6-py3-none-any.whl
```

## 安装与运行（离线真卡机）

运行依赖 torch（hcPyTorch）与 triton（hcTriton），已在共享 venv 中。
**不要往共享 `~/fa-venv` 里 pip install**；用独立 venv + PYTHONPATH 借用其
site-packages：

```bash
# 一次性：建独立 venv（基于 fa-venv 的 python）
~/fa-venv/bin/python -m venv --system-site-packages ~/venv-prefill
# 装 wheel（离线、不解析依赖）
~/venv-prefill/bin/pip install --no-index --no-deps \
    ~/flash-prefill-wheels/flash_prefill-1.0.0+mars3.10.2.6-py3-none-any.whl

# 运行环境（triton mars driver 依赖 HPCC_PATH 定位 SDK include/lib）
export HPCC_PATH=/opt/hpcc
export PATH=/opt/hpcc/bin:$PATH
export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib:/opt/hpcc/lib64
export PYTHONPATH=$HOME/fa-venv/lib/python3.12/site-packages
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=1200
ht-smi   # 先确认目标卡空闲
CUDA_VISIBLE_DEVICES=0 ~/venv-prefill/bin/python tests/test_flash_prefill_mars.py
```

注意：`venv --system-site-packages` 只暴露基座解释器（conda）的 site-packages，
**不含** fa-venv 的，故必须用 PYTHONPATH 显式带上 fa-venv site-packages。

## 功能验证

`tests/test_flash_prefill_mars.py`（上游无测试，本树新增）：上游仓库不带任何测试，
此脚本用 dense causal attention（fp32 数学）做参考，把稀疏阈值放宽到全选
（`alpha=0`、window 覆盖全序列、`attention_sink=0`、`last_n_blocks_full>=tile 数`），
此时块稀疏 kernel 必须还原 dense attention：

- native forward（BSHD 定长）：fp16 MHA、bf16 MHA、fp16 GQA（Hq=8/Hk=2, D=128）
- varlen forward（cu_seqlens 打包变长，2 条序列 384/256）：fp16 + bf16

判过标准：输出全有限，`max|diff|` fp16 ≤ 2e-2、bf16 ≤ 5e-2。

> 2026-12-24 起功能测试以 `mars/tests/` 套件为准（一键 `bash mars/tests/run_all.sh`，
> 覆盖矩阵与用例见下文「测试覆盖明细」）；`tests/test_flash_prefill_mars.py` 为
> 12-18 首轮验证脚本，保留作历史入口（新套件为其超集）。

## 真卡验证数据（Mars GPU，CUDA_VISIBLE_DEVICES=0，2026-12-18）

| 用例 | dtype | max\|diff\| vs dense 参考 | 结果 |
|---|---|---|---|
| native_forward B=1 S=512 Hq=Hk=8 D=64 | fp16 | 9.77e-04 | PASS |
| native_forward B=1 S=512 Hq=Hk=8 D=64 | bf16 | 7.81e-03 | PASS |
| native_forward B=1 S=256 Hq=8 Hk=2 D=128（GQA） | fp16 | 1.95e-03 | PASS |
| varlen seq0 len=384 | fp16 | 9.77e-04 | PASS |
| varlen seq1 len=256 | fp16 | 9.77e-04 | PASS |
| varlen seq0 len=384 | bf16 | 7.81e-03 | PASS |
| varlen seq1 len=256 | bf16 | 7.81e-03 | PASS |

另做稀疏路径 sanity（默认阈值参数 `attention_sink=2, window=4, alpha=0.7,
last_n_blocks_full=2`，S=1024）：fp16/bf16 输出均全有限、量级正常
（max|o| ≈ 3.3 / 2.9，mean|o| ≈ 0.076）。autotune 全配置基准跑通，无 HCR 报错。

## 测试覆盖明细（2026-12-24 功能测试闭环）

**覆盖类别**：算子 + 函数 API（纯算子库，无 CLI/服务/Web，不建对应清单）。
**覆盖率结论**：算子 11/11（8 Triton kernel + 3 主机端 helper），用例级 12/12 PASS，
覆盖率 100%；函数 API 9/14，支持率 64%（不支持项逐条含原因：上游未实现/栈限制/离线依赖缺失）。
清单：`mars/reports/ops-coverage.md`、`mars/reports/api-coverage.md`；
测试代码：`mars/tests/`（一键运行 `bash mars/tests/run_all.sh`，先 test_api 后 test_ops）。

本轮（2026-12-24，Mars GPU，CUDA_VISIBLE_DEVICES=1，flock 排队；venv-prefill 按 HEAD
重建 wheel 后 `--force-reinstall` 安装，安装物与 HEAD 对应）真机实测：

API 契约（test_api.py，10/10 PASS）：包导出 / 入口签名与默认值 / autograd forward-only /
`deal_output_score` 4 组参数对独立循环参考逐值一致 / `normalize_scores` 含 -inf 与全无效行
一致（atol 1e-6）/ `get_cu_tile_seqlens` 3 组 lens 一致 / `_compat` 装饰器 /
`block_size==k_stride` 断言 / native+varlen 入口 smoke（有限、写入调用方缓冲、无梯度图，
max|o| 3.117）。

算子 dense 对拍（test_ops.py，12/12 PASS；判过 fp16 atol 2e-2 / bf16 5e-2）：

| 用例 | dtype | max\|diff\| | 结果 |
|---|---|---|---|
| native S=512 Hq=Hk=8 D=64 block=128 | fp16 | 9.77e-04 | PASS |
| native S=512 Hq=Hk=8 D=64 block=128 | bf16 | 7.81e-03 | PASS |
| native S=256 Hq=8 Hk=2 D=128（GQA） | fp16 | 1.95e-03 | PASS |
| native S=1024 block=64 | fp16 | 9.77e-04 | PASS |
| native S=512 block=64 | bf16 | 7.81e-03 | PASS |
| native S=512 min_budget=4（top-k 路径） | fp16 | 9.77e-04 | PASS |
| varlen 2seq 384/256 | fp16 | 9.77e-04（两序列） | PASS |
| varlen 2seq 384/256 | bf16 | 7.81e-03（两序列） | PASS |
| varlen 3seq 512/256/128 | fp16 | 9.77e-04 ~ 1.95e-03 | PASS |
| varlen GQA 2×256 Hq=8 Hk=2 D=128 | fp16 | 1.95e-03（两序列） | PASS |
| native 稀疏 sanity S=1024 默认阈值 | fp16 | 有限，max\|o\|=2.891 | PASS |
| varlen 稀疏 sanity 512/384 默认阈值 | bf16 | 有限，max\|o\|=3.297 | PASS |

矩阵规模：native S∈{256,512,1024}、D∈{64,128}、block∈{64,128}、MHA/GQA；
varlen 2–3 条打包序列。hcTriton 后端缺口如实记录（bf16 tile `tl.sum` 缺口已算子内绕行、
varlen 阈值 kernel 128×128×stage≥4 配置带裁剪）——见 `mars/reports/ops-coverage.md`
「已知编译器缺口与规避」节与下文适配清单 4/5。

## 适配清单（上游 → 本树）

1. **`fla.utils` 依赖内联化**：上游 `from fla.utils import autocast_custom_fwd,
   contiguous`（flash-linear-attention 重依赖，离线不可得）。新增
   `flash_prefill/_compat.py` 等价内联：`autocast_custom_fwd` =
   `torch.amp.custom_fwd(device_type='cuda')`（与上游 fla 现行实现同映射）；
   `contiguous` = 张量位置参数 `.contiguous()` 后透传。
2. **包更名 `ops` → `flash_prefill`**：上游以顶层 `ops` 包导入，wheel 化后命名
   空间冲突风险大；`patches/*.py`、`ruler/models/*.py` 的导入已同步更新
   （`from flash_prefill import ...`）。
3. **移除 `torch.compile` 装饰器**（`deal_output_score`、`normalize_scores`）：
   mars torch 2.13 的 inductor 不完整——`torch.compile` 任一模态（含默认）都在
   编译期 `ImportError: cannot import name 'hpcc' from 'torch._inductor.config'`。
   两函数回退 eager，语义完全一致（仅损失主机端融合加速）。
4. **`compute_mean_vector` / `compute_mean_vector_varlen` 求和改 fp32 累加**：
   hcTriton mars 后端对 **bf16 tile 的 `tl.sum`** 存在 lowering 缺口——
   MLIR→LLIR 报 `builtin.unrealized_conversion_cast ... i16 to bf16` 翻译失败
   （fp16 同构代码正常）。改 `tl.sum(q.to(tl.float32), axis=0)`、计数也走
   fp32，store 时隐式回转输出 dtype（fp32→bf16/fp16 store 转换后端支持，已验证）。
   fp16 路径同样受益（均值向量精度略升）。
5. **varlen 阈值 kernel autotune 配置裁剪**（`get_score_sub_max_configs` /
   `get_score_max_configs`）：`Q_TILE_SIZE=128 且 K_TILE_SIZE=128 且
   num_stages>=4` 的配置在 Mars GPU 上寄存器溢出到 private memory 超系统上限
   （4KB/thread，实测请求 5–6KB/thread），launch 报
   `Triton Error [HPCC]: memory size or pointer value too large to fit in 32 bit`
   （伴随 HCR `hc_platform.cpp: Error in allocating private memory`）。
   该 band 共 8 配置已从 autotune 候选剔除（真卡 sweep 72 配置证实仅该 band 失败，
   其余 68+ 配置全部可用）；对结果无影响（autotune 仍覆盖其余全部组合）。
6. **死导入清理**：删除两模块顶部无用的 `from numpy import dtype`。

## 已知限制

- **仅前向**：上游即 `@torch.no_grad()` 纯前向算子（autograd.Function 只实现
  forward），无 backward，本移植未新增。
- **torch.compile 不可用**（见适配 3）：`deal_output_score`/`normalize_scores`
  为 eager torch 实现，超长序列下该主机端部分耗时高于编译融合版，属栈限制非算法限制。
- **bf16 tile 级 `tl.sum` 缺口**：已在算子内绕开（fp32 累加）；其他代码若在
  Mars GPU 上对 bf16 tile 用 `tl.sum` 会踩同一坑。
- **大 tile 高 stage 配置被裁剪**：见适配 5；若未来后端修复 private memory
  溢出，可恢复完整配置表。
- **算子约束（上游固有）**：自注意力 prefill（key_len == query_len）；
  varlen 路径 `block_size == k_stride`；native 路径 `block_size` 建议为
  2 的幂且 ≥ Q/K tile。
- **评测/集成脚本未验证**：`ruler/`、`mllm/`、`patches/`（vLLM 0.10.0/0.12.0
  patch、Qwen-VL patch）依赖 transformers/vllm/flash_attn 与真实模型权重，
  超出本次算子级移植验证范围；其导入已适配为 `flash_prefill` 包名。
- HCR 运行期如出现 `private memory` 告警，先怀疑 autotune 选中了大 tile 高
  stage 配置（见适配 5 的排查方法：单配置 sweep）。

## 铁律自查

- 全树无团队受限字样（按受限词表大小写不敏感 grep 为零；硬件/栈名一律
  "Mars GPU"、"HTHPCC / hpcc / mars"）。
- 无任何 CI 配置（.github/、.gitlab-ci.yml、azure-pipelines.yml、.travis.yml、.ci/）。
- 不含离线机 IP/口令等运维信息。