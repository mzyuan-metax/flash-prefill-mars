# flash-prefill-mars

[English](README.md)

## 1. 概述

FlashPrefill 是论文「FlashPrefill: Instantaneous Pattern Discovery and Thresholding for Ultra-Fast Long-Context Prefilling」的官方实现——基于瞬时模式发现与动态阈值的超长上下文 prefill 稀疏注意力框架。本仓库是其 Mars HTHPCC 栈源码移植版：纯 Python + Triton 包（无 native extension），保持上游算法与接口，kernel 全走 hcTriton，并已在真实 Mars GPU 上完成功能验证。

> 上游源：[qhfan/FlashPrefill](https://github.com/qhfan/FlashPrefill)（许可从上游仓库；本树未附带 LICENSE 文件，上游 README 备份见 `mars/README.orig.md`）。
> 版本线信息（含 mars 版本标识与 SDK 口径）见 [AGENTS.md](AGENTS.md)。

### 版本

| 分支 | 版本 | 特性要点 |
|---|---|---|
| `main` | 1.0.0 | 当前基线：prefill 块稀疏注意力前向（native + varlen），真卡验证通过 |

## 2. 特性

**支持**：

1. 纯 Python + Triton（hcTriton）实现：块均值 / 块打分 / 阈值选块 / 块稀疏 flash 前向四类 kernel。
2. native forward（BSHD 定长）与 varlen forward（cu_seqlens 打包变长）。
3. fp16 / bf16；MHA / GQA；`min_budget` top-k 强制保留路径。
4. wheel 为 `py3-none-any`：构建无需 GPU 与编译器。
5. 上游 `fla.utils` 重依赖已内联等价实现（`_compat.py`），离线可构建。

**不支持 / 已知限制**：

1. 仅前向（无 backward；上游即纯前向算子）。
2. `torch.compile` 不可用（相关主机端函数回退 eager，语义不变；栈限制非算法限制）。
3. 算子约束（上游固有）：自注意力 prefill（key_len == query_len）；varlen 路径 `block_size == k_stride`；native 路径 `block_size` 建议为 2 的幂且 ≥ Q/K tile。
4. 评测/集成脚本（`ruler/`、`mllm/`、`patches/`）未验证（依赖 transformers/vllm/flash_attn 与真实模型权重；导入已适配包名）。
5. 大 tile 高 stage 的部分 autotune 配置已裁剪（private memory 溢出规避；详见 AGENTS.md）。

支持/不支持逐项清单：`mars/reports/ops-coverage.md`、`mars/reports/api-coverage.md`。

## 3. 功能

核心功能：超长上下文 prefill 阶段的块稀疏注意力前向：

1. 先用块均值 + 块打分快速发现竖直/斜线/块稀疏模式。
2. 再经动态阈值选块（保留哪些 KV 块）。
3. 最后块稀疏 flash 前向只计算被选中的 KV 块。

**测试覆盖情况**（清单见 `mars/reports/`，逐项数据与复现见 [AGENTS.md](AGENTS.md) §6 与 `mars/tests/`）：

| 覆盖类别 | 结论 | 清单 |
|---|---|---|
| 算子 | 11/11 支持（8 Triton kernel + 3 主机端 helper），12/12 dense 对拍/sanity 用例通过，覆盖率 100% | [ops-coverage.md](mars/reports/ops-coverage.md) |
| 函数 API | 9/14 支持，支持率 64%（不支持项均为上游未实现/栈限制/离线依赖缺失，逐条含原因） | [api-coverage.md](mars/reports/api-coverage.md) |

矩阵规模：native S∈{256, 512, 1024}、D∈{64, 128}、block∈{64, 128}、MHA/GQA(Hq8/Hk2)；varlen 2–3 条打包序列（最长 512）。

## 4. 提示词

复制以下提示词给 AI agent（完整版与约束见 [mars/PROMPT.md](mars/PROMPT.md)）：

```text
在 Mars HTHPCC 真机（GPU 经 flock 排队，CUDA_VISIBLE_DEVICES=1）上：
1. 检测环境：ht-smi 查空闲卡；确认 ~/venv-prefill、/opt/hpcc、~/fa-venv 基座存在
2. 同步源码后构建纯 Python wheel：python3 setup.py bdist_wheel -d dist
3. 隔离 venv 离线安装：pip install --no-index --no-deps <wheel>
4. export HPCC_PATH=/opt/hpcc（import torch 前必须）+ PYTHONPATH 带基座 site-packages
5. 一键测试：bash mars/tests/run_all.sh（dense 对拍 + API 契约）
6. 测试后 ht-smi 复核无残留进程，释放 GPU
完整版与约束见 mars/PROMPT.md。
```

## 5. 编译

纯 Python 包，构建无需 GPU/编译器（任何有 setuptools 的机器可构建）；运行需平台 torch 与 triton（hcTriton）。完整构建环境、依赖与实机注意事项见 [AGENTS.md](AGENTS.md)。

```bash
python3 setup.py bdist_wheel -d dist
```

## 6. 验证

```bash
flock -w 7200 "$HOME/.gpu-test.lock" \
  env CUDA_VISIBLE_DEVICES=1 bash mars/tests/run_all.sh
```

测试条件、逐项数据与方法见 [AGENTS.md](AGENTS.md)，概要：

1. Mars GPU 真卡；上游无测试，本树新增脚本以放宽阈值（稀疏退化为全选）方式要求块稀疏 kernel 还原 dense attention。
2. fp16/bf16（MHA/GQA/varlen）与 fp32 dense 参考在精度内一致；另含默认阈值 sanity 与 API 契约/主机端 helper 对拍。

## 7. 运行（Demo）

安装 wheel 后在 Python 中调用 `flash_prefill` 包接口：

```python
from flash_prefill import flash_prefill, flash_prefill_varlen_func
```

1. Demo 案例：`mars/tests/test_ops.py`（dense 还原验证，兼作用法示例）。
2. 模型：算子库，面向超长上下文 prefill 稀疏注意力；`ruler/`、`mllm/` 集成脚本未验证，详见 [AGENTS.md](AGENTS.md)。
3. 算子性能：autotune 全配置基准已在真卡跑通；台账与数据见 [mars/PERF.md](mars/PERF.md)。

## 8. Requirements

1. **硬件**：Mars GPU。
2. **软件门槛**：HTHPCC SDK ≥ 3.10.2（驱动 + `/opt/hpcc` 工具链）。
3. **关键依赖**：

| 依赖 | 版本 |
|---|---|
| torch（hcPyTorch） | 2.13.0（平台基座环境提供） |
| triton（hcTriton） | 3.6.0（平台基座环境提供） |

精确版本锁定与安装：[mars/requirements.txt](mars/requirements.txt) + [mars/scripts/install_deps.sh](mars/scripts/install_deps.sh)（离线感知）。

## 9. Release 情况

各版本以 tag 发布，预编译 wheel 见附件；见 [Releases](https://github.com/mzyuan-metax/flash-prefill-mars/releases) 页。
许可与引用：许可从上游仓库（本树未附带 LICENSE 文件）。若对您的研究有帮助，请引用原始工作：

```latex
@article{fan2026flashprefill,
      title={FlashPrefill: Instantaneous Pattern Discovery and Thresholding for Ultra-Fast Long-Context Prefilling},
      author={Qihang Fan and Huaibo Huang and Zhiying Wu and Juqiu Wang and Bingning Wang and Ran He},
      year={2026},
      journal={arXiv preprint arXiv:2603.06199},
      eprint={2603.06199},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2603.06199},
}
```

本实现基于 [MInference](https://github.com/microsoft/MInference)、[XAttention](https://github.com/mit-han-lab/x-attention) 与 [FlexPrefill](https://github.com/ByteDance-Seed/FlexPrefill)，感谢这些工作的贡献。

## 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.