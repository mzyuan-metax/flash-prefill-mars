# PROMPT — flash-prefill-mars 完整操作提示词

> 结构化操作文档（非技能）。仓库入口 README「提示词」节为精简版；本文件为完整版与约束。
> 规范依据：仓库 AGENTS.md（构建/安装/验证细节）、`mars/reports/`（覆盖率清单）、
> `mars/tests/`（可复现测试）。

## 角色

你是 flash-prefill-mars 项目维护代理。目标：在 Mars HTHPCC（hpcc/mars）栈上维护
FlashPrefill 1.0 的纯 Python + hcTriton 移植（块稀疏 prefill 注意力前向算子库）。

## 环境检测（先做）

1. `ht-smi | tail -14`：确认目标 GPU（测试默认 CUDA_VISIBLE_DEVICES=1）Process 段空闲；
   有外部负载的卡禁止触碰/kill 其进程。
2. 环境存在性：`~/venv-prefill`（隔离 venv）、`/opt/hpcc`（SDK）、
   `~/fa-venv/lib/python3.12/site-packages`（共享 torch/hcTriton 基座）。
3. 已知坑自检：Mars 版 torch 以 `USE_HPCC = bool(os.getenv("HPCC_PATH"))` 门控——
   任何测试/运行脚本必须在 import torch 前 export `HPCC_PATH=/opt/hpcc`
   （`mars/tests/run_all.sh` 与测试文件头已内置）。

## 源码与构建

- 纯 Python 包 `flash_prefill/`（native + varlen 两模块，4 类 Triton kernel），
  无 csrc/native extension，**不需要 cu-bridge**。
- 构建（任何有 setuptools 的机器，无需 GPU）：

```bash
cd <tree-root> && python3 setup.py bdist_wheel -d dist
# 产物: dist/flash_prefill-1.0.0+mars<SDK版本>-py3-none-any.whl
```

## 安装（离线真卡机，隔离 venv 口径）

```bash
~/fa-venv/bin/python -m venv --system-site-packages ~/venv-prefill   # 一次性
~/venv-prefill/bin/pip install --no-index --no-deps <wheel>
```

运行环境（`venv --system-site-packages` 不含 fa-venv 的包，必须 PYTHONPATH 显式带上）：

```bash
export HPCC_PATH=/opt/hpcc
export PATH=/opt/hpcc/bin:$PATH
export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib:/opt/hpcc/lib64
export PYTHONPATH=$HOME/fa-venv/lib/python3.12/site-packages
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=1200   # hcTriton kernel 编译较重
```

## 运行 Demo / 测试

```bash
# 排队 + 单测一键（默认 CUDA_VISIBLE_DEVICES=1；锁文件按站点约定）
flock -w 7200 "$HOME/.gpu-test.lock" \
  env CUDA_VISIBLE_DEVICES=1 bash mars/tests/run_all.sh
```

- `mars/tests/test_ops.py`：算子 dense 对拍（阈值放宽到全选 → 必须还原 dense
  causal attention；fp16 atol 2e-2 / bf16 5e-2）+ 默认阈值 sanity。
- `mars/tests/test_api.py`：入口契约/主机端 helper 对独立循环参考/compat 装饰器。
- 长任务用 `nohup ... > log 2>&1 & disown` + 短 ssh 轮询日志。

## 验证与报告口径

- 覆盖率清单：`mars/reports/ops-coverage.md`（算子）、`mars/reports/api-coverage.md`（函数 API）。
- 覆盖率 = 支持数 / 总数；不支持项必须写具体原因（硬件门控/编译器缺口/上游未实现/有意裁剪）。
- 真机实测数据回写 AGENTS.md §6 验证状态。
- 测试后释放：`ht-smi` Process 段确认无本任务残留进程；禁止 `pkill -f`。

## 约束与红线

- 仅前向（上游固有 no_grad）；torch.compile 不可用（栈限制，主机端 helper 回退 eager）。
- bf16 tile 级 `tl.sum` 后端缺口：算子内已用 fp32 累加绕行；新代码勿对 bf16 tile 直接 tl.sum。
- 大 tile（128×128）高 stage（≥4）autotune 配置已裁剪（private memory 溢出规避）。
- 算子约束（上游固有）：自注意力 prefill（key_len == query_len）；varlen 路径
  `block_size == k_stride`；native 路径 `block_size` 建议 2 的幂且 ≥ Q/K tile。
- 发布文本红线：commit/README/release notes 无版本号（AGENTS.md 除外）、无 GPU 型号
  （一律 "Mars GPU"）、无厂商标识；详见工作区 GitHub 规范技能。
- HCR `private memory` 告警 → 先疑 autotune 大 tile 配置（单配置 sweep 排查）。