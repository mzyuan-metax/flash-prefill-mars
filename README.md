# flash-prefill-mars

[中文版](README_CN.md)

## 1. Overview

FlashPrefill is the official implementation of the paper "FlashPrefill: Instantaneous Pattern Discovery and Thresholding for Ultra-Fast Long-Context Prefilling" — a sparse-attention framework for ultra-long-context prefill based on instantaneous pattern discovery and dynamic thresholding.

This repository is its source port to the Mars HTHPCC stack: a pure Python + Triton package (no native extension) that keeps the upstream algorithm and interfaces, with all kernels running on hcTriton, functionally verified on real Mars GPUs.

> Upstream: [qhfan/FlashPrefill](https://github.com/qhfan/FlashPrefill) (license per the upstream repository; this tree ships no LICENSE file — see `mars/README.orig.md` for the upstream README backup).
> Version-line information (including the mars version identifier and SDK baseline) lives in [AGENTS.md](AGENTS.md).

### Versions

| Branch | Version | Highlights |
|---|---|---|
| `main` | 1.0.0 | Current baseline: prefill block-sparse attention forward (native + varlen), verified on real hardware |

## 2. Features

**Supported**:

1. Pure Python + Triton (hcTriton) implementation: four kernel families — block mean / block scoring / thresholded block selection / block-sparse flash forward.
2. Native forward (BSHD fixed-length) and varlen forward (cu_seqlens-packed variable length).
3. fp16 / bf16; MHA / GQA; `min_budget` top-k forced-keep path.
4. Wheel is `py3-none-any`: building needs neither GPU nor compiler.
5. The upstream heavy `fla.utils` dependency is inlined as an equivalent (`_compat.py`), so the tree builds offline.

**Unsupported / known limitations**:

1. Forward only (no backward; the upstream is a forward-only operator).
2. `torch.compile` unavailable (the related host-side functions fall back to eager with identical semantics; a stack limitation, not an algorithmic one).
3. Operator constraints (inherent to upstream): self-attention prefill (key_len == query_len); `block_size == k_stride` on the varlen path; on the native path `block_size` should be a power of two and ≥ the Q/K tile.
4. Evaluation/integration scripts (`ruler/`, `mllm/`, `patches/`) are unverified (they need transformers/vllm/flash_attn and real model weights; imports are already adapted to the package name).
5. Some large-tile high-stage autotune configurations are pruned (private-memory overflow workaround; see AGENTS.md).

Per-item supported/unsupported lists: `mars/reports/ops-coverage.md`, `mars/reports/api-coverage.md`.

## 3. Functionality

Core capability: block-sparse attention forward for the prefill stage of ultra-long contexts:

1. Block mean + block scoring quickly discover vertical / diagonal / block-sparse patterns.
2. A dynamic threshold selects the KV blocks to keep.
3. The block-sparse flash forward computes only the selected KV blocks.

**Test coverage** (lists in `mars/reports/`; per-item data and reproduction in [AGENTS.md](AGENTS.md) §6 and `mars/tests/`):

| Category | Conclusion | List |
|---|---|---|
| Operators | 11/11 supported (8 Triton kernels + 3 host-side helpers); 12/12 dense-parity/sanity cases pass, 100% coverage | [ops-coverage.md](mars/reports/ops-coverage.md) |
| Function API | 9/14 supported, 64% support rate (unsupported items are all upstream-unimplemented / stack-limited / offline-dependency-missing, each with a reason) | [api-coverage.md](mars/reports/api-coverage.md) |

Matrix scale: native S ∈ {256, 512, 1024}, D ∈ {64, 128}, block ∈ {64, 128}, MHA/GQA (Hq8/Hk2); varlen with 2–3 packed sequences (up to 512).

## 4. Prompt

Copy the following prompt to an AI agent (full version and constraints: [mars/PROMPT.md](mars/PROMPT.md)):

```text
On a Mars HTHPCC real machine (GPU queued via flock, CUDA_VISIBLE_DEVICES=1):
1. Detect the environment: check free cards with ht-smi; confirm ~/venv-prefill, /opt/hpcc and the ~/fa-venv base exist
2. Build the pure-Python wheel after syncing the source: python3 setup.py bdist_wheel -d dist
3. Install offline into the isolated venv: pip install --no-index --no-deps <wheel>
4. export HPCC_PATH=/opt/hpcc (required before import torch) + PYTHONPATH pointing at the base site-packages
5. Run the full suite: bash mars/tests/run_all.sh (dense parity + API contracts)
6. After testing, re-check with ht-smi that no processes remain, and release the GPU
See mars/PROMPT.md for the full version and constraints.
```

## 5. Build

Pure Python package: building needs no GPU or compiler (any machine with setuptools); running requires platform torch and triton (hcTriton). See [AGENTS.md](AGENTS.md) for the full build environment, dependencies and on-machine notes.

```bash
python3 setup.py bdist_wheel -d dist
```

## 6. Verification

```bash
flock -w 7200 "$HOME/.gpu-test.lock" \
  env CUDA_VISIBLE_DEVICES=1 bash mars/tests/run_all.sh
```

Test conditions, per-item data and methodology are in [AGENTS.md](AGENTS.md); in short:

1. Real Mars GPU; the upstream ships no tests, so this tree adds scripts that relax the sparsity threshold to select-all, requiring the block-sparse kernels to reproduce dense attention.
2. fp16/bf16 (MHA/GQA/varlen) must match the fp32 dense reference within tolerance; default-threshold sanity cases and API-contract / host-helper parity checks are included.

## 7. Run (Demo)

After installing the wheel, call the `flash_prefill` package interfaces from Python:

```python
from flash_prefill import flash_prefill, flash_prefill_varlen_func
```

1. Demo cases: `mars/tests/test_ops.py` (dense-reproduction verification, doubling as usage examples).
2. Model: an operator library targeting block-sparse attention for ultra-long-context prefill; the `ruler/`, `mllm/` integration scripts are unverified — see [AGENTS.md](AGENTS.md).
3. Operator performance: the autotune full-configuration baseline runs on the real card; ledger and numbers in [mars/PERF.md](mars/PERF.md).

## 8. Requirements

1. **Hardware**: Mars GPU.
2. **Software baseline**: HTHPCC SDK ≥ 3.10.2 (driver + `/opt/hpcc` toolchain).
3. **Key dependencies**:

| Dependency | Version |
|---|---|
| torch (hcPyTorch) | 2.13.0 (provided by the platform base environment) |
| triton (hcTriton) | 3.6.0 (provided by the platform base environment) |

Exact version locks and installation: [mars/requirements.txt](mars/requirements.txt) + [mars/scripts/install_deps.sh](mars/scripts/install_deps.sh) (offline-aware).

## 9. Release Status

Each version is published as a tag with the prebuilt wheel attached; see the [Releases](https://github.com/mzyuan-metax/flash-prefill-mars/releases) page.
License and citation: the license follows the upstream repository (this tree ships no LICENSE file). If this work helps your research, please cite the original:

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

This implementation builds on [MInference](https://github.com/microsoft/MInference), [XAttention](https://github.com/mit-han-lab/x-attention) and [FlexPrefill](https://github.com/ByteDance-Seed/FlexPrefill); thanks to these works.

## Disclaimer

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.