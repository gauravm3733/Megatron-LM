# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Installation

```bash
# Install with all dev dependencies (requires NVIDIA GPU environment)
pip install --no-build-isolation .[dev]

# Install with uv (recommended, manages linting/test deps automatically)
uv sync
```

Some packages (`causal-conv1d`, `mamba-ssm`, `transformer-engine`, `nv-grouped-gemm`) require `--no-build-isolation` and CUDA at build time.

## Commands

### Running tests

```bash
# Run a single unit test file
pytest tests/unit_tests/test_training.py

# Run a specific test
pytest tests/unit_tests/test_optimizer.py::TestOptimizer::test_zero_grad

# Run all unit tests
pytest tests/unit_tests/

# Run with coverage
pytest --cov=megatron tests/unit_tests/

# Multi-GPU tests use torchrun
torchrun --nproc-per-node=2 examples/run_simple_mcore_train_loop.py
```

### Linting and formatting

```bash
# Run the full autoformatter on files changed vs main (the standard pre-PR check)
BASE_REF=main bash tools/autoformat.sh

# Check only (no changes written)
CHECK_ONLY=true BASE_REF=main bash tools/autoformat.sh

# Run formatters individually
black --skip-magic-trailing-comma --skip-string-normalization <file>
isort <file>
pylint <file>
ruff check --fix <file>
```

Pre-commit hooks run `black`, `pylint`, and `isort` automatically on `megatron/core/` and `tests/unit_tests/`. Line length is 100 for all tools.

### API backward compatibility check

```bash
pip install griffe
python scripts/check_api_backwards_compatibility.py --baseline core_r0.8.0
```

This runs automatically in CI on any PR touching `megatron/core`.

## Architecture

### Two-component structure

The repo contains two distinct things:

- **Megatron Core** (`megatron/core/`): A composable, installable library (`pip install megatron-core`). This is where active development happens and API stability is enforced.
- **Megatron-LM** (`pretrain_*.py`, `megatron/training/`, `megatron/legacy/`): Reference training scripts built on top of Megatron Core. `megatron/legacy/` is deprecated and should not receive new features.

### megatron/core layout

| Path | Purpose |
|---|---|
| `parallel_state.py` | Global singleton for all distributed process groups (TP, PP, DP, CP, EP). Must be initialized with `initialize_model_parallel()` before any model ops. |
| `model_parallel_config.py` | `ModelParallelConfig` dataclass — base config with all parallelism sizes |
| `transformer/transformer_config.py` | `TransformerConfig` (extends `ModelParallelConfig`) — primary config object passed to all transformer components |
| `transformer/spec_utils.py` | `ModuleSpec` + `build_module()` — the composability system |
| `transformer/transformer_layer.py` | `TransformerLayer` — single transformer layer |
| `transformer/attention.py` | `Attention`, `SelfAttention`, `CrossAttention` |
| `transformer/mlp.py` | `MLP` |
| `transformer/moe/` | Mixture-of-Experts: router, token dispatcher (all-to-all/all-gather/flex), experts, shared experts |
| `models/gpt/` | `GPTModel` + layer specs (`gpt_layer_specs.py`) |
| `models/bert/`, `models/T5/`, etc. | Other model families |
| `pipeline_parallel/schedules.py` | Forward-backward schedules; `get_forward_backward_func()` selects the right schedule |
| `dist_checkpointing/` | Distributed checkpoint save/load using `ShardedTensor`/`ShardedObject` |
| `datasets/` | `IndexedDataset` → `MegatronDataset` → `BlendedDataset` hierarchy |
| `tensor_parallel/` | Tensor-parallel ops: column/row linear, all-reduce, all-gather, scatter |
| `distributed/` | `DistributedDataParallel`, FSDP, gradient/param buffers |
| `optimizer/` | `DistributedOptimizer` (ZeRO-style), fp32/bf16/fp16 optimizers |
| `inference/` | Inference engine, KV cache, text-generation server |
| `extensions/transformer_engine.py` | TransformerEngine integration (FP8/FP4 support) |
| `post_training/` | Quantization, distillation, pruning (via NVIDIA ModelOpt) |

### megatron/training layout

Contains the `pretrain()` entry point, CLI argument parsing (`arguments.py`), `initialize_megatron()`, checkpointing utilities, and dataset utilities used by the `pretrain_*.py` scripts. These are not part of the published `megatron-core` package.

### The ModuleSpec composability pattern

Megatron Core uses `ModuleSpec` to make every component swappable without subclassing:

```python
from megatron.core.transformer.spec_utils import ModuleSpec, build_module

# A spec names either an imported class or a (module_path, class_name) tuple
spec = ModuleSpec(module=MyAttentionClass, params={"extra_arg": 42})

# build_module() instantiates it, forwarding config and other kwargs
attention = build_module(spec, config=transformer_config, layer_number=1)
```

`get_gpt_layer_local_spec()` and `get_gpt_layer_with_transformer_engine_spec()` return ready-made specs. Create custom model variants by modifying the spec rather than patching classes.

### Parallelism dimensions

Megatron supports composing five parallelism types simultaneously:

- **TP** (tensor parallel): splits weight matrices within a layer across GPUs
- **PP** (pipeline parallel): splits layers across GPUs; schedules in `pipeline_parallel/schedules.py`
- **CP** (context parallel): splits sequences across GPUs for long-context training
- **DP** (data parallel): standard data replication with gradient synchronization
- **EP** (expert parallel): distributes MoE experts across GPUs, orthogonal to TP/PP/DP

All process groups are registered in `parallel_state.py` and must be initialized before model construction. Never call `torch.distributed` primitives directly — use the wrappers in `tensor_parallel/` and `distributed/`.

### Distributed checkpointing

`megatron/core/dist_checkpointing/` implements checkpoint resharding (save with N GPUs, load with M GPUs). Models expose `sharded_state_dict()` returning a dict of `ShardedTensor` / `ShardedObject` instances that describe each tensor's global shape and each rank's slice. Use `dist_checkpointing.save()` and `dist_checkpointing.load()` rather than `torch.save`/`torch.load`.

### Data pipeline

Raw data is preprocessed into binary `.bin` + `.idx` pairs (an `IndexedDataset`). At training time:
1. `BlendedMegatronDatasetBuilder` wraps one or more `MegatronDataset` subclasses (e.g., `GPTDataset`)
2. `GPTDataset` builds three cached index arrays (document, sample, shuffle) from the `IndexedDataset`
3. `BlendedDataset` samples from multiple datasets in proportion to configured weights

Preprocess data with `tools/preprocess_data.py`.

## Key conventions

### Logging
- **Never use `print()`** in `megatron/core/`. Pylint is configured to flag it as a bad builtin.
- Use `import logging; logger = logging.getLogger(__name__)` and standard `logger.info/warning/error`.
- For messages that should only appear on rank 0, use `megatron.core.utils.log_single_rank(logger, logging.INFO, msg)`.
- In `megatron/training/`, use `print_rank_0()` from `megatron.training.utils`.

### API stability
- Public APIs in `megatron/core/` are checked for backward compatibility in CI.
- Mark internal functions with `@internal_api` (from `megatron.core.utils`) to exempt them from the check.
- Mark experimental functions with `@experimental_api` to signal instability.
- Use `@deprecated(version=..., removal_version=..., alternative=...)` for planned removals.
- Removing/reordering parameters or making optional parameters required are breaking changes that will fail CI.

### Copyright headers
All new Python files must start with:
```python
# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
```

### Typing
All new code in `megatron/core/` should include type annotations. The autoformat script runs `mypy` (non-blocking) for reference.

### Config dataclasses
`TransformerConfig` and `ModelParallelConfig` are `@dataclass` objects. Add new parameters as keyword arguments with defaults so existing callers are not broken. Add docstrings to each field — pylint enforces class and function docstrings in `megatron/core/`.

## PR process

1. Run `tools/autoformat.sh` before opening a PR.
2. Add unit tests for new functionality; functional tests for larger features.
3. For changes to `megatron/core/`, expert review is auto-assigned via CODEOWNERS, followed by final review. Changes outside `megatron/core/` only need one approval.
4. For major changes, share a design doc with `@mcore-oncall` before coding.
5. Target the `main` branch for standard contributions; `dev` branch for experimental features (needs approval from `eharper@nvidia.com` or `zijiey@nvidia.com`).
