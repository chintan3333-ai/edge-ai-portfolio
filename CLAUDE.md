# CLAUDE.md — edge-ai-portfolio

## Project Overview

**edge-ai-portfolio** is a Python-based portfolio of Computer Vision and Edge AI projects targeting industrial automation. The focus is on real-time inference on constrained hardware using:

- **YOLOv8** — object detection and segmentation models
- **TensorRT** — NVIDIA's inference optimization and deployment SDK
- **NVIDIA Jetson Orin** — target edge deployment platform
- **Python** — primary implementation language

**Current state**: The repository is in its initial skeleton phase. Source code, dependencies, and project structure are yet to be added. Use this file to understand the intended conventions and architecture before contributing.

---

## Repository Structure (Intended)

When fully built out, the repo should follow this layout:

```
edge-ai-portfolio/
├── CLAUDE.md                  # This file
├── README.md                  # Project overview and getting started
├── LICENSE                    # MIT License
├── .gitignore                 # Python + tooling ignores
├── pyproject.toml             # Project metadata, dependencies, tool config
├── requirements.txt           # Pinned runtime dependencies (optional)
├── requirements-dev.txt       # Dev/test-only dependencies
│
├── src/                       # All importable Python source packages
│   └── <project_name>/        # One package per portfolio project
│       ├── __init__.py
│       ├── detect.py          # Inference entry points
│       ├── model.py           # Model loading and wrapping
│       ├── preprocess.py      # Input preprocessing pipelines
│       ├── postprocess.py     # Output decoding / NMS
│       └── utils.py           # Shared helpers
│
├── scripts/                   # Standalone runnable scripts (not importable)
│   ├── export_trt.py          # ONNX → TensorRT engine conversion
│   ├── benchmark.py           # Latency / throughput benchmarking
│   └── eval.py                # Accuracy evaluation on a dataset
│
├── models/                    # Model weights (gitignored large files)
│   └── .gitkeep
│
├── data/                      # Sample inputs, test images (gitignored large files)
│   └── .gitkeep
│
├── notebooks/                 # Jupyter notebooks for exploration and demos
│   └── demo.ipynb
│
├── tests/                     # pytest test suite
│   ├── conftest.py
│   ├── unit/
│   └── integration/
│
├── docs/                      # Sphinx or MkDocs documentation source
│   └── index.md
│
└── .github/
    └── workflows/
        └── ci.yml             # Lint, type-check, and test on push/PR
```

---

## Tech Stack & Key Conventions

### Language

- **Python 3.10+** is the minimum supported version.
- Use type hints on all function signatures. Run `mypy` for static type checking.
- Code style enforced by **Ruff** (linting + formatting). There is no separate Black/isort step — Ruff handles both.

### Dependency Management

Prefer **`pyproject.toml`** (PEP 517/518) for project metadata and dependency declaration. If a `requirements.txt` exists, it is for pinned deployment environments only and should be generated via `pip freeze` or `uv export`.

### Inference Stack

| Layer | Tool |
|---|---|
| Model training / export | YOLOv8 (Ultralytics) |
| Optimization | TensorRT via `tensorrt` Python bindings |
| Runtime (Jetson) | NVIDIA DeepStream or direct TensorRT API |
| Preprocessing | OpenCV (`cv2`) or `numpy` |
| Postprocessing | Custom NMS + decode or Ultralytics helpers |

### Hardware Target

All inference code must be compatible with **NVIDIA Jetson Orin** (ARM64, JetPack 6.x). Do not assume CUDA toolkit versions beyond what JetPack 6 provides. Do not use x86-only CUDA features.

When writing device-specific code, gate it with a runtime check rather than compile-time constants:

```python
import torch
device = "cuda" if torch.cuda.is_available() else "cpu"
```

---

## Development Workflows

### Environment Setup

```bash
# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install project + dev dependencies
pip install -e ".[dev]"
```

On Jetson: install PyTorch and TensorRT wheels from NVIDIA's JetPack-specific index, not PyPI.

### Running Tests

```bash
pytest tests/
```

Use `pytest -x` to stop on first failure. Use `pytest -k <pattern>` to target specific tests. Coverage reports via `pytest --cov=src`.

### Linting and Formatting

```bash
ruff check .          # lint
ruff format .         # format
mypy src/             # type check
```

All three must pass cleanly before committing. Configure them in `pyproject.toml` under `[tool.ruff]` and `[tool.mypy]`.

### Model Export (ONNX → TensorRT)

```bash
python scripts/export_trt.py \
  --weights models/yolov8n.pt \
  --output models/yolov8n.engine \
  --fp16
```

TensorRT engines are **not** committed to git (they are hardware-specific binaries). Add them to `.gitignore`.

### Benchmarking

```bash
python scripts/benchmark.py --engine models/yolov8n.engine --input data/sample.jpg
```

---

## Code Style Rules

1. **No comments explaining what code does** — use descriptive names instead. Only add comments for non-obvious WHY (hardware quirks, workarounds, hidden constraints).
2. **No multi-line docstrings** for simple functions. A single-line summary is sufficient.
3. **No unnecessary abstractions** — don't generalize until there are at least 3 concrete use cases.
4. **No error handling for impossible cases** — trust framework guarantees; only validate at system boundaries (user CLI args, file I/O, network).
5. **Keep scripts self-contained** — scripts in `scripts/` use `argparse` or `typer`, not hardcoded paths.
6. **Model weights and large binary files** go in `models/` or `data/` and must be gitignored.

---

## Git Conventions

- **Branch naming**: `feature/<short-description>`, `fix/<short-description>`, `docs/<short-description>`
- **Commit messages**: imperative mood, present tense. Example: `Add TensorRT FP16 export script`
- **No force-pushing to `main`**
- **PRs require** passing linting, type checks, and tests before merge

---

## AI Assistant Notes

- This project is at the **skeleton stage** — there is no source code yet. When adding code, follow the intended structure above and establish `pyproject.toml` as the first infrastructure step.
- When generating model code, prefer **Ultralytics YOLOv8 API** (`from ultralytics import YOLO`) over raw PyTorch unless TensorRT-specific optimization requires dropping to the lower level.
- When adding TensorRT code, prefer the **Python `tensorrt` bindings** over `trtexec` CLI wrappers for anything that needs to be part of the importable library. Use `trtexec` only in scripts.
- Target **JetPack 6 / L4T R36** unless the task specifies otherwise. Do not assume `onnxruntime-gpu` is available on Jetson — TensorRT is the preferred runtime.
- **Do not commit model weights** (`.pt`, `.engine`, `.onnx` > a few MB) to git.
- When writing tests, mock hardware dependencies (`torch.cuda`, TensorRT) so the test suite can run on CPU-only CI machines.
- Always run `ruff check . && mypy src/` before committing generated code.
