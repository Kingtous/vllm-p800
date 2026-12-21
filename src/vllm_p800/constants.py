"""Pinned versions and download locations for the Kunlun P800 stack.

Everything that is not on PyPI (vendor binaries, the vLLM-Kunlun plugin source)
is fetched from the URLs documented in vLLM-Kunlun's
``docs/source/installation.md``.  Nothing is taken from a local checkout.
"""

from __future__ import annotations

# --- Python / PyPI ---------------------------------------------------------
REQUIRES_PYTHON = ">=3.10,<3.11"

# vLLM must be installed with --no-deps: its metadata pins torch==2.11.0 while
# the Kunlun xpytorch build is built against torch 2.9.0.
VLLM_VERSION = "0.25.1"
TORCH_VERSION = "2.9.0"
HYPERPARAMETER_VERSION = "0.5.6"  # PyPI, Apache-2.0, provides `param_scope`

# --- vLLM-Kunlun plugin (not on PyPI at this version) -----------------------
PLUGIN_REF = "v0.25.1-dev"
PLUGIN_COMMIT = "4d5718e60e4bb60e4fb59085110aaa0c19ced31a"
PLUGIN_SDIST_URL = (
    "https://github.com/baidu/vLLM-Kunlun/archive/refs/heads/"
    f"{PLUGIN_REF}.tar.gz"
)

# --- Vendor binaries (closed source, cannot be redistributed on PyPI) ------
XPYTORCH_RUN_URL = (
    "https://klx-sdk-release-public.su.bcebos.com/kunlun2jituan/20260806/"
    "xpytorch-cp310-torch290-ubuntu2004-x64.run"
)
XPYTORCH_RUN_NAME = "xpytorch-cp310-torch290-ubuntu2004-x64.run"

KUNLUN_OPS_URL = (
    "https://klx-sdk-release-public.su.bcebos.com/kunlun2jituan/20260806/"
    "kunlun_ops-0.1.227%2B2b100f96-cp310-cp310-linux_x86_64.whl"
)
XSPEEDGATE_OPS_URL = (
    "https://vllm-ai-models.bj.bcebos.com/aiak_share/20260827/torch29/"
    "xspeedgate_ops-1.5.1%2B87067b3.torch29-cp310-cp310-linux_x86_64.whl"
)

# --- Install-time file overrides (vLLM-Kunlun installation.md) -------------
# torch/_dynamo/eval_frame.py is intentionally NOT listed: the shipped copy
# imports `skip_code`, which was removed in torch 2.9.0, so applying it breaks
# `import torch` outright.  See bootstrap.apply_torch_eval_frame_override.
QUANTIZATION_OVERRIDE = (
    "vllm/model_executor/layers/quantization/__init__.py",
    "vllm_kunlun/quantization/__init__.py",
)
TORCH_EVAL_FRAME_TARGET = "torch/_dynamo/eval_frame.py"
TORCH_EVAL_FRAME_SOURCE = "vllm_kunlun/patches/eval_frame.py"

# --- State marker ----------------------------------------------------------
STATE_FILENAME = ".vllm_p800_state.json"
# Directory (inside site-packages) holding the libpython3.so symlink that
# xpytorch's import hook dlopen()s.
NATIVE_DIRNAME = ".vllm_p800_native"

# Small PyPI packages the xpytorch import hook needs at interpreter start-up.
BASE_PYPI_DEPS = (
    f"hyperparameter=={HYPERPARAMETER_VERSION}",  # provides param_scope
    "colorama",
)

# --- Dependency filtering --------------------------------------------------
# Distributions that only work on NVIDIA GPUs.  Installing them pulls in
# CUDA wheels and, worse, breaks the XPU stack at runtime: torchcodec, for
# example, fails to load libtorchcodec_image.so on Kunlun.  None of them are
# present in the vendor's own reference environment.
CUDA_ONLY_PREFIXES = (
    "nvidia-",
    "cuda-",
    "flashinfer",
    "tokenspeed",
    "quack-",
    "humming-",
    "tilelang",
    "torchcodec",
    "pynvvideocodec",
    "nvtx",
    "torch-c-dlpack-ext",
)

