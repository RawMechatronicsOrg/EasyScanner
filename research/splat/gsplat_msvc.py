"""gsplat, on Windows too: its kernels are built on the first import, and MSVC refuses one of the flags meant for gcc."""

import sys

if sys.platform == "win32":
    import torch.utils.cpp_extension as ext

    build = ext._jit_compile
    ext._jit_compile = lambda name, sources, flags, *a, **k: build(name, sources, [f for f in flags or [] if f != "-Wno-attributes"], *a, **k)

import gsplat  # noqa: F401
from gsplat.cuda._backend import _C

assert _C is not None, "gsplat has no CUDA kernels: on Windows start it through run_gsplat.bat"
