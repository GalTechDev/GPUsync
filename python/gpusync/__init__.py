"""GPUsync — write GPU kernels in Python and run them on any GPU.

    import numpy as np
    import gpusync as gs

    @gs.kernel
    def normalize(x: gs.f32[:], mean: gs.f32, std: gs.f32) -> gs.f32[:]:
        return (x - mean) / std

    x = np.random.rand(1_000_000).astype(np.float32)
    y = normalize(x, x.mean(), x.std())     # gs.Array: computation launched on the GPU
    print(y[:5])                            # waits for the end and copies back

Status: milestone M6 (element-wise, indexed, explicit mode with atomics; no size limit; await, DLPack; CUDA).
See docs/ and ARCHITECTURE.md.
"""

def _nvrtc_dirs() -> None:
    """Folders of the NVIDIA pip wheels (`nvidia-cuda-nvrtc-cu12`…) where the CUDA backend looks for NVRTC,
    besides the CUDA toolkit and the PATH. Read when the first kernel is compiled with CUDA."""
    import glob
    import os
    import sys

    if "GPUSYNC_NVRTC_DIRS" in os.environ:  # chosen by the user (empty: no wheel)
        return
    found = []
    for base in sys.path:
        for pattern in ("nvidia/*/bin", "nvidia/*/lib", "nvidia/*/bin/*", "nvidia/*/lib/*"):
            for d in glob.glob(os.path.join(base or ".", pattern)):
                if os.path.isdir(d) and glob.glob(os.path.join(d, "*nvrtc*")):
                    found.append(d)
    if found:
        os.environ["GPUSYNC_NVRTC_DIRS"] = os.pathsep.join(found)


_nvrtc_dirs()

# The graphics engine `gpusync.gfx` is a separate package (gpusync-gfx) that adds `gpusync/gfx/`: installed
# next to the library or elsewhere on sys.path (editable mode), it is found as a subpackage.
__path__ = __import__("pkgutil").extend_path(__path__, __name__)

from . import _core  # noqa: E402
from ._array import Array
from ._core import (
    BackendStatus,
    Device,
    DeviceError,
    GpusyncError,
    KernelSyntaxError,
    ShapeMismatch,
    TypeMismatch,
    UnsupportedFeature,
    __version__,
)
from ._device import (
    CompatibilityWarning,
    backends,
    batch,
    default_device,
    device,
    devices,
    set_default_device,
    set_memory_budget,
    sync,
)
from ._kernel import Kernel, OutOfBounds, OutOfMemory, kernel
from ._random import Generator
from ._linalg import conv2d, matmul
from ._compile import compile  # noqa: A004
from . import autograd  # noqa: E402
from . import nn  # noqa: E402
from . import optim  # noqa: E402
from . import augment  # noqa: E402
from ._tensor import (  # noqa: E402
    broadcast_to, cat, empty, gather, norm, one_hot, pad, scatter, scatter_add, stack, take, topk, where,
)
from ._math import *  # noqa: F403  (sqrt, exp, … usable in kernels)
from ._math import __all__ as _math_all
from ._types import Out, bf16, f16, f32, f64, i32, i64, u32, u64
from ._window import Window

__all__ = [
    "kernel", "Kernel", "Array", "Window", "batch", "sync", "compile", "Generator", "matmul", "conv2d",
    "cat", "stack", "pad", "gather", "take", "scatter", "scatter_add", "one_hot", "topk", "where", "norm",
    "broadcast_to", "empty",
    "devices", "backends", "Device", "BackendStatus",
    "device", "default_device", "set_default_device", "set_memory_budget",
    "f32", "f64", "i32", "u32", "i64", "u64", "f16", "bf16", "Out",
    "CompatibilityWarning", "OutOfMemory", "OutOfBounds",
    "GpusyncError", "KernelSyntaxError", "TypeMismatch", "ShapeMismatch", "UnsupportedFeature", "DeviceError",
    "__version__",
    *_math_all,
]


def __getattr__(name: str):
    if name == "gfx":
        # `gs.gfx`: loaded on first access, if installed
        import importlib

        try:
            mod = importlib.import_module(".gfx", __name__)
        except ModuleNotFoundError as e:
            if e.name != f"{__name__}.gfx":
                raise
            raise ImportError(
                "gs.gfx: the graphics engine is a separate package. Install it: pip install gpusync-gfx "
                "(from the repository: pip install -e gfx)"
            ) from None
        globals()["gfx"] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
