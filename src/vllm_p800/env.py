"""Runtime environment for the Kunlun XPU stack.

Mirrors vLLM-Kunlun's ``setup_env.sh``.  These variables are read by
``torch_xmlir`` / ``xspeedgate_ops`` and are *not* managed by vLLM's own
``vllm/envs.py``, so they must be in ``os.environ`` before ``torch`` is
imported.  ``vllm_p800._autostart`` (installed as a ``.pth`` hook) applies them
at interpreter start-up; ``vllm-p800`` CLI applies them before exec'ing vLLM.
"""

from __future__ import annotations

import glob
import os
import socket
import sys
import sysconfig

# Values taken verbatim from setup_env.sh (8-device P800 node).
BASE_ENV: dict[str, str] = {
    "XFT_USE_FAST_SWIGLU": "1",
    "XPU_USE_FAST_SWIGLU": "1",
    "XMLIR_CUDNN_ENABLED": "1",
    "XPU_USE_DEFAULT_CTX": "1",
    "XMLIR_FORCE_USE_XPU_GRAPH": "1",
    "XMLIR_ENABLE_MOCK_TORCH_COMPILE": "false",
    "XMLIR_DYNAMO_WORKAROUND": "1",
}

# setup_env.sh does `unset XPU_DUMMY_EVENT`: use real XPU events.
UNSET_ENV = ("XPU_DUMMY_EVENT",)

REEXEC_GUARD = "VLLM_P800_REEXECED"


def _site_packages() -> str:
    for key in ("purelib", "platlib"):
        path = sysconfig.get_paths().get(key)
        if path and os.path.isdir(path):
            return path
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _library_dirs() -> list[str]:
    """Directories that must be on LD_LIBRARY_PATH for torch_xmlir."""
    sp = _site_packages()
    dirs = [
        os.path.join(sp, "lib"),
        os.path.join(sp, "lib64"),
        os.path.join(sp, "xcudart", "lib"),
        os.path.join(sp, ".vllm_p800_native"),
        "/lib/x86_64-linux-gnu",
    ]
    # libxpurt.so.2 ships next to the xblas kernels, not on the default path.
    dirs.extend(
        sorted(glob.glob(os.path.join(sp, "torch_xmlir", "xhpc", "xblas", "dependency_so")))
    )
    return [d for d in dirs if os.path.isdir(d)]


def library_dirs() -> list[str]:
    """Public accessor for the directories the loader has to search."""
    return _library_dirs()


# Directories glibc searches by file name, no cache entry required.
SYSTEM_LIB_DIRS = (
    "/usr/lib/x86_64-linux-gnu",
    "/lib/x86_64-linux-gnu",
    "/usr/lib64",
    "/usr/lib",
)


def loader_dirs() -> list[str]:
    """Directories to register with ldconfig.

    Only the Kunlun CUDA-compatibility layer is registered.  The xblas
    ``dependency_so`` directory is deliberately left out: it ships its own
    ``libcudart.so.12``, which would shadow the vendor build in the cache.
    """
    sp = _site_packages()
    dirs = [
        os.path.join(sys.prefix, "xcudart", "lib"),
        os.path.join(sp, "xcudart", "lib"),
        os.path.join(sp, ".vllm_p800_native"),
    ]
    return [d for d in dirs if os.path.isdir(d)]


def _host_ip() -> str:
    try:
        return socket.gethostbyname(socket.gethostname())
    except OSError:
        return "127.0.0.1"


def _visible_devices() -> str | None:
    if os.environ.get("XPU_VISIBLE_DEVICES"):
        return None
    devices = sorted(glob.glob("/dev/xpu[0-9]*"))
    if not devices:
        return None
    ids = [os.path.basename(d)[3:] for d in devices if os.path.basename(d)[3:].isdigit()]
    return ",".join(ids) if ids else None


def build_env() -> dict[str, str]:
    """Return the environment deltas to apply (does not mutate os.environ)."""
    env: dict[str, str] = dict(BASE_ENV)

    devices = _visible_devices()
    if devices:
        env["XPU_VISIBLE_DEVICES"] = devices

    env.setdefault("VLLM_HOST_IP", _host_ip())

    lib_dirs = _library_dirs()
    current = os.environ.get("LD_LIBRARY_PATH", "")
    parts = [p for p in current.split(":") if p]
    missing = [d for d in lib_dirs if d not in parts]
    if missing:
        env["LD_LIBRARY_PATH"] = ":".join(missing + parts)
    return env


def preload_native_libs() -> list[str]:
    """dlopen the vendor runtime that is not on the default loader path.

    glibc resolves the loader search path at process start-up, so mutating
    ``LD_LIBRARY_PATH`` from a ``.pth`` hook is too late for libraries that
    ``torch_xmlir`` dlopens later.  Loading ``libxpurt.so.2`` up front by
    absolute path registers its SONAME, and later ``dlopen("libxpurt.so.2")``
    calls hit the already-loaded object.  Only that library is preloaded:
    loading everything in the directory pulls in ASan-instrumented objects,
    which makes the sanitizer complain about load order.
    """
    import ctypes

    loaded: list[str] = []
    for directory in _library_dirs():
        for path in sorted(glob.glob(os.path.join(directory, "libxpurt.so*"))):
            try:
                ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
                loaded.append(path)
            except OSError:
                continue
    return loaded


def needs_reexec() -> bool:
    """True when LD_LIBRARY_PATH must change.

    glibc caches the loader search path at process start-up, so mutating
    ``os.environ`` afterwards does not affect later ``dlopen`` calls.  The
    process has to be re-executed for the new path to take effect.
    """
    if os.environ.get(REEXEC_GUARD):
        return False
    return "LD_LIBRARY_PATH" in build_env()


def apply_env() -> dict[str, str]:
    """Apply the Kunlun environment in-process. Returns what was changed."""
    changed = build_env()
    for key in UNSET_ENV:
        os.environ.pop(key, None)
    for key, value in changed.items():
        os.environ[key] = value
    return changed


def reexec() -> None:
    """Re-exec the current interpreter with the corrected environment."""
    env = dict(os.environ)
    env.update(build_env())
    for key in UNSET_ENV:
        env.pop(key, None)
    env[REEXEC_GUARD] = "1"
    os.execve(sys.executable, [sys.executable, *sys.argv], env)
