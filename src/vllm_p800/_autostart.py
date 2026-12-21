"""Interpreter start-up hook (invoked from ``vllm_p800_autostart.pth``).

``site`` executes ``.pth`` lines that start with ``import`` before any user
code runs, which gives us two things a wheel install script cannot:

* the one-shot installation can happen on first use, and
* ``torch_xmlir`` environment variables are set *before* ``torch`` is imported.

This module must never raise: a broken hook would break every interpreter in
the environment.
"""

from __future__ import annotations

import os
import sys

_DISABLE = "VLLM_P800_DISABLE_AUTOSTART"
_INSTALLING = "VLLM_P800_INSTALLING"
_REEXECED = "VLLM_P800_REEXECED"
_WARNED = "VLLM_P800_AUTOSTART_WARNED"


def _warn_once(message: str) -> None:
    if os.environ.get(_WARNED):
        return
    os.environ[_WARNED] = "1"
    print(f"[vllm-p800] {message}", file=sys.stderr, flush=True)


def _ensure_installed() -> bool:
    """Install the stack if needed. Returns True when an install ran."""
    from . import bootstrap

    state = bootstrap.read_state()
    if state and state.get("version") == bootstrap.dist_version("vllm-p800"):
        return False

    # Serialise concurrent interpreters; a second process just continues
    # without installing if someone else holds the lock.
    import fcntl

    lock_path = bootstrap.cache_dir() / "install.lock"
    with open(lock_path, "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            _warn_once("another process is installing vllm-p800, skipping")
            return False
        bootstrap.log("first run: installing the Kunlun P800 vLLM stack")
        bootstrap.install_all()
    return True


def _reexec() -> None:
    """Restart this interpreter so it picks up a clean import environment.

    The vendor import hooks are installed while we install, and a hook that
    failed early (missing libpython3.so, missing colorama) stays in a failed
    state for the rest of the process.  A fresh interpreter does not.
    """
    orig_argv = getattr(sys, "orig_argv", None)
    if not orig_argv or len(orig_argv) < 2 or os.environ.get(_REEXECED):
        return
    os.environ[_REEXECED] = "1"
    os.execv(sys.executable, [sys.executable, *orig_argv[1:]])


def main() -> None:
    # Subprocesses started by the installer itself must not re-enter.
    if os.environ.get(_DISABLE) or os.environ.get(_INSTALLING):
        return
    try:
        from . import env

        installed = _ensure_installed()
        env.apply_env()
        env.preload_native_libs()
        if installed:
            _reexec()
    except Exception as exc:  # never break the interpreter
        _warn_once(
            f"auto-install failed ({exc.__class__.__name__}: {exc}); "
            f"run `vllm-p800 install` for details"
        )


main()
