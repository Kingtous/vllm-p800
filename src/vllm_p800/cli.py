"""``vllm-p800`` command line entry point."""

from __future__ import annotations

import os
import sys

USAGE = """\
usage: vllm-p800 <command> [args]

commands:
  install [--force]   install/refresh the Kunlun P800 vLLM stack
  doctor              report what is installed and what is missing
  env                 print the environment vllm-p800 applies
  serve [vllm args]   run `python -m vllm.entrypoints.openai.api_server`
  bench [bench args]  measure TTFT/TPOT/throughput against a running server
  --version           print the vllm-p800 version

examples:
  vllm-p800 install
  vllm-p800 serve --model /models/Qwen2.5-0.5B-Instruct --port 8356
  vllm-p800 bench --model qwen-test --concurrency 1,4,8
"""


def _ensure_installed() -> None:
    from . import bootstrap

    if bootstrap.read_state() is None:
        bootstrap.install_all()


def cmd_install(args: list[str]) -> int:
    from . import bootstrap

    return bootstrap.install_all(force="--force" in args)


def cmd_doctor(_args: list[str]) -> int:
    from . import bootstrap, constants as C, env

    sp = bootstrap.site_packages()
    rows: list[tuple[str, str, bool]] = []

    def row(label: str, value: str | None, ok: bool) -> None:
        rows.append((label, value or "-", ok))

    row("python", sys.version.split()[0], sys.version_info[:2] == (3, 10))
    for dist in ("torch", "vllm", "vllm-kunlun", "kunlun_ops", "xspeedgate_ops", "hyperparameter"):
        version = bootstrap.dist_version(dist)
        row(dist, version, version is not None)
    row("torch_xmlir", str(sp / "torch_xmlir"), (sp / "torch_xmlir").is_dir())
    row("colorama", bootstrap.dist_version("colorama"), bootstrap.dist_version("colorama") is not None)
    try:
        import ctypes

        ctypes.CDLL("libpython3.so")
        libpython = "resolvable"
        libpython_ok = True
    except OSError as exc:
        libpython = f"missing ({exc})"
        libpython_ok = False
    row("libpython3.so", libpython, libpython_ok)
    row(
        "quantization override",
        "applied" if "patched by vLLM-Kunlun"
        in (sp / C.QUANTIZATION_OVERRIDE[0]).read_text(errors="ignore")
        else "missing",
        "patched by vLLM-Kunlun"
        in (sp / C.QUANTIZATION_OVERRIDE[0]).read_text(errors="ignore"),
    )
    gate = sp / "vllm_kunlun" / "registration" / "compat_patches.py"
    has_gate = gate.exists() and "_missing_xspeedgate_ops" in gate.read_text(errors="ignore")
    row("xspeedgate gate patch", "applied" if has_gate else "missing", has_gate)
    import glob

    devices = sorted(glob.glob("/dev/xpu[0-9]*"))
    row("xpu devices", ",".join(d[8:] for d in devices) or "-", bool(devices))
    row("install state", str(bootstrap.read_state()), bootstrap.read_state() is not None)

    width = max(len(r[0]) for r in rows)
    failed = 0
    for label, value, ok in rows:
        failed += not ok
        print(f"{'OK ' if ok else 'FAIL'}  {label:<{width}}  {value}")
    print(f"\n{len(rows) - failed}/{len(rows)} checks passed")
    return 1 if failed else 0


def cmd_env(_args: list[str]) -> int:
    from . import env

    for key, value in sorted(env.build_env().items()):
        print(f"{key}={value}")
    for key in env.UNSET_ENV:
        print(f"unset {key}")
    return 0


def cmd_serve(args: list[str]) -> int:
    from . import env

    _ensure_installed()
    env.apply_env()
    if env.needs_reexec():
        # Re-exec so the loader picks up LD_LIBRARY_PATH (glibc caches it).
        env.reexec()
    os.execv(
        sys.executable,
        [sys.executable, "-m", "vllm.entrypoints.openai.api_server", *args],
    )


def cmd_bench(args: list[str]) -> int:
    from . import bench

    return bench.main(args)


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(USAGE)
        return 0
    cmd, args = argv[0], argv[1:]
    if cmd == "--version":
        from . import __version__

        print(__version__)
        return 0
    handlers = {
        "install": cmd_install,
        "doctor": cmd_doctor,
        "env": cmd_env,
        "serve": cmd_serve,
        "bench": cmd_bench,
    }
    handler = handlers.get(cmd)
    if handler is None:
        print(USAGE, file=sys.stderr)
        return 2
    return handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
