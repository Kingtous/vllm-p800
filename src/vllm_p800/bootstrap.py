"""One-shot installer for the Kunlun P800 vLLM stack.

Wheels cannot run install scripts, so ``pip install vllm-p800`` only places
this package (plus a ``.pth`` hook) into the environment.  The heavy lifting
happens on first use, here, and is idempotent: every step is skipped when its
result is already present.

Steps (order matters):

1. torch 2.9.0                      (PyPI)
2. xpytorch / KL3 build             (vendor ``.run``, provides torch_xmlir)
3. kunlun_ops, xspeedgate_ops       (vendor wheels)
4. vllm 0.25.1                      (PyPI, ``--no-deps``)
5. vLLM's own dependencies          (PyPI, only the missing ones)
6. hyperparameter 0.5.6             (PyPI, provides ``param_scope``)
7. vLLM-Kunlun plugin               (GitHub sdist, ``--no-deps``)
8. plugin requirements.txt          (PyPI)
9. install-time file overrides      (quantization map + xspeedgate gate patch)
"""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
import sys
import sysconfig
import tarfile
import time
import urllib.request
from pathlib import Path

from . import constants as C

PIP = [sys.executable, "-m", "pip"]


def log(msg: str) -> None:
    print(f"[vllm-p800] {msg}", flush=True)


def warn(msg: str) -> None:
    print(f"[vllm-p800] WARNING: {msg}", file=sys.stderr, flush=True)


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def site_packages() -> Path:
    for key in ("purelib", "platlib"):
        path = sysconfig.get_paths().get(key)
        if path and os.path.isdir(path):
            return Path(path)
    return Path(__file__).resolve().parent.parent


def cache_dir() -> Path:
    path = Path(os.environ.get("VLLM_P800_CACHE_DIR", Path.home() / ".cache" / "vllm-p800"))
    path.mkdir(parents=True, exist_ok=True)
    return path


def dist_version(name: str) -> str | None:
    import importlib.metadata as md

    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return None


def pip(*args: str, check: bool = True) -> int:
    cmd = [*PIP, *args]
    log("pip " + " ".join(args))
    env = dict(os.environ)
    # The pip subprocess starts an interpreter, which would re-enter the .pth
    # hook and try to install again while we are installing.
    env["VLLM_P800_INSTALLING"] = "1"
    proc = subprocess.run(cmd, env=env)
    if check and proc.returncode != 0:
        raise RuntimeError(f"pip failed ({proc.returncode}): {' '.join(args)}")
    return proc.returncode


def _opener() -> urllib.request.OpenerDirector:
    proxy = (
        os.environ.get("VLLM_P800_PROXY")
        or os.environ.get("HTTPS_PROXY")
        or os.environ.get("https_proxy")
    )
    if proxy:
        return urllib.request.build_opener(
            urllib.request.ProxyHandler({"http": proxy, "https": proxy})
        )
    return urllib.request.build_opener()


def download(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        log(f"cached: {dest.name}")
        return dest
    log(f"downloading {url}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    opener = _opener()
    with opener.open(url, timeout=120) as resp, open(tmp, "wb") as fh:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        last = 0.0
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            fh.write(chunk)
            done += len(chunk)
            now = time.time()
            if total and now - last > 5:
                last = now
                log(f"  {done / total:6.1%}  ({done >> 20} / {total >> 20} MiB)")
    tmp.replace(dest)
    return dest


# --------------------------------------------------------------------------
# steps
# --------------------------------------------------------------------------
def preflight() -> None:
    if sys.version_info[:2] != (3, 10):
        raise RuntimeError(
            f"vllm-p800 requires Python 3.10 (vendor wheels are cp310 only), "
            f"got {platform.python_version()}"
        )
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise RuntimeError("vllm-p800 supports Linux x86_64 only")
    if not os.path.exists("/dev/xpuctrl"):
        warn("no /dev/xpuctrl found - Kunlun XPU devices do not look available")


def step_torch() -> None:
    current = dist_version("torch") or ""
    if current.split("+")[0] == C.TORCH_VERSION:
        log(f"torch {current} already installed")
        return
    pip("install", f"torch=={C.TORCH_VERSION}", "torchvision", "torchaudio")


def step_xpytorch() -> None:
    sp = site_packages()
    if (sp / "torch_xmlir").is_dir() and dist_version("xmlir"):
        log("xpytorch already installed")
        return

    run_file = download(C.XPYTORCH_RUN_URL, cache_dir() / C.XPYTORCH_RUN_NAME)
    target = cache_dir() / "xpytorch_unpack"
    if not (target / "setup.sh").exists():
        log("unpacking xpytorch installer")
        subprocess.run(
            ["bash", str(run_file), "--noexec", "--target", str(target)],
            check=True,
            cwd=str(cache_dir()),
        )

    # The shipped setup.sh calls a bare `pip`, installs the xcudart deb into
    # $CONDA_PREFIX and ends with `XFLAGS --reset` under `set -e`.  Rewrite it
    # for the current interpreter/prefix, and tolerate a missing XFLAGS (it is
    # not on PATH in a plain venv).
    setup_src = (target / "setup.sh").read_text()
    setup_src = setup_src.replace("pip install", f'"{sys.executable}" -m pip install')
    setup_src = setup_src.replace("${CONDA_PREFIX:-/usr/local}", str(sys.prefix))
    setup_src = setup_src.replace("XFLAGS --reset", "XFLAGS --reset || true")
    patched = target / "setup_vllm_p800.sh"
    patched.write_text(setup_src)
    patched.chmod(0o755)

    log("running xpytorch setup (installs xmlir, flash_attn, xcudart, ...)")
    env = dict(os.environ)
    env["VLLM_P800_INSTALLING"] = "1"  # keep the .pth hook out of the subprocesses
    env["PATH"] = f"{sys.prefix}/bin:{env.get('PATH', '')}"
    subprocess.run(["bash", str(patched)], check=True, cwd=str(target), env=env)


def step_vendor_wheels() -> None:
    if dist_version("kunlun_ops"):
        log("kunlun_ops already installed")
    else:
        pip("install", C.KUNLUN_OPS_URL)
    if dist_version("xspeedgate_ops"):
        log("xspeedgate_ops already installed")
    else:
        pip("install", C.XSPEEDGATE_OPS_URL)


def step_vllm() -> None:
    if dist_version("vllm") == C.VLLM_VERSION:
        log(f"vllm {C.VLLM_VERSION} already installed")
        return
    pip(
        "install",
        f"vllm=={C.VLLM_VERSION}",
        "--no-deps",
        "--no-build-isolation",
    )


def _norm(name: str) -> str:
    return name.lower().replace("_", "-")


def _req_name(req: str) -> str:
    return _norm(re.split(r"[<>=!~\[; ]", req, 1)[0].strip())


def _marker_applies(req: str) -> bool:
    """False when the requirement's environment marker does not match."""
    if ";" not in req:
        return True
    try:
        from packaging.requirements import Requirement

        marker = Requirement(req).marker
    except Exception:
        return True
    return marker is None or marker.evaluate()


def is_cuda_only(name: str) -> bool:
    name = _norm(name)
    return any(name.startswith(prefix) for prefix in C.CUDA_ONLY_PREFIXES)


def _installed_names() -> set[str]:
    import importlib.metadata as md

    return {_norm(d.metadata["Name"] or "") for d in md.distributions()} - {""}


def _missing_requirements(dists: list[str]) -> list[str]:
    """Requirements declared by ``dists`` that are neither installed nor CUDA-only."""
    import importlib.metadata as md

    skip = {"torch", "torchvision", "torchaudio", "vllm", "vllm-kunlun"}
    have = _installed_names()
    todo: list[str] = []
    for dist in dists:
        try:
            declared = md.metadata(dist).get_all("Requires-Dist") or []
        except md.PackageNotFoundError:
            continue
        for req in declared:
            if re.search(r"""extra\s*==\s*['"]""", req):  # extras-only
                continue
            if not _marker_applies(req):
                continue
            name = _req_name(req)
            if not name or name in skip or name in have or is_cuda_only(name):
                continue
            todo.append(req)
    return todo


def _constraints_file() -> Path:
    """Pin the torch family so dependency resolution cannot replace xpytorch."""
    path = cache_dir() / "constraints.txt"
    path.write_text(
        f"torch=={C.TORCH_VERSION}\n"
        "torchvision==0.24.0\n"
        f"torchaudio=={C.TORCH_VERSION}\n"
    )
    return path


def step_fill_deps(dists: list[str]) -> None:
    """Install the dependencies declared by ``dists`` that are still missing.

    vLLM is installed with --no-deps (its metadata pins torch==2.11.0 while
    the Kunlun xpytorch build needs torch 2.9.0) and the plugin's
    requirements.txt is installed with --no-deps as well (compressed-tensors
    0.17.0 asks for a newer torch), so their dependencies are filled in here.

    Already-installed distributions are skipped, which also keeps the pins
    from vLLM-Kunlun's requirements.txt (e.g. transformers 5.5.3) from being
    downgraded by vLLM's own metadata.
    """
    todo = _missing_requirements(dists)
    log(f"missing dependencies for {dists}: {len(todo)}")
    if not todo:
        return
    constraints = _constraints_file()
    if pip("install", "-c", str(constraints), *todo, check=False) == 0:
        return
    warn("batch dependency install failed, retrying one by one")
    for req in todo:
        if _req_name(req) in _installed_names():
            continue
        if pip("install", "-c", str(constraints), req, check=False) != 0:
            # Do not force it with --no-deps: vLLM's pins are not always
            # installable next to the plugin's own pins (apache-tvm-ffi==0.1.9
            # vs xgrammar's >=0.1.11).  step_pip_check repairs those.
            warn(f"skipping {req}; pip check will repair the conflict")


def step_pip_check() -> None:
    """Repair dependency conflicts left behind by the pinned installs.

    Installing one requirement at a time hides conflicts from pip.  Two kinds
    show up afterwards:

    * vLLM's own metadata pins packages the plugin deliberately overrides
      (``numba==0.65.0`` vs the pinned 0.61.2, ``apache-tvm-ffi==0.1.9`` ...).
      Those are expected and left alone - the vendor's reference environment
      runs with the plugin's pins.
    * Another package needs something incompatible, e.g. xgrammar wants
      ``apache-tvm-ffi>=0.1.11``.  Those break at import time and are repaired
      here, one at a time, with the torch family pinned.
    """
    proc = subprocess.run([*PIP, "check"], capture_output=True, text=True)
    out = (proc.stdout or "") + (proc.stderr or "")
    if "No broken requirements" in out:
        log("pip check: no conflicts")
        return

    torch_family = {"torch", "torchvision", "torchaudio"}
    # Debug-only vendor tooling; its test dependencies are not needed to serve.
    ignored_requirers = {"vllm", "torch-xray", "torch_xray"}

    fixes: list[str] = []
    for line in out.splitlines():
        match = re.match(
            r"^(\S+)\s+\S+\s+(?:has requirement|requires)\s+([^,]+?)"
            r"(?:, but you have|, which is not installed)",
            line.strip(),
        )
        if not match:
            continue
        requirer, req = _norm(match.group(1)), match.group(2).strip()
        name = _req_name(req)
        if requirer in ignored_requirers or name in torch_family or is_cuda_only(name):
            continue
        if req not in fixes:
            fixes.append(req)

    log(f"pip check: repairing {fixes or '-'}")
    for req in fixes:
        if pip("install", "-c", str(_constraints_file()), req, check=False) != 0:
            warn(f"could not repair {req}")


def step_base_deps() -> None:
    """Small PyPI packages the xpytorch import hook needs at start-up."""
    for req in C.BASE_PYPI_DEPS:
        name = _req_name(req)
        want = req.split("==", 1)[1] if "==" in req else None
        current = dist_version(name)
        if current and (want is None or current == want):
            log(f"{name} {current} already installed")
            continue
        pip("install", req)


def _libpython_candidates() -> list[str]:
    import glob as _glob

    ver = f"{sys.version_info.major}.{sys.version_info.minor}"
    libdir = sysconfig.get_config_var("LIBDIR") or ""
    candidates = [
        os.path.join(libdir, f"libpython{ver}.so.1.0"),
        os.path.join(libdir, f"libpython{ver}.so"),
    ]
    candidates += sorted(_glob.glob(f"/usr/lib/x86_64-linux-gnu/libpython{ver}*.so*"))
    return [c for c in candidates if os.path.exists(c)]


# Generic runtime libraries that must never be shadowed in a system directory.
GENERIC_LIB_PREFIXES = (
    "libclang",
    "libgfortran",
    "libomp",
    "libstdc++",
    "libgcc_s",
    "libz.",
    "libssl",
    "libcrypto",
    "libnuma",
    "libibverbs",
    "libmlx5",
    "libpython",
    "libc.",
    "libm.",
    "libdl",
    "libpthread",
    "librt",
    "libutil",
)


def _vendor_lib_dirs() -> list[Path]:
    sp = site_packages()
    candidates = [
        Path(sys.prefix) / "xcudart" / "lib",
        sp / "xcudart" / "lib",
        sp / "torch_xmlir" / "xhpc" / "xblas" / "dependency_so",
    ]
    return [c for c in candidates if c.is_dir()]


def step_native_libs() -> None:
    """Make the vendor libraries resolvable by plain ``dlopen(name)``.

    Two things get in the way in a fresh environment:

    * ``libpython3.so`` is what the vendor objects dlopen; Debian/Ubuntu only
      ship ``libpython3.10.so.1.0`` outside conda.
    * ``libcuda.so.1`` and friends are symlinks to ``libxpucuda.so``, whose
      SONAME is ``libxpucuda.so.1``, so ldconfig never indexes them under the
      name that gets requested.

    ldconfig cannot fix either (it indexes by SONAME), and ``LD_LIBRARY_PATH``
    set from a ``.pth`` hook is too late - glibc caches its search path at
    process start-up.  glibc does search its default directories by file
    name, so the missing names are symlinked there.  Existing files are never
    replaced; without root the step warns and ``vllm-p800 serve`` still works
    because it re-execs with ``LD_LIBRARY_PATH``.
    """
    import ctypes

    from . import env

    sysdir = next(
        (d for d in env.SYSTEM_LIB_DIRS if os.path.isdir(d) and os.access(d, os.W_OK)),
        None,
    )
    if sysdir is None:
        warn(
            "no writable system library directory; vendor libraries may not "
            "resolve - use `vllm-p800 serve` (it re-execs with LD_LIBRARY_PATH)"
        )
        return

    links: list[tuple[str, Path]] = []
    try:
        ctypes.CDLL("libpython3.so")
    except OSError:
        target = next(iter(_libpython_candidates()), None)
        if target:
            links.append(("libpython3.so", Path(target)))
        else:
            warn("no libpython found to link as libpython3.so")

    seen: set[str] = set()
    for directory in _vendor_lib_dirs():
        for path in sorted(directory.glob("*.so*")):
            name = path.name
            if name in seen or name.startswith(GENERIC_LIB_PREFIXES):
                continue
            seen.add(name)
            links.append((name, path))

    linked: list[str] = []
    for name, target in links:
        link = Path(sysdir) / name
        if link.exists() or link.is_symlink():
            continue
        try:
            link.symlink_to(target)
        except OSError:
            continue
        linked.append(name)
    log(f"linked {len(linked)} vendor libraries into {sysdir}: {', '.join(linked) or '-'}")


def step_ldconfig() -> None:
    """Register the vendor library directories with the dynamic loader.

    glibc caches its search path at process start-up, so a ``.pth`` hook that
    only updates ``os.environ`` cannot make ``libxpurt.so.2`` or
    ``libpython3.so`` resolvable.  Updating the loader cache does.  Without
    root this fails, and the environment has to be applied by re-execing
    (``vllm-p800 serve`` does that).
    """
    from . import env

    dirs = env.loader_dirs()
    conf = Path("/etc/ld.so.conf.d/vllm-p800.conf")
    try:
        conf.write_text("".join(f"{d}\n" for d in dirs))
        subprocess.run(["ldconfig"], check=True)
        log(f"registered {len(dirs)} library directories via {conf}")
    except (OSError, subprocess.CalledProcessError) as exc:
        warn(
            f"could not update the loader cache ({exc}); use `vllm-p800 serve` "
            f"(it re-execs with LD_LIBRARY_PATH) or export LD_LIBRARY_PATH"
        )


def _plugin_sdist() -> Path:
    dest = cache_dir() / f"vLLM-Kunlun-{C.PLUGIN_REF}.tar.gz"
    return download(C.PLUGIN_SDIST_URL, dest)


def _plugin_extract_dir() -> Path:
    """Unpack the plugin sdist and return its top-level directory."""
    sdist = _plugin_sdist()
    with tarfile.open(sdist) as tf:
        top = tf.getnames()[0].split("/", 1)[0]
        extract = cache_dir() / top
        if not (extract / "requirements.txt").exists():
            log("extracting plugin sdist")
            tf.extractall(cache_dir())
    return extract


def step_plugin(force: bool = False) -> None:
    current = dist_version("vllm-kunlun")
    if current and not force:
        log(f"vllm-kunlun {current} already installed")
        return
    pip("install", "setuptools>=80.9.0", "wheel")
    sdist = _plugin_sdist()
    pip("install", str(sdist), "--no-deps", "--no-build-isolation")


def step_plugin_requirements() -> list[str]:
    """Install the plugin's requirements.txt, one entry at a time, --no-deps.

    Entries are installed individually and without dependency resolution: a
    couple of them (e.g. compressed-tensors 0.17.0) ask for a torch newer than
    the one xpytorch is built against, which would make pip replace the whole
    torch stack.  Their dependencies are filled in afterwards by
    ``step_fill_deps``.  Returns the distributions that were installed.
    """
    extract = _plugin_extract_dir()
    req = extract / "requirements.txt"
    if not req.exists():
        warn("plugin sdist has no requirements.txt, skipping")
        return []

    installed: list[str] = []
    constraints = _constraints_file()
    for line in req.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        name = _req_name(line)
        if is_cuda_only(name):
            log(f"skipping CUDA-only requirement {name}")
            continue
        if name in _installed_names():
            continue
        if pip("install", "-c", str(constraints), line, check=False) == 0:
            installed.append(name)
        else:
            warn(f"could not resolve {line}; installing without dependencies")
            if pip("install", "--no-deps", line, check=False) == 0:
                installed.append(name)
    log(f"plugin requirements installed: {installed}")
    return installed


def apply_unified_diff(original: str, diff: str) -> str:
    """Minimal unified-diff applier (no external `patch` dependency)."""
    src = original.splitlines(keepends=True)
    hunks: list[tuple[int, list[str], list[str]]] = []
    old_start = new_start = 0
    old_lines: list[str] = []
    new_lines: list[str] = []

    def flush() -> None:
        if old_lines or new_lines:
            hunks.append((old_start, list(old_lines), list(new_lines)))

    for line in diff.splitlines(keepends=True):
        if line.startswith("@@"):
            flush()
            old_lines, new_lines = [], []
            m = re.match(r"@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@", line)
            if not m:
                raise ValueError(f"bad hunk header: {line!r}")
            old_start, new_start = int(m.group(1)), int(m.group(2))
        elif line.startswith(("---", "+++", "index ", "diff --git")):
            continue
        elif line.startswith(" "):
            old_lines.append(line[1:])
            new_lines.append(line[1:])
        elif line.startswith("-"):
            old_lines.append(line[1:])
        elif line.startswith("+"):
            new_lines.append(line[1:])
    flush()

    out: list[str] = []
    pos = 0
    for start, old, new in hunks:
        want = max(start - 1, 0)
        loc = None
        for delta in range(0, 400):
            for cand in (want + delta, want - delta):
                if cand < pos or cand + len(old) > len(src):
                    continue
                if src[cand : cand + len(old)] == old:
                    loc = cand
                    break
            if loc is not None:
                break
        if loc is None:
            raise RuntimeError("patch context not found - vllm-kunlun source changed?")
        out.extend(src[pos:loc])
        out.extend(new)
        pos = loc + len(old)
    out.extend(src[pos:])
    return "".join(out)


def step_overrides() -> None:
    sp = site_packages()

    # 1. xspeedgate capability gate (required: the pinned xspeedgate_ops wheel
    #    lacks 33 of the 69 operators the plugin's Model Runner V2 path uses).
    target = sp / "vllm_kunlun" / "registration" / "compat_patches.py"
    patch_file = Path(__file__).with_name("patches") / "compat_patches_xspeedgate_gate.diff"
    if target.exists():
        text = target.read_text()
        if "_missing_xspeedgate_ops" in text:
            log("xspeedgate gate patch already applied")
        else:
            log("applying xspeedgate gate patch to vllm_kunlun")
            target.write_text(apply_unified_diff(text, patch_file.read_text()))
    else:
        warn(f"{target} not found, skipping gate patch")

    # 2. quantization map override (vLLM-Kunlun installation.md#L106)
    dst_rel, src_rel = C.QUANTIZATION_OVERRIDE
    src, dst = sp / src_rel, sp / dst_rel
    if src.exists() and dst.exists():
        if "patched by vLLM-Kunlun" in dst.read_text():
            log("quantization override already applied")
        else:
            log(f"overriding {dst_rel}")
            shutil.copyfile(src, dst)
    else:
        warn("quantization override source/target missing, skipping")

    # 3. torch/_dynamo/eval_frame.py override - only when this torch build
    #    still exports `skip_code` from torch._C._dynamo.eval_frame.  The
    #    shipped file targets torch 2.5.x; torch 2.9.0 dropped that symbol, so
    #    applying it there breaks `import torch`.  Detected from the import
    #    statement in the installed file (torch 2.9.0 defines a *Python*
    #    skip_code but no longer imports it from the C extension).
    patched_eval_frame = sp / C.TORCH_EVAL_FRAME_SOURCE
    torch_eval_frame = sp / C.TORCH_EVAL_FRAME_TARGET
    if patched_eval_frame.exists() and torch_eval_frame.exists():
        current = torch_eval_frame.read_text(errors="ignore")
        if current == patched_eval_frame.read_text(errors="ignore"):
            log("torch/_dynamo/eval_frame.py override already applied")
        elif not re.search(
            r"from torch\._C\._dynamo\.eval_frame import \([^)]*\bskip_code\b",
            current,
            re.S,
        ):
            log(
                "skipping torch/_dynamo/eval_frame.py override "
                "(this torch build does not export skip_code; upstream file kept)"
            )
        else:
            log("overriding torch/_dynamo/eval_frame.py")
            shutil.copyfile(patched_eval_frame, torch_eval_frame)


def write_state() -> None:
    state = {
        "version": dist_version("vllm-p800"),
        "vllm": dist_version("vllm"),
        "vllm_kunlun": dist_version("vllm-kunlun"),
        "plugin_ref": C.PLUGIN_REF,
        "plugin_commit": C.PLUGIN_COMMIT,
        "python": platform.python_version(),
        "installed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    path = site_packages() / C.STATE_FILENAME
    path.write_text(json.dumps(state, indent=2) + "\n")
    log(f"state written to {path}")


def read_state() -> dict | None:
    path = site_packages() / C.STATE_FILENAME
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def install_all(force: bool = False) -> int:
    preflight()
    step_base_deps()  # xpytorch's import hook needs param_scope / colorama
    step_torch()
    step_xpytorch()
    # Vendor libraries only exist after xpytorch is unpacked, and they have to
    # be resolvable before anything imports torch_xmlir.
    step_native_libs()
    step_ldconfig()
    step_vendor_wheels()
    step_vllm()
    step_plugin(force=force)
    installed_reqs = step_plugin_requirements()
    step_fill_deps(["vllm", *installed_reqs])
    step_pip_check()
    step_overrides()
    step_ldconfig()  # pick up directories created by the steps above
    write_state()
    log("installation complete")
    return 0
