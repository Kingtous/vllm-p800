"""In-tree build backend: ship a ``.pth`` start-up hook inside the wheel.

A wheel cannot run an install script, so the only way to run code at
interpreter start-up is a ``.pth`` file at the root of ``site-packages``.
setuptools has no supported way to place a file there, so this backend wraps
``setuptools.build_meta.build_wheel`` and injects one entry.
"""

from __future__ import annotations

import base64
import hashlib
import os
import zipfile

from setuptools.build_meta import *  # noqa: F401,F403
from setuptools.build_meta import build_sdist  # noqa: F401
from setuptools.build_meta import build_wheel as _build_wheel

PTH_NAME = "vllm_p800_autostart.pth"
PTH_CONTENT = "import vllm_p800._autostart\n"


def _record_line(name: str, data: bytes) -> str:
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
    return f"{name},sha256={digest},{len(data)}"


def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    name = _build_wheel(wheel_directory, config_settings, metadata_directory)
    path = os.path.join(wheel_directory, name)
    tmp = path + ".tmp"
    pth_bytes = PTH_CONTENT.encode()

    with zipfile.ZipFile(path) as zin, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        record_name = None
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename.endswith(".dist-info/RECORD"):
                record_name = item.filename
                record_data = data
                continue
            zout.writestr(item, data)
        zout.writestr(PTH_NAME, pth_bytes)
        if record_name:
            lines = record_data.decode().splitlines()
            lines.append(_record_line(PTH_NAME, pth_bytes))
            zout.writestr(record_name, "\n".join(lines) + "\n")

    os.replace(tmp, path)
    return name
