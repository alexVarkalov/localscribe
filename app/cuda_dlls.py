"""Make the CUDA DLLs shipped as pip wheels (nvidia-cublas-cu12, nvidia-cudnn-cu12)
visible to CTranslate2 on Windows. Must be imported before ctranslate2 / faster_whisper."""

import os
import sys
from pathlib import Path


def register() -> list[str]:
    added: list[str] = []
    if sys.platform != "win32":
        return added
    site = Path(sys.prefix) / "Lib" / "site-packages" / "nvidia"
    if not site.is_dir():
        return added
    for bin_dir in sorted(site.glob("*/bin")):
        os.add_dll_directory(str(bin_dir))
        # Some loaders (cuDNN sub-libraries) look up PATH, not the DLL directory list.
        os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")
        added.append(str(bin_dir))
    return added


register()
