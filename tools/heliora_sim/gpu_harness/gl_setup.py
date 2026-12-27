"""Headless OpenGL / panda3d setup for GPU or CPU (Xvfb + llvmpipe) rendering."""
from __future__ import annotations

import os
import shutil
import subprocess
from typing import Any


_CONFIGURED = False


def gpu_device_present() -> bool:
  return os.path.exists("/dev/dri") or shutil.which("nvidia-smi") is not None


def ensure_display() -> str:
  """Ensure an X display exists. Prefer the existing DISPLAY, otherwise start Xvfb."""
  display = os.environ.get("DISPLAY", "")
  if display:
    return display
  if shutil.which("Xvfb") is None:
    os.environ["DISPLAY"] = ":99"
    return os.environ["DISPLAY"]
  # Start a dedicated Xvfb if nothing is listening on :99.
  subprocess.Popen(
    ["Xvfb", ":99", "-screen", "0", "1920x1200x24", "-ac", "+extension", "GLX", "+render", "-noreset"],
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
  )
  os.environ["DISPLAY"] = ":99"
  return os.environ["DISPLAY"]


def configure_headless_gl() -> dict[str, Any]:
  """Configure software or hardware GL before importing panda3d / MetaDrive."""
  global _CONFIGURED
  info: dict[str, Any] = {
    "display": None,
    "software_gl": False,
    "gpu_device": gpu_device_present(),
  }
  if _CONFIGURED:
    info["display"] = os.environ.get("DISPLAY")
    info["software_gl"] = os.environ.get("LIBGL_ALWAYS_SOFTWARE") == "1"
    return info

  display = ensure_display()
  info["display"] = display

  # No NVIDIA / DRM device on this class of VM: force Mesa llvmpipe.
  if not gpu_device_present() or os.environ.get("HELIORA_FORCE_SOFTWARE_GL") == "1":
    os.environ["LIBGL_ALWAYS_SOFTWARE"] = "1"
    os.environ["GALLIUM_DRIVER"] = "llvmpipe"
    os.environ["MESA_GL_VERSION_OVERRIDE"] = "3.3"
    os.environ["MESA_GLSL_VERSION_OVERRIDE"] = "330"
    info["software_gl"] = True

  try:
    from panda3d.core import loadPrcFileData
    loadPrcFileData("", "window-type offscreen")
    loadPrcFileData("", "audio-library-name null")
    loadPrcFileData("", "notify-level error")
    loadPrcFileData("", "notify-level-glgsg error")
    loadPrcFileData("", "framebuffer-multisample 0")
    loadPrcFileData("", "depth-bits 16")
    loadPrcFileData("", "color-bits 24")
    if info["software_gl"]:
      loadPrcFileData("", "framebuffer-hardware false")
  except Exception:
    pass

  _CONFIGURED = True
  return info
