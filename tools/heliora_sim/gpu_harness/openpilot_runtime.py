"""Launch and keep alive a SIMULATION openpilot stack for vision-in-the-loop runs."""
from __future__ import annotations

import os
import signal
import subprocess
import time
from pathlib import Path
from typing import Any


_RUNTIME: "OpenpilotRuntime | None" = None


class OpenpilotRuntime:
  def __init__(self, target_repo: str | Path, log_path: str | Path | None = None):
    self.target_repo = Path(target_repo).resolve()
    self.log_path = Path(log_path) if log_path else Path("/tmp/heliora_openpilot_sim.log")
    self.proc: subprocess.Popen[Any] | None = None

  def start(self) -> None:
    if self.proc is not None and self.proc.poll() is None:
      return

    env = os.environ.copy()
    # Python rejects PYTHONUTF8 values other than 0/1, including empty string.
    utf8 = env.get("PYTHONUTF8")
    if utf8 not in ("0", "1"):
      env.pop("PYTHONUTF8", None)
    env["SIMULATION"] = "1"
    env["PASSIVE"] = "0"
    env["NOSENSOR"] = "1"
    env["NOBOARD"] = "1"
    env["SKIP_FW_QUERY"] = "1"
    env["FINGERPRINT"] = env.get("HELIORA_SIM_FINGERPRINT", "HONDA_CIVIC_2022")
    blocked = [
      "camerad", "loggerd", "encoderd", "micd", "manage_athenad",
      "ui", "soundd", "uploader", "deleter", "proclogd", "journald",
    ]
    extra_block = env.get("BLOCK", "")
    env["BLOCK"] = ",".join([p for p in extra_block.split(",") if p] + blocked)

    pythonpath = [
      str(self.target_repo),
      str(self.target_repo / "opendbc_repo"),
      str(self.target_repo / "msgq_repo"),
      str(self.target_repo / "tinygrad_repo"),
      str(self.target_repo / "rednose_repo"),
    ]
    if env.get("PYTHONPATH"):
      pythonpath.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(pythonpath)
    venv_bin = str(self.target_repo / ".venv" / "bin")
    env["PATH"] = venv_bin + os.pathsep + env.get("PATH", "")

    launch = self.target_repo / "openpilot" / "tools" / "sim" / "launch_openpilot_heliora.sh"
    if not launch.exists():
      launch = self.target_repo / "openpilot" / "tools" / "sim" / "launch_openpilot.sh"
    self.log_path.parent.mkdir(parents=True, exist_ok=True)
    log_f = open(self.log_path, "ab", buffering=0)
    self.proc = subprocess.Popen(
      ["bash", str(launch)],
      cwd=str(self.target_repo),
      env=env,
      stdout=log_f,
      stderr=subprocess.STDOUT,
      start_new_session=True,
    )

  def stop(self) -> None:
    if self.proc is None:
      return
    if self.proc.poll() is None:
      try:
        os.killpg(self.proc.pid, signal.SIGTERM)
      except ProcessLookupError:
        pass
      try:
        self.proc.wait(timeout=8)
      except subprocess.TimeoutExpired:
        try:
          os.killpg(self.proc.pid, signal.SIGKILL)
        except ProcessLookupError:
          pass
        self.proc.wait(timeout=3)
    self.proc = None


def get_runtime(target_repo: str | Path) -> OpenpilotRuntime:
  global _RUNTIME
  target_repo = str(Path(target_repo).resolve())
  if _RUNTIME is None or str(_RUNTIME.target_repo) != target_repo:
    if _RUNTIME is not None:
      _RUNTIME.stop()
    _RUNTIME = OpenpilotRuntime(target_repo)
  return _RUNTIME


def stop_runtime() -> None:
  global _RUNTIME
  if _RUNTIME is not None:
    _RUNTIME.stop()
    _RUNTIME = None
