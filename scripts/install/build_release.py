#!/usr/bin/env python3
"""Make the commit for heliora/v6-release: the source tree without the files that a comma four never uses.

  scripts/install/build_release.py --source heliora/v6-candidate --parent origin/heliora/v6-release

It prints the new commit. The branch stays a normal fast-forward, and an update then only downloads what changed.
The source branch keeps every file, for tests and for a PC.
"""
import argparse
import ast
import os
import re
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from heliora_verify_release import BUILD_ONLY

UNUSED = re.compile("|".join((
  r"^(?!openpilot/selfdrive/heliora/models/).*\.onnx$",  # the driving models run from their compiled copies
  # only for the HelioraVisionLights comparison, which nothing brakes for. Without them it says that it sees no light
  r"^openpilot/selfdrive/heliora/models/(heliora_traffic_lights|sunnypilot_sign_(classifier|cutter))\.onnx$",
  r"^openpilot/common/hardware/comma/updater$",  # only to reflash AGNOS. The installer keeps a copy if that is needed
  r"^openpilot/selfdrive/assets/training/",  # pictures for the comma 3X's bigger screen
  r"\.(o|os)$",  # left over from the build
  r"(^|/)tests?/", r"(^|/)test_[^/]*\.(py|sh)$",
  r"^tinygrad_repo/(?!tinygrad/|examples/openpilot/(helpers|compile_onnx)\.py$|LICENSE$|pyproject\.toml$)",
  r"^(training|docs|sim_reports|sim_reports_full|\.github|\.vscode)/", r"^sim_\w+\.sh$",
  r"^tools/(?!heliora_tapbox/|__init__\.py$)",
  r"^openpilot/tools/(cabana|jotpluggler|replay|sim|plotjuggler)/",
  r"^rednose_repo/examples/", r"^panda/(scripts|examples)/",
  r"^scripts/(?!install/)", r"^scripts/install/(build_|compare_|replay_)",
)))

# Imports of removed files that a comma never reaches: they need a debug variable, a mock GPU or an x86 machine
UNREACHED = re.compile(r"^(tinygrad_repo/tinygrad/|openpilot/tools/|scripts/)")


def is_unused(path: str) -> bool:
  return path in BUILD_ONLY or UNUSED.search(path) is not None


def imported_modules(source: str, path: str) -> set[str]:
  """Every module that the file imports, also inside functions"""
  modules = set()
  package = path.split("/")[:-1]
  for node in ast.walk(ast.parse(source)):
    if isinstance(node, ast.Import):
      modules |= {alias.name for alias in node.names}
    elif isinstance(node, ast.ImportFrom):
      base = [*package[:len(package) - node.level + 1]] if node.level else []
      name = ".".join(base + ([node.module] if node.module else []))
      modules |= {name} | {f"{name}.{alias.name}" for alias in node.names}
  return modules


def broken_imports(kept: list[str], removed: list[str], read: Callable[[str], str]) -> list[str]:
  """Kept files that import a removed one"""
  roots = ("", "msgq_repo/", "opendbc_repo/", "rednose_repo/", "teleoprtc_repo/", "tinygrad_repo/")
  gone = {}
  for path in removed:
    if path.endswith(".py"):
      for root in roots:
        if path.startswith(root):
          gone[path.removeprefix(root).removesuffix(".py").removesuffix("/__init__").replace("/", ".")] = path
  problems = []
  for path in kept:
    if path.endswith(".py") and not UNREACHED.match(path):
      problems += [f"{path} imports {gone[m]}" for m in sorted(imported_modules(read(path), path)) if m in gone]
  return problems


def main() -> int:
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--source", default="HEAD")
  parser.add_argument("--parent", required=True, help="the release that this one follows")
  parser.add_argument("--message", default="Heliora release")
  args = parser.parse_args()

  with tempfile.TemporaryDirectory() as tmp:
    env = os.environ | {"GIT_INDEX_FILE": f"{tmp}/index"}

    def git(*command: str, data: str | None = None) -> str:
      return subprocess.run(["git", *command], env=env, input=data, check=True, capture_output=True, text=True).stdout

    os.chdir(git("rev-parse", "--show-toplevel").strip())
    source = git("rev-parse", f"{args.source}^{{commit}}").strip()
    parent = git("rev-parse", f"{args.parent}^{{commit}}").strip()
    git("read-tree", source)
    files = git("ls-files", "-z").split("\0")[:-1]
    removed = [f for f in files if is_unused(f)]
    kept = [f for f in files if not is_unused(f)]

    git("checkout-index", "-z", "--stdin", f"--prefix={tmp}/tree/", data="\0".join(f for f in kept if f.endswith(".py")))
    if problems := broken_imports(kept, removed, lambda path: Path(tmp, "tree", path).read_text()):
      print("\n".join(problems), file=sys.stderr)
      return 1

    git("update-index", "-z", "--force-remove", "--stdin", data="\0".join(removed))
    tree = git("write-tree").strip()
    print(f"{len(kept)} files kept, {len(removed)} left out", file=sys.stderr)
    print(git("commit-tree", tree, "-p", parent, "-m", args.message, "-m", f"Built from {source} without the files that a comma four never uses.").strip())
  return 0


if __name__ == "__main__":
  sys.exit(main())
