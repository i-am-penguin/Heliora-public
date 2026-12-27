"""Inventory of Hugging Face / public mirrors used when official logins are pending."""
from __future__ import annotations

from pathlib import Path

from tools.heliora_sim.realworld.loaders.common import DATA_ROOT

MIRRORS = {
  "waymo_motion": "https://huggingface.co/datasets/AnnaZhang/waymo_open_dataset_motion_v_1_3_0",
  "pandaset": "https://huggingface.co/datasets/georghess/pandaset",
  "interaction": "https://huggingface.co/datasets/INTERACTION-dataset/INTERACTION-dataset",
  "comma2k19": "https://huggingface.co/datasets/commaai/comma2k19",
  "commavq": "https://huggingface.co/datasets/commaai/commavq",
  "nuscenes_can_bus": "https://huggingface.co/datasets/mitanshu17/Nuscenes",
  "nuscenes_mini_pickle": "https://huggingface.co/datasets/Shing-Hei/Nuscenes-mini-subset",
  "ddad": "https://tri-ml-public.s3.amazonaws.com/github/packnet-sfm/datasets/DDAD_tiny.tar",
  "argoverse2": "s3://argoverse/datasets/av2/",
  "nuplan": "s3://motional-nuplan/public/nuplan-v1.1/",
}

# Datasets that still need a request form. Official nuScenes / nuPlan / Waymo
# archives used here are the public HTTPS links supplied for this validation.
PENDING_SIGNED = {
  "lyft_l5": "woven.toyota / Lyft L5 requires registration; no stable public HF dump found",
  "highd": "levelxdata.com request form; no public redistributable mirror",
}


def mirror_status(root: Path | None = None) -> dict:
  root = Path(root or DATA_ROOT)
  present = {name: (root / name.split("_")[0]).exists() for name in MIRRORS}
  return {"mirrors": MIRRORS, "pending_signed": PENDING_SIGNED, "local_guess": present}
