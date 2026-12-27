"""Heliora GPU Vision-in-the-Loop Simulator Harness (MetaDrive + CARLA + CPU controls fallback)."""
from tools.heliora_sim.gpu_harness.backend import detect_gpu_capabilities, run_full_scenario

__all__ = ["detect_gpu_capabilities", "run_full_scenario"]
