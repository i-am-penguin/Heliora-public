"""Exact PyTorch reconstruction of openpilot 1.0 Scarab policy heads + surgical ONNX weight export.

Architecture extracted directly from openpilot/selfdrive/modeld/models/driving_supercombo.onnx (Opset 20):
- Vision backbone + temporal summarizers (frozen during policy fine-tuning) produce:
    select_4: [B, 512]  (off-policy temporal summary)
    select_7: [B, 512]  (on-policy temporal summary)
- Trainable student heads (~3.92M params total):
  1. off_policy.temporal_hydra.plan          (1,556,446 params): LayerNorm -> MLP(512->1024->512, GELU tanh) + res -> Linear(512->990) * scale
  2. off_policy.temporal_hydra.action        (1,051,656 params): LayerNorm -> MLP(512->1024->512, GELU tanh) + res -> Linear(512->4) * scale
  3. on_policy.action_encoder + residual_hydra (1,314,818 params):
     SiLU MLP(2->512->512) + select_7 -> LayerNorm -> MLP(512->1024->512, GELU tanh) + res -> Linear(512->2) + base_action_mu

Because every parameter maps 1-to-1 to a FLOAT16 initializer in driving_supercombo.onnx,
export_weights_to_onnx() writes fine-tuned weights directly back into the shipped ONNX graph
with zero structural changes, guaranteeing 100% tinygrad / comma four QCOM:IR3 compatibility.
"""
from __future__ import annotations

import base64
import os
from pathlib import Path
import pickle
import tempfile
from typing import Any

import numpy as np
import onnx
from onnx import helper, numpy_helper
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F

from training.data.comma2k19 import IDX_N, PLAN_WIDTH, T_IDXS


def os_cpu_count() -> int:
  return int(os.cpu_count() or 4)


PARAM_MAP: dict[str, str] = {
  # Plan head
  "model.off_policy.temporal_hydra.head_mlp.plan.norm.weight": "plan_norm.weight",
  "model.off_policy.temporal_hydra.head_mlp.plan.norm.bias": "plan_norm.bias",
  "model.off_policy.temporal_hydra.head_mlp.plan.c_fc.weight": "plan_fc1.weight",
  "model.off_policy.temporal_hydra.head_mlp.plan.c_proj.weight": "plan_fc2.weight",
  "model.off_policy.temporal_hydra.final_layer.plan.weight": "plan_out.weight",
  "model.off_policy.temporal_hydra.final_layer.plan.bias": "plan_out.bias",
  "model.off_policy.temporal_hydra.scale_layer.plan.scale": "plan_scale",
  # Base action head
  "model.off_policy.temporal_hydra.head_mlp.action.norm.weight": "act_norm.weight",
  "model.off_policy.temporal_hydra.head_mlp.action.norm.bias": "act_norm.bias",
  "model.off_policy.temporal_hydra.head_mlp.action.c_fc.weight": "act_fc1.weight",
  "model.off_policy.temporal_hydra.head_mlp.action.c_proj.weight": "act_fc2.weight",
  "model.off_policy.temporal_hydra.final_layer.action.weight": "act_out.weight",
  "model.off_policy.temporal_hydra.final_layer.action.bias": "act_out.bias",
  "model.off_policy.temporal_hydra.scale_layer.action.scale": "act_scale",
  # On-policy residual action encoder & hydra
  "model.on_policy.action_encoder.net.0.weight": "act_enc_0.weight",
  "model.on_policy.action_encoder.net.0.bias": "act_enc_0.bias",
  "model.on_policy.action_encoder.net.2.weight": "act_enc_2.weight",
  "model.on_policy.residual_hydra.head_mlp.residual_action.norm.weight": "res_norm.weight",
  "model.on_policy.residual_hydra.head_mlp.residual_action.norm.bias": "res_norm.bias",
  "model.on_policy.residual_hydra.head_mlp.residual_action.c_fc.weight": "res_fc1.weight",
  "model.on_policy.residual_hydra.head_mlp.residual_action.c_proj.weight": "res_fc2.weight",
  "model.on_policy.residual_hydra.final_layer.residual_action.weight": "res_out.weight",
  "model.on_policy.residual_hydra.final_layer.residual_action.bias": "res_out.bias",
}

RESIDUAL_ONLY_PREFIXES = ("act_enc_", "res_")


def get_output_slices(onnx_path: Path) -> dict[str, slice]:
  m = onnx.load(str(onnx_path), load_external_data=False)
  for prop in m.metadata_props:
    if prop.key == "output_slices":
      return pickle.loads(base64.b64decode(prop.value))
  raise ValueError(f"Missing output_slices metadata in {onnx_path}")


class ScarabPolicyHeads(nn.Module):
  """Exact PyTorch replica of openpilot 1.0 Scarab plan + action + residual_action heads.

  Construction always starts from comma's shipped driving_supercombo.onnx weights.
  Random / scratch initialization is rejected so fine-tunes stay on the public
  pretrained policy.
  """

  def __init__(self, onnx_path: Path | str | None = None) -> None:
    super().__init__()
    self.init_source: str | None = None
    self.plan_norm = nn.LayerNorm(512, eps=1e-5)
    self.plan_fc1 = nn.Linear(512, 1024, bias=False)
    self.plan_fc2 = nn.Linear(1024, 512, bias=False)
    self.plan_out = nn.Linear(512, 990, bias=True)
    self.plan_scale = nn.Parameter(torch.ones(990))

    self.act_norm = nn.LayerNorm(512, eps=1e-5)
    self.act_fc1 = nn.Linear(512, 1024, bias=False)
    self.act_fc2 = nn.Linear(1024, 512, bias=False)
    self.act_out = nn.Linear(512, 4, bias=True)
    self.act_scale = nn.Parameter(torch.ones(4))

    self.act_enc_0 = nn.Linear(2, 512, bias=True)
    self.act_enc_2 = nn.Linear(512, 512, bias=False)
    self.res_norm = nn.LayerNorm(512, eps=1e-5)
    self.res_fc1 = nn.Linear(512, 1024, bias=False)
    self.res_fc2 = nn.Linear(1024, 512, bias=False)
    self.res_out = nn.Linear(512, 2, bias=True)
    if onnx_path is None:
      raise RuntimeError(
        "ScarabPolicyHeads cannot start from random weights. "
        "Load comma stock weights with ScarabPolicyHeads.from_onnx(driving_supercombo.onnx)."
      )
    self.load_stock_onnx(Path(onnx_path))

  def forward(self, select_4: torch.Tensor, select_7: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    hp = self.plan_norm(select_4)
    hp = self.plan_fc2(F.gelu(self.plan_fc1(hp), approximate="tanh")) + select_4
    plan_raw = self.plan_out(hp) * self.plan_scale

    ha = self.act_norm(select_4)
    ha = self.act_fc2(F.gelu(self.act_fc1(ha), approximate="tanh")) + select_4
    base_act = self.act_out(ha) * self.act_scale
    base_mu, base_log_std = base_act[:, :2], base_act[:, 2:]

    enc = self.act_enc_2(F.silu(self.act_enc_0(base_mu)))
    hr_in = select_7 + enc
    hr = self.res_norm(hr_in)
    hr = self.res_fc2(F.gelu(self.res_fc1(hr), approximate="tanh")) + hr_in
    delta_mu = self.res_out(hr)
    final_mu = base_mu + delta_mu
    action_raw = torch.cat([final_mu, base_log_std], dim=-1)
    return plan_raw, action_raw

  def set_trainable_scope(self, scope: str = "all_policy") -> int:
    if scope not in ("all_policy", "residual_only"):
      raise ValueError(f"Unknown trainable_scope: {scope}")
    n_train = 0
    for name, p in self.named_parameters():
      if scope == "residual_only":
        req = name.startswith(RESIDUAL_ONLY_PREFIXES)
      else:
        req = not name.endswith("_scale")
      p.requires_grad = req
      if req:
        n_train += p.numel()
    return n_train

  def load_stock_onnx(self, onnx_path: Path) -> None:
    onnx_path = Path(onnx_path)
    if not onnx_path.exists() or onnx_path.stat().st_size < 1_000_000:
      raise FileNotFoundError(
        f"Stock pretrained ONNX missing or still an LFS pointer: {onnx_path}. "
        "Run: python3 lfs.py --exclude '*big_driving*,*dmonitoring*' pull"
      )
    onnx_model = onnx.load(str(onnx_path))
    inits = {i.name: numpy_helper.to_array(i).astype(np.float32) for i in onnx_model.graph.initializer}
    state = self.state_dict()
    for onnx_name, pt_name in PARAM_MAP.items():
      if onnx_name not in inits:
        raise KeyError(f"Expected initializer {onnx_name} missing from {onnx_path}")
      arr = inits[onnx_name]
      if tuple(state[pt_name].shape) != tuple(arr.shape):
        raise ValueError(f"Shape mismatch for {pt_name}: expected {tuple(state[pt_name].shape)}, got {arr.shape}")
      state[pt_name] = torch.from_numpy(arr.copy())
    self.load_state_dict(state)
    self.init_source = str(onnx_path)

  @classmethod
  def from_onnx(cls, onnx_path: Path) -> "ScarabPolicyHeads":
    return cls(onnx_path)


def export_weights_to_onnx(
  base_onnx_path: Path,
  policy_heads: ScarabPolicyHeads,
  output_onnx_path: Path,
  checkpoint_tag: str = "heliora-finetuned",
) -> Path:
  """Splice fine-tuned PyTorch weights directly into driving_supercombo.onnx FLOAT16 initializers."""
  onnx_model = onnx.load(str(base_onnx_path))
  state = {k: v.detach().cpu().numpy() for k, v in policy_heads.state_dict().items()}

  updated = 0
  for init in onnx_model.graph.initializer:
    if init.name in PARAM_MAP:
      pt_name = PARAM_MAP[init.name]
      arr = state[pt_name]
      if init.data_type == onnx.TensorProto.FLOAT16:
        arr = np.clip(arr, -65000.0, 65000.0).astype(np.float16)
      else:
        arr = arr.astype(np.float32)
      new_init = numpy_helper.from_array(arr, name=init.name)
      init.CopyFrom(new_init)
      updated += 1

  if updated != len(PARAM_MAP):
    raise RuntimeError(f"Expected to update {len(PARAM_MAP)} initializers, updated {updated}")

  tagged = False
  for prop in onnx_model.metadata_props:
    if prop.key == "model_checkpoint":
      prop.value = f"{prop.value}|{checkpoint_tag}"
      tagged = True
  if not tagged:
    p = onnx_model.metadata_props.add()
    p.key = "model_checkpoint"
    p.value = checkpoint_tag

  output_onnx_path.parent.mkdir(parents=True, exist_ok=True)
  onnx.save(onnx_model, str(output_onnx_path))
  onnx.checker.check_model(str(output_onnx_path))
  return output_onnx_path


class FeatureExtractorONNX:
  """Runs stock driving_supercombo.onnx with select_4 and select_7 exposed as outputs."""

  def __init__(self, onnx_path: Path, use_cuda: bool = True) -> None:
    self.onnx_path = Path(onnx_path)
    self.output_slices = get_output_slices(self.onnx_path)

    m = onnx.load(str(self.onnx_path))
    existing_outs = {o.name for o in m.graph.output}
    for extra in ("select_4", "select_7"):
      if extra not in existing_outs:
        vi = helper.make_tensor_value_info(extra, onnx.TensorProto.FLOAT16, [1, 512])
        m.graph.output.append(vi)

    self._tmp = tempfile.NamedTemporaryFile(suffix=".onnx", delete=False)
    self._tmp.close()
    onnx.save(m, self._tmp.name)

    avail = ort.get_available_providers()
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if (use_cuda and "CUDAExecutionProvider" in avail) else ["CPUExecutionProvider"]
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    opts.intra_op_num_threads = max(1, (os_cpu_count()))
    opts.inter_op_num_threads = 1
    self.sess = ort.InferenceSession(self._tmp.name, sess_options=opts, providers=providers)
    self.provider = self.sess.get_providers()[0]
    self.output_names = [o.name for o in self.sess.get_outputs()]
    self.reset_state()

  def close(self) -> None:
    Path(self._tmp.name).unlink(missing_ok=True)

  def reset_state(self) -> None:
    self.state_img_q = np.zeros((2, 5, 6, 128, 256), dtype=np.uint8)
    self.state_desire_q = np.zeros((132, 1, 8), dtype=np.float32)
    self.state_feat_q = np.zeros((128, 1, 512), dtype=np.float32)

  def step(
    self,
    new_img: np.ndarray,
    desire: np.ndarray,
    traffic_convention: np.ndarray,
    action_t: np.ndarray,
  ) -> dict[str, np.ndarray]:
    feed = {
      "new_img": new_img,
      "desire": desire,
      "traffic_convention": traffic_convention,
      "action_t": action_t,
      "state_img_q": self.state_img_q,
      "state_desire_q": self.state_desire_q,
      "state_feat_q": self.state_feat_q,
    }
    named = dict(zip(self.output_names, self.sess.run(self.output_names, feed)))
    outputs = named["outputs"]
    self.state_img_q = named["next_state_img_q"]
    self.state_desire_q = named["next_state_desire_q"]
    self.state_feat_q = named["next_state_feat_q"]
    select_4 = named["select_4"]
    select_7 = named["select_7"]
    return {
      "outputs": outputs[0].astype(np.float32),
      "plan_raw": outputs[0, self.output_slices["plan"]].astype(np.float32),
      "action_raw": outputs[0, self.output_slices["action"]].astype(np.float32),
      "select_4": select_4[0].astype(np.float32),
      "select_7": select_7[0].astype(np.float32),
    }


class SafetyFirstLoss(nn.Module):
  """Safety-first multi-objective loss with optional offline teacher->student distillation."""

  def __init__(self, cfg: dict[str, Any]) -> None:
    super().__init__()
    self.cfg = cfg
    tau = float(cfg.get("horizon_decay_tau_s", 4.0))
    hw = np.exp(-T_IDXS / max(tau, 0.5)).astype(np.float32)
    hw = hw / hw.mean()
    self.register_buffer("horizon_weights", torch.from_numpy(hw).view(1, IDX_N, 1))

  def forward(
    self,
    pred_plan_raw: torch.Tensor,
    pred_action_raw: torch.Tensor,
    target_plan: torch.Tensor,
    target_action: torch.Tensor,
    stock_plan_raw: torch.Tensor,
    stock_action_raw: torch.Tensor,
    teacher_plan: torch.Tensor | None = None,
    teacher_action: torch.Tensor | None = None,
    teacher_conf: torch.Tensor | None = None,
  ) -> tuple[torch.Tensor, dict[str, float]]:
    n_vals = IDX_N * PLAN_WIDTH
    pred_mu = pred_plan_raw[:, :n_vals].view(-1, IDX_N, PLAN_WIDTH)
    pred_log_std = torch.clamp(pred_plan_raw[:, n_vals:], -6.0, 4.0).view(-1, IDX_N, PLAN_WIDTH)
    hw = self.horizon_weights

    pos_err = F.smooth_l1_loss(pred_mu[:, :, 0:3], target_plan[:, :, 0:3], reduction="none")
    lat_mult = float(self.cfg.get("plan_lat_multiplier", 3.0))
    pos_weights = torch.tensor([1.0, lat_mult, 0.5], device=pred_mu.device, dtype=pred_mu.dtype).view(1, 1, 3)
    loss_pos = (pos_err * pos_weights * hw).mean()

    loss_vel = (F.smooth_l1_loss(pred_mu[:, :, 3:6], target_plan[:, :, 3:6], reduction="none") * hw).mean()
    loss_acc = (F.smooth_l1_loss(pred_mu[:, :, 6:9], target_plan[:, :, 6:9], reduction="none") * hw).mean()
    loss_euler = (F.smooth_l1_loss(pred_mu[:, :, 9:15], target_plan[:, :, 9:15], reduction="none") * hw).mean()

    std = torch.exp(pred_log_std)
    loss_nll = ((torch.abs(pred_mu - target_plan) / (std + 1e-3) + pred_log_std) * hw).mean()

    pred_act_mu = pred_action_raw[:, :2]
    loss_act_lat = F.smooth_l1_loss(pred_act_mu[:, 0], target_action[:, 0])
    lon_diff = pred_act_mu[:, 1] - target_action[:, 1]
    underbrake_mask = (target_action[:, 1] < -0.5) & (lon_diff > 0.0)
    lon_weights = torch.where(
      underbrake_mask,
      torch.full_like(lon_diff, float(self.cfg.get("underbrake_multiplier", 2.0))),
      torch.ones_like(lon_diff),
    )
    loss_act_lon = (F.smooth_l1_loss(pred_act_mu[:, 1], target_action[:, 1], reduction="none") * lon_weights).mean()

    stock_plan_mu = stock_plan_raw[:, :n_vals].view(-1, IDX_N, PLAN_WIDTH)
    loss_anchor_plan = F.mse_loss(pred_mu, stock_plan_mu)
    loss_anchor_act = F.mse_loss(pred_act_mu, stock_action_raw[:, :2])

    total = (
      float(self.cfg.get("plan_pos_weight", 1.0)) * loss_pos
      + float(self.cfg.get("plan_vel_weight", 0.5)) * loss_vel
      + float(self.cfg.get("plan_acc_weight", 0.25)) * loss_acc
      + float(self.cfg.get("plan_euler_weight", 0.5)) * loss_euler
      + float(self.cfg.get("plan_nll_weight", 0.10)) * loss_nll
      + float(self.cfg.get("action_lat_weight", 2.0)) * loss_act_lat
      + float(self.cfg.get("action_long_weight", 1.5)) * loss_act_lon
      + float(self.cfg.get("stock_anchor_plan_weight", 0.15)) * loss_anchor_plan
      + float(self.cfg.get("stock_anchor_action_weight", 0.20)) * loss_anchor_act
    )

    loss_distill_val = 0.0
    if teacher_plan is not None and teacher_action is not None:
      conf = teacher_conf if teacher_conf is not None else torch.ones((len(pred_mu),), device=pred_mu.device, dtype=pred_mu.dtype)
      c3 = conf.view(-1, 1, 1)
      c2 = conf.view(-1, 1)
      d_plan = (F.smooth_l1_loss(pred_mu[:, :, 0:3], teacher_plan[:, :, 0:3], reduction="none") * pos_weights * hw * c3).mean()
      d_act = (F.smooth_l1_loss(pred_act_mu, teacher_action, reduction="none") * c2).mean()
      w_dp = float(self.cfg.get("teacher_plan_weight", 0.50))
      w_da = float(self.cfg.get("teacher_action_weight", 0.50))
      loss_distill = w_dp * d_plan + w_da * d_act
      total = total + loss_distill
      loss_distill_val = float(loss_distill.item())

    parts = {
      "total": float(total.item()),
      "pos": float(loss_pos.item()),
      "vel": float(loss_vel.item()),
      "acc": float(loss_acc.item()),
      "euler": float(loss_euler.item()),
      "nll": float(loss_nll.item()),
      "act_lat": float(loss_act_lat.item()),
      "act_lon": float(loss_act_lon.item()),
      "anchor_plan": float(loss_anchor_plan.item()),
      "anchor_act": float(loss_anchor_act.item()),
      "anchor": float((loss_anchor_plan + loss_anchor_act).item()),
      "distill": loss_distill_val,
    }
    return total, parts
