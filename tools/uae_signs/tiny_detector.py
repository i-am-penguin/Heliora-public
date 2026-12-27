"""Tiny YOLO-style UAE sign detector (~1M params, ONNX well under 10 MB).

Apache/BSD-friendly: original Heliora code, no Ultralytics dependency.
Output tensor matches UAESignDetector: [1, 4+nc, N] with cx,cy,w,h in input
pixels and per-class scores already sigmoid-activated.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from openpilot.selfdrive.heliora.uae_signs import UAE_SIGN_CLASSES


class ConvBNAct(nn.Module):
  def __init__(self, cin: int, cout: int, k: int = 3, s: int = 1):
    super().__init__()
    self.conv = nn.Conv2d(cin, cout, k, s, k // 2, bias=False)
    self.bn = nn.BatchNorm2d(cout)
    self.act = nn.SiLU(inplace=True)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.act(self.bn(self.conv(x)))


class TinyUAEDetector(nn.Module):
  def __init__(self, num_classes: int | None = None, width: int = 32):
    super().__init__()
    self.num_classes = int(num_classes or len(UAE_SIGN_CLASSES))
    w = width
    self.stem = nn.Sequential(
      ConvBNAct(3, w, 3, 2),       # /2
      ConvBNAct(w, w * 2, 3, 2),   # /4
      ConvBNAct(w * 2, w * 2, 3, 1),
      ConvBNAct(w * 2, w * 4, 3, 2),  # /8
      ConvBNAct(w * 4, w * 4, 3, 1),
      ConvBNAct(w * 4, w * 8, 3, 2),  # /16
      ConvBNAct(w * 8, w * 8, 3, 1),
    )
    self.neck = nn.Sequential(
      ConvBNAct(w * 8, w * 4, 1, 1),
      ConvBNAct(w * 4, w * 4, 3, 1),
    )
    # per-cell: tx, ty, tw, th, obj, cls[0..C)
    self.head = nn.Conv2d(w * 4, 5 + self.num_classes, 1)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    feat = self.neck(self.stem(x))
    pred = self.head(feat)  # [B, 5+C, H, W]
    b, _, h, w = pred.shape
    pred = pred.permute(0, 2, 3, 1).contiguous()  # [B, H, W, 5+C]
    device = pred.device
    ys, xs = torch.meshgrid(
      torch.arange(h, device=device, dtype=pred.dtype),
      torch.arange(w, device=device, dtype=pred.dtype),
      indexing="ij",
    )
    stride_x = x.shape[-1] / float(w)
    stride_y = x.shape[-2] / float(h)
    tx, ty, tw, th = pred[..., 0], pred[..., 1], pred[..., 2], pred[..., 3]
    cx = (xs + tx.sigmoid()) * stride_x
    cy = (ys + ty.sigmoid()) * stride_y
    bw = tw.clamp(-6, 6).exp() * stride_x * 4.0
    bh = th.clamp(-6, 6).exp() * stride_y * 4.0
    obj = pred[..., 4].sigmoid()
    cls = pred[..., 5:].sigmoid() * obj.unsqueeze(-1)
    boxes = torch.stack((cx, cy, bw, bh), dim=-1)
    out = torch.cat((boxes, cls), dim=-1)  # [B, H, W, 4+C]
    out = out.view(b, h * w, 4 + self.num_classes).permute(0, 2, 1).contiguous()
    return out


def count_params(model: nn.Module) -> int:
  return sum(p.numel() for p in model.parameters())
