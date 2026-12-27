"""Tesla dashcam SEI telemetry extraction.

Tesla firmware 2025.44.25+ (HW3/HW4) embeds one SeiMetadata protobuf message per video
frame as an H.264 SEI "user data unregistered" NAL unit (NAL type 6, payload type 5).
The official schema and reference parser are published by Tesla:
  * https://github.com/teslamotors/dashcam/blob/master/dashcam.proto
  * https://github.com/teslamotors/dashcam/blob/master/sei_extractor.py
  * https://github.com/teslamotors/dashcam/blob/master/dashcam-mp4.js
  * viewer: https://teslamotors.github.io/dashcam/sei_explorer.html

This module re-implements that parser (same NAL walk, same marker scan, same
emulation-prevention removal) with a dependency-free protobuf decoder for the official
schema, and additionally maps every SEI message to the video frame (access unit) that
follows it, so telemetry stays frame-aligned even if some frames carry no SEI.
It also reads the MP4 sample tables so each frame gets its presentation timestamp.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO, Iterator

import numpy as np

GEAR_NAMES = {0: "PARK", 1: "DRIVE", 2: "REVERSE", 3: "NEUTRAL"}
AUTOPILOT_NAMES = {0: "NONE", 1: "SELF_DRIVING", 2: "AUTOSTEER", 3: "TACC"}

# field number -> (name, kind)  kind: varint | f32 | f64 | bool | enum
SEI_FIELDS: dict[int, tuple[str, str]] = {
  1: ("version", "varint"),
  2: ("gear_state", "enum"),
  3: ("frame_seq_no", "varint"),
  4: ("vehicle_speed_mps", "f32"),
  5: ("accelerator_pedal_position", "f32"),
  6: ("steering_wheel_angle", "f32"),
  7: ("blinker_on_left", "bool"),
  8: ("blinker_on_right", "bool"),
  9: ("brake_applied", "bool"),
  10: ("autopilot_state", "enum"),
  11: ("latitude_deg", "f64"),
  12: ("longitude_deg", "f64"),
  13: ("heading_deg", "f64"),
  14: ("linear_acceleration_mps2_x", "f64"),
  15: ("linear_acceleration_mps2_y", "f64"),
  16: ("linear_acceleration_mps2_z", "f64"),
}
SEI_COLUMNS = [name for name, _ in SEI_FIELDS.values()]
_DEFAULTS = {"varint": 0, "enum": 0, "bool": False, "f32": 0.0, "f64": 0.0}


class SeiDecodeError(ValueError):
  pass


# --------------------------------------------------------------------------- protobuf
def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
  result = 0
  shift = 0
  while True:
    if pos >= len(buf) or shift > 63:
      raise SeiDecodeError("truncated/oversized varint")
    b = buf[pos]
    pos += 1
    result |= (b & 0x7F) << shift
    if not b & 0x80:
      return result, pos
    shift += 7


def decode_sei_metadata(buf: bytes) -> dict:
  """Decode a SeiMetadata protobuf message (proto3 defaults for absent fields)."""
  out = {name: _DEFAULTS[kind] for name, kind in SEI_FIELDS.values()}
  pos = 0
  n = len(buf)
  while pos < n:
    key, pos = _read_varint(buf, pos)
    fnum, wtype = key >> 3, key & 7
    if fnum == 0:
      raise SeiDecodeError("invalid field number 0")
    if wtype == 0:
      val, pos = _read_varint(buf, pos)
    elif wtype == 1:
      if pos + 8 > n:
        raise SeiDecodeError("truncated fixed64")
      val = struct.unpack_from("<d", buf, pos)[0]
      pos += 8
    elif wtype == 5:
      if pos + 4 > n:
        raise SeiDecodeError("truncated fixed32")
      val = struct.unpack_from("<f", buf, pos)[0]
      pos += 4
    elif wtype == 2:
      ln, pos = _read_varint(buf, pos)
      if pos + ln > n:
        raise SeiDecodeError("truncated length-delimited")
      val = buf[pos:pos + ln]
      pos += ln
    else:
      raise SeiDecodeError(f"unsupported wire type {wtype}")
    if fnum in SEI_FIELDS:
      name, kind = SEI_FIELDS[fnum]
      if kind == "bool":
        out[name] = bool(val)
      elif kind in ("varint", "enum"):
        out[name] = int(val)
      elif kind == "f32":
        out[name] = float(val) if wtype == 5 else float("nan")
      elif kind == "f64":
        out[name] = float(val) if wtype == 1 else float("nan")
  return out


def _write_varint(v: int) -> bytes:
  v &= (1 << 64) - 1
  out = bytearray()
  while True:
    b = v & 0x7F
    v >>= 7
    if v:
      out.append(b | 0x80)
    else:
      out.append(b)
      return bytes(out)


def encode_sei_metadata(meta: dict) -> bytes:
  """Encode a dict of SeiMetadata fields (proto3: default values are omitted)."""
  out = bytearray()
  for fnum, (name, kind) in SEI_FIELDS.items():
    if name not in meta or meta[name] is None:
      continue
    v = meta[name]
    if kind in ("varint", "enum", "bool"):
      iv = int(v)
      if iv == 0:
        continue
      out += _write_varint(fnum << 3) + _write_varint(iv)
    elif kind == "f32":
      if float(v) == 0.0:
        continue
      out += _write_varint((fnum << 3) | 5) + struct.pack("<f", float(v))
    elif kind == "f64":
      if float(v) == 0.0:
        continue
      out += _write_varint((fnum << 3) | 1) + struct.pack("<d", float(v))
  return bytes(out)


# --------------------------------------------------------------------------- NAL / SEI
def strip_emulation_prevention_bytes(data: bytes) -> bytes:
  out = bytearray()
  zeros = 0
  for b in data:
    if zeros >= 2 and b == 0x03:
      zeros = 0
      continue
    out.append(b)
    zeros = 0 if b != 0 else zeros + 1
  return bytes(out)


def add_emulation_prevention_bytes(data: bytes) -> bytes:
  out = bytearray()
  zeros = 0
  for b in data:
    if zeros >= 2 and b <= 0x03:
      out.append(0x03)
      zeros = 0
    out.append(b)
    zeros = 0 if b != 0 else zeros + 1
  return bytes(out)


TESLA_SEI_MARKER = b"BBBi"  # prefix skipped by the official parser (>=1 bytes 0x42 then 0x69)


def extract_proto_payload(nal: bytes) -> bytes | None:
  """Same logic as Tesla's sei_extractor.extract_proto_payload."""
  if len(nal) < 2:
    return None
  for i in range(3, len(nal) - 1):
    b = nal[i]
    if b == 0x42:
      continue
    if b == 0x69:
      if i > 2:
        return strip_emulation_prevention_bytes(nal[i + 1:-1])
      break
    break
  return None


def build_sei_nal(meta: dict) -> bytes:
  """Build a Tesla-style SEI NAL (no start code / length prefix) carrying meta."""
  proto = add_emulation_prevention_bytes(encode_sei_metadata(meta))
  payload = TESLA_SEI_MARKER + proto
  size = bytearray()
  s = len(payload)
  while s >= 255:
    size.append(255)
    s -= 255
  size.append(s)
  return bytes([0x06, 0x05]) + bytes(size) + payload + bytes([0x80])


# --------------------------------------------------------------------------- MP4 boxes
@dataclass
class Box:
  type: bytes
  start: int
  body: int
  end: int


def iter_boxes(fp: BinaryIO, start: int, end: int) -> Iterator[Box]:
  pos = start
  while pos + 8 <= end:
    fp.seek(pos)
    hdr = fp.read(8)
    if len(hdr) < 8:
      return
    size32, btype = struct.unpack(">I4s", hdr)
    hsize = 8
    if size32 == 1:
      ext = fp.read(8)
      if len(ext) < 8:
        return
      size = struct.unpack(">Q", ext)[0]
      hsize = 16
    elif size32 == 0:
      size = end - pos
    else:
      size = size32
    if size < hsize:
      return
    yield Box(btype, pos, pos + hsize, min(pos + size, end))
    pos += size


def _file_size(fp: BinaryIO) -> int:
  cur = fp.tell()
  fp.seek(0, 2)
  n = fp.tell()
  fp.seek(cur)
  return n


def _find_child(fp, parent: Box, path: list[bytes]) -> Box | None:
  cur = parent
  for name in path:
    nxt = None
    for c in iter_boxes(fp, cur.body, cur.end):
      if c.type == name:
        nxt = c
        break
    if nxt is None:
      return None
    cur = nxt
  return cur


@dataclass
class TrackInfo:
  codec: str = "unknown"
  nal_length_size: int = 4
  width: int = 0
  height: int = 0
  timescale: int = 0
  sample_sizes: list[int] = field(default_factory=list)
  sample_offsets: list[int] = field(default_factory=list)
  sample_dts: list[int] = field(default_factory=list)
  sample_pts: list[int] = field(default_factory=list)
  fragmented: bool = False


def _full_box(fp, b: Box) -> tuple[int, int]:
  fp.seek(b.body)
  vb = fp.read(4)
  return vb[0], int.from_bytes(vb[1:], "big")


def _parse_video_track(fp, trak: Box) -> TrackInfo | None:
  hdlr = _find_child(fp, trak, [b"mdia", b"hdlr"])
  if hdlr is None:
    return None
  fp.seek(hdlr.body + 8)
  if fp.read(4) != b"vide":
    return None
  ti = TrackInfo()
  mdhd = _find_child(fp, trak, [b"mdia", b"mdhd"])
  if mdhd is not None:
    ver, _ = _full_box(fp, mdhd)
    fp.seek(mdhd.body + (20 if ver == 1 else 12))
    ti.timescale = struct.unpack(">I", fp.read(4))[0]
  stbl = _find_child(fp, trak, [b"mdia", b"minf", b"stbl"])
  if stbl is None:
    return ti
  stsd = _find_child(fp, stbl, [b"stsd"])
  if stsd is not None:
    for entry in iter_boxes(fp, stsd.body + 8, stsd.end):
      ti.codec = entry.type.decode("latin1")
      fp.seek(entry.body + 24)
      ti.width, ti.height = struct.unpack(">HH", fp.read(4))
      cfg_name = b"avcC" if entry.type in (b"avc1", b"avc3") else b"hvcC" if entry.type in (b"hvc1", b"hev1") else None
      if cfg_name:
        for c in iter_boxes(fp, entry.body + 78, entry.end):
          if c.type == cfg_name:
            fp.seek(c.body)
            cfg = fp.read(c.end - c.body)
            if cfg_name == b"avcC" and len(cfg) > 4:
              ti.nal_length_size = (cfg[4] & 3) + 1
            elif cfg_name == b"hvcC" and len(cfg) > 21:
              ti.nal_length_size = (cfg[21] & 3) + 1
      break
  sizes: list[int] = []
  stsz = _find_child(fp, stbl, [b"stsz"])
  if stsz is not None:
    fp.seek(stsz.body + 4)
    fixed, count = struct.unpack(">II", fp.read(8))
    if fixed:
      sizes = [fixed] * count
    else:
      sizes = list(struct.unpack(f">{count}I", fp.read(4 * count)))
  chunk_offsets: list[int] = []
  stco = _find_child(fp, stbl, [b"stco"])
  co64 = _find_child(fp, stbl, [b"co64"])
  if stco is not None:
    fp.seek(stco.body + 4)
    n = struct.unpack(">I", fp.read(4))[0]
    chunk_offsets = list(struct.unpack(f">{n}I", fp.read(4 * n)))
  elif co64 is not None:
    fp.seek(co64.body + 4)
    n = struct.unpack(">I", fp.read(4))[0]
    chunk_offsets = list(struct.unpack(f">{n}Q", fp.read(8 * n)))
  stsc_entries: list[tuple[int, int]] = []
  stsc = _find_child(fp, stbl, [b"stsc"])
  if stsc is not None:
    fp.seek(stsc.body + 4)
    n = struct.unpack(">I", fp.read(4))[0]
    for _ in range(n):
      first, spc, _sdi = struct.unpack(">III", fp.read(12))
      stsc_entries.append((first, spc))
  offsets: list[int] = []
  si = 0
  for ci, coff in enumerate(chunk_offsets):
    spc = 1
    for first, s in stsc_entries:
      if first <= ci + 1:
        spc = s
      else:
        break
    off = coff
    for _ in range(spc):
      if si >= len(sizes):
        break
      offsets.append(off)
      off += sizes[si]
      si += 1
  dts: list[int] = []
  stts = _find_child(fp, stbl, [b"stts"])
  if stts is not None:
    fp.seek(stts.body + 4)
    n = struct.unpack(">I", fp.read(4))[0]
    t = 0
    for _ in range(n):
      cnt, delta = struct.unpack(">II", fp.read(8))
      for _ in range(cnt):
        dts.append(t)
        t += delta
  ctts_off = [0] * len(sizes)
  ctts = _find_child(fp, stbl, [b"ctts"])
  if ctts is not None:
    ver, _ = _full_box(fp, ctts)
    n = struct.unpack(">I", fp.read(4))[0]
    idx = 0
    for _ in range(n):
      cnt, off = struct.unpack(">Ii" if ver == 1 else ">II", fp.read(8))
      for _ in range(cnt):
        if idx < len(ctts_off):
          ctts_off[idx] = off
        idx += 1
  ti.sample_sizes = sizes
  ti.sample_offsets = offsets
  ti.sample_dts = dts[:len(sizes)] if dts else list(range(len(sizes)))
  ti.sample_pts = [d + c for d, c in zip(ti.sample_dts, ctts_off)]
  return ti


def read_track_info(path: str | Path) -> TrackInfo:
  with open(path, "rb") as fp:
    fsize = _file_size(fp)
    top = list(iter_boxes(fp, 0, fsize))
    moov = next((b for b in top if b.type == b"moov"), None)
    if moov is None:
      raise RuntimeError(f"no moov box in {path} (truncated recording?)")
    for trak in iter_boxes(fp, moov.body, moov.end):
      if trak.type != b"trak":
        continue
      ti = _parse_video_track(fp, trak)
      if ti is not None:
        ti.fragmented = any(b.type == b"moof" for b in top)
        return ti
  raise RuntimeError(f"no video track in {path}")


# --------------------------------------------------------------------------- extraction
@dataclass
class SeiTrack:
  path: str
  codec: str
  width: int
  height: int
  fps: float
  frame_times: np.ndarray          # presentation time of each frame, s from first frame
  sei: list                       # SEI dict for each frame in presentation order (None if absent)
  n_sei_total: int

  @property
  def n_frames(self) -> int:
    return len(self.sei)

  @property
  def n_sei(self) -> int:
    return sum(s is not None for s in self.sei)


def _split_nals(sample: bytes, length_size: int) -> list[bytes]:
  nals = []
  pos = 0
  n = len(sample)
  while pos + length_size <= n:
    ln = int.from_bytes(sample[pos:pos + length_size], "big")
    pos += length_size
    if ln <= 0 or pos + ln > n:
      break
    nals.append(sample[pos:pos + ln])
    pos += ln
  return nals


def _is_first_vcl(nal: bytes, hevc: bool) -> bool | None:
  """True if first slice of an access unit, False if later slice, None if not VCL."""
  if hevc:
    ntype = (nal[0] >> 1) & 0x3F
    if ntype > 31:
      return None
    if len(nal) < 3:
      return True
    return bool(nal[2] & 0x80)  # first_slice_segment_in_pic_flag
  ntype = nal[0] & 0x1F
  if ntype not in (1, 2, 3, 4, 5):
    return None
  rbsp = strip_emulation_prevention_bytes(nal[1:6])
  return bool(rbsp and rbsp[0] & 0x80)  # first_mb_in_slice ue(v) == 0


def extract_sei_track(path: str | Path) -> SeiTrack:
  """Extract per-frame SEI telemetry from a Tesla dashcam MP4 (presentation order)."""
  path = str(path)
  ti = read_track_info(path)
  hevc = ti.codec in ("hvc1", "hev1")
  frames_sei: list = []
  decode_index: list[int] = []
  pending = None
  n_sei_total = 0
  with open(path, "rb") as fp:
    for s_idx, (off, size) in enumerate(zip(ti.sample_offsets, ti.sample_sizes)):
      fp.seek(off)
      sample = fp.read(size)
      for nal in _split_nals(sample, ti.nal_length_size):
        if not nal:
          continue
        if hevc:
          sei_ok = ((nal[0] >> 1) & 0x3F) in (39, 40) and len(nal) > 2 and nal[2] == 5
          nal_body = nal[1:]
        else:
          sei_ok = (nal[0] & 0x1F) == 6 and len(nal) > 1 and nal[1] == 5
          nal_body = nal
        if sei_ok:
          payload = extract_proto_payload(nal_body)
          if payload:
            try:
              pending = decode_sei_metadata(payload)
              n_sei_total += 1
            except SeiDecodeError:
              pass
          continue
        if _is_first_vcl(nal, hevc):
          frames_sei.append(pending)
          decode_index.append(s_idx)
          pending = None

  n = len(frames_sei)
  ts = ti.timescale or 0
  if ts and n and len(ti.sample_pts) > max(decode_index):
    pts_dec = np.array([ti.sample_pts[i] for i in decode_index], dtype=np.float64) / ts
  else:
    pts_dec = np.arange(n, dtype=np.float64) / 30.0
  # reorder decode order -> presentation order
  order = np.argsort(pts_dec, kind="stable")
  pts = pts_dec[order]
  if n:
    pts = pts - pts[0]
  sei_pres = [frames_sei[i] for i in order]
  if n > 1:
    d = np.diff(pts)
    d = d[d > 1e-6]
    fps = float(1.0 / np.median(d)) if len(d) else 30.0
  else:
    fps = 30.0
  return SeiTrack(path=path, codec=ti.codec, width=ti.width, height=ti.height, fps=fps,
                  frame_times=pts, sei=sei_pres, n_sei_total=n_sei_total)


def sei_rows_decode_order(path: str | Path) -> list[dict]:
  """SEI messages in file order, like Tesla's sei_extractor.py output."""
  track = extract_sei_track(path)
  return [s for s in track.sei if s is not None]
