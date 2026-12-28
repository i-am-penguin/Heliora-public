#!/usr/bin/env python3
"""Cut the roads of one area out of a Protomaps basemap, for the map mapsd draws without a connection.

  build_area_map.py https://build.protomaps.com/20261227.pmtiles

Keeps only what the renderer reads: the zoom 15 road lines, their kind, and whether they are a bridge or tunnel.
Licence: © OpenStreetMap contributors, ODbL 1.0. https://www.openstreetmap.org/copyright
"""
import argparse
import gzip
import json
import math
import re
import struct
from pathlib import Path

import requests

from openpilot.selfdrive.navigation.pmtiles import HEADER_LENGTH, PMTiles, tile_id
from openpilot.selfdrive.navigation.renderer import ZOOM
from openpilot.selfdrive.navigation.tiles import MERGE_GAP
from openpilot.selfdrive.navigation.vector_tile import decode_value, fields, integers

AL_AIN = (24.00, 55.45, 24.45, 55.95)  # min lat, min lon, max lat, max lon
OUT = Path(__file__).resolve().parents[2] / "openpilot/selfdrive/heliora/data/al_ain_map.pmtiles"
KEYS = ("kind", "kind_detail", "is_bridge", "is_tunnel")
KINDS = ("highway", "major_road", "minor_road", "other")


class HttpSource:
  def __init__(self, url: str):
    self.url = url
    self.session = requests.Session()
    self.cache: dict[tuple[int, int], bytes] = {}
    self.size = HEADER_LENGTH
    self.read(0, HEADER_LENGTH)

  def _fetch(self, offset: int, length: int) -> bytes:
    response = self.session.get(self.url, headers={"Range": f"bytes={offset}-{offset + length - 1}"}, timeout=60)
    match = re.fullmatch(r"bytes \d+-\d+/(\d+)", response.headers.get("Content-Range", ""))
    if response.status_code != 206 or match is None:
      raise OSError(f"Range request failed ({response.status_code})")
    self.size = int(match[1])
    return response.content

  def read(self, offset: int, length: int) -> bytes:
    if (offset, length) not in self.cache:
      self.cache[offset, length] = self._fetch(offset, length)
    return self.cache[offset, length]

  def prefetch(self, ranges):
    groups: list[list[tuple[int, int]]] = []
    for offset, length in sorted(set(ranges)):
      if groups and offset - sum(groups[-1][-1]) <= MERGE_GAP:
        groups[-1].append((offset, length))
      else:
        groups.append([(offset, length)])
    for group in groups:
      start = group[0][0]
      data = self._fetch(start, sum(group[-1]) - start)
      for offset, length in group:
        self.cache[offset, length] = data[offset - start:offset - start + length]

  def close(self):
    self.session.close()


def varint(value: int) -> bytes:
  output = bytearray()
  while value > 127:
    output.append((value & 127) | 128)
    value >>= 7
  output.append(value)
  return bytes(output)


def field(number: int, value: int | bytes) -> bytes:
  if isinstance(value, int):
    return varint(number << 3) + varint(value)
  return varint(number << 3 | 2) + varint(len(value)) + value


def roads_only(tile: bytes) -> bytes:
  """The roads layer with only the lines and tags that decode_roads uses."""
  for number, _, layer in fields(tile):
    parts = list(fields(layer)) if number == 3 else []
    if next((v for n, _, v in parts if n == 1), b"") != b"roads":
      continue
    keys = [v.decode() for n, _, v in parts if n == 3]
    values = [v for n, _, v in parts if n == 4]
    used: dict[bytes, int] = {}
    features = b""
    for feature in (list(fields(v)) for n, _, v in parts if n == 2):
      tags = integers(b"".join(v for n, _, v in feature if n == 2))
      kept = {keys[k]: values[v] for k, v in zip(tags[::2], tags[1::2], strict=True) if keys[k] in KEYS}
      if next((v for n, _, v in feature if n == 3), 0) != 2 or decode_value(kept.get("kind", b"")) not in KINDS:
        continue
      packed = b"".join(varint(KEYS.index(k)) + varint(used.setdefault(v, len(used))) for k, v in kept.items())
      features += field(2, field(2, packed) + field(3, 2) + b"".join(field(4, v) for n, _, v in feature if n == 4))
    extent = next((v for n, _, v in parts if n == 5), 4096)
    return field(3, field(15, 2) + field(1, b"roads") + features + b"".join(field(3, k.encode()) for k in KEYS) +
                 b"".join(field(4, v) for v in used) + field(5, extent))
  return b""


def tile_at(lat: float, lon: float) -> tuple[int, int]:
  count = 1 << ZOOM
  return int((lon + 180.0) / 360.0 * count), int((1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2.0 * count)


def build(archive: PMTiles, bbox: tuple[float, float, float, float], source: str) -> bytes:
  (x0, y1), (x1, y0) = tile_at(bbox[0], bbox[1]), tile_at(bbox[2], bbox[3])
  tiles = sorted((tile_id(ZOOM, x, y), x, y) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1))
  archive.prefetch((ZOOM, x, y) for _, x, y in tiles)
  data = bytearray()
  stored: dict[bytes, int] = {}
  ids, lengths, offsets = [], [], []
  for number, x, y in tiles:
    tile = archive.get(ZOOM, x, y)
    if tile is None:
      raise ValueError(f"The basemap has no tile {ZOOM}/{x}/{y}")
    packed = gzip.compress(roads_only(tile), mtime=0)
    if packed not in stored:
      stored[packed] = len(data)
      data += packed
    ids.append(number)
    lengths.append(len(packed))
    offsets.append(stored[packed])
  deltas = [b - a for a, b in zip([0, *ids], ids, strict=False)]
  columns = (deltas, [1] * len(ids), lengths, [offset + 1 for offset in offsets])
  root = gzip.compress(varint(len(ids)) + b"".join(varint(v) for column in columns for v in column), mtime=0)
  metadata = gzip.compress(json.dumps({
    "attribution": "© OpenStreetMap contributors (https://www.openstreetmap.org/copyright), Protomaps",
    "licence": "ODbL-1.0", "source": source, "vector_layers": [{"id": "roads", "fields": {}}],
  }).encode(), mtime=0)
  metadata_offset = HEADER_LENGTH + len(root)
  data_offset = metadata_offset + len(metadata)
  header = struct.pack("<7sB11Q6B4iB2i", b"PMTiles", 3, HEADER_LENGTH, len(root), metadata_offset, len(metadata), data_offset, 0, data_offset, len(data),
                       len(ids), len(ids), len(stored), 0, 2, 2, 1, ZOOM, ZOOM,
                       *(round(v * 1e7) for v in (bbox[1], bbox[0], bbox[3], bbox[2])), ZOOM,
                       round((bbox[1] + bbox[3]) / 2 * 1e7), round((bbox[0] + bbox[2]) / 2 * 1e7))
  return header + root + metadata + bytes(data)


def main():
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("basemap", help="URL of a Protomaps basemap")
  parser.add_argument("--bbox", type=float, nargs=4, default=AL_AIN, metavar=("MIN_LAT", "MIN_LON", "MAX_LAT", "MAX_LON"))
  parser.add_argument("--out", type=Path, default=OUT)
  args = parser.parse_args()
  archive = PMTiles(HttpSource(args.basemap))
  args.out.write_bytes(build(archive, tuple(args.bbox), args.basemap.rsplit("/", 1)[-1]))
  archive.close()
  print(f"wrote {args.out} ({args.out.stat().st_size} bytes)")


if __name__ == "__main__":
  main()
