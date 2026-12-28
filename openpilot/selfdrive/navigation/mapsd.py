#!/usr/bin/env python3
import time
from pathlib import Path

import numpy as np

import openpilot.cereal.messaging as messaging
from msgq.visionipc import VisionIpcServer
from openpilot.cereal.visionipc import VisionStreamType
from openpilot.common.realtime import Ratekeeper
from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.navigation.helpers import latest_gps_source
from openpilot.selfdrive.navigation.pmtiles import PMTiles
from openpilot.selfdrive.navigation.renderer import SIZE, MapRenderer
from openpilot.selfdrive.navigation.route import RouteTracker
from openpilot.selfdrive.navigation.tiles import LocalTiles, RemoteTiles

RETRY_SECONDS = 10
# Roads of Al Ain, so the map works there without a connection. Built by tools/heliora_nav/build_area_map.py
LOCAL_MAP = Path(__file__).resolve().parents[1] / 'heliora' / 'data' / 'al_ain_map.pmtiles'


class MapsD:
  def __init__(self):
    self.local = self._open_local()
    self.renderer = None
    self.tracker = None
    self.route = np.empty((0, 2))
    self.prefetched = False
    self.retry_at = 0.0

  @staticmethod
  def _open_local() -> MapRenderer | None:
    try:
      return MapRenderer(PMTiles(LocalTiles(LOCAL_MAP)))
    except Exception:  # the hosted map still works
      cloudlog.exception('mapsd.local_map_failed')
      return None

  def update(self, sm) -> tuple[np.ndarray, int]:
    """The map frame for the latest messages: black with a zero timestamp without a usable map, never stale."""
    if sm.updated['navRoute']:
      route = np.array([(c.longitude, c.latitude) for c in sm['navRoute'].coordinates], dtype=np.float64).reshape((-1, 2))
      if not np.array_equal(route, self.route):
        self.route = route
        self.tracker = RouteTracker(route) if len(route) >= 2 else None  # progress along the route starts over
        self.prefetched = False
    now = time.monotonic()
    source = latest_gps_source(sm)
    # As in training, the map is centered on the route and headed along it, not at the GPS fix.
    pose = self.tracker.snap(sm[source].longitude, sm[source].latitude) if self.tracker is not None and source is not None else None
    try:
      if pose is not None and self.local is not None and self.local.covers(*pose[:2]):
        # Never wait for the network here: without a connection each attempt would hold up the frames.
        image, valid = self.local.render(*pose, self.route)
        return (image, sm.logMonoTime[source]) if valid else (np.zeros((SIZE, SIZE), dtype=np.uint8), 0)
      if self.tracker is not None and now >= self.retry_at:
        if self.renderer is None:
          self.renderer = MapRenderer(PMTiles(RemoteTiles()))
        if not self.prefetched:
          # TODO: fetch the tiles more intelligently on demand
          # Every tile the route can show is fetched up front, so each render below is a cache hit.
          self.renderer.prefetch(self.route)
          self.prefetched = True
        if pose is not None:
          image, valid = self.renderer.render(*pose, self.route)
          if valid:
            return image, sm.logMonoTime[source]
    except Exception:  # a failed fetch, or a corrupt cached tile
      cloudlog.exception('mapsd.render_failed')
      self.close()  # a changed archive needs a fresh reader
      self.retry_at = now + RETRY_SECONDS
    return np.zeros((SIZE, SIZE), dtype=np.uint8), 0

  def close(self):
    if self.renderer is not None:
      self.renderer.archive.close()
    self.renderer = None
    self.prefetched = False


def main():
  rk = Ratekeeper(20.0)
  sm = messaging.SubMaster(['gpsLocation', 'gpsLocationExternal', 'navRoute'])
  server = VisionIpcServer('mapsd')
  server.create_buffers_with_sizes(VisionStreamType.VISION_STREAM_MAP, 4, SIZE, SIZE, SIZE * SIZE, SIZE, SIZE * SIZE)
  server.start_listener()
  mapsd = MapsD()
  try:
    while True:
      sm.update(0)
      image, timestamp = mapsd.update(sm)
      server.send(VisionStreamType.VISION_STREAM_MAP, image.tobytes(), rk.frame, timestamp, time.monotonic_ns())
      rk.keep_time()
  finally:
    mapsd.close()


if __name__ == '__main__':
  main()
