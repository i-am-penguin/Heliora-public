# Map data

Map data © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), available under the
[Open Database License (ODbL) 1.0](https://opendatacommons.org/licenses/odbl/1-0/). The licence of the rest of this
repository does not apply to these files. If you share them or a database made from them, keep this credit and the same licence.

| File | Content | Made by |
|---|---|---|
| `uae_nav_graph.json.gz` | Roads of the UAE for offline routing | `tools/heliora_nav/build_uae_graph.py` |
| `uae_nav_graph.json` | Small fallback of the same | |
| `al_ain_map.pmtiles` | Roads of Al Ain for the map on the screen, cut from a [Protomaps](https://protomaps.com) basemap | `tools/heliora_nav/build_area_map.py` |
| `uae_seed_map.json` | Speed corridors, toll gates, tunnels, roundabouts and school zones | `tools/uae_signs/build_osm_uae.py` |
| `uae_stop_signs.json` | Stop and give way signs, with the heading of the traffic they are for | `tools/heliora_nav/build_stop_signs.py` |
| `uae_speed_cameras.json` | Speed cameras | `tools/heliora_nav/extract_uae_cameras.py` |
