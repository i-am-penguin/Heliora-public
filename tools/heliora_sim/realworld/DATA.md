# Real-world closed-loop data

Raw logs stay under `$HELIORA_DATA_ROOT` (default `/home/ubuntu/heliora-data`).
They are for internal validation only. Do not commit or redistribute them.

nuScenes, nuPlan, and Waymo are non-commercial research datasets.

## Download

```bash
# no-login public sets
./tools/heliora_sim/realworld/download_public.sh

# official HTTPS archives and Waymo HF mirrors
./tools/heliora_sim/realworld/download_gated.sh
```

Use `curl -L -C -` for resume. Keep at least 40 GB free.

## Load and score

```bash
python tools/heliora_sim/realworld/test_loaders.py
python tools/heliora_sim/realworld/run_realworld.py --limit 48 --per-source 6 --stack both
```

The scorecard writes `sim_reports_realworld/realworld_report.json` with per-dataset
scenario counts and Heliora vs stock metrics.
