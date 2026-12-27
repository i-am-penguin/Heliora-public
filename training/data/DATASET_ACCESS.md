# Dataset access on this training VM

Fine-tunes start only from comma stock `driving_supercombo.onnx`.

| Source | Loaded on this VM | Why |
| --- | --- | --- |
| comma2k19 | yes, all 10 chunks, 2035 segments | public MIT download |
| commaCarSegments | yes, one public rlog | public MIT |
| commaVQ | yes, GitHub sample tokens and video | public MIT |
| Argoverse 2 | yes, two public motion scenarios | S3, no account |
| BDD100K | yes, one HF mirror image | official portal dead; HF copy reachable |
| KITTI | yes, one raw drive | AWS Open Data |
| OpenDV-YouTube | metadata only | public CSV; videos stay under YouTube ToS |
| CARLA / MetaDrive | synthetic fallback | simulators not installed |
| TeslaCam | no | no USB footage on this VM |
| nvidia/PhysicalAI-Autonomous-Vehicles | no | gated; HF_TOKEN missing; download returned 401 |
| Yuqi1997/DrivingDojo | no | gated; HF_TOKEN missing; download returned 401 |
| roaddata-ai/real-driving-events-and-scenarios | no | gated; HF_TOKEN missing; download returned 401 |
| Kaggle BDD100K / Lyft mirrors | no | KAGGLE_USERNAME/KAGGLE_KEY and ~/.kaggle/kaggle.json missing |
| Mapillary MTSD / Vistas | no | Mapillary download requires accepting the licence; no local copy |
