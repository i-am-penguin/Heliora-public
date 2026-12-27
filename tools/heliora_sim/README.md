# Heliora Headless Simulation & Validation Suite

Deterministic, reproducible 100 Hz closed-loop simulation and validation harness for **i-am-penguin/Heliora** (2026 Tesla Model Y Juniper AWD + comma four).

## Fidelity & Architecture

On a headless CPU-only Linux host (no NVIDIA GPU, no OpenGL/Mesa/Docker), MetaDrive's 3D Panda3D camera renderer and openpilot's 764 MB GPU vision network (modeld) cannot run. Instead, this suite achieves the highest workable closed-loop fidelity on CPU:

- **Real openpilot & opendbc code from the target branch** (loaded via a clean temporary git worktree):
  - opendbc.car.tesla.interface.CarInterface (TESLA_MODEL_Y, wheelbase 2.890 m, steerRatio 12.0, angle steering)
  - opendbc.car.tesla.fingerprints (verifies 2026 Model Y Juniper AWD EPS firmware TeMYG4_Main_0.0.0 (92),Y4OC003.11.2)
  - opendbc.car.vehicle_model.VehicleModel
  - openpilot.selfdrive.controls.lib.drive_helpers.clip_curvature (ISO lateral accel/jerk limits)
  - openpilot.selfdrive.controls.lib.latcontrol_angle.LatControlAngle
  - openpilot.selfdrive.controls.lib.longcontrol.LongControl
  - openpilot.selfdrive.controls.lib.curve_speed.CurveSpeed
  - openpilot.selfdrive.controls.lib.desire_helper.DesireHelper
  - opendbc.car.tesla.carcontroller.CarController (apply_steer_angle_limits_vm 50 Hz safety limiter + real CANPacker)
- **100 Hz Tesla Model Y Plant & Traffic Engine**:
  - Bicycle model with 100 ms steering actuator delay, understeer gradient, and longitudinal lag.
  - Exact Frenet road geometry (straight, gentle/sharp clothoid curves, roundabout arc).
  - Camera mount pitch/yaw tilt (with calibrationd convergence envelope) and lateral mounting offset.
  - Multi-lane dynamic traffic actors generating Tesla blind-spot (leftBlindspot / rightBlindspot) and lead-vehicle kinematics.
- **Automatic Branch Feature Detection**:
  - Automatically probes and exercises CameraOffset and HelioraLateralBuffer (from feature/lateral-buffer) and UAE localisation modules (from feature/uae) when present on the tested branch.

## Usage

Run against any branch (default master):

    ./sim_suite.sh master
    ./sim_suite.sh feature/lateral-buffer
    ./sim_suite.sh feature/uae

Reports are written to sim_reports/<branch>_report.json and sim_reports/<branch>_report.md.
