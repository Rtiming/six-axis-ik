<h1 align="center">arm-kinematics</h1>

<p align="center">
  <strong>Forward and inverse kinematics for 6-axis industrial robots, in pure Python.</strong>
</p>

<p align="center">
  Product-of-Exponentials FK · analytic-seeded numeric IK · all IK branches · KUKA controller joint-frame handling.
</p>

<p align="center">
  For robotics students and engineers who need IK inside their own scripts (planning, optimisation, batch simulation) without RoboDK or a controller in the loop.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/version-0.1.0-orange.svg" alt="Version 0.1.0">
  <img src="https://img.shields.io/badge/license-MIT-green.svg" alt="MIT License">
  <img src="https://img.shields.io/badge/python-3.8%2B-blue.svg" alt="Python 3.8+">
  <img src="https://img.shields.io/badge/deps-numpy%20%2B%20scipy-orange.svg" alt="numpy + scipy">
  <img src="https://img.shields.io/badge/hardware-not%20required-brightgreen.svg" alt="No hardware required">
</p>

<p align="center">
  <a href="./README.zh-CN.md">简体中文</a> · <a href="#why">Why</a> · <a href="#install">Install</a> · <a href="#quick-start">Quick Start</a> · <a href="#modelling-your-own-robot">Your Robot</a> · <a href="#api">API</a>
</p>

---

## Why

Inverse kinematics for a 6-axis arm sounds solved — until you actually need it offline:

- **No vendor lock-in.** RoboDK, the KUKA controller, and most simulators solve IK *inside the tool*. The moment you want IK in your own pipeline (planning, optimisation, batch simulation) you're stuck shelling out to a GUI.
- **DH tables are guesses.** Hand-fitted Denavit–Hartenberg parameters rarely match the real arm. This library uses a **Product-of-Exponentials (POE)** model — screw axes plus a measured home pose — so forward kinematics is *exact* for your geometry.
- **You need every branch.** A reachable pose usually has multiple valid joint solutions (shoulder/elbow/wrist flips). This returns **all of them**, deduplicated and filtered to the ranges you care about.
- **KUKA joint conventions bite.** The angle a KUKA controller reports is offset from the "model" frame. This library converts between the two so your numbers match the teach pendant.

It depends only on `numpy` and `scipy`, runs with **no hardware and no RoboDK**, and is small enough to read in an afternoon.

---

## Install

```bash
pip install numpy scipy
git clone https://github.com/Rtiming/arm-kinematics.git
cd arm-kinematics
pip install -e .
```

Or drop the `six_axis_ik/` package into your project. The import name is `six_axis_ik`.

---

## Quick Start

```python
import numpy as np
from six_axis_ik import SixAxisIKSolver

# Build a solver around the example robot model in six_axis_ik/config.py
solver = SixAxisIKSolver.from_config()
model = solver.robot_model

# Forward kinematics: joint angles (deg) -> 4x4 TCP pose
q = [20.0, -30.0, 45.0, 15.0, 60.0, -25.0]
pose = model.fk_tcp_in_frame(q)

# Inverse kinematics: pose -> joint angles
result = solver.solve_ik(pose, seed_joints_deg=[0, -90, 90, 0, 0, 0])
print(result.preferred_solution.joints_deg)     # ~ [20, -30, 45, 15, 60, -25]
print(result.preferred_solution.position_error_mm)      # ~ 0.0
print(result.preferred_solution.orientation_error_deg)  # ~ 0.0

# Every valid IK branch for a pose:
allres = solver.solve_ik_all(pose)
for s in allres.filtered_solutions:
    print(np.round(s.joints_deg, 2))
```

Run the bundled demo (no hardware):

```bash
python examples/fk_ik_roundtrip.py
```

---

## Modelling Your Own Robot

The shipped model in [`six_axis_ik/config.py`](six_axis_ik/config.py) is an example generic arm. To model your robot, set four POE quantities at the zero pose:

| Constant | Meaning |
|----------|---------|
| `LOCAL_JOINT_AXIS_DIRECTIONS_BASE` | unit direction of each joint axis in the base frame |
| `LOCAL_JOINT_AXIS_POINTS_BASE_MM` | any point on each joint axis (mm) |
| `LOCAL_JOINT_SENSES` | `+1` / `-1` per joint (commanded angle vs. right-hand rule) |
| `LOCAL_HOME_FLANGE_MATRIX` | 4x4 flange pose in the base frame at all-zero joints |

Then set `CONFIGURED_TOOL_POSE_*` (your TCP offset), `CONFIGURED_FRAME_POSE_*` (your work frame), and the joint limits. You can read these straight off a CAD/URDF model or a calibration tool — no DH fitting required.

---

## API

| Entry point | Purpose |
|-------------|---------|
| `SixAxisIKSolver.from_config()` | build a solver from the model in `config.py` |
| `SixAxisIKSolver(robot_model, ...)` | build a solver from your own `RobotModel` |
| `solver.solve_ik(pose, seed_joints_deg=...)` | single IK solution near a seed |
| `solver.solve_ik_all(pose)` | every valid IK branch, filtered & deduplicated |
| `model.fk_tcp_in_frame(q)` / `fk_tcp_in_robot_base(q)` / `fk_flange(q)` | forward kinematics |
| `make_pose_zyx(x, y, z, rz, ry, rx)` | build a 4x4 pose from XYZ + ZYX Euler angles |
| `model_to_controller_joints` / `controller_to_model_joints` | KUKA joint-frame conversion |
| `print_fk_report` / `print_ik_report` | human-readable diagnostics |

Poses are accepted as numpy `4x4`, nested lists, or a RoboDK `Mat`. Results are structured objects carrying joint angles, position/orientation error, residual norm, turn offsets, and limit-check flags.

### How IK works here

1. **Analytic seeding** — the wrist-partitioned geometry is solved analytically to generate good initial guesses across all arm/wrist branches.
2. **Numeric refinement** — each seed is refined with a `scipy.optimize.least_squares` solve on an SE(3) error (position + weighted orientation).
3. **Branch enumeration + turn expansion** — solutions are deduplicated periodically, expanded across full-turn offsets, and filtered to your configured ranges.

This hybrid is robust near singularities where a purely analytic solver gets brittle, while staying far faster and more complete than a single numeric seed.

---

## Testing

```bash
pip install pytest
python -m pytest tests/ -q
```

---

## Notes

- The package is the kinematics layer only. Higher-level concerns (path planning, collision checking, branch-selection *policy*) are intentionally left to the caller.
- Inline implementation comments are bilingual (English / Chinese); all public APIs and docs are English.

## Status

Version 0.1.0, first public release (June 2026). The tests run FK→IK round trips on the example arm and need no hardware. The example model in `config.py` is a generic arm, not a specific commercial robot. The repository was renamed from `six-axis-ik` in December 2026; the import name did not change. See [CHANGELOG.md](CHANGELOG.md) and [CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT
