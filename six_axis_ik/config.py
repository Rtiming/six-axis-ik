"""
Robot model and solver configuration.

Everything that describes *the robot* and *solver defaults* lives here:
the local Product-of-Exponentials (POE) kinematic parameters, joint limits,
tool/reference frames, and numeric-IK tolerances.

The values below define an EXAMPLE 6-axis arm (a generic large industrial
robot, spherical wrist). They are real, self-consistent POE parameters so the
package works out of the box, but you are expected to replace them with your
own robot's geometry. See README.md for how to obtain POE parameters for your
arm (e.g. from a CAD/URDF model or a calibration tool).
"""

from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np

from .joint_angle_frame import (
    KUKA_CONTROLLER_JOINT_FRAME,
    LEGACY_MODEL_JOINT_FRAME,
    MODEL_TO_CONTROLLER_OFFSETS_DEG,
    convert_joint_limits,
    model_to_controller_joints,
)
from .kinematics import JOINT_COUNT, RobotModel, make_pose_zyx

# Default IK backend ("local" = the bundled analytic+numeric solver).
DEFAULT_BACKEND = "local"

# A target pose is interpreted as a TCP pose expressed in the reference frame.
DEFAULT_TARGET_SPACE = "frame"

# ---------------------------------------------------------------------------
# Tool (TCP) and reference frame
# ---------------------------------------------------------------------------
# Tool pose relative to the flange, as (X, Y, Z, Rz, Ry, Rx) in mm/deg.
# Example: a 319.5 mm tool sticking straight out along the flange Z axis.
# Replace with your own TCP offset.
CONFIGURED_TOOL_POSE_XYZ_RZYX_MM_DEG = (0.0, 0.0, 319.5, 0.0, 0.0, 0.0)

# Reference (work) frame relative to the robot base, as (X, Y, Z, Rz, Ry, Rx).
# Identity by default = work directly in the robot base frame.
# Replace with your own work-frame pose if you target poses in a fixture frame.
CONFIGURED_FRAME_POSE_XYZ_RZYX_MM_DEG = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

# ---------------------------------------------------------------------------
# Hard joint limits (robot envelope), example values in degrees.
# ---------------------------------------------------------------------------
LEGACY_MODEL_JOINT_LIMITS_DEG = [
    (-185.0, 185.0),
    (-95.0, 155.0),
    (-210.0, 88.0),
    (-200.0, 200.0),
    (-200.0, 200.0),
    (-358.0, 358.0),
]
CONFIGURED_JOINT_LIMITS_DEG = convert_joint_limits(
    LEGACY_MODEL_JOINT_LIMITS_DEG,
    from_frame=LEGACY_MODEL_JOINT_FRAME,
    to_frame=KUKA_CONTROLLER_JOINT_FRAME,
)

# ---------------------------------------------------------------------------
# Application-level solution filter ranges.
# ---------------------------------------------------------------------------
# These are NOT the hard robot limits. IK solutions are computed first and then
# filtered down to the branches you actually want to keep.
LEGACY_MODEL_IK_FILTER_JOINT_RANGES_DEG = [
    (-185.0, 185.0),
    (-95.0, 155.0),
    (-210.0, 88.0),
    (-200.0, 200.0),
    (-200.0, 200.0),
    (-358.0, 358.0),
]
IK_FILTER_JOINT_RANGES_DEG = convert_joint_limits(
    LEGACY_MODEL_IK_FILTER_JOINT_RANGES_DEG,
    from_frame=LEGACY_MODEL_JOINT_FRAME,
    to_frame=KUKA_CONTROLLER_JOINT_FRAME,
)

# ---------------------------------------------------------------------------
# Local POE model parameters (the heart of the kinematic model)
# ---------------------------------------------------------------------------
# 1. LOCAL_JOINT_AXIS_DIRECTIONS_BASE
#    Direction of each joint axis in the robot base frame, at the zero pose.
# 2. LOCAL_JOINT_AXIS_POINTS_BASE_MM
#    Any point on each joint axis in the base frame, at the zero pose (mm).
# 3. LOCAL_JOINT_SENSES
#    Sign relating the commanded angle to the right-hand rule (+1 same, -1 flip).
# 4. LOCAL_HOME_FLANGE_MATRIX
#    4x4 pose of the flange in the base frame when all joint angles are zero.
#
# Together these are an exact POE description of the arm — no guessed DH table.
LOCAL_JOINT_AXIS_DIRECTIONS_BASE = [
    (0.0, 0.0, 1.0),
    (0.0, 1.0, 0.0),
    (0.0, 1.0, 0.0),
    (1.0, 0.0, 0.0),
    (0.0, 1.0, 0.0),
    (1.0, 0.0, 0.0),
]

LOCAL_JOINT_AXIS_POINTS_BASE_MM = [
    (0.0, 0.0, 0.0),
    (150.0, 0.0, 443.5),
    (150.0, 0.0, 1253.5),
    (1007.0, 0.0, 1453.5),
    (1007.0, 0.0, 1453.5),
    (1007.0, 0.0, 1453.5),
]

LOCAL_JOINT_SENSES = [-1.0, 1.0, 1.0, -1.0, 1.0, -1.0]

LOCAL_HOME_FLANGE_MATRIX = [
    [0.0, 0.0, 1.0, 1097.0],
    [0.0, 1.0, 0.0, 0.0],
    [-1.0, 0.0, 0.0, 1453.5],
    [0.0, 0.0, 0.0, 1.0],
]

# ---------------------------------------------------------------------------
# Numeric IK and multi-solution enumeration
# ---------------------------------------------------------------------------
# Weight of orientation error inside the least-squares cost. Larger = the solver
# treats orientation error as more "expensive" relative to position error.
NUMERIC_ROTATION_WEIGHT_MM = 200.0

# Max function evaluations for a single full IK solve.
NUMERIC_MAX_NFEV = 250

# q2/q3 seeds for the wrist-center stage. These are not final solutions; they
# scout the different shoulder/elbow branches of axes 1-3.
LEGACY_MODEL_LOCAL_ARM_Q2Q3_SEEDS_DEG = [
    (-40.0, -120.0),
    (40.0, -120.0),
    (-40.0, 40.0),
    (80.0, -40.0),
]
LOCAL_ARM_Q2Q3_SEEDS_DEG = [
    (float(q2 + MODEL_TO_CONTROLLER_OFFSETS_DEG[1]), float(q3 + MODEL_TO_CONTROLLER_OFFSETS_DEG[2]))
    for q2, q3 in LEGACY_MODEL_LOCAL_ARM_Q2Q3_SEEDS_DEG
]

# Seeds for wrist axes 4-6 in a full 6-axis solve. Both wrist-flip combinations
# are included on purpose so the solver finds both wrist branches.
LOCAL_WRIST_SEED_TRIPLETS_DEG = [
    (0.0, -90.0, 0.0),
    (0.0, 90.0, 0.0),
    (-180.0, -90.0, 180.0),
    (-180.0, 90.0, 180.0),
]

# Thresholds deciding when the local solver accepts a solution as valid.
LOCAL_ARM_POSITION_TOLERANCE_MM = 1e-4
LOCAL_IK_POSITION_TOLERANCE_MM = 1e-4
LOCAL_IK_ORIENTATION_TOLERANCE_DEG = 1e-5
LOCAL_IK_PERIODIC_DEDUP_TOLERANCE_DEG = 1e-2


def _validate_joint_ranges(ranges: Sequence[Tuple[float, float]]) -> None:
    """Validate a joint-range configuration."""
    if len(ranges) != JOINT_COUNT:
        raise ValueError(f"Expected {JOINT_COUNT} joint ranges, got {len(ranges)}.")

    for index, (lower_deg, upper_deg) in enumerate(ranges, start=1):
        if lower_deg > upper_deg:
            raise ValueError(f"Joint {index} lower limit must be <= upper limit.")


def _ranges_to_arrays(ranges: Sequence[Tuple[float, float]]) -> Tuple[np.ndarray, np.ndarray]:
    """Convert ``[(low, high), ...]`` into two numpy vectors."""
    _validate_joint_ranges(ranges)
    lower = np.array([pair[0] for pair in ranges], dtype=float)
    upper = np.array([pair[1] for pair in ranges], dtype=float)
    return lower, upper


def get_configured_tool_pose() -> np.ndarray:
    """Return the configured tool (TCP) pose matrix."""
    return make_pose_zyx(*CONFIGURED_TOOL_POSE_XYZ_RZYX_MM_DEG)


def get_configured_frame_pose() -> np.ndarray:
    """Return the configured reference (work) frame pose matrix."""
    return make_pose_zyx(*CONFIGURED_FRAME_POSE_XYZ_RZYX_MM_DEG)


def get_configured_lower_limits_deg() -> np.ndarray:
    """Return the robot hard lower limits."""
    lower, _ = _ranges_to_arrays(CONFIGURED_JOINT_LIMITS_DEG)
    return lower


def get_configured_upper_limits_deg() -> np.ndarray:
    """Return the robot hard upper limits."""
    _, upper = _ranges_to_arrays(CONFIGURED_JOINT_LIMITS_DEG)
    return upper


def get_filter_lower_limits_deg() -> np.ndarray:
    """Return the application-level solution-filter lower bounds."""
    lower, _ = _ranges_to_arrays(IK_FILTER_JOINT_RANGES_DEG)
    return lower


def get_filter_upper_limits_deg() -> np.ndarray:
    """Return the application-level solution-filter upper bounds."""
    _, upper = _ranges_to_arrays(IK_FILTER_JOINT_RANGES_DEG)
    return upper


def get_default_seed_joints() -> np.ndarray:
    """Return the default seed / initial joint vector."""
    return model_to_controller_joints(np.zeros(JOINT_COUNT, dtype=float))


def build_local_robot_model() -> RobotModel:
    """Build the local robot model from the POE parameters in this file."""
    return RobotModel(
        joint_axis_directions_base=np.array(LOCAL_JOINT_AXIS_DIRECTIONS_BASE, dtype=float),
        joint_axis_points_base_mm=np.array(LOCAL_JOINT_AXIS_POINTS_BASE_MM, dtype=float),
        joint_senses=np.array(LOCAL_JOINT_SENSES, dtype=float),
        home_flange_T=np.array(LOCAL_HOME_FLANGE_MATRIX, dtype=float),
        joint_min_deg=get_configured_lower_limits_deg(),
        joint_max_deg=get_configured_upper_limits_deg(),
        tool_T=get_configured_tool_pose(),
        frame_T=get_configured_frame_pose(),
        joint_angle_frame=KUKA_CONTROLLER_JOINT_FRAME,
        model_to_controller_offsets_deg=MODEL_TO_CONTROLLER_OFFSETS_DEG.copy(),
    )
