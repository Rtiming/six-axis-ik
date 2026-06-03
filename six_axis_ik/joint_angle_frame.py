"""Joint-angle coordinate frame helpers for the calibrated KUKA model.

The POE geometry was calibrated in the legacy model-angle frame.  The public
runtime interface now uses the real KUKA controller frame, where A2/A3 are
offset from that legacy model frame by the same values previously applied by
AxisRemap.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np

JOINT_COUNT = 6
LEGACY_MODEL_JOINT_FRAME = "legacy_model_v1"
KUKA_CONTROLLER_JOINT_FRAME = "kuka_controller_v1"

MODEL_TO_CONTROLLER_OFFSETS_DEG = np.array(
    [0.0, -90.0, 90.0, 0.0, 0.0, 0.0],
    dtype=float,
)


def as_joint_vector(q_deg: Iterable[float], name: str = "q_deg") -> np.ndarray:
    q = np.asarray(list(q_deg), dtype=float).reshape(-1)
    if q.size != JOINT_COUNT:
        raise ValueError(f"{name} must contain {JOINT_COUNT} values, got {q.size}.")
    return q


def model_to_controller_joints(q_model_deg: Iterable[float]) -> np.ndarray:
    """Convert calibrated POE model angles to real KUKA controller angles."""

    return as_joint_vector(q_model_deg, "q_model_deg") + MODEL_TO_CONTROLLER_OFFSETS_DEG


def controller_to_model_joints(q_controller_deg: Iterable[float]) -> np.ndarray:
    """Convert real KUKA controller angles to calibrated POE model angles."""

    return as_joint_vector(q_controller_deg, "q_controller_deg") - MODEL_TO_CONTROLLER_OFFSETS_DEG


def convert_joint_vector(
    values_deg: Iterable[float],
    *,
    from_frame: str | None,
    to_frame: str | None,
) -> np.ndarray:
    """Convert a six-axis joint vector between supported joint-angle frames."""

    source = normalize_joint_angle_frame(from_frame)
    target = normalize_joint_angle_frame(to_frame)
    q = as_joint_vector(values_deg, "values_deg")
    if source == target:
        return q
    if source == LEGACY_MODEL_JOINT_FRAME and target == KUKA_CONTROLLER_JOINT_FRAME:
        return model_to_controller_joints(q)
    if source == KUKA_CONTROLLER_JOINT_FRAME and target == LEGACY_MODEL_JOINT_FRAME:
        return controller_to_model_joints(q)
    raise ValueError(f"Unsupported joint angle frame conversion: {source!r} -> {target!r}")


def convert_joint_limits(
    ranges: Sequence[tuple[float, float]],
    *,
    from_frame: str | None,
    to_frame: str | None,
) -> list[tuple[float, float]]:
    """Convert lower/upper limit pairs between supported joint-angle frames."""

    source = normalize_joint_angle_frame(from_frame)
    target = normalize_joint_angle_frame(to_frame)
    if len(ranges) != JOINT_COUNT:
        raise ValueError(f"Expected {JOINT_COUNT} joint ranges, got {len(ranges)}.")
    if source == target:
        return [(float(low), float(high)) for low, high in ranges]
    if source == LEGACY_MODEL_JOINT_FRAME and target == KUKA_CONTROLLER_JOINT_FRAME:
        offsets = MODEL_TO_CONTROLLER_OFFSETS_DEG
    elif source == KUKA_CONTROLLER_JOINT_FRAME and target == LEGACY_MODEL_JOINT_FRAME:
        offsets = -MODEL_TO_CONTROLLER_OFFSETS_DEG
    else:
        raise ValueError(f"Unsupported joint angle frame conversion: {source!r} -> {target!r}")
    return [
        (float(low) + float(offset), float(high) + float(offset))
        for (low, high), offset in zip(ranges, offsets)
    ]


def normalize_joint_angle_frame(value: str | None) -> str:
    """Return a supported frame name, defaulting to real KUKA controller angles."""

    if value is None or str(value).strip() == "":
        return KUKA_CONTROLLER_JOINT_FRAME
    normalized = str(value).strip().lower()
    aliases = {
        "legacy": LEGACY_MODEL_JOINT_FRAME,
        "model": LEGACY_MODEL_JOINT_FRAME,
        "model_v1": LEGACY_MODEL_JOINT_FRAME,
        "legacy_model": LEGACY_MODEL_JOINT_FRAME,
        "legacy_model_v1": LEGACY_MODEL_JOINT_FRAME,
        "controller": KUKA_CONTROLLER_JOINT_FRAME,
        "kuka": KUKA_CONTROLLER_JOINT_FRAME,
        "kuka_controller": KUKA_CONTROLLER_JOINT_FRAME,
        "kuka_controller_v1": KUKA_CONTROLLER_JOINT_FRAME,
    }
    if normalized in aliases:
        return aliases[normalized]
    raise ValueError(f"Unsupported joint_angle_frame={value!r}.")
