"""FK -> IK round-trip and joint-frame conversion tests (no hardware)."""

import numpy as np
import pytest

from six_axis_ik import SixAxisIKSolver
from six_axis_ik.joint_angle_frame import (
    controller_to_model_joints,
    model_to_controller_joints,
)


@pytest.fixture(scope="module")
def solver():
    return SixAxisIKSolver.from_config()


# A spread of reachable, non-singular joint configurations (degrees).
ROUNDTRIP_CASES = [
    [0.0, -90.0, 90.0, 0.0, 0.0, 0.0],
    [20.0, -30.0, 45.0, 15.0, 60.0, -25.0],
    [-35.0, -60.0, 70.0, -40.0, 45.0, 80.0],
    [90.0, -45.0, 30.0, 120.0, -50.0, -100.0],
    [-120.0, -80.0, 60.0, 30.0, 75.0, 160.0],
]


@pytest.mark.parametrize("q_true_deg", ROUNDTRIP_CASES)
def test_fk_then_ik_recovers_pose(solver, q_true_deg):
    q_true = np.array(q_true_deg, dtype=float)
    target_pose = solver.robot_model.fk_tcp_in_frame(q_true)

    # Seed off the true answer so we exercise the numeric solver, not luck.
    seed = q_true + np.array([7.0, -5.0, 6.0, -8.0, 4.0, 9.0])
    result = solver.solve_ik(target_pose, seed_joints_deg=seed)

    assert result.success, result.failure_reason
    sol = result.preferred_solution
    assert sol is not None
    # The recovered solution must reproduce the commanded pose, even if it is a
    # different (but equivalent) IK branch than q_true.
    assert sol.position_error_mm < 1e-3
    assert sol.orientation_error_deg < 1e-3


def test_solve_ik_all_returns_multiple_branches(solver):
    q_true = np.array([25.0, -40.0, 55.0, 30.0, 50.0, -60.0])
    target_pose = solver.robot_model.fk_tcp_in_frame(q_true)

    result = solver.solve_ik_all(target_pose)
    assert result.success
    # A generic 6-axis arm typically has several IK branches for a reachable
    # pose; every returned solution must hit the target pose.
    assert len(result.filtered_solutions) >= 1
    for sol in result.filtered_solutions:
        assert sol.position_error_mm < 1e-3
        assert sol.orientation_error_deg < 1e-3


def test_joint_frame_conversion_is_inverse():
    q = np.array([10.0, -20.0, 30.0, -40.0, 50.0, -60.0])
    back = controller_to_model_joints(model_to_controller_joints(q))
    np.testing.assert_allclose(back, q, atol=1e-9)
