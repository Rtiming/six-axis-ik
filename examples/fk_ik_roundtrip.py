#!/usr/bin/env python3
"""
FK -> IK round-trip demo (no hardware, no RoboDK).

Pick a set of joint angles, run forward kinematics to get a TCP pose, then ask
the solver to recover joint angles from that pose. The recovered solution
should reproduce the original pose to within sub-millimetre / sub-millidegree
accuracy.

Run from the repo root:
    python examples/fk_ik_roundtrip.py
"""

import numpy as np

from six_axis_ik import SixAxisIKSolver


def main():
    # Build a solver around the example robot model in six_axis_ik/config.py.
    solver = SixAxisIKSolver.from_config()
    model = solver.robot_model

    # A reachable, non-singular joint configuration (degrees, KUKA controller frame).
    q_true_deg = np.array([20.0, -30.0, 45.0, 15.0, 60.0, -25.0])

    # Forward kinematics: joint angles -> TCP pose in the reference frame.
    target_pose = model.fk_tcp_in_frame(q_true_deg)

    print("Target joint angles (deg):", np.round(q_true_deg, 3))
    print("Target TCP position (mm):", np.round(target_pose[:3, 3], 3))

    # Inverse kinematics: pose -> joint angles. Seed away from the true answer
    # to show the numeric solver still converges.
    seed_deg = q_true_deg + np.array([8.0, -6.0, 5.0, -7.0, 4.0, 9.0])
    result = solver.solve_ik(target_pose, seed_joints_deg=seed_deg)

    if not result.success or result.preferred_solution is None:
        print("\nIK did not converge:", result.failure_reason)
        return

    sol = result.preferred_solution
    print("\nRecovered joint angles (deg):", np.round(sol.joints_deg, 3))
    print(f"Position error : {sol.position_error_mm:.6f} mm")
    print(f"Orientation err: {sol.orientation_error_deg:.6f} deg")
    print(f"Filtered IK solutions found: {len(result.filtered_solutions)}")

    print("\nOK" if result.success else "\nFAILED")


if __name__ == "__main__":
    main()
