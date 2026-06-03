"""
six_axis_ik — a self-contained six-axis robot kinematics package.

Layers:
1. ``config`` — robot model parameters and solver defaults (edit these).
2. ``kinematics`` — Product-of-Exponentials forward kinematics, the local
   solver primitives, multi-solution enumeration, and pretty-printing helpers.
3. ``interface`` / ``backends`` — the stable public solver entry points
   (``SixAxisIKSolver`` and the analytic / numeric IK backends).

Depends only on numpy and scipy.
"""

from . import config
from .backends import (
    AnalyticIKBackend,
    IKBackend,
    IKSolveAllRequest,
    IKSolveRequest,
    NumericIKBackend,
    build_ik_backend,
)
from .interface import IKDiagnostics, IKSolutionRecord, IKSolveResult, SixAxisIKSolver
from .kinematics import (
    IKResult,
    JOINT_COUNT,
    POSE_VECTOR_SIZE,
    LocalIKSolution,
    LocalIKSolutionSet,
    RobotModel,
    as_joint_vector,
    deduplicate_joint_vectors_periodic,
    format_pose,
    joint_distance_deg,
    make_pose_zyx,
    pick_preferred_local_solution,
    pose_to_xyz_zyx,
    print_fk_report,
    print_ik_report,
    print_joint_vector,
    print_local_ik_solution_set,
    print_pose,
)
__all__ = [
    "config",
    "AnalyticIKBackend",
    "IKBackend",
    "IKDiagnostics",
    "IKResult",
    "IKSolveAllRequest",
    "IKSolveRequest",
    "IKSolutionRecord",
    "IKSolveResult",
    "JOINT_COUNT",
    "POSE_VECTOR_SIZE",
    "LocalIKSolution",
    "LocalIKSolutionSet",
    "RobotModel",
    "NumericIKBackend",
    "SixAxisIKSolver",
    "as_joint_vector",
    "build_ik_backend",
    "deduplicate_joint_vectors_periodic",
    "format_pose",
    "joint_distance_deg",
    "make_pose_zyx",
    "pick_preferred_local_solution",
    "pose_to_xyz_zyx",
    "print_fk_report",
    "print_ik_report",
    "print_joint_vector",
    "print_local_ik_solution_set",
    "print_pose",
]
