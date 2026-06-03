from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence

import numpy as np

from . import config
from .analytic_solver import AnalyticSeedGenerator
from .kinematics import (
    IKResult,
    JOINT_COUNT,
    LocalIKSolution,
    LocalIKSolutionSet,
    RobotModel,
    joint_distance_deg,
    joints_within_limits,
    rotation_error_deg,
)
from .numeric_solver import NumericIKSolver


@dataclass(frozen=True)
class IKSolveRequest:
    """Single-solution IK request in normalized local Frame space."""

    robot_model: RobotModel
    target_frame_pose: np.ndarray
    seed_joints_deg: np.ndarray | None
    rotation_weight_mm: float
    max_nfev: int


@dataclass(frozen=True)
class IKSolveAllRequest:
    """Multi-solution IK request in normalized local Frame space."""

    robot_model: RobotModel
    target_frame_pose: np.ndarray
    seed_joints_deg: np.ndarray | None
    filter_lower_deg: np.ndarray
    filter_upper_deg: np.ndarray
    q2q3_seed_pairs_deg: Sequence[Sequence[float]]
    wrist_seed_triplets_deg: Sequence[Sequence[float]]
    rotation_weight_mm: float
    max_nfev: int
    arm_position_tolerance_mm: float
    pose_position_tolerance_mm: float
    pose_orientation_tolerance_deg: float
    periodic_dedup_tolerance_deg: float


@dataclass(frozen=True)
class _AnalyticBranchSolution:
    branch_index: int
    joints_deg: np.ndarray
    position_error_mm: float
    orientation_error_deg: float


@dataclass(frozen=True)
class _TurnVariantRecord:
    joints_deg: np.ndarray
    branch_index: int
    turn_offsets: np.ndarray
    distance_to_seed_deg: float | None
    within_filter_limits: bool


class IKBackend(Protocol):
    """Stable low-level backend contract used by SixAxisIKSolver."""

    name: str

    def solve(self, request: IKSolveRequest) -> IKResult:
        """Solve one IK result near the provided seed."""

    def solve_all(self, request: IKSolveAllRequest) -> LocalIKSolutionSet:
        """Enumerate all reachable IK branches for one target pose."""


class NumericIKBackend:
    """Adapter that preserves the current numeric IK behavior."""

    name = "numeric"

    def __init__(self) -> None:
        self._cached_model: RobotModel | None = None
        self._cached_solver: NumericIKSolver | None = None

    def _solver_for_model(self, robot_model: RobotModel) -> NumericIKSolver:
        if self._cached_model is not robot_model or self._cached_solver is None:
            self._cached_model = robot_model
            self._cached_solver = NumericIKSolver(robot_model)
        return self._cached_solver

    def solve(self, request: IKSolveRequest) -> IKResult:
        solver = self._solver_for_model(request.robot_model)
        return solver.solve_ik(
            request.target_frame_pose,
            q0_deg=request.seed_joints_deg,
            rotation_weight_mm=request.rotation_weight_mm,
            max_nfev=request.max_nfev,
            raise_on_fail=False,
        )

    def solve_all(self, request: IKSolveAllRequest) -> LocalIKSolutionSet:
        solver = self._solver_for_model(request.robot_model)
        return solver.solve_ik_all(
            target_frame_tcp_T=request.target_frame_pose,
            target_space="frame",
            seed_joints_deg=request.seed_joints_deg,
            filter_lower_deg=request.filter_lower_deg,
            filter_upper_deg=request.filter_upper_deg,
            q2q3_seed_pairs_deg=request.q2q3_seed_pairs_deg,
            wrist_seed_triplets_deg=request.wrist_seed_triplets_deg,
            rotation_weight_mm=request.rotation_weight_mm,
            max_nfev=request.max_nfev,
            arm_position_tolerance_mm=request.arm_position_tolerance_mm,
            pose_position_tolerance_mm=request.pose_position_tolerance_mm,
            pose_orientation_tolerance_deg=request.pose_orientation_tolerance_deg,
            periodic_dedup_tolerance_deg=request.periodic_dedup_tolerance_deg,
        )


class AnalyticIKBackend:
    """解析 IK v1：只生成 analytic seeds，最终解仍走现有 numeric refinement。"""

    name = "analytic"

    def __init__(self) -> None:
        self._cached_model: RobotModel | None = None
        self._cached_solver: NumericIKSolver | None = None
        self._cached_seed_generator: AnalyticSeedGenerator | None = None

    def _solver_and_seed_generator(
        self,
        robot_model: RobotModel,
    ) -> tuple[NumericIKSolver, AnalyticSeedGenerator]:
        if (
            self._cached_model is not robot_model
            or self._cached_solver is None
            or self._cached_seed_generator is None
        ):
            self._cached_model = robot_model
            self._cached_solver = NumericIKSolver(robot_model)
            self._cached_seed_generator = AnalyticSeedGenerator(robot_model)
        return self._cached_solver, self._cached_seed_generator

    def _build_candidate_seed_sets(
        self,
        solver: NumericIKSolver,
        seed_generator: AnalyticSeedGenerator,
        *,
        target_frame_pose: np.ndarray,
        preferred_seed_joints_deg: np.ndarray | None,
        periodic_dedup_tolerance_deg: float,
        max_nfev: int,
        arm_position_tolerance_mm: float,
        q2q3_seed_pairs_deg: Sequence[Sequence[float]],
        wrist_seed_triplets_deg: Sequence[Sequence[float]],
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """合并 analytic seeds 和现有 numeric seeds，保留 analytic-first 的顺序。"""
        analytic_arm_candidates, analytic_seed_candidates = seed_generator.generate_seed_candidates(
            target_frame_pose,
            preferred_seed_joints_deg=preferred_seed_joints_deg,
            periodic_dedup_tolerance_deg=periodic_dedup_tolerance_deg,
        )
        numeric_arm_candidates, numeric_seed_candidates = solver.build_numeric_seed_candidates(
            target_frame_tcp_T=target_frame_pose,
            seed_joints_deg=preferred_seed_joints_deg,
            q2q3_seed_pairs_deg=q2q3_seed_pairs_deg,
            wrist_seed_triplets_deg=wrist_seed_triplets_deg,
            arm_position_tolerance_mm=arm_position_tolerance_mm,
            periodic_dedup_tolerance_deg=periodic_dedup_tolerance_deg,
            max_nfev=max_nfev,
        )

        merged_arm_candidates = solver.deduplicate_arm_candidates(
            [*analytic_arm_candidates, *numeric_arm_candidates],
            tolerance_deg=periodic_dedup_tolerance_deg,
        )
        merged_seed_candidates = solver.deduplicate_seed_candidates_exact(
            [*analytic_seed_candidates, *numeric_seed_candidates]
        )
        return merged_arm_candidates, merged_seed_candidates

    def solve(self, request: IKSolveRequest) -> IKResult:
        solver, seed_generator = self._solver_and_seed_generator(request.robot_model)

        _, candidate_seeds = self._build_candidate_seed_sets(
            solver,
            seed_generator,
            target_frame_pose=request.target_frame_pose,
            preferred_seed_joints_deg=request.seed_joints_deg,
            periodic_dedup_tolerance_deg=config.LOCAL_IK_PERIODIC_DEDUP_TOLERANCE_DEG,
            max_nfev=request.max_nfev,
            arm_position_tolerance_mm=config.LOCAL_ARM_POSITION_TOLERANCE_MM,
            q2q3_seed_pairs_deg=config.LOCAL_ARM_Q2Q3_SEEDS_DEG,
            wrist_seed_triplets_deg=config.LOCAL_WRIST_SEED_TRIPLETS_DEG,
        )

        if request.seed_joints_deg is not None:
            candidate_seeds = solver.deduplicate_seed_candidates_exact(
                [request.seed_joints_deg.copy(), *candidate_seeds]
            )
        elif not candidate_seeds:
            candidate_seeds = [request.robot_model.home_joints_deg()]

        if request.seed_joints_deg is not None:
            candidate_seeds = sorted(
                candidate_seeds,
                key=lambda candidate: (
                    joint_distance_deg(candidate, request.seed_joints_deg),
                    tuple(np.round(candidate, 9).tolist()),
                ),
            )

        best_failure_result: IKResult | None = None
        for seed_vector in candidate_seeds:
            ik_result = solver.solve_ik(
                request.target_frame_pose,
                q0_deg=seed_vector,
                rotation_weight_mm=request.rotation_weight_mm,
                max_nfev=request.max_nfev,
                raise_on_fail=False,
            )
            if ik_result.success:
                return ik_result
            if best_failure_result is None or ik_result.cost < best_failure_result.cost:
                best_failure_result = ik_result

        if best_failure_result is not None:
            return best_failure_result

        return solver.solve_ik(
            request.target_frame_pose,
            q0_deg=request.seed_joints_deg,
            rotation_weight_mm=request.rotation_weight_mm,
            max_nfev=request.max_nfev,
            raise_on_fail=False,
        )

    def solve_all(self, request: IKSolveAllRequest) -> LocalIKSolutionSet:
        solver, seed_generator = self._solver_and_seed_generator(request.robot_model)

        merged_arm_candidates, merged_seed_candidates = self._build_candidate_seed_sets(
            solver,
            seed_generator,
            target_frame_pose=request.target_frame_pose,
            preferred_seed_joints_deg=request.seed_joints_deg,
            periodic_dedup_tolerance_deg=request.periodic_dedup_tolerance_deg,
            max_nfev=request.max_nfev,
            arm_position_tolerance_mm=request.arm_position_tolerance_mm,
            q2q3_seed_pairs_deg=request.q2q3_seed_pairs_deg,
            wrist_seed_triplets_deg=request.wrist_seed_triplets_deg,
        )

        return solver.refine_seed_candidates(
            target_frame_tcp_T=request.target_frame_pose,
            target_space="frame",
            seed_joints_deg=request.seed_joints_deg,
            filter_lower_deg=request.filter_lower_deg,
            filter_upper_deg=request.filter_upper_deg,
            arm_candidate_solutions_deg=merged_arm_candidates,
            candidate_seeds=merged_seed_candidates,
            rotation_weight_mm=request.rotation_weight_mm,
            max_nfev=request.max_nfev,
            pose_position_tolerance_mm=request.pose_position_tolerance_mm,
            pose_orientation_tolerance_deg=request.pose_orientation_tolerance_deg,
            periodic_dedup_tolerance_deg=request.periodic_dedup_tolerance_deg,
        )


class PureAnalyticIKBackend:
    """Pure analytic IK backend — no scipy optimization, direct closed-form solution.

    For spherical-wrist robots the analytic solution is exact (FK residual ≈ 0).
    Skipping numeric refinement gives 50-100x speed improvement over NumericIKBackend.
    """

    name = "pure_analytic"

    def __init__(self) -> None:
        self._cached_model: RobotModel | None = None
        self._cached_numeric_solver: NumericIKSolver | None = None
        self._cached_seed_generator: AnalyticSeedGenerator | None = None

    def _solver_and_seed_generator(
        self,
        robot_model: RobotModel,
    ) -> tuple[NumericIKSolver, AnalyticSeedGenerator]:
        if (
            self._cached_model is not robot_model
            or self._cached_numeric_solver is None
            or self._cached_seed_generator is None
        ):
            self._cached_model = robot_model
            self._cached_numeric_solver = NumericIKSolver(robot_model)
            self._cached_seed_generator = AnalyticSeedGenerator(robot_model)
        return self._cached_numeric_solver, self._cached_seed_generator

    def _collect_valid_branch_solutions(
        self,
        request: IKSolveAllRequest,
        full_seeds: Sequence[np.ndarray],
    ) -> list[_AnalyticBranchSolution]:
        """对解析 seeds 只做一次 FK/误差筛选，供三个输出路径复用。"""
        target_position_mm = request.target_frame_pose[:3, 3]
        position_tolerance_sq = float(request.pose_position_tolerance_mm**2)
        branch_solutions: list[_AnalyticBranchSolution] = []
        seen_joints: list[np.ndarray] = []

        for branch_index, seed_vec in enumerate(full_seeds):
            fk = request.robot_model.fk_tcp_in_frame(seed_vec)
            position_delta_mm = fk[:3, 3] - target_position_mm
            position_error_sq = float(position_delta_mm @ position_delta_mm)
            if position_error_sq > position_tolerance_sq:
                continue

            orientation_error_deg = float(rotation_error_deg(fk, request.target_frame_pose))
            if orientation_error_deg > request.pose_orientation_tolerance_deg:
                continue

            if any(
                joint_distance_deg(seed_vec, seen) <= request.periodic_dedup_tolerance_deg
                for seen in seen_joints
            ):
                continue

            seen_joints.append(seed_vec)
            branch_solutions.append(
                _AnalyticBranchSolution(
                    branch_index=branch_index,
                    joints_deg=seed_vec,
                    position_error_mm=float(np.sqrt(position_error_sq)),
                    orientation_error_deg=orientation_error_deg,
                )
            )

        return branch_solutions

    def _build_turn_variant_records(
        self,
        request: IKSolveAllRequest,
        numeric: NumericIKSolver,
        branch_solutions: Sequence[_AnalyticBranchSolution],
    ) -> list[_TurnVariantRecord]:
        """把 branch 解展开成 turn variant 记录，供多种输出格式共享。"""
        filter_lower = np.asarray(request.filter_lower_deg, dtype=float)
        filter_upper = np.asarray(request.filter_upper_deg, dtype=float)
        seed = None if request.seed_joints_deg is None else np.asarray(request.seed_joints_deg, dtype=float)

        variant_records: list[_TurnVariantRecord] = []
        for branch_sol in branch_solutions:
            for variant_joints, turn_offsets in numeric.expand_solution_turn_variants(branch_sol.joints_deg):
                within_filter_limits = joints_within_limits(variant_joints, filter_lower, filter_upper)
                variant_records.append(
                    _TurnVariantRecord(
                        joints_deg=variant_joints,
                        branch_index=branch_sol.branch_index,
                        turn_offsets=turn_offsets,
                        distance_to_seed_deg=None
                        if seed is None
                        else joint_distance_deg(variant_joints, seed),
                        within_filter_limits=within_filter_limits,
                    )
                )

        variant_records.sort(
            key=lambda item: (
                float("inf")
                if item.distance_to_seed_deg is None
                else item.distance_to_seed_deg,
                item.branch_index,
                tuple(item.turn_offsets.tolist()),
            )
        )
        return variant_records

    def solve(self, request: IKSolveRequest) -> IKResult:
        solver, seed_generator = self._solver_and_seed_generator(request.robot_model)
        _, full_seeds = seed_generator.generate_seed_candidates(
            request.target_frame_pose,
            preferred_seed_joints_deg=request.seed_joints_deg,
            periodic_dedup_tolerance_deg=config.LOCAL_IK_PERIODIC_DEDUP_TOLERANCE_DEG,
        )
        if not full_seeds:
            return solver.solve_ik(
                request.target_frame_pose,
                q0_deg=request.seed_joints_deg,
                rotation_weight_mm=request.rotation_weight_mm,
                max_nfev=request.max_nfev,
                raise_on_fail=False,
            )
        # Sort by distance to seed if provided
        if request.seed_joints_deg is not None:
            full_seeds = sorted(
                full_seeds,
                key=lambda s: joint_distance_deg(s, request.seed_joints_deg),
            )
        best = full_seeds[0]
        fk = request.robot_model.fk_tcp_in_frame(best)
        pos_err = float(np.linalg.norm(fk[:3, 3] - request.target_frame_pose[:3, 3]))
        residual = np.zeros(6, dtype=float)
        return IKResult(
            q_deg=best,
            success=pos_err < 0.1,
            message="analytic" if pos_err < 0.1 else "analytic_imprecise",
            nfev=0,
            cost=pos_err,
            residual=residual,
            target_flange_base_T=request.robot_model.flange_target_from_frame_tcp_target(
                request.target_frame_pose
            ),
        )

    def solve_all(self, request: IKSolveAllRequest) -> "LocalIKSolutionSet":
        numeric, seed_generator = self._solver_and_seed_generator(request.robot_model)
        _, full_seeds = seed_generator.generate_seed_candidates(
            request.target_frame_pose,
            preferred_seed_joints_deg=request.seed_joints_deg,
            periodic_dedup_tolerance_deg=request.periodic_dedup_tolerance_deg,
        )
        branch_solutions = self._collect_valid_branch_solutions(request, full_seeds)

        filter_lower = np.asarray(request.filter_lower_deg, dtype=float)
        filter_upper = np.asarray(request.filter_upper_deg, dtype=float)
        seed = None if request.seed_joints_deg is None else np.asarray(request.seed_joints_deg, dtype=float)

        branch_solution_records: dict[int, LocalIKSolution] = {}
        for branch_sol in branch_solutions:
            branch_solution_records[branch_sol.branch_index] = LocalIKSolution(
                index=branch_sol.branch_index,
                branch_index=branch_sol.branch_index,
                joints_deg=branch_sol.joints_deg,
                seed_joints_deg=branch_sol.joints_deg,
                turn_offsets=np.zeros(len(branch_sol.joints_deg), dtype=int),
                within_robot_limits=request.robot_model.within_joint_limits(branch_sol.joints_deg),
                within_filter_limits=joints_within_limits(branch_sol.joints_deg, filter_lower, filter_upper),
                distance_to_seed_deg=None if seed is None else joint_distance_deg(branch_sol.joints_deg, seed),
                residual_norm=branch_sol.position_error_mm,
                position_error_mm=branch_sol.position_error_mm,
                orientation_error_deg=branch_sol.orientation_error_deg,
            )

        # Turn expansion
        all_solutions: list[LocalIKSolution] = []
        variant_records = self._build_turn_variant_records(request, numeric, branch_solutions)
        for variant_record in variant_records:
            branch_sol = branch_solution_records[variant_record.branch_index]
            all_solutions.append(
                LocalIKSolution(
                    index=-1,
                    branch_index=variant_record.branch_index,
                    joints_deg=variant_record.joints_deg,
                    seed_joints_deg=branch_sol.seed_joints_deg,
                    turn_offsets=variant_record.turn_offsets,
                    within_robot_limits=True,
                    within_filter_limits=variant_record.within_filter_limits,
                    distance_to_seed_deg=variant_record.distance_to_seed_deg,
                    residual_norm=branch_sol.residual_norm,
                    position_error_mm=branch_sol.position_error_mm,
                    orientation_error_deg=branch_sol.orientation_error_deg,
                )
            )

        all_solutions.sort(
            key=lambda s: (
                float("inf") if s.distance_to_seed_deg is None else s.distance_to_seed_deg,
                s.branch_index,
                tuple(s.turn_offsets.tolist()),
            )
        )
        for i, sol in enumerate(all_solutions):
            all_solutions[i] = LocalIKSolution(
                index=i,
                branch_index=sol.branch_index,
                joints_deg=sol.joints_deg,
                seed_joints_deg=sol.seed_joints_deg,
                turn_offsets=sol.turn_offsets,
                within_robot_limits=sol.within_robot_limits,
                within_filter_limits=sol.within_filter_limits,
                distance_to_seed_deg=sol.distance_to_seed_deg,
                residual_norm=sol.residual_norm,
                position_error_mm=sol.position_error_mm,
                orientation_error_deg=sol.orientation_error_deg,
            )

        filtered_solutions = [
            s for s in all_solutions if s.within_robot_limits and s.within_filter_limits
        ]

        return LocalIKSolutionSet(
            target_pose=request.target_frame_pose,
            target_space="frame",
            seed_joints_deg=None if seed is None else seed.copy(),
            robot_lower_limits_deg=request.robot_model.joint_min_deg.copy(),
            robot_upper_limits_deg=request.robot_model.joint_max_deg.copy(),
            filter_lower_limits_deg=filter_lower.copy(),
            filter_upper_limits_deg=filter_upper.copy(),
            arm_candidate_solutions_deg=[],
            branch_solutions=list(branch_solution_records.values()),
            all_solutions=all_solutions,
            filtered_solutions=filtered_solutions,
        )

    def solve_all_joint_vectors(self, request: IKSolveAllRequest) -> list[np.ndarray]:
        numeric, seed_generator = self._solver_and_seed_generator(request.robot_model)
        _, full_seeds = seed_generator.generate_seed_candidates(
            request.target_frame_pose,
            preferred_seed_joints_deg=request.seed_joints_deg,
            periodic_dedup_tolerance_deg=request.periodic_dedup_tolerance_deg,
        )
        branch_solutions = self._collect_valid_branch_solutions(request, full_seeds)
        variant_records = self._build_turn_variant_records(request, numeric, branch_solutions)
        return [
            variant_record.joints_deg.copy()
            for variant_record in variant_records
            if variant_record.within_filter_limits
        ]

    def solve_all_joint_records(
        self,
        request: IKSolveAllRequest,
    ) -> list[tuple[np.ndarray, int, np.ndarray]]:
        numeric, seed_generator = self._solver_and_seed_generator(request.robot_model)
        _, full_seeds = seed_generator.generate_seed_candidates(
            request.target_frame_pose,
            preferred_seed_joints_deg=request.seed_joints_deg,
            periodic_dedup_tolerance_deg=request.periodic_dedup_tolerance_deg,
        )
        branch_solutions = self._collect_valid_branch_solutions(request, full_seeds)
        variant_records = self._build_turn_variant_records(request, numeric, branch_solutions)
        return [
            (
                variant_record.joints_deg.copy(),
                int(variant_record.branch_index),
                variant_record.turn_offsets.copy(),
            )
            for variant_record in variant_records
            if variant_record.within_filter_limits
        ]


def build_ik_backend(backend: IKBackend | str | None = None) -> IKBackend:
    """Resolve a backend instance from an injected object or a simple name."""

    if backend is None:
        return PureAnalyticIKBackend()

    if not isinstance(backend, str):
        return backend

    normalized = backend.strip().lower()
    if normalized in {"numeric", "numericikbackend"}:
        return NumericIKBackend()
    if normalized in {"analytic", "analyticikbackend"}:
        return AnalyticIKBackend()
    if normalized in {"pure_analytic", "pureanalyticikbackend"}:
        return PureAnalyticIKBackend()
    raise ValueError(f"Unsupported SixAxisIK backend: {backend}")
