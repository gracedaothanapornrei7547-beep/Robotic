"""平面 2R 雅可比矩阵数值验证与奇异性测试（对应 雅可比矩阵Jacobian.md）。"""

from __future__ import annotations

import numpy as np
import pytest


def fk_2r(q: np.ndarray, l1: float, l2: float) -> np.ndarray:
    """计算平面二自由度机械臂末端位置 [x, y]^T。"""
    q1, q2 = float(q[0]), float(q[1])
    x = l1 * np.cos(q1) + l2 * np.cos(q1 + q2)
    y = l1 * np.sin(q1) + l2 * np.sin(q1 + q2)
    return np.array([x, y], dtype=float)


def jacobian_2r(q: np.ndarray, l1: float, l2: float) -> np.ndarray:
    """计算平面二自由度机械臂 2x2 解析位置雅可比矩阵。"""
    q1, q2 = float(q[0]), float(q[1])
    s1, c1 = np.sin(q1), np.cos(q1)
    s12, c12 = np.sin(q1 + q2), np.cos(q1 + q2)
    return np.array(
        [
            [-l1 * s1 - l2 * s12, -l2 * s12],
            [l1 * c1 + l2 * c12, l2 * c12],
        ],
        dtype=float,
    )


def finite_diff_jacobian_2r(
    q: np.ndarray, l1: float, l2: float, eps: float = 1e-6
) -> np.ndarray:
    """中心有限差分计算 2R 位置雅可比矩阵。"""
    q = np.asarray(q, dtype=float)
    jac = np.zeros((2, 2), dtype=float)
    for i in range(2):
        dq = np.zeros(2, dtype=float)
        dq[i] = eps
        jac[:, i] = (fk_2r(q + dq, l1, l2) - fk_2r(q - dq, l1, l2)) / (2.0 * eps)
    return jac


def test_analytic_vs_finite_difference_multi_config() -> None:
    rng = np.random.default_rng(seed=42)
    l1, l2 = 0.3, 0.2
    for _ in range(20):
        q = rng.uniform(-np.pi, np.pi, size=2)
        j_ana = jacobian_2r(q, l1, l2)
        j_fd = finite_diff_jacobian_2r(q, l1, l2, eps=1e-6)
        assert np.allclose(j_ana, j_fd, atol=1e-8, rtol=1e-8)


def test_worked_example_velocity_torque_and_power() -> None:
    l1, l2 = 0.3, 0.2
    q = np.deg2rad([0.0, 90.0])
    dq = np.array([1.0, 2.0])
    force = np.array([10.0, 20.0])

    jac = jacobian_2r(q, l1, l2)
    expected_j = np.array([[-0.2, -0.2], [0.3, 0.0]])
    assert np.allclose(jac, expected_j, atol=1e-12)

    velocity = jac @ dq
    torque = jac.T @ force

    assert np.allclose(velocity, [-0.6, 0.3], atol=1e-12)
    assert np.allclose(torque, [4.0, -2.0], atol=1e-12)
    assert np.isclose(force @ velocity, torque @ dq, atol=1e-12)
    assert np.isclose(force @ velocity, 0.0, atol=1e-12)


def test_power_conservation_random_inputs() -> None:
    rng = np.random.default_rng(seed=7)
    l1, l2 = 0.45, 0.35
    for _ in range(15):
        q = rng.uniform(-np.pi, np.pi, size=2)
        dq = rng.normal(size=2)
        force = rng.normal(size=2)
        jac = jacobian_2r(q, l1, l2)
        velocity = jac @ dq
        torque = jac.T @ force
        assert np.isclose(force @ velocity, torque @ dq, atol=1e-12)


@pytest.mark.parametrize("q2", [0.0, np.pi, -np.pi])
def test_singularity_determinant_and_min_singular_value(q2: float) -> None:
    l1, l2 = 0.3, 0.2
    q = np.array([0.4, q2])
    jac = jacobian_2r(q, l1, l2)
    assert np.isclose(np.linalg.det(jac), l1 * l2 * np.sin(q2), atol=1e-12)
    assert np.isclose(np.linalg.det(jac), 0.0, atol=1e-12)
    singular_values = np.linalg.svd(jac, compute_uv=False)
    assert np.isclose(singular_values[-1], 0.0, atol=1e-12)
