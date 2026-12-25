"""串联正逆运动学（标准 DH / MDH、2R 解析/DLS IK、UR5e FK）数值验证。"""

from __future__ import annotations

import numpy as np
import pytest


def rot_x(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=float)


def rot_z(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)


def dh_transform(theta: float, d: float, a: float, alpha: float) -> np.ndarray:
    """标准 DH 齐次变换矩阵: Rz(theta) Tz(d) Tx(a) Rx(alpha)。"""
    ct, st = np.cos(theta), np.sin(theta)
    ca, sa = np.cos(alpha), np.sin(alpha)
    return np.array(
        [
            [ct, -st * ca, st * sa, a * ct],
            [st, ct * ca, -ct * sa, a * st],
            [0.0, sa, ca, d],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=float,
    )


def mdh_transform(alpha_prev: float, a_prev: float, theta: float, d: float) -> np.ndarray:
    """Craig MDH 齐次变换矩阵: Rx(alpha_{i-1}) Tx(a_{i-1}) Rz(theta_i) Tz(d_i)。"""
    ct, st = np.cos(theta), np.sin(theta)
    ca, sa = np.cos(alpha_prev), np.sin(alpha_prev)
    return np.array(
        [
            [ct, -st, 0.0, a_prev],
            [ca * st, ca * ct, -sa, -d * sa],
            [sa * st, sa * ct, ca, d * ca],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=float,
    )


def fk_2r_pose(q: np.ndarray, l1: float, l2: float) -> tuple[np.ndarray, np.ndarray]:
    """用标准 DH 递推计算平面 2R 末端三维位置与旋转矩阵。"""
    t01 = dh_transform(float(q[0]), 0.0, l1, 0.0)
    t12 = dh_transform(float(q[1]), 0.0, l2, 0.0)
    t02 = t01 @ t12
    return t02[:3, 3], t02[:3, :3]


def ur5e_nominal_fk(q: np.ndarray) -> np.ndarray:
    """计算课堂名义标准 DH 表下 UR5e 法兰（第 6 轴）齐次变换矩阵。"""
    # (a, d, alpha_deg)
    table = [
        (0.0, 0.1625, 90.0),
        (-0.425, 0.0, 0.0),
        (-0.3922, 0.0, 0.0),
        (0.0, 0.1333, 90.0),
        (0.0, 0.0997, -90.0),
        (0.0, 0.0996, 0.0),
    ]
    t = np.eye(4, dtype=float)
    for qi, (a, d, alpha_deg) in zip(q, table):
        t = t @ dh_transform(float(qi), d, a, np.deg2rad(alpha_deg))
    return t


def ik_2r_analytic(
    target_xy: np.ndarray, l1: float, l2: float
) -> list[np.ndarray]:
    """平面 2R 双支路解析逆运动学，超出可达空间抛出 ValueError。"""
    x, y = float(target_xy[0]), float(target_xy[1])
    c2 = (x * x + y * y - l1 * l1 - l2 * l2) / (2.0 * l1 * l2)
    if abs(c2) > 1.0 + 1e-12:
        raise ValueError(f"目标 ({x:.3f}, {y:.3f}) 超出工作空间: cos(q2)={c2:.4f}")
    c2 = float(np.clip(c2, -1.0, 1.0))
    s2_abs = np.sqrt(max(0.0, 1.0 - c2 * c2))
    solutions = []
    for s2 in (s2_abs, -s2_abs):
        q2 = np.arctan2(s2, c2)
        q1 = np.arctan2(y, x) - np.arctan2(l2 * s2, l1 + l2 * c2)
        solutions.append(np.array([q1, q2], dtype=float))
    return solutions


def ik_2r_dls(
    target_xy: np.ndarray,
    q_init: np.ndarray,
    l1: float,
    l2: float,
    damping: float = 1e-2,
    max_iter: int = 200,
    tol: float = 1e-9,
) -> np.ndarray:
    """使用阻尼最小二乘（DLS）求解 2R 数值 IK。"""
    q = np.array(q_init, dtype=float)
    target_xy = np.asarray(target_xy, dtype=float)
    for _ in range(max_iter):
        pos, _ = fk_2r_pose(q, l1, l2)
        err = target_xy - pos[:2]
        if np.linalg.norm(err) < tol:
            break
        q1, q2 = q
        s1, c1 = np.sin(q1), np.cos(q1)
        s12, c12 = np.sin(q1 + q2), np.cos(q1 + q2)
        jac = np.array([[-l1 * s1 - l2 * s12, -l2 * s12], [l1 * c1 + l2 * c12, l2 * c12]])
        dq = jac.T @ np.linalg.solve(jac @ jac.T + (damping**2) * np.eye(2), err)
        q += dq
    return q


def test_dh_and_mdh_matrix_consistency() -> None:
    theta, d, a, alpha = 0.4, 0.15, 0.3, -0.5
    t_dh = dh_transform(theta, d, a, alpha)
    t_dh_chain = (
        np.block([[rot_z(theta), np.zeros((3, 1))], [np.zeros((1, 3)), 1.0]])
        @ np.array([[1, 0, 0, a], [0, 1, 0, 0], [0, 0, 1, d], [0, 0, 0, 1]], dtype=float)
        @ np.block([[rot_x(alpha), np.zeros((3, 1))], [np.zeros((1, 3)), 1.0]])
    )
    assert np.allclose(t_dh, t_dh_chain, atol=1e-12)

    t_mdh = mdh_transform(alpha, a, theta, d)
    t_mdh_chain = (
        np.block([[rot_x(alpha), np.zeros((3, 1))], [np.zeros((1, 3)), 1.0]])
        @ np.array([[1, 0, 0, a], [0, 1, 0, 0], [0, 0, 1, d], [0, 0, 0, 1]], dtype=float)
        @ np.block([[rot_z(theta), np.zeros((3, 1))], [np.zeros((1, 3)), 1.0]])
    )
    assert np.allclose(t_mdh, t_mdh_chain, atol=1e-12)


def test_2r_example_fk() -> None:
    pos, rot = fk_2r_pose(np.deg2rad([90.0, -90.0]), 0.5, 0.4)
    assert np.allclose(pos, [0.4, 0.5, 0.0], atol=1e-12)
    assert np.allclose(rot, np.eye(3), atol=1e-12)


def test_ur5e_nominal_zero_pose() -> None:
    t06 = ur5e_nominal_fk(np.zeros(6))
    assert np.allclose(t06[:3, 3], [-0.8172, -0.2329, 0.0628], atol=1e-4)
    assert np.allclose(t06[:3, :3], rot_x(np.pi / 2.0), atol=1e-12)


def test_2r_analytic_ik_and_out_of_reach() -> None:
    l1, l2 = 0.5, 0.4
    target = np.array([0.4, 0.5])
    sols = ik_2r_analytic(target, l1, l2)
    assert len(sols) == 2
    for q in sols:
        pos, _ = fk_2r_pose(q, l1, l2)
        assert np.allclose(pos[:2], target, atol=1e-12)

    with pytest.raises(ValueError):
        ik_2r_analytic(np.array([0.95, 0.0]), l1, l2)


def test_2r_dls_numeric_ik_regular_and_near_singular() -> None:
    l1, l2 = 0.5, 0.4
    q_reg = ik_2r_dls(np.array([0.4, 0.5]), np.array([0.5, 0.5]), l1, l2)
    pos_reg, _ = fk_2r_pose(q_reg, l1, l2)
    assert np.allclose(pos_reg[:2], [0.4, 0.5], atol=1e-8)

    # 接近全伸展奇异边界的目标 (0.895 < 0.9)
    q_near = ik_2r_dls(
        np.array([0.895, 0.0]), np.array([0.1, 0.2]), l1, l2, damping=0.02, max_iter=500
    )
    pos_near, _ = fk_2r_pose(q_near, l1, l2)
    assert np.linalg.norm(pos_near[:2] - np.array([0.895, 0.0])) < 1e-4
