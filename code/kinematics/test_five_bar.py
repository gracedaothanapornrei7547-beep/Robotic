"""十二自由度并联腿五杆闭链运动学、多支路 IK 与 3D 解析 Jacobian 验证。"""

from __future__ import annotations

import numpy as np
import pytest

L1 = 0.130
L2 = 0.160
L3 = 0.055
K_EXT = (L2 + L3) / L2  # 1.34375
GAMMA = np.deg2rad(60.0)
BRANCH = -1


def skew(v: np.ndarray) -> np.ndarray:
    vx, vy, vz = float(v[0]), float(v[1]), float(v[2])
    return np.array([[0.0, -vz, vy], [vz, 0.0, -vx], [-vy, vx, 0.0]], dtype=float)


def rodrigues_rotation(u: np.ndarray, theta: float) -> np.ndarray:
    """绕单位轴 u 旋转 theta 的 Rodrigues 旋转矩阵。"""
    u_skew = skew(u)
    return np.eye(3) + np.sin(theta) * u_skew + (1.0 - np.cos(theta)) * (u_skew @ u_skew)


def oblique_axis(gamma: float = GAMMA) -> np.ndarray:
    return np.array([np.sin(gamma), 0.0, np.cos(gamma)], dtype=float)


def five_bar_fk_2d(
    theta1: float, theta2: float, l1: float = L1, l2: float = L2, k_ext: float = K_EXT, branch: int = BRANCH
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """平面 x-z 五杆闭链正运动学，返回 (A, C, B, L_2D)。"""
    A = np.array([l1 * np.cos(theta1), l1 * np.sin(theta1)], dtype=float)
    C = np.array([l1 * np.cos(theta2), l1 * np.sin(theta2)], dtype=float)
    d = C - A
    rho = float(np.linalg.norm(d))
    if rho < 1e-9 or rho >= 2.0 * l2:
        raise ValueError(f"闭链不可装配: rho={rho:.6f}")
    m = 0.5 * (A + C)
    n = np.array([-d[1], d[0]], dtype=float) / rho
    h = float(np.sqrt(l2 * l2 - 0.25 * rho * rho))
    B = m + branch * h * n
    L_2d = A + k_ext * (B - A)
    return A, C, B, L_2d


def five_bar_fk_3d(q: np.ndarray) -> np.ndarray:
    """三维足端正运动学，q = [theta3, theta1, theta2]^T。"""
    theta3, theta1, theta2 = float(q[0]), float(q[1]), float(q[2])
    _, _, _, L_2d = five_bar_fk_2d(theta1, theta2)
    p_2d = np.array([L_2d[0], 0.0, L_2d[1]], dtype=float)
    return rodrigues_rotation(oblique_axis(), theta3) @ p_2d


def five_bar_jacobian_3d(q: np.ndarray) -> np.ndarray:
    """基于隐函数约束矩阵与斜轴旋转的三维解析 Jacobian（对应 q = [theta3, theta1, theta2]^T）。"""
    theta3, theta1, theta2 = float(q[0]), float(q[1]), float(q[2])
    A, C, B, L_2d = five_bar_fk_2d(theta1, theta2)
    R_u = rodrigues_rotation(oblique_axis(), theta3)
    p_3d = R_u @ np.array([L_2d[0], 0.0, L_2d[1]], dtype=float)

    col_theta3 = np.cross(oblique_axis(), p_3d)

    # 闭链约束线性系统: [(B-A)^T; (B-C)^T] dB = [(B-A)^T dA; (B-C)^T dC]
    M_B = np.vstack([(B - A), (B - C)])
    dA_dth1 = np.array([-L1 * np.sin(theta1), L1 * np.cos(theta1)], dtype=float)
    dC_dth2 = np.array([-L1 * np.sin(theta2), L1 * np.cos(theta2)], dtype=float)

    dB_dth1 = np.linalg.solve(M_B, np.array([(B - A) @ dA_dth1, 0.0]))
    dB_dth2 = np.linalg.solve(M_B, np.array([0.0, (B - C) @ dC_dth2]))

    dL_dth1 = dA_dth1 + K_EXT * (dB_dth1 - dA_dth1)
    dL_dth2 = K_EXT * dB_dth2

    col_theta1 = R_u @ np.array([dL_dth1[0], 0.0, dL_dth1[1]], dtype=float)
    col_theta2 = R_u @ np.array([dL_dth2[0], 0.0, dL_dth2[1]], dtype=float)

    return np.column_stack([col_theta3, col_theta1, col_theta2])


def _circle_intersections_from_origin(
    center: np.ndarray, r_origin: float, r_center: float
) -> list[np.ndarray]:
    """求原点半径 r_origin 圆与 center 半径 r_center 圆的交点。"""
    dist = float(np.linalg.norm(center))
    if dist < 1e-12 or dist > r_origin + r_center or dist < abs(r_origin - r_center):
        return []
    a = (r_origin**2 - r_center**2 + dist**2) / (2.0 * dist)
    h_sq = max(0.0, r_origin**2 - a**2)
    h = float(np.sqrt(h_sq))
    ex = center / dist
    ey = np.array([-ex[1], ex[0]], dtype=float)
    p_mid = a * ex
    return [p_mid + h * ey, p_mid - h * ey]


def five_bar_ik_3d(p_d: np.ndarray) -> np.ndarray:
    """多支路三维五杆逆运动学，通过 FK 回代残差与限位选出有效装配支路。"""
    p_d = np.asarray(p_d, dtype=float)
    u = oblique_axis()
    kx, kz = float(u[0]), float(u[2])
    xd, yd, zd = float(p_d[0]), float(p_d[1]), float(p_d[2])

    th3_candidates = [
        float(np.arctan2(yd, kz * xd - kx * zd)),
        float(np.arctan2(-yd, -kz * xd + kx * zd)),
    ]

    best_q = None
    best_cost = float("inf")
    for th3 in th3_candidates:
        p_local = rodrigues_rotation(u, th3).T @ p_d
        qy = abs(float(p_local[1]))
        L_target = np.array([p_local[0], p_local[2]], dtype=float)

        for A in _circle_intersections_from_origin(L_target, L1, K_EXT * L2):
            th1 = float(np.arctan2(A[1], A[0]))
            B = A + (L_target - A) / K_EXT
            for C in _circle_intersections_from_origin(B, L1, L2):
                th2 = float(np.arctan2(C[1], C[0]))
                q_cand = np.array([th3, th1, th2], dtype=float)
                try:
                    p_fk = five_bar_fk_3d(q_cand)
                except ValueError:
                    continue
                e_fk = float(np.linalg.norm(p_fk - p_d))
                # 倾向标准站立角域（两主动杆向下、branch=-1 自然回代）
                cost = e_fk + 10.0 * qy
                if cost < best_cost:
                    best_cost = cost
                    best_q = q_cand

    if best_q is None:
        raise ValueError(f"无法为目标位置 {p_d} 找到有效五杆装配解")
    return best_q


def test_five_bar_3d_jacobian_vs_finite_diff() -> None:
    configs = [
        np.deg2rad([0.0, -120.0, -60.0]),
        np.deg2rad([12.0, -135.0, -45.0]),
        np.deg2rad([-15.0, -110.0, -70.0]),
        np.deg2rad([20.0, -145.0, -35.0]),
        np.deg2rad([-8.0, -125.0, -55.0]),
    ]
    eps = 1e-6
    for q in configs:
        j_ana = five_bar_jacobian_3d(q)
        j_fd = np.zeros((3, 3), dtype=float)
        for i in range(3):
            dq = np.zeros(3)
            dq[i] = eps
            j_fd[:, i] = (five_bar_fk_3d(q + dq) - five_bar_fk_3d(q - dq)) / (2.0 * eps)
        assert np.allclose(j_ana, j_fd, atol=1e-8, rtol=1e-8)


def test_five_bar_virtual_work_power_conservation() -> None:
    rng = np.random.default_rng(seed=2026)
    q = np.deg2rad([10.0, -125.0, -55.0])
    jac = five_bar_jacobian_3d(q)
    for _ in range(10):
        dq = rng.normal(size=3)
        force = rng.normal(scale=50.0, size=3)
        vel = jac @ dq
        tau = jac.T @ force
        assert np.isclose(force @ vel, tau @ dq, atol=1e-11)


def test_five_bar_3d_ik_roundtrip() -> None:
    configs = [
        np.deg2rad([0.0, -120.0, -60.0]),
        np.deg2rad([15.0, -130.0, -50.0]),
        np.deg2rad([-18.0, -115.0, -65.0]),
    ]
    for q in configs:
        p_target = five_bar_fk_3d(q)
        q_rec = five_bar_ik_3d(p_target)
        p_rec = five_bar_fk_3d(q_rec)
        assert np.allclose(p_rec, p_target, atol=1e-10)


def test_five_bar_standing_numeric_example() -> None:
    """核验闭链解析雅可比第 5 节站立构型手算中间量与映射力矩。"""
    q = np.deg2rad([0.0, -120.0, -60.0])
    A, C, B, L_2d = five_bar_fk_2d(q[1], q[2])
    assert np.allclose(A, [-0.065, -0.112583], atol=1e-6)
    assert np.allclose(C, [0.065, -0.112583], atol=1e-6)
    assert np.allclose(B, [0.0, -0.258785], atol=1e-6)
    assert np.allclose(L_2d, [0.022344, -0.309042], atol=1e-6)

    M_B = np.vstack([B - A, B - C])
    assert np.isclose(np.linalg.det(M_B), -0.019006, atol=1e-6)

    jac = five_bar_jacobian_3d(q)
    expected_jac = np.array(
        [
            [0.0, 0.135171, 0.173871],
            [0.278810, 0.0, 0.0],
            [0.0, -0.054958, 0.077302],
        ]
    )
    assert np.allclose(jac, expected_jac, atol=1e-6)

    tau_math = jac.T @ np.array([0.0, 0.0, -50.0])
    assert np.allclose(tau_math, [0.0, 2.74789, -3.86508], atol=1e-4)
