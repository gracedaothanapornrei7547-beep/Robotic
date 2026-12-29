"""刚体动力学（拉格朗日、RNEA、CRBA、ABA）与浮动基座（SRBD、CMM）数值验证。"""

from __future__ import annotations

import numpy as np

# 统一 2R 物理参数（对应 机械臂.md 第 3–5 章）
L1_2R, L2_2R = 0.5, 0.4
M1_2R, M2_2R = 2.0, 1.0
LC1_2R, LC2_2R = L1_2R / 2.0, L2_2R / 2.0
I1_2R = M1_2R * L1_2R**2 / 12.0
I2_2R = M2_2R * L2_2R**2 / 12.0
G_ACC = 9.81

A_2R = I1_2R + I2_2R + M1_2R * LC1_2R**2 + M2_2R * (L1_2R**2 + LC2_2R**2)
B_2R = M2_2R * L1_2R * LC2_2R
D_2R = I2_2R + M2_2R * LC2_2R**2


def lagrangian_matrices_2r(
    q: np.ndarray, dq: np.ndarray, g: float = G_ACC
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """返回 2R 动力学 M(q), C(q, dq), G(q)。"""
    q1, q2 = float(q[0]), float(q[1])
    dq1, dq2 = float(dq[0]), float(dq[1])
    c2, s2 = np.cos(q2), np.sin(q2)

    M = np.array(
        [[A_2R + 2.0 * B_2R * c2, D_2R + B_2R * c2], [D_2R + B_2R * c2, D_2R]],
        dtype=float,
    )
    C = np.array(
        [[-B_2R * s2 * dq2, -B_2R * s2 * (dq1 + dq2)], [B_2R * s2 * dq1, 0.0]],
        dtype=float,
    )
    G = np.array(
        [
            (M1_2R * LC1_2R + M2_2R * L1_2R) * g * np.cos(q1)
            + M2_2R * g * LC2_2R * np.cos(q1 + q2),
            M2_2R * g * LC2_2R * np.cos(q1 + q2),
        ],
        dtype=float,
    )
    return M, C, G


def rnea_2r_vector(
    q: np.ndarray, dq: np.ndarray, ddq: np.ndarray, g: float = G_ACC
) -> np.ndarray:
    """三维向量形式平面 2R 牛顿-欧拉逆动力学（XY 平面，Y 向上）。"""
    q1, q2 = float(q[0]), float(q[1])
    dq1, dq2 = float(dq[0]), float(dq[1])
    ddq1, ddq2 = float(ddq[0]), float(ddq[1])

    z = np.array([0.0, 0.0, 1.0])
    g0 = np.array([0.0, -g, 0.0])

    O1 = np.array([0.0, 0.0, 0.0])
    O2 = np.array([L1_2R * np.cos(q1), L1_2R * np.sin(q1), 0.0])
    pc1 = np.array([LC1_2R * np.cos(q1), LC1_2R * np.sin(q1), 0.0])
    pc2 = O2 + np.array([LC2_2R * np.cos(q1 + q2), LC2_2R * np.sin(q1 + q2), 0.0])

    # 正向运动递推
    w1 = z * dq1
    a1_ang = z * ddq1
    w2 = w1 + z * dq2
    a2_ang = a1_ang + z * ddq2 + np.cross(w1, z * dq2)

    r12 = O2 - O1
    aO1 = np.zeros(3)
    aO2 = aO1 + np.cross(a1_ang, r12) + np.cross(w1, np.cross(w1, r12))
    ac1 = aO1 + np.cross(a1_ang, pc1 - O1) + np.cross(w1, np.cross(w1, pc1 - O1))
    ac2 = aO2 + np.cross(a2_ang, pc2 - O2) + np.cross(w2, np.cross(w2, pc2 - O2))

    F1 = M1_2R * (ac1 - g0)
    F2 = M2_2R * (ac2 - g0)
    N1 = I1_2R * a1_ang
    N2 = I2_2R * a2_ang

    # 反向负载递推
    f2 = F2
    n2 = N2 + np.cross(pc2 - O2, F2)
    tau2 = float(z @ n2)

    f1 = F1 + f2
    n1 = N1 + np.cross(pc1 - O1, F1) + n2 + np.cross(O2 - O1, f2)
    tau1 = float(z @ n1)

    return np.array([tau1, tau2], dtype=float)


def _planar_spatial_inertia(m: float, ic: float, lc: float) -> np.ndarray:
    """平面空间向量 [wz, vx, vy] 表达的连杆空间惯量（关节原点处，质心位于 (lc, 0)）。"""
    return np.array(
        [[ic + m * lc * lc, 0.0, m * lc], [0.0, m, 0.0], [m * lc, 0.0, m]],
        dtype=float,
    )


def _planar_spatial_xform(theta: float, dx: float, dy: float = 0.0) -> np.ndarray:
    """父系到子系的平面运动变换矩阵 X（子系原点在父系 (dx, dy)，转角 theta）。"""
    c, s = np.cos(theta), np.sin(theta)
    # 先平移 (dx, dy) 再旋转 theta:
    # v_child_rot = R^T (v_parent + w x (-r) -> v_x_p + w*dy, v_y_p - w*dx? 注意线速度关系: v_child = v_parent + w x r = [vx - wy*... -> [-dy*w, dx*w]] )
    # 对平面向量 [w, vx, vy]: v_O2 = v_O1 + w x r_12 = [vx1 - w*dy, vy1 + w*dx], 再乘 R(theta)^T
    x_trans = np.array([[1.0, 0.0, 0.0], [-dy, 1.0, 0.0], [dx, 0.0, 1.0]], dtype=float)
    r_inv = np.array([[1.0, 0.0, 0.0], [0.0, c, s], [0.0, -s, c]], dtype=float)
    return r_inv @ x_trans


def _planar_crm(v: np.ndarray) -> np.ndarray:
    w, vx, vy = float(v[0]), float(v[1]), float(v[2])
    return np.array([[0.0, 0.0, 0.0], [vy, 0.0, -w], [-vx, w, 0.0]], dtype=float)


def crba_2r_spatial(q: np.ndarray) -> np.ndarray:
    """平面 2R 空间 CRBA 复合刚体质量矩阵计算。"""
    q2 = float(q[1])
    I1_sp = _planar_spatial_inertia(M1_2R, I1_2R, LC1_2R)
    I2_sp = _planar_spatial_inertia(M2_2R, I2_2R, LC2_2R)
    S = np.array([1.0, 0.0, 0.0], dtype=float)
    X2 = _planar_spatial_xform(q2, L1_2R, 0.0)

    Ic2 = I2_sp.copy()
    Ic1 = I1_sp + X2.T @ Ic2 @ X2

    M = np.zeros((2, 2), dtype=float)
    F2 = Ic2 @ S
    M[1, 1] = float(S @ F2)
    F1_from_2 = X2.T @ F2
    M[0, 1] = float(S @ F1_from_2)
    M[1, 0] = M[0, 1]
    M[0, 0] = float(S @ (Ic1 @ S))
    return M


def aba_2r_spatial(
    q: np.ndarray,
    dq: np.ndarray,
    tau: np.ndarray,
    g: float = G_ACC,
    armature: np.ndarray | None = None,
) -> np.ndarray:
    """平面 2R 空间 ABA 三次递推正动力学（支持转子反射惯量 armature = I_r * N^2）。"""
    q1, q2 = float(q[0]), float(q[1])
    dq1, dq2 = float(dq[0]), float(dq[1])
    Ia = np.zeros(2, dtype=float) if armature is None else np.asarray(armature, dtype=float)
    S = np.array([1.0, 0.0, 0.0], dtype=float)

    I1_sp = _planar_spatial_inertia(M1_2R, I1_2R, LC1_2R)
    I2_sp = _planar_spatial_inertia(M2_2R, I2_2R, LC2_2R)

    X1 = _planar_spatial_xform(q1, 0.0, 0.0)
    X2 = _planar_spatial_xform(q2, L1_2R, 0.0)

    # 1. 正向速度与偏置项
    v1 = S * dq1
    c1 = np.zeros(3)
    v2 = X2 @ v1 + S * dq2
    c2 = _planar_crm(v2) @ (S * dq2)

    p1_A = -_planar_crm(v1).T @ (I1_sp @ v1)
    p2_A = -_planar_crm(v2).T @ (I2_sp @ v2)

    # 2. 反向消元
    U2 = I2_sp @ S
    d2 = float(S @ U2) + float(Ia[1])
    u2 = float(tau[1] - S @ p2_A)
    I2_bar = I2_sp - np.outer(U2, U2) / d2
    p2_bar = p2_A + I2_bar @ c2 + U2 * (u2 / d2)

    I1_A = I1_sp + X2.T @ I2_bar @ X2
    p1_A = p1_A + X2.T @ p2_bar

    U1 = I1_A @ S
    d1 = float(S @ U1) + float(Ia[0])
    u1 = float(tau[0] - S @ p1_A)

    # 3. 正向回代（基座虚拟向上加速度 = +g）
    a0 = np.array([0.0, 0.0, g], dtype=float)
    a1_prime = X1 @ a0 + c1
    ddq1 = (u1 - float(U1 @ a1_prime)) / d1
    a1 = a1_prime + S * ddq1

    a2_prime = X2 @ a1 + c2
    ddq2 = (u2 - float(U2 @ a2_prime)) / d2
    return np.array([ddq1, ddq2], dtype=float)


def _planar_chain_crba(
    q: np.ndarray, lengths: list[float], inertias: list[np.ndarray]
) -> np.ndarray:
    """任意深度 n 平面串联臂空间 CRBA 质量矩阵。"""
    n = len(q)
    S = np.array([1.0, 0.0, 0.0], dtype=float)
    X = [
        _planar_spatial_xform(float(q[i]), 0.0 if i == 0 else lengths[i - 1], 0.0)
        for i in range(n)
    ]
    Ic = [mat.copy() for mat in inertias]
    for i in range(n - 1, 0, -1):
        Ic[i - 1] = Ic[i - 1] + X[i].T @ Ic[i] @ X[i]

    M = np.zeros((n, n), dtype=float)
    for i in range(n):
        F = Ic[i] @ S
        M[i, i] = float(S @ F)
        j = i
        while j > 0:
            F = X[j].T @ F
            j -= 1
            M[j, i] = float(S @ F)
            M[i, j] = M[j, i]
    return M


def _planar_chain_rnea(
    q: np.ndarray,
    dq: np.ndarray,
    ddq: np.ndarray,
    lengths: list[float],
    inertias: list[np.ndarray],
    g: float = G_ACC,
    armature: np.ndarray | None = None,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """任意深度 n 平面串联臂空间 RNEA 逆动力学（同时返回各连杆空间速度 v_i）。"""
    n = len(q)
    Ia = np.zeros(n, dtype=float) if armature is None else np.asarray(armature, dtype=float)
    S = np.array([1.0, 0.0, 0.0], dtype=float)
    X = [
        _planar_spatial_xform(float(q[i]), 0.0 if i == 0 else lengths[i - 1], 0.0)
        for i in range(n)
    ]

    v_list: list[np.ndarray] = []
    a_list: list[np.ndarray] = []
    f_list: list[np.ndarray] = []
    a0 = np.array([0.0, 0.0, g], dtype=float)

    for i in range(n):
        v_prev = np.zeros(3) if i == 0 else v_list[i - 1]
        a_prev = a0 if i == 0 else a_list[i - 1]
        vi = X[i] @ v_prev + S * float(dq[i])
        ai = X[i] @ a_prev + S * float(ddq[i]) + _planar_crm(vi) @ (S * float(dq[i]))
        fi = inertias[i] @ ai - _planar_crm(vi).T @ (inertias[i] @ vi)
        v_list.append(vi)
        a_list.append(ai)
        f_list.append(fi)

    tau = np.zeros(n, dtype=float)
    for i in range(n - 1, -1, -1):
        tau[i] = float(S @ f_list[i]) + float(Ia[i] * ddq[i])
        if i > 0:
            f_list[i - 1] = f_list[i - 1] + X[i].T @ f_list[i]
    return tau, v_list


def _planar_chain_aba(
    q: np.ndarray,
    dq: np.ndarray,
    tau: np.ndarray,
    lengths: list[float],
    inertias: list[np.ndarray],
    g: float = G_ACC,
    armature: np.ndarray | None = None,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """任意深度 n 平面串联臂空间 ABA 正动力学（同时返回各关节消元后 Schur 补惯量 I_bar_i）。"""
    n = len(q)
    Ia = np.zeros(n, dtype=float) if armature is None else np.asarray(armature, dtype=float)
    S = np.array([1.0, 0.0, 0.0], dtype=float)
    X = [
        _planar_spatial_xform(float(q[i]), 0.0 if i == 0 else lengths[i - 1], 0.0)
        for i in range(n)
    ]

    v = [np.zeros(3)] * n
    c = [np.zeros(3)] * n
    I_A = [mat.copy() for mat in inertias]
    p_A = [np.zeros(3)] * n

    for i in range(n):
        v_prev = np.zeros(3) if i == 0 else v[i - 1]
        v[i] = X[i] @ v_prev + S * float(dq[i])
        c[i] = _planar_crm(v[i]) @ (S * float(dq[i]))
        p_A[i] = -_planar_crm(v[i]).T @ (inertias[i] @ v[i])

    U = [np.zeros(3)] * n
    d = np.zeros(n, dtype=float)
    u = np.zeros(n, dtype=float)
    I_bar_list = [np.zeros((3, 3))] * n

    for i in range(n - 1, -1, -1):
        U[i] = I_A[i] @ S
        d[i] = float(S @ U[i]) + float(Ia[i])
        u[i] = float(tau[i] - S @ p_A[i])
        I_bar = I_A[i] - np.outer(U[i], U[i]) / d[i]
        I_bar_list[i] = I_bar
        if i > 0:
            p_bar = p_A[i] + I_bar @ c[i] + U[i] * (u[i] / d[i])
            I_A[i - 1] = I_A[i - 1] + X[i].T @ I_bar @ X[i]
            p_A[i - 1] = p_A[i - 1] + X[i].T @ p_bar

    a0 = np.array([0.0, 0.0, g], dtype=float)
    a = [np.zeros(3)] * n
    ddq = np.zeros(n, dtype=float)
    for i in range(n):
        a_prev = a0 if i == 0 else a[i - 1]
        a_prime = X[i] @ a_prev + c[i]
        ddq[i] = (u[i] - float(U[i] @ a_prime)) / d[i]
        a[i] = a_prime + S * ddq[i]

    return ddq, I_bar_list


def test_2r_lagrangian_matrices_and_skew_symmetry() -> None:
    assert np.isclose(A_2R, 0.47, atol=1e-6)
    assert np.isclose(B_2R, 0.1, atol=1e-12)
    assert np.isclose(D_2R, 0.0533333, atol=1e-6)

    M_rt, _, G_rt = lagrangian_matrices_2r(np.array([0.0, np.pi / 2.0]), np.zeros(2))
    assert np.allclose(M_rt, [[0.47, 0.0533333], [0.0533333, 0.0533333]], atol=1e-6)
    assert np.allclose(G_rt, [9.81, 0.0], atol=1e-12)

    # 检验 dM/dt - 2C 反对称性
    rng = np.random.default_rng(seed=9)
    for _ in range(10):
        q = rng.uniform(-np.pi, np.pi, size=2)
        dq = rng.normal(size=2)
        _, C, _ = lagrangian_matrices_2r(q, dq)
        s2, dq2 = np.sin(q[1]), dq[1]
        dM = np.array(
            [[-2.0 * B_2R * s2 * dq2, -B_2R * s2 * dq2], [-B_2R * s2 * dq2, 0.0]]
        )
        skew_mat = dM - 2.0 * C
        assert np.allclose(skew_mat + skew_mat.T, np.zeros((2, 2)), atol=1e-12)


def test_2r_rnea_matches_lagrangian() -> None:
    tau_ex = rnea_2r_vector(np.array([0.0, np.pi / 2.0]), np.zeros(2), np.array([2.0, 0.0]))
    assert np.allclose(tau_ex, [10.75, 0.1066667], atol=1e-6)

    rng = np.random.default_rng(seed=11)
    for _ in range(15):
        q = rng.uniform(-np.pi, np.pi, size=2)
        dq = rng.normal(size=2)
        ddq = rng.normal(size=2)
        M, C, G = lagrangian_matrices_2r(q, dq)
        tau_lag = M @ ddq + C @ dq + G
        tau_rnea = rnea_2r_vector(q, dq, ddq)
        assert np.allclose(tau_rnea, tau_lag, atol=1e-11)


def test_2r_crba_and_aba_match_lagrangian() -> None:
    # 直角无重力算例：锁定惯量 0.47 vs 自由惯量 0.4166667，净力矩 [1, 0] -> ddq = [2.4, -2.4]
    q_rt = np.array([0.0, np.pi / 2.0])
    M_crba = crba_2r_spatial(q_rt)
    assert np.allclose(M_crba, [[0.47, 0.0533333], [0.0533333, 0.0533333]], atol=1e-6)

    schur_i1 = M_crba[0, 0] - M_crba[0, 1] ** 2 / M_crba[1, 1]
    assert np.isclose(schur_i1, 0.4166667, atol=1e-6)

    # 核验 ABA 中间矩阵 I2_bar = diag(0, 1, 0.25) 与 I1_A
    S = np.array([1.0, 0.0, 0.0])
    I1_sp = _planar_spatial_inertia(M1_2R, I1_2R, LC1_2R)
    I2_sp = _planar_spatial_inertia(M2_2R, I2_2R, LC2_2R)
    X2 = _planar_spatial_xform(float(q_rt[1]), L1_2R, 0.0)
    U2 = I2_sp @ S
    d2 = float(S @ U2)
    I2_bar = I2_sp - np.outer(U2, U2) / d2
    I1_A = I1_sp + X2.T @ I2_bar @ X2
    assert np.allclose(I2_bar, np.diag([0.0, 1.0, 0.25]), atol=1e-12)
    assert np.allclose(
        I1_A,
        [[0.4166667, 0.0, 1.0], [0.0, 2.25, 0.0], [1.0, 0.0, 3.0]],
        atol=1e-6,
    )

    ddq_rt = aba_2r_spatial(q_rt, np.zeros(2), np.array([1.0, 0.0]), g=0.0)
    assert np.allclose(ddq_rt, [2.4, -2.4], atol=1e-11)

    # 随机状态 + 重力 全量交叉核对 ABA == M^{-1}(tau - C dq - G)
    rng = np.random.default_rng(seed=23)
    for _ in range(15):
        q = rng.uniform(-np.pi, np.pi, size=2)
        dq = rng.normal(size=2)
        tau = rng.normal(scale=5.0, size=2)
        M, C, G = lagrangian_matrices_2r(q, dq)
        assert np.allclose(crba_2r_spatial(q), M, atol=1e-12)
        ddq_lag = np.linalg.solve(M, tau - C @ dq - G)
        ddq_aba = aba_2r_spatial(q, dq, tau, g=G_ACC)
        assert np.allclose(ddq_aba, ddq_lag, atol=1e-11)


def test_aba_projection_nullspace_armature_and_3r() -> None:
    """校验 ABA 零空间投影 I_bar S = 0 与半正定性、转子反射惯量 armature 等价性、以及深度 3 的 3R 链 CRBA/动能/ABA 一致性。"""
    S = np.array([1.0, 0.0, 0.0], dtype=float)
    rng = np.random.default_rng(seed=41)

    # 1. 2R 链反射惯量 armature (I_a = I_r * N^2) 在 CRBA 与 ABA 间的等价性 (10 组随机状态)
    I_r_2r = np.array([2.0e-4, 1.5e-4])
    N_2r = np.array([50.0, 80.0])
    I_a_2r = I_r_2r * (N_2r**2)  # [0.5, 0.96] kg*m^2
    for _ in range(10):
        q = rng.uniform(-np.pi, np.pi, size=2)
        dq = rng.normal(size=2)
        tau = rng.normal(scale=5.0, size=2)
        M_crba, C, G = lagrangian_matrices_2r(q, dq)
        h = C @ dq + G
        M_eff = crba_2r_spatial(q) + np.diag(I_a_2r)
        assert np.allclose(M_eff, M_crba + np.diag(I_a_2r), atol=1e-12)
        ddq_crba = np.linalg.solve(M_eff, tau - h)
        ddq_aba = aba_2r_spatial(q, dq, tau, g=G_ACC, armature=I_a_2r)
        assert np.allclose(ddq_aba, ddq_crba, atol=1e-11)

    # 2. 深度 3 的 3R 平面链：ABA Schur 补零投影 I_bar_i S_i = 0、半正定性、动能等价性与 ABA == M^-1(tau - h)
    lengths_3r = [0.5, 0.4, 0.3]
    masses_3r = [2.0, 1.2, 0.8]
    lc_3r = [0.25, 0.20, 0.15]
    inertias_3r = [
        _planar_spatial_inertia(m, m * (L**2) / 12.0, lc)
        for m, L, lc in zip(masses_3r, lengths_3r, lc_3r)
    ]
    I_a_3r = np.array([0.5, 0.32, 0.18])

    for _ in range(10):
        q3 = rng.uniform(-np.pi, np.pi, size=3)
        dq3 = rng.normal(size=3)
        tau3 = rng.normal(scale=6.0, size=3)

        M_3r = _planar_chain_crba(q3, lengths_3r, inertias_3r)
        assert np.allclose(M_3r, M_3r.T, atol=1e-12)
        assert np.min(np.linalg.eigvalsh(M_3r)) > 0.0

        # CRBA 动能 0.5 dq^T M dq == 连杆空间动能 0.5 sum(v_i^T I_i v_i)
        h_3r, v_3r = _planar_chain_rnea(q3, dq3, np.zeros(3), lengths_3r, inertias_3r, g=G_ACC)
        ke_crba = 0.5 * float(dq3 @ M_3r @ dq3)
        ke_links = 0.5 * sum(float(vi @ Ii @ vi) for vi, Ii in zip(v_3r, inertias_3r))
        assert np.isclose(ke_crba, ke_links, atol=1e-12)

        # 无 armature 时：ABA Schur 补满足 I_bar_i S_i = 0 与 I_bar_i >= 0，且 ddq == M^-1(tau - h)
        ddq_aba_3r, I_bar_list = _planar_chain_aba(q3, dq3, tau3, lengths_3r, inertias_3r, g=G_ACC)
        for I_bar in I_bar_list:
            assert np.allclose(I_bar, I_bar.T, atol=1e-12)
            assert np.allclose(I_bar @ S, np.zeros(3), atol=1e-12)
            assert np.min(np.linalg.eigvalsh(I_bar)) >= -1e-12
        ddq_crba_3r = np.linalg.solve(M_3r, tau3 - h_3r)
        assert np.allclose(ddq_aba_3r, ddq_crba_3r, atol=1e-11)

        # 含 armature 时：ABA(..., I_a) == (M_crba + diag(I_a))^-1 (tau - h)
        ddq_aba_arm, _ = _planar_chain_aba(
            q3, dq3, tau3, lengths_3r, inertias_3r, g=G_ACC, armature=I_a_3r
        )
        ddq_crba_arm = np.linalg.solve(M_3r + np.diag(I_a_3r), tau3 - h_3r)
        assert np.allclose(ddq_aba_arm, ddq_crba_arm, atol=1e-11)


def test_srbd_and_cmm_two_mass_examples() -> None:
    # 1. 惯量坐标变换: I_B=diag(1,2,3), yaw 90° -> I_W=diag(2,1,3)
    I_B = np.diag([1.0, 2.0, 3.0])
    Rz = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    I_W = Rz @ I_B @ Rz.T
    assert np.allclose(I_W, np.diag([2.0, 1.0, 3.0]), atol=1e-12)

    # 2. 双足 SRBD 小案例: m=10, I_yy=0.5, g=10, F1z=55, F2z=45 -> dwy=-4
    r1 = np.array([0.2, 0.0, -0.3])
    r2 = np.array([-0.2, 0.0, -0.3])
    F1 = np.array([0.0, 0.0, 55.0])
    F2 = np.array([0.0, 0.0, 45.0])
    net_force = F1 + F2 + np.array([0.0, 0.0, -10.0 * 10.0])
    net_torque = np.cross(r1, F1) + np.cross(r2, F2)
    assert np.allclose(net_force, np.zeros(3))
    assert np.isclose(net_torque[1], -2.0, atol=1e-12)
    assert np.isclose(net_torque[1] / 0.5, -4.0, atol=1e-12)

    # 3. 两质量 (3 kg + 1 kg) 三种动力学对照
    M_two = np.array([[4.0, 1.0], [1.0, 1.0]])
    A_G = np.array([[4.0, 1.0]])
    a_full = np.linalg.solve(M_two, np.array([10.0, 4.0]))
    assert np.allclose(a_full, [2.0, 2.0], atol=1e-12)
    a_b_cmm = (10.0 - A_G[0, 1] * a_full[1]) / A_G[0, 0]
    a_srbd_locked = 10.0 / 4.0
    assert np.isclose(a_b_cmm, 2.0, atol=1e-12)
    assert np.isclose(a_srbd_locked, 2.5, atol=1e-12)
