"""四、感知与状态估计（KF/EKF/ESKF/UKF、可观测性、NIS/NEES/Joseph、预积分/因子图/Schur补、去畸变与触地估计、Mahony）数值验证。"""

from __future__ import annotations

import numpy as np


def hat(v: np.ndarray) -> np.ndarray:
    """三维向量反对称算子 [v]_x。"""
    x, y, z = float(v[0]), float(v[1]), float(v[2])
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=float)


def so3_exp(theta: np.ndarray) -> np.ndarray:
    """SO(3) Rodrigues 指数映射 Exp([theta]_x)。"""
    ang = float(np.linalg.norm(theta))
    K = hat(theta)
    if ang < 1e-12:
        return np.eye(3) + K + 0.5 * (K @ K)
    return (
        np.eye(3)
        + (np.sin(ang) / ang) * K
        + ((1.0 - np.cos(ang)) / (ang**2)) * (K @ K)
    )


def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton 四元数乘法 [w, x, y, z]。"""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=float,
    )


def quat_exp(theta: np.ndarray) -> np.ndarray:
    """由三维旋转矢量构造标量在前的修正四元数 [w, x, y, z]。"""
    phi = float(np.linalg.norm(theta))
    if phi < 1e-12:
        q = np.array([1.0, 0.5 * theta[0], 0.5 * theta[1], 0.5 * theta[2]], dtype=float)
        return q / np.linalg.norm(q)
    return np.array(
        [np.cos(0.5 * phi), *(np.sin(0.5 * phi) / phi * theta)],
        dtype=float,
    )


def quat_to_rot(q: np.ndarray) -> np.ndarray:
    """单位四元数 [w, x, y, z] 转旋转矩阵 R_WB。"""
    w, x, y, z = q / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ],
        dtype=float,
    )


def test_kf_gps_imu_five_steps() -> None:
    # 滤波式状态估计.md 第一篇第 8 章: GPS + IMU 一轮 KF
    x_prev = np.array([10.0, 2.0])
    P_prev = np.diag([0.04, 0.09])
    dt, u, z = 0.1, 1.0, 10.35
    F = np.array([[1.0, dt], [0.0, 1.0]])
    B = np.array([0.5 * dt * dt, dt])
    H = np.array([[1.0, 0.0]])
    Q = np.diag([0.0004, 0.01])
    R = np.array([[0.09]])

    x_minus = F @ x_prev + B * u
    FPFt = F @ P_prev @ F.T
    P_minus = FPFt + Q
    assert np.allclose(x_minus, [10.205, 2.100], atol=1e-12)
    assert np.allclose(FPFt, [[0.0409, 0.009], [0.009, 0.09]], atol=1e-12)
    assert np.allclose(P_minus, [[0.0413, 0.009], [0.009, 0.100]], atol=1e-12)

    S = H @ P_minus @ H.T + R
    assert np.isclose(float(S[0, 0]), 0.1313, atol=1e-12)
    K = P_minus @ H.T @ np.linalg.inv(S)
    assert np.allclose(K[:, 0], [0.31454684, 0.06854532], atol=1e-6)

    y = z - float((H @ x_minus)[0])
    assert np.isclose(y, 0.145, atol=1e-12)
    x_post = x_minus + K[:, 0] * y
    assert np.allclose(x_post, [10.25060929, 2.10993907], atol=1e-6)

    I = np.eye(2)
    P_simp = (I - K @ H) @ P_minus
    P_jos = (I - K @ H) @ P_minus @ (I - K @ H).T + K @ R @ K.T
    assert np.allclose(P_simp, [[0.02830922, 0.00616908], [0.00616908, 0.09938309]], atol=1e-6)
    assert np.allclose(P_jos, P_simp, atol=1e-12)

    # 验证第 12 章题一: 当 P_12^- = 0 时 K 的速度分量为零
    P_diag = np.diag([0.04, 0.09])
    K_diag = P_diag @ H.T @ np.linalg.inv(H @ P_diag @ H.T + R)
    assert np.isclose(float(K_diag[1, 0]), 0.0, atol=1e-12)


def test_ekf_5state_prediction_and_jacobians() -> None:
    dt = 0.10
    x = np.array([1.0, 2.0, 0.10, 1.0, 0.01])
    u = np.array([0.20, 0.030])

    def f_mid(xv: np.ndarray, uv: np.ndarray) -> np.ndarray:
        px, py, psi, v, bd = xv
        dv, dpsi = uv
        delta = dpsi - bd * dt
        v_bar = v + 0.5 * dv
        psi_bar = psi + 0.5 * delta
        return np.array(
            [
                px + v_bar * np.cos(psi_bar) * dt,
                py + v_bar * np.sin(psi_bar) * dt,
                psi + delta,
                v + dv,
                bd,
            ],
            dtype=float,
        )

    x_pred = f_mid(x, u)
    assert np.allclose(x_pred, [1.1092796, 2.0125673, 0.129, 1.20, 0.01], atol=1e-5)

    # 解析 F, G 与中心有限差分对比
    delta = u[1] - x[4] * dt
    v_bar = x[3] + 0.5 * u[0]
    psi_bar = x[2] + 0.5 * delta
    s, c = np.sin(psi_bar), np.cos(psi_bar)

    F_ana = np.array(
        [
            [1.0, 0.0, -v_bar * s * dt, c * dt, 0.5 * v_bar * s * dt * dt],
            [0.0, 1.0, v_bar * c * dt, s * dt, -0.5 * v_bar * c * dt * dt],
            [0.0, 0.0, 1.0, 0.0, -dt],
            [0.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 1.0],
        ]
    )
    G_ana = np.array(
        [
            [0.5 * c * dt, -0.5 * v_bar * s * dt],
            [0.5 * s * dt, 0.5 * v_bar * c * dt],
            [0.0, 1.0],
            [1.0, 0.0],
            [0.0, 0.0],
        ]
    )

    eps = 1e-7
    F_num = np.zeros((5, 5))
    for i in range(5):
        dx = np.zeros(5)
        dx[i] = eps
        F_num[:, i] = (f_mid(x + dx, u) - f_mid(x - dx, u)) / (2.0 * eps)
    G_num = np.zeros((5, 2))
    for j in range(2):
        du = np.zeros(2)
        du[j] = eps
        G_num[:, j] = (f_mid(x, u + du) - f_mid(x, u - du)) / (2.0 * eps)

    assert np.allclose(F_num, F_ana, atol=1e-7)
    assert np.allclose(G_num, G_ana, atol=1e-7)

    # 一维增大 P^- 对观测权重的影响 (8.3 节)
    p_minus, z_gnss, R_val = 10.9, 10.0, 0.09
    k1 = 0.04 / (0.04 + R_val)
    k2 = 0.36 / (0.36 + R_val)
    assert np.isclose(p_minus + k1 * (z_gnss - p_minus), 10.6230769, atol=1e-5)
    assert np.isclose(p_minus + k2 * (z_gnss - p_minus), 10.18, atol=1e-12)


def test_ekf_5state_full_numeric_update() -> None:
    """校验 5 维二维定位 EKF 从预测到 Joseph 量测更新的完整数值算例（对应第 8.2 节）。"""
    dt = 0.10
    x_prev = np.array([1.0, 2.0, 0.10, 1.0, 0.01])
    u = np.array([0.20, 0.030])

    delta = u[1] - x_prev[4] * dt
    v_bar = x_prev[3] + 0.5 * u[0]
    psi_bar = x_prev[2] + 0.5 * delta
    s, c = np.sin(psi_bar), np.cos(psi_bar)

    x_minus = np.array(
        [
            x_prev[0] + v_bar * c * dt,
            x_prev[1] + v_bar * s * dt,
            x_prev[2] + delta,
            x_prev[3] + u[0],
            x_prev[4],
        ],
        dtype=float,
    )
    F = np.array(
        [
            [1.0, 0.0, -v_bar * s * dt, c * dt, 0.5 * v_bar * s * dt * dt],
            [0.0, 1.0, v_bar * c * dt, s * dt, -0.5 * v_bar * c * dt * dt],
            [0.0, 0.0, 1.0, 0.0, -dt],
            [0.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    G = np.array(
        [
            [0.5 * c * dt, -0.5 * v_bar * s * dt],
            [0.5 * s * dt, 0.5 * v_bar * c * dt],
            [0.0, 1.0],
            [1.0, 0.0],
            [0.0, 0.0],
        ],
        dtype=float,
    )

    P_prev = np.diag([0.04, 0.04, 0.01, 0.04, 0.0004])
    N = np.diag([0.01, 0.0004])
    Q_drift = np.diag([0.0, 0.0, 0.0, 0.0, 1e-5])
    Q = G @ N @ G.T + Q_drift
    P_minus = F @ P_prev @ F.T + Q

    z = np.array([1.18, 2.06])
    H = np.array([[1.0, 0.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0, 0.0]])
    R = np.diag([0.09, 0.09])

    y = z - H @ x_minus
    S = H @ P_minus @ H.T + R
    K = P_minus @ H.T @ np.linalg.inv(S)
    x_post = x_minus + K @ y
    I5 = np.eye(5)
    P_jos = (I5 - K @ H) @ P_minus @ (I5 - K @ H).T + K @ R @ K.T
    P_simp = (I5 - K @ H) @ P_minus

    assert np.allclose(x_minus, [1.10927972, 2.01256750, 0.129, 1.2, 0.01], atol=1e-6)
    assert np.allclose(y, [0.07072028, 0.04743250], atol=1e-6)
    assert np.allclose(S, [[0.13042105, 0.00003437], [0.00003437, 0.13012617]], atol=1e-6)
    # 仅测量位置 (px, py)，但 K 的第 3/4/5 行因 P_minus 互协方差而均非零
    assert np.allclose(
        K,
        [
            [0.30992729, 0.00018225],
            [0.00018225, 0.30836354],
            [-0.00098533, 0.00856788],
            [0.03427667, 0.00394192],
            [0.00000193, -0.00001680],
        ],
        atol=1e-6,
    )
    assert np.allclose(x_post, [1.13120651, 2.02720684, 0.12933671, 1.20261103, 0.00999934], atol=1e-6)
    assert np.all(np.diag(P_jos) <= np.diag(P_minus))
    assert np.allclose(P_jos, P_jos.T, atol=1e-12)
    assert np.allclose(P_jos, P_simp, atol=1e-12)
    assert np.min(np.linalg.eigvalsh(P_jos)) > 0.0
    nis = float(y.T @ np.linalg.inv(S) @ y)
    assert np.isclose(nis, 0.05562390, atol=1e-6)


def test_observability_matrices() -> None:
    dt, v = 0.1, 2.0
    # 1. [p, v]
    F2 = np.array([[1.0, dt], [0.0, 1.0]])
    H2 = np.array([[1.0, 0.0]])
    O2 = np.vstack([H2, H2 @ F2])
    assert np.isclose(np.linalg.det(O2), dt, atol=1e-12)

    # 2. [p_y, psi, b_d]
    F3 = np.array([[1.0, v * dt, 0.0], [0.0, 1.0, -dt], [0.0, 0.0, 1.0]])
    H3 = np.array([[1.0, 0.0, 0.0]])
    O3 = np.vstack([H3, H3 @ F3, H3 @ F3 @ F3])
    assert np.allclose(O3[2], [1.0, 2.0 * v * dt, -v * dt * dt], atol=1e-12)
    assert np.isclose(np.linalg.det(O3), -(v**2) * (dt**3), atol=1e-12)

    # 静止时 v=0 -> 不可观
    F3_stop = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, -dt], [0.0, 0.0, 1.0]])
    O3_stop = np.vstack([H3, H3 @ F3_stop, H3 @ F3_stop @ F3_stop])
    assert np.linalg.matrix_rank(O3_stop) == 1

    # 3. 静止 [psi, b_d] 配独立航向观测
    F_yaw = np.array([[1.0, -dt], [0.0, 1.0]])
    O_yaw = np.vstack([H2, H2 @ F_yaw])
    assert np.isclose(np.linalg.det(O_yaw), -dt, atol=1e-12)


def test_joseph_vs_simplified_and_nees_nis() -> None:
    P_m, R_m, K_sub = 0.25, 0.09, 0.4
    P_simp = (1.0 - K_sub) * P_m
    P_jos = (1.0 - K_sub) ** 2 * P_m + (K_sub**2) * R_m
    assert np.isclose(P_simp, 0.15, atol=1e-12)
    assert np.isclose(P_jos, 0.1044, atol=1e-12)

    K_opt = P_m / (P_m + R_m)
    P_opt = (1.0 - K_opt) * P_m
    assert np.isclose(K_opt, 0.25 / 0.34, atol=1e-12)
    assert np.isclose(P_opt, 0.0225 / 0.34, atol=1e-12)

    # NEES & NIS 示例
    assert np.isclose((2.0**2) / (0.1**2), 400.0)
    assert np.isclose(((-0.4) ** 2) / 0.04, 4.0)
    assert np.isclose(((-0.9) ** 2) / 0.13, 6.23076923, atol=1e-6)

    # 航向跨 +-180 度包裹: -179 - 179 = +2 deg
    d_psi = np.deg2rad(-179.0 - 179.0)
    wrapped = np.arctan2(np.sin(d_psi), np.cos(d_psi))
    assert np.isclose(np.rad2deg(wrapped), 2.0, atol=1e-10)


def test_eskf_error_dynamics_and_injection() -> None:
    # 1. 绕 Z 轴 30 deg 注入 -1.6 deg -> 28.4 deg
    q_nom = quat_exp(np.array([0.0, 0.0, np.deg2rad(30.0)]))
    dq_inj = quat_exp(np.array([0.0, 0.0, np.deg2rad(-1.6)]))
    q_plus = quat_mul(q_nom, dq_inj)
    R_plus = quat_to_rot(q_plus)
    yaw_plus = np.arctan2(R_plus[1, 0], R_plus[0, 0])
    assert np.isclose(np.rad2deg(yaw_plus), 28.4, atol=1e-10)

    # 2. 连续误差动力学线性化校验: dv_tilde_dot = -R[a_hat]_x dtheta - R db_a, dtheta_dot = -[w_hat]_x dtheta - db_g
    q0 = quat_exp(np.array([0.2, -0.15, 0.4]))
    R0 = quat_to_rot(q0)
    a_m = np.array([0.6, -0.4, 9.9])
    w_m = np.array([0.25, -0.15, 0.40])
    ba0 = np.array([0.05, -0.02, 0.03])
    bg0 = np.array([-0.01, 0.02, -0.015])
    a_hat = a_m - ba0
    w_hat = w_m - bg0

    # 加小扰动 (dtheta, dba, dbg) 推进极短时间 dt 核对连续误差动力学一阶导数
    dtheta = np.array([1e-6, -2e-6, 1.5e-6])
    dba = np.array([-1e-6, 0.5e-6, 2e-6])
    dbg = np.array([0.8e-6, -1.2e-6, 0.6e-6])

    dt_tiny = 1e-7
    R_true0 = R0 @ so3_exp(dtheta)
    a_true = a_m - (ba0 + dba)
    w_true = w_m - (bg0 + dbg)

    # 速度误差导数比较 (重力 g 抵消)
    dv_dot_nl = (R_true0 @ a_true) - (R0 @ a_hat)
    dv_dot_lin = -R0 @ hat(a_hat) @ dtheta - R0 @ dba
    assert np.allclose(dv_dot_nl, dv_dot_lin, atol=1e-10)

    # 姿态误差在 dt_tiny 后的右乘演化比较: R_nom(dt) = R0 Exp(w_hat*dt), R_true(dt) = R_true0 Exp(w_true*dt)
    R_nom_1 = R0 @ so3_exp(w_hat * dt_tiny)
    R_true_1 = R_true0 @ so3_exp(w_true * dt_tiny)
    dR_1 = R_nom_1.T @ R_true_1
    dtheta_1 = np.array([dR_1[2, 1] - dR_1[1, 2], dR_1[0, 2] - dR_1[2, 0], dR_1[1, 0] - dR_1[0, 1]]) * 0.5
    dtheta_dot_nl = (dtheta_1 - dtheta) / dt_tiny
    dtheta_dot_lin = -hat(w_hat) @ dtheta - dbg
    assert np.allclose(dtheta_dot_nl, dtheta_dot_lin, atol=1e-9)

    # 3. 验证姿态重置 Jacobian Gamma = diag(I, I, I - 0.5 [dtheta]_x, I, I) 保持半正定对称性，并核对右雅可比有限差分
    dth_est = np.array([0.04, -0.02, 0.03])
    Gamma = np.eye(15)
    Gamma[6:9, 6:9] = np.eye(3) - 0.5 * hat(dth_est)
    P_upd = np.diag(np.linspace(0.01, 0.15, 15))
    P_reset = Gamma @ P_upd @ Gamma.T
    assert np.allclose(P_reset, P_reset.T, atol=1e-12)
    assert np.min(np.linalg.eigvalsh(P_reset)) > 0.0

    def _so3_log(R: np.ndarray) -> np.ndarray:
        tr = float(np.clip(0.5 * (np.trace(R) - 1.0), -1.0, 1.0))
        theta_n = float(np.arccos(tr))
        vee = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=float)
        if theta_n < 1e-12:
            return 0.5 * vee
        return (theta_n / (2.0 * np.sin(theta_n))) * vee

    ang_d = float(np.linalg.norm(dth_est))
    K_d = hat(dth_est)
    Jr_exact = (
        np.eye(3)
        - ((1.0 - np.cos(ang_d)) / (ang_d**2)) * K_d
        + ((ang_d - np.sin(ang_d)) / (ang_d**3)) * (K_d @ K_d)
    )
    eps_r = 1e-7
    J_fd = np.zeros((3, 3), dtype=float)
    R_inv = so3_exp(-dth_est)
    for j in range(3):
        ej = np.zeros(3)
        ej[j] = eps_r
        vp = _so3_log(R_inv @ so3_exp(dth_est + ej))
        vm = _so3_log(R_inv @ so3_exp(dth_est - ej))
        J_fd[:, j] = (vp - vm) / (2.0 * eps_r)
    assert np.allclose(J_fd, Jr_exact, atol=1e-6)
    assert np.allclose(J_fd, Gamma[6:9, 6:9], atol=(ang_d**2))

    # 4. 显式校验 Gamma_theta = I_3 - 0.5 [dtheta_hat]_x 中 -0.5 [dtheta_hat]_x 项的 BCH 来源:
    #    Log(Exp(dth_hat)^-1 Exp(dth_true))^vee = (I_3 - 0.5 [dth_hat]_x)(dth_true - dth_hat) + O(||dth||^2)
    u_hat = np.array([0.4, -0.2, 0.3])
    u_true = np.array([0.43, -0.24, 0.32])
    errs_gamma, errs_eye, scales = [], [], [0.2, 0.1, 0.05]
    for sc in scales:
        dth_h = sc * u_hat
        dth_t = sc * u_true
        delta = dth_t - dth_h
        dth_plus = _so3_log(so3_exp(-dth_h) @ so3_exp(dth_t))
        gamma_th = np.eye(3) - 0.5 * hat(dth_h)
        errs_gamma.append(float(np.linalg.norm(dth_plus - gamma_th @ delta)))
        errs_eye.append(float(np.linalg.norm(dth_plus - delta)))
    # 含 -0.5 [dth_hat]_x 时余项远小于 ||dth||^2（实际上为 O(||dth||^3)），且显著优于忽略该项的 I_3
    for sc, eg, ee in zip(scales, errs_gamma, errs_eye):
        assert eg < 0.05 * (sc**2)
        assert eg < 0.1 * ee
    assert errs_gamma[2] / errs_gamma[1] < 0.25

    # 5. 验证 §4 数值算例: dtheta_hat = [0, 0, 0.1]^T, P_upd_theta = diag(0.04, 0.01, 0.01)
    dth_ex = np.array([0.0, 0.0, 0.1])
    Gamma_ex = np.eye(3) - 0.5 * hat(dth_ex)
    P_upd_ex = np.diag([0.04, 0.01, 0.01])
    P_reset_ex = Gamma_ex @ P_upd_ex @ Gamma_ex.T
    assert np.allclose(
        P_reset_ex,
        [[0.040025, -0.0015, 0.0], [-0.0015, 0.0101, 0.0], [0.0, 0.0, 0.01]],
        atol=1e-12,
    )
    ang_ex = float(np.linalg.norm(dth_ex))
    K_ex = hat(dth_ex)
    Jr_ex = (
        np.eye(3)
        - ((1.0 - np.cos(ang_ex)) / (ang_ex**2)) * K_ex
        + ((ang_ex - np.sin(ang_ex)) / (ang_ex**3)) * (K_ex @ K_ex)
    )
    assert np.isclose(Jr_ex[0, 0], 0.998334, atol=1e-6)

    # 6. 验证 IEKF 式 (9) 与 MAP 目标 (0.5 ||x (-) x^-||_{P^-1}^2 + 0.5 ||z - h(x)||_{R^-1}^2) 高斯-牛顿极小化等价性
    #    15 维状态中非线性测距观测量 h(x) = ||p + R(q) l_b - p_anchor|| (含姿态杆臂耦合) 与纯测距对照
    rng_iekf = np.random.default_rng(seed=37)
    p_minus = np.array([0.8, 0.3, 0.2])
    v_minus = np.array([0.1, -0.2, 0.0])
    q_minus = quat_exp(np.array([0.05, -0.04, 0.12]))
    ba_minus = np.zeros(3)
    bg_minus = np.zeros(3)

    # 构造带交叉协方差的 15x15 正定先验协方差 P_prior
    A_tmp = rng_iekf.normal(scale=0.05, size=(15, 15))
    P_prior = A_tmp @ A_tmp.T + np.diag([0.36] * 3 + [0.04] * 3 + [0.04] * 3 + [0.01] * 6)
    P_prior_inv = np.linalg.inv(P_prior)

    p_anchor = np.array([2.5, 1.8, -0.4])
    l_body = np.array([0.25, -0.10, 0.05])
    R_meas = np.array([[0.01]])
    R_meas_inv = np.linalg.inv(R_meas)
    z_range = np.array([2.15])

    def boxplus(state: tuple[np.ndarray, ...], dx: np.ndarray):
        p, v, q, ba, bg = state
        return (
            p + dx[0:3],
            v + dx[3:6],
            quat_mul(q, quat_exp(dx[6:9])),
            ba + dx[9:12],
            bg + dx[12:15],
        )

    def boxminus(state: tuple[np.ndarray, ...], ref: tuple[np.ndarray, ...]) -> np.ndarray:
        p, v, q, ba, bg = state
        pr, vr, qr, bar, bgr = ref
        dR = quat_to_rot(qr).T @ quat_to_rot(q)
        return np.concatenate([p - pr, v - vr, _so3_log(dR), ba - bar, bg - bgr])

    def h_range_and_jac(state: tuple[np.ndarray, ...]) -> tuple[np.ndarray, np.ndarray]:
        p, _, q, _, _ = state
        R_wb = quat_to_rot(q)
        diff = p + R_wb @ l_body - p_anchor
        dist = float(np.linalg.norm(diff))
        u_dir = diff / dist
        H_delta = np.zeros((1, 15))
        H_delta[0, 0:3] = u_dir
        # 右扰动 R(q) Exp(dth) l_b ≈ R(q)(I + [dth]_x) l_b = R(q) l_b - R(q)[l_b]_x dth
        H_delta[0, 6:9] = -u_dir @ R_wb @ hat(l_body)
        return np.array([dist]), H_delta

    def map_cost(state: tuple[np.ndarray, ...], x_ref: tuple[np.ndarray, ...]) -> float:
        e_p = boxminus(state, x_ref)
        r_m = z_range - h_range_and_jac(state)[0]
        return 0.5 * float(e_p @ P_prior_inv @ e_p) + 0.5 * float(r_m @ R_meas_inv @ r_m)

    x_ref = (p_minus, v_minus, q_minus, ba_minus, bg_minus)
    x_iekf = x_ref
    for _ in range(2):
        h_k, H_k = h_range_and_jac(x_iekf)
        r_k = z_range - h_k
        dx_prior = boxminus(x_iekf, x_ref)
        # 式 (9) 信息形式
        H_info = P_prior_inv + H_k.T @ R_meas_inv @ H_k
        b_info = H_k.T @ R_meas_inv @ r_k - P_prior_inv @ dx_prior
        dx_eq9 = np.linalg.solve(H_info, b_info)
        # 等价卡尔曼增益形式: K(r_k + H_k dx_prior) - dx_prior
        K_k = P_prior @ H_k.T @ np.linalg.inv(H_k @ P_prior @ H_k.T + R_meas)
        dx_kalman = K_k @ (r_k + H_k @ dx_prior) - dx_prior
        assert np.allclose(dx_eq9, dx_kalman, atol=1e-11)
        x_iekf = boxplus(x_iekf, dx_eq9)

    # 独立 Gauss-Newton 最小化 MAP 目标 J_MAP(x)（运行 10 轮至收敛，并对比 2 轮 GN 与 2 轮 IEKF）
    x_gn = x_ref
    x_gn_2 = None
    for it in range(10):
        h_k, H_k = h_range_and_jac(x_gn)
        r_k = z_range - h_k
        dx_prior = boxminus(x_gn, x_ref)
        dth_pr = dx_prior[6:9]
        ang_pr = float(np.linalg.norm(dth_pr))
        J_prior_mat = np.eye(15)
        if ang_pr > 1e-12:
            Kp = hat(dth_pr)
            J_prior_mat[6:9, 6:9] = (
                np.eye(3)
                + 0.5 * Kp
                + (1.0 / (ang_pr**2) - (1.0 + np.cos(ang_pr)) / (2.0 * ang_pr * np.sin(ang_pr))) * (Kp @ Kp)
            )
        H_gn = J_prior_mat.T @ P_prior_inv @ J_prior_mat + H_k.T @ R_meas_inv @ H_k
        g_gn = J_prior_mat.T @ P_prior_inv @ dx_prior - H_k.T @ R_meas_inv @ r_k
        x_gn = boxplus(x_gn, np.linalg.solve(H_gn, -g_gn))
        if it == 1:
            x_gn_2 = x_gn

    assert np.allclose(boxminus(x_iekf, x_gn_2), np.zeros(15), atol=1e-4)
    assert np.allclose(boxminus(x_iekf, x_gn), np.zeros(15), atol=1e-4)
    assert map_cost(x_iekf, x_ref) < map_cost(boxplus(x_ref, np.linalg.solve(P_prior_inv + h_range_and_jac(x_ref)[1].T @ R_meas_inv @ h_range_and_jac(x_ref)[1], h_range_and_jac(x_ref)[1].T @ R_meas_inv @ (z_range - h_range_and_jac(x_ref)[0]))), x_ref)

    # 纯位置测距 (l_body = 0, 分块先验无 p-theta 交叉) 时 IEKF 式 (9) 2 轮与 GN 2 轮精确严格一致 (< 1e-12)
    P_p_only = np.diag([0.36, 0.25, 0.16])
    P_p_inv = np.linalg.inv(P_p_only)
    p_iekf_2, p_gn_2 = p_minus.copy(), p_minus.copy()
    for _ in range(2):
        for state_vec, is_gn in [(p_iekf_2, False), (p_gn_2, True)]:
            diff = state_vec - p_anchor
            dist = float(np.linalg.norm(diff))
            H_p = (diff / dist)[None, :]
            r_p = z_range - np.array([dist])
            dp_pr = state_vec - p_minus
            step = np.linalg.solve(P_p_inv + H_p.T @ R_meas_inv @ H_p, H_p.T @ R_meas_inv @ r_p - P_p_inv @ dp_pr)
            if is_gn:
                p_gn_2 += step
            else:
                p_iekf_2 += step
    assert np.allclose(p_iekf_2, p_gn_2, atol=1e-12)


def test_ukf_vs_ekf_polar_to_cartesian() -> None:
    # 极坐标转直角坐标非线性变换: r ~ N(2.0, 0.05^2), theta ~ N(pi/2, 0.25^2)
    x_mean = np.array([2.0, np.pi / 2.0])
    sig_r, sig_th = 0.05, 0.25
    P_x = np.diag([sig_r**2, sig_th**2])

    h = lambda polar: np.array([polar[0] * np.cos(polar[1]), polar[0] * np.sin(polar[1])])

    # 1. 精确解析均值: E[r*cos(th)] = 0, E[r*sin(th)] = r0 * exp(-sig_th^2 / 2)
    exact_mean_y = 2.0 * np.exp(-0.5 * sig_th**2)
    assert np.isclose(exact_mean_y, 1.93846559, atol=1e-6)

    # 2. EKF 一阶预测均值直接等于 h(x_mean) = [0, 2.0]
    ekf_mean = h(x_mean)
    assert np.allclose(ekf_mean, [0.0, 2.0], atol=1e-12)
    ekf_err = abs(ekf_mean[1] - exact_mean_y)

    # 3. 缩放无迹变换 UKF (alpha=0.5, beta=2.0, kappa=0 -> lambda = 0.25*2 - 2 = -1.5, n+lam = 0.5)
    n = 2
    alpha, beta, kappa = 0.5, 2.0, 0.0
    lam = alpha**2 * (n + kappa) - n
    scale = np.sqrt(n + lam)
    L_sqrt = np.linalg.cholesky(P_x)

    pts = [x_mean]
    for i in range(n):
        pts.append(x_mean + scale * L_sqrt[:, i])
        pts.append(x_mean - scale * L_sqrt[:, i])

    Wm = np.full(2 * n + 1, 0.5 / (n + lam))
    Wc = np.full(2 * n + 1, 0.5 / (n + lam))
    Wm[0] = lam / (n + lam)
    Wc[0] = Wm[0] + (1.0 - alpha**2 + beta)

    y_pts = np.array([h(pt) for pt in pts])
    ukf_mean = np.sum(Wm[:, None] * y_pts, axis=0)
    P_ukf = np.zeros((2, 2))
    for w, yp in zip(Wc, y_pts):
        d = yp - ukf_mean
        P_ukf += w * np.outer(d, d)

    ukf_err = abs(ukf_mean[1] - exact_mean_y)
    assert np.isclose(ukf_mean[0], 0.0, atol=1e-12)
    assert ukf_err < 0.001 and ukf_err < 0.05 * ekf_err
    assert np.allclose(ukf_mean, [0.0, 1.93766259], atol=1e-6)
    assert np.allclose(P_ukf, [[0.24740666, 0.0], [0.0, 0.01124339]], atol=1e-6)


def test_preintegration_and_factor_graph_1d() -> None:
    # 1. 三状态一维因子图算例: x0=0, odom1=1, odom2=1, map=2.4 -> x1=17/15, x2=34/15
    H_fg = np.array([[2.0, -1.0], [-1.0, 2.0]])
    b_fg = np.array([0.0, 3.4])
    x_sol = np.linalg.solve(H_fg, b_fg)
    assert np.allclose(x_sol, [17.0 / 15.0, 34.0 / 15.0], atol=1e-12)
    assert np.allclose(x_sol, [1.13333333, 2.26666667], atol=1e-6)

    # 2. 三维 IMU 预积分与起始局部系无关性校验
    rng = np.random.default_rng(seed=7)
    g_w = np.array([0.0, 0.0, -9.81])
    dt_imu = 0.005
    N_steps = 40
    total_dt = N_steps * dt_imu
    a_seq = rng.normal(loc=[0.4, -0.2, 9.81], scale=0.8, size=(N_steps, 3))
    w_seq = rng.normal(loc=[0.1, -0.05, 0.3], scale=0.1, size=(N_steps, 3))

    def integrate_full(Ri: np.ndarray, vi: np.ndarray, pi: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        R, v, p = Ri.copy(), vi.copy(), pi.copy()
        for ak, wk in zip(a_seq, w_seq):
            acc_w = R @ ak + g_w
            p = p + v * dt_imu + 0.5 * acc_w * (dt_imu**2)
            v = v + acc_w * dt_imu
            R = R @ so3_exp(wk * dt_imu)
        return R, v, p

    # 预积分量仅依赖 IMU 序列，完全不依赖 Ri, vi, pi
    dR, dv, dp = np.eye(3), np.zeros(3), np.zeros(3)
    for ak, wk in zip(a_seq, w_seq):
        dp = dp + dv * dt_imu + 0.5 * (dR @ ak) * (dt_imu**2)
        dv = dv + (dR @ ak) * dt_imu
        dR = dR @ so3_exp(wk * dt_imu)

    for _ in range(3):
        Ri = so3_exp(rng.normal(scale=0.8, size=3))
        vi = rng.normal(scale=2.0, size=3)
        pi = rng.normal(scale=5.0, size=3)
        Rj_full, vj_full, pj_full = integrate_full(Ri, vi, pi)
        Rj_pre = Ri @ dR
        vj_pre = vi + g_w * total_dt + Ri @ dv
        pj_pre = pi + vi * total_dt + 0.5 * g_w * (total_dt**2) + Ri @ dp
        assert np.allclose(Rj_full, Rj_pre, atol=1e-12)
        assert np.allclose(vj_full, vj_pre, atol=1e-12)
        assert np.allclose(pj_full, pj_pre, atol=1e-12)


def test_schur_complement_and_loop_closure() -> None:
    # 1. x0 ~ N(0, 0.01), x1 - x0 = 1 (var=0.04) -> Schur 补给出 x1 ~ N(1, 0.05), H_prior = 20
    H = np.array([[100.0 + 25.0, -25.0], [-25.0, 25.0]])
    b = np.array([-25.0, 25.0])
    Hmm_inv = 1.0 / H[0, 0]
    H_prior = H[1, 1] - H[1, 0] * Hmm_inv * H[0, 1]
    b_prior = b[1] - H[1, 0] * Hmm_inv * b[0]
    assert np.isclose(H_prior, 20.0, atol=1e-12)
    assert np.isclose(1.0 / H_prior, 0.05, atol=1e-12)
    assert np.isclose(b_prior / H_prior, 1.0, atol=1e-12)

    # 1. 验证式 (2) 联合高斯边际协方差恒等式 (H_prior)^-1 == (H^-1)_rr 与信息单调性 H_prior <= H_rr
    H_inv = np.linalg.inv(H)
    assert np.isclose(1.0 / H_prior, H_inv[1, 1], atol=1e-12)
    assert H[1, 1] - H_prior >= -1e-12

    # 2. 一维闭环算例: x0=0 固定, x1-x0=1, x2-x1=1, 回环 x2-x0=1.7 -> x1=0.9, x2=1.8
    H_loop = np.array([[2.0, -1.0], [-1.0, 2.0]])
    b_loop = np.array([0.0, 2.7])
    x_loop = np.linalg.solve(H_loop, b_loop)
    assert np.allclose(x_loop, [0.9, 1.8], atol=1e-12)

    # 3. 最小 2-位姿 + 1-路标 2D 玩具系统 FEJ 零空间一致性检验（全局平移 + 全局偏航不可观）
    #    状态 x = [px0, py0, th0, px1, py1, th1, lx, ly]^T (8 维)
    def rot2d(th: float) -> np.ndarray:
        c, s = np.cos(th), np.sin(th)
        return np.array([[c, -s], [s, c]], dtype=float)

    def residuals_2d(x: np.ndarray, z_odom: np.ndarray, z_obs0: np.ndarray, z_obs1: np.ndarray):
        p0, th0 = x[0:2], float(x[2])
        p1, th1 = x[3:5], float(x[5])
        lm = x[6:8]
        r_odom = np.concatenate([rot2d(th0).T @ (p1 - p0) - z_odom[:2], [th1 - th0 - z_odom[2]]])
        r_obs0 = rot2d(th0).T @ (lm - p0) - z_obs0
        r_obs1 = rot2d(th1).T @ (lm - p1) - z_obs1
        return r_odom, r_obs0, r_obs1

    def fd_jac(fn, x: np.ndarray) -> np.ndarray:
        eps_j = 1e-7
        y0 = fn(x)
        J = np.zeros((len(y0), len(x)), dtype=float)
        for col in range(len(x)):
            dx = np.zeros_like(x)
            dx[col] = eps_j
            J[:, col] = (fn(x + dx) - fn(x - dx)) / (2.0 * eps_j)
        return J

    x_lin = np.array([0.2, -0.1, 0.15, 1.4, 0.5, 0.40, 2.2, 1.1], dtype=float)
    z_odom = np.concatenate([rot2d(x_lin[2]).T @ (x_lin[3:5] - x_lin[0:2]), [x_lin[5] - x_lin[2]]])
    z_obs0 = rot2d(x_lin[2]).T @ (x_lin[6:8] - x_lin[0:2])
    z_obs1 = rot2d(x_lin[5]).T @ (x_lin[6:8] - x_lin[3:5])

    J_old = np.vstack([
        fd_jac(lambda xv: residuals_2d(xv, z_odom, z_obs0, z_obs1)[0], x_lin),
        fd_jac(lambda xv: residuals_2d(xv, z_odom, z_obs0, z_obs1)[1], x_lin),
    ])
    J_new_fej = fd_jac(lambda xv: residuals_2d(xv, z_odom, z_obs0, z_obs1)[2], x_lin)
    H_old = J_old.T @ J_old

    # 状态漂移至 x_now != x_lin（例如优化迭代使位姿与路标整体/相对偏移）
    x_now = x_lin + np.array([0.15, -0.25, 0.08, 0.35, 0.10, -0.05, -0.20, 0.30])
    J_new_nofej = fd_jac(lambda xv: residuals_2d(xv, z_odom, z_obs0, z_obs1)[2], x_now)

    H_fej = H_old + J_new_fej.T @ J_new_fej
    H_no_fej = H_old + J_new_nofej.T @ J_new_nofej

    evals_fej = np.linalg.eigvalsh(H_fej)
    evals_no_fej = np.linalg.eigvalsh(H_no_fej)
    # 开启 FEJ 保持完整 3 维不可观零空间 (tx, ty, yaw -> 前 3 个特征值 < 1e-12)
    assert np.min(evals_fej) < 1e-12
    assert np.all(evals_fej[:3] < 1e-12)
    assert evals_fej[3] > 1e-2
    # 关闭 FEJ 时前两个全局平移仍是零空间，但第 3 个全局偏航模式泄漏出显著非零特征值
    assert evals_no_fej[2] > 1e-3


def test_lidar_deskew_and_quadruped_contact() -> None:
    # 1. MID360 偏移时间与去畸变
    offset_ns = 45_000_000
    assert np.isclose(offset_ns * 1e-9, 0.045, atol=1e-12)

    # 转弯角速度 1 rad/s，时差 20ms，在 10m 处横向错位 ~0.2m
    omega_z, dt_skew, dist = 1.0, 0.02, 10.0
    lat_err = dist * np.sin(omega_z * dt_skew)
    assert np.isclose(lat_err, 0.20, atol=1e-3)

    # 刚体去畸变: 真实墙面世界坐标 p_w = [10, 0, 0]^T, 外参 T_BL = I
    # t_i 时机身朝前偏转 0.1 rad, t_e 时机身偏转 0.3 rad 且向前走 0.5m
    p_wall_w = np.array([10.0, 0.0, 0.0])
    T_ti = np.eye(4)
    T_ti[:3, :3] = so3_exp(np.array([0.0, 0.0, 0.1]))
    T_te = np.eye(4)
    T_te[:3, :3] = so3_exp(np.array([0.0, 0.0, 0.3]))
    T_te[:3, 3] = np.array([0.5, 0.0, 0.0])

    # 在 t_i 采到的雷达点坐标 p_Li = T_ti^-1 p_wall_w
    p_Li = np.linalg.inv(T_ti) @ np.append(p_wall_w, 1.0)
    p_Le_deskew = np.linalg.inv(T_te) @ T_ti @ p_Li
    p_Le_true = np.linalg.inv(T_te) @ np.append(p_wall_w, 1.0)
    assert np.allclose(p_Le_deskew[:3], p_Le_true[:3], atol=1e-12)

    # 2. 四足连续支撑权重与遗漏 omega x p_i 的线速度差异
    dt_ctrl = 0.002
    alpha_w = dt_ctrl / (0.015 + dt_ctrl)
    assert np.isclose(alpha_w, 2.0 / 17.0, atol=1e-12)
    w_prev, c_cur = 0.2, 0.8
    w_next = alpha_w * c_cur + (1.0 - alpha_w) * w_prev
    assert np.isclose(w_next, (2.0 * 0.8 + 15.0 * 0.2) / 17.0, atol=1e-12)

    # 机身绕 Y 轴角速度 1 rad/s, 支撑足相对质心 p_B = [0.2, 0, -0.3]^T -> 真实足端机体系速度 v_i^B = -R^T v_w - omega x p_B
    omega_B = np.array([0.0, 1.0, 0.0])
    p_B = np.array([0.2, 0.0, -0.3])
    v_body_true_B = np.array([0.5, 0.0, 0.0])
    # 无滑移支撑足在世界系速度为零: v_body_true + omega x p_i + v_foot = 0 -> v_foot^B = -v_body_B - omega_B x p_B
    v_foot_B = -v_body_true_B - np.cross(omega_B, p_B)
    v_est_no_omega = -v_foot_B
    v_est_exact = -(v_foot_B + np.cross(omega_B, p_B))
    assert np.allclose(v_est_exact, v_body_true_B, atol=1e-12)
    assert np.linalg.norm(v_est_no_omega - v_body_true_B) > 0.35


def test_mahony_attitude_convergence_and_offset() -> None:
    # 仿真静止倾斜 IMU (roll=15 deg, pitch=-10 deg) 带陀螺仪零偏 [0.03, -0.02, 0.05] rad/s
    R_true = so3_exp(np.array([0.0, np.deg2rad(-10.0), 0.0])) @ so3_exp(
        np.array([np.deg2rad(15.0), 0.0, 0.0])
    )
    bias_true = np.array([0.03, -0.02, 0.05])
    # 静止比力在世界系方向为 +e_z -> 机体系测量 a_m = R_true^T e_z
    a_meas = R_true.T @ np.array([0.0, 0.0, 1.0])
    w_meas = bias_true.copy()

    q = np.array([1.0, 0.0, 0.0, 0.0])
    int_err = np.zeros(3)
    kp, ki = 3.0, 2.0
    dt = 0.002

    for _ in range(5000):  # 10 s
        R_est = quat_to_rot(q)
        g_b_est = R_est.T @ np.array([0.0, 0.0, 1.0])
        err = np.cross(a_meas / np.linalg.norm(a_meas), g_b_est)
        int_err += ki * err * dt
        w_corr = w_meas + kp * err + int_err
        q = quat_mul(q, quat_exp(w_corr * dt))
        q /= np.linalg.norm(q)

    R_final = quat_to_rot(q)
    # 比较估计重力方向与真实机体系重力方向: 对齐误差应收敛到几乎 0
    g_err = np.linalg.norm(R_final.T @ np.array([0.0, 0.0, 1.0]) - a_meas)
    assert g_err < 1e-4

    # 机械零点偏移修正校验
    theta_filtered = 3.5
    assert np.isclose(theta_filtered - 1.2, 2.3, atol=1e-12)


def test_kf_supplements_qd_information_dare_sequential() -> None:
    # 1. 连续白噪声积分 Q_d 与分段常值加速度 B*sigma_a^2*B^T 对比
    dt, qc = 0.1, 1.0
    Q_cont = qc * np.array([[dt**3 / 3.0, dt**2 / 2.0], [dt**2 / 2.0, dt]])
    assert np.isclose(np.linalg.det(Q_cont), (qc**2) * (dt**4) / 12.0, atol=1e-15)
    assert np.min(np.linalg.eigvalsh(Q_cont)) > 0.0  # 严格正定 (满秩)

    B = np.array([[0.5 * dt * dt], [dt]])
    Q_pwc = B @ np.array([[qc]]) @ B.T
    assert np.linalg.matrix_rank(Q_pwc) == 1  # 秩 1 半正定
    assert np.isclose(np.linalg.det(Q_pwc), 0.0, atol=1e-15)

    # 2. 信息滤波形式 (Information Form) 与标准 KF 等价性验证 (沿用 §8 数值)
    x_minus = np.array([10.205, 2.100])
    P_minus = np.array([[0.0413, 0.009], [0.009, 0.100]])
    H = np.array([[1.0, 0.0]])
    R = np.array([[0.09]])
    z = np.array([10.35])

    S = H @ P_minus @ H.T + R
    K = P_minus @ H.T @ np.linalg.inv(S)
    x_std = x_minus + K @ (z - H @ x_minus)
    P_std = (np.eye(2) - K @ H) @ P_minus

    Y_minus = np.linalg.inv(P_minus)
    y_minus = Y_minus @ x_minus
    R_inv = np.linalg.inv(R)
    Y_post = Y_minus + H.T @ R_inv @ H
    y_post = y_minus + H.T @ R_inv @ z
    P_info = np.linalg.inv(Y_post)
    x_info = P_info @ y_post

    assert np.allclose(x_info, x_std, atol=1e-12)
    assert np.allclose(P_info, P_std, atol=1e-12)

    # 3. 对角 R 标量顺序更新 vs 批量矩阵更新等价性 (二维联合观测)
    H2 = np.eye(2)
    R2 = np.diag([0.09, 0.04])
    z2 = np.array([10.35, 2.25])
    S2 = H2 @ P_minus @ H2.T + R2
    K2 = P_minus @ H2.T @ np.linalg.inv(S2)
    x_batch = x_minus + K2 @ (z2 - H2 @ x_minus)
    P_batch = (np.eye(2) - K2 @ H2) @ P_minus

    x_seq, P_seq = x_minus.copy(), P_minus.copy()
    for i in range(2):
        hi = H2[i : i + 1, :]
        ri = R2[i, i]
        si = float((hi @ P_seq @ hi.T)[0, 0]) + ri
        ki = (P_seq @ hi.T) / si
        x_seq = x_seq + ki[:, 0] * (z2[i] - float((hi @ x_seq)[0]))
        I_KH = np.eye(2) - ki @ hi
        P_seq = I_KH @ P_seq @ I_KH.T + ki @ np.array([[ri]]) @ ki.T

    assert np.allclose(x_seq, x_batch, atol=1e-12)
    assert np.allclose(P_seq, P_batch, atol=1e-12)

    # 4. DARE 稳态收玫与 (Q, R) 同比例缩放不变性
    F = np.array([[1.0, dt], [0.0, 1.0]])

    def solve_steady_kf(Q_mat: np.ndarray, R_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        P_m = np.eye(2)
        for _ in range(500):
            S_m = H @ P_m @ H.T + R_mat
            K_m = P_m @ H.T @ np.linalg.inv(S_m)
            P_upd = (np.eye(2) - K_m @ H) @ P_m
            P_next = F @ P_upd @ F.T + Q_mat
            if np.max(np.abs(P_next - P_m)) < 1e-13:
                P_m = P_next
                break
            P_m = P_next
        S_m = H @ P_m @ H.T + R_mat
        K_m = P_m @ H.T @ np.linalg.inv(S_m)
        return P_m, K_m

    P_inf_1, K_inf_1 = solve_steady_kf(Q_cont, R)
    alpha_scale = 10.0
    P_inf_2, K_inf_2 = solve_steady_kf(alpha_scale * Q_cont, alpha_scale * R)
    assert np.allclose(K_inf_1, K_inf_2, atol=1e-11)
    assert np.allclose(P_inf_2, alpha_scale * P_inf_1, atol=1e-11)


def test_eskf_chain_rule_quaternion_jacobian() -> None:
    # 校验右乘误差约定 q_true = q_nom (*) dq(dtheta) 下 4x3 雅可比 Q_dtheta
    # 显式验证 Q_dtheta 来源于 q_bar (*) [1, 0.5*dtheta^T]^T 的左乘矩阵分块
    q_nom = quat_exp(np.array([0.2, -0.15, 0.4]))
    w, x, y, z = q_nom
    q_left_mat = np.array(
        [
            [w, -x, -y, -z],
            [x, w, -z, y],
            [y, z, w, -x],
            [z, -y, x, w],
        ],
        dtype=float,
    )
    Q_from_mul = 0.5 * q_left_mat[:, 1:4]
    Q_ana = 0.5 * np.array(
        [
            [-x, -y, -z],
            [w, -z, y],
            [z, w, -x],
            [-y, x, w],
        ],
        dtype=float,
    )
    assert np.allclose(Q_from_mul, Q_ana, atol=1e-14)
    dth_test = np.array([0.03, -0.02, 0.04])
    dq_lin = np.array([1.0, *(0.5 * dth_test)])
    assert np.allclose(quat_mul(q_nom, dq_lin), q_nom + Q_ana @ dth_test, atol=1e-14)

    eps = 1e-7
    Q_num = np.zeros((4, 3), dtype=float)
    for j in range(3):
        dth = np.zeros(3)
        dth[j] = eps
        qp = quat_mul(q_nom, quat_exp(dth))
        qm = quat_mul(q_nom, quat_exp(-dth))
        Q_num[:, j] = (qp - qm) / (2.0 * eps)

    assert np.allclose(Q_num, Q_ana, atol=1e-7)


def test_ukf_full_five_step_update() -> None:
    # 2D 雷达距离-方位角一步完整 UKF 量测更新算例
    x_minus = np.array([3.0, 4.0])
    P_minus = np.diag([0.25, 0.25])
    R = np.diag([0.04, 0.01**2])
    z = np.array([5.20, 0.90])

    def h_rb(xv: np.ndarray) -> np.ndarray:
        px, py = xv
        return np.array([np.hypot(px, py), np.arctan2(py, px)], dtype=float)

    n = 2
    alpha, beta, kappa = 0.5, 2.0, 0.0
    lam = alpha**2 * (n + kappa) - n  # -1.5
    scale = np.sqrt(n + lam)          # sqrt(0.5)
    L_chol = np.linalg.cholesky(P_minus)

    X_pts = [x_minus]
    for i in range(n):
        X_pts.append(x_minus + scale * L_chol[:, i])
        X_pts.append(x_minus - scale * L_chol[:, i])

    Wm = np.full(2 * n + 1, 0.5 / (n + lam))
    Wc = np.full(2 * n + 1, 0.5 / (n + lam))
    Wm[0] = lam / (n + lam)
    Wc[0] = Wm[0] + (1.0 - alpha**2 + beta)

    Z_pts = np.array([h_rb(pt) for pt in X_pts])
    z_hat = np.sum(Wm[:, None] * Z_pts, axis=0)

    S = R.copy()
    P_xz = np.zeros((2, 2))
    for i in range(2 * n + 1):
        dz = Z_pts[i] - z_hat
        dx = X_pts[i] - x_minus
        S += Wc[i] * np.outer(dz, dz)
        P_xz += Wc[i] * np.outer(dx, dz)

    K = P_xz @ np.linalg.inv(S)
    x_post = x_minus + K @ (z - z_hat)
    P_post = P_minus - K @ S @ K.T

    # 与实际精确数值比对并检验对称正定性
    assert np.allclose(z_hat, [5.02504070, 0.92728178], atol=1e-6)
    assert np.allclose(
        S,
        [[0.29069029, 0.00007775], [0.00007775, 0.01015109]],
        atol=1e-6,
    )
    assert np.allclose(
        P_xz,
        [[0.14976015, -0.04002908], [0.19981967, 0.03007798]],
        atol=1e-6,
    )
    assert np.allclose(
        K,
        [[0.51624371, -3.94728261], [0.68660602, 2.95777085]],
        atol=1e-6,
    )
    assert np.allclose(x_post, [3.19801053, 4.03943486], atol=1e-6)
    assert np.allclose(
        P_post,
        [[0.01468116, 0.01557064], [0.01557064, 0.02383884]],
        atol=1e-6,
    )
    assert np.allclose(P_post, P_post.T, atol=1e-12)
    assert np.min(np.linalg.eigvalsh(P_post)) > 0.0
    assert np.all(np.diag(P_post) < np.diag(P_minus))
    # 确保非线性量测均值相比 EKF 一阶均值 h(x_minus)=[5.0, 0.927295] 显式体现出曲率偏移
    assert z_hat[0] > 5.0


def test_ukf_sut_moment_recovery_and_second_order_mean() -> None:
    """校验缩放无迹变换（SUT）对输入一二阶矩的精确恢复，以及对二次函数真实均值（含二阶曲率偏移 0.5 tr(Q_g P)）的无偏捕获。"""
    x_hat = np.array([1.2, -0.7], dtype=float)
    P = np.array([[0.36, 0.15], [0.15, 0.25]], dtype=float)
    n = 2
    for alpha in (0.5, 1.0):
        beta, kappa = 2.0, 0.0
        lam = alpha**2 * (n + kappa) - n
        scale = np.sqrt(n + lam)
        L = np.linalg.cholesky(P)

        X_pts = [x_hat]
        for i in range(n):
            X_pts.append(x_hat + scale * L[:, i])
            X_pts.append(x_hat - scale * L[:, i])
        X_arr = np.array(X_pts)

        Wm = np.full(2 * n + 1, 0.5 / (n + lam))
        Wc = np.full(2 * n + 1, 0.5 / (n + lam))
        Wm[0] = lam / (n + lam)
        Wc[0] = Wm[0] + (1.0 - alpha**2 + beta)

        # 1. 精确恢复输入一、二阶矩
        x_rec = np.sum(Wm[:, None] * X_arr, axis=0)
        dX = X_arr - x_rec
        P_rec = sum(Wc[i] * np.outer(dX[i], dX[i]) for i in range(2 * n + 1))
        assert np.allclose(x_rec, x_hat, atol=1e-12)
        assert np.allclose(P_rec, P, atol=1e-12)

        # 2. 对二次函数 g(x) = a + b^T x + 0.5 x^T Q_g x 精确捕获二阶曲率偏移 0.5 * tr(Q_g P)
        a_const = -0.3
        b_vec = np.array([2.1, -1.4])
        Q_g = np.array([[1.4, -0.4], [-0.4, 0.8]])
        g = lambda xv: float(a_const + b_vec @ xv + 0.5 * (xv @ Q_g @ xv))

        y_sut = sum(Wm[i] * g(X_arr[i]) for i in range(2 * n + 1))
        y_exact = g(x_hat) + 0.5 * float(np.trace(Q_g @ P))
        assert np.isclose(y_sut, y_exact, atol=1e-12)


def test_legged_odometry_contact_kf_and_momentum_observer() -> None:
    """验证足式广义动量/力矩残差触地估计、迟滞/连续权重滤波、18 维接触融合 KF 及顺序/批更新等价性。"""
    # 1. 二连杆矢状面腿运动学 Jacobian 有限差分核验与足端接触力反解
    l1, l2 = 0.22, 0.22
    q = np.array([0.6, -1.2], dtype=float)

    def foot_xz(qv: np.ndarray) -> np.ndarray:
        q1, q2 = float(qv[0]), float(qv[1])
        return np.array(
            [
                -l1 * np.sin(q1) - l2 * np.sin(q1 + q2),
                -l1 * np.cos(q1) - l2 * np.cos(q1 + q2),
            ],
            dtype=float,
        )

    J_ana = np.array(
        [
            [-l1 * np.cos(q[0]) - l2 * np.cos(q[0] + q[1]), -l2 * np.cos(q[0] + q[1])],
            [l1 * np.sin(q[0]) + l2 * np.sin(q[0] + q[1]), l2 * np.sin(q[0] + q[1])],
        ],
        dtype=float,
    )
    eps = 1e-7
    J_fd = np.zeros((2, 2), dtype=float)
    for k in range(2):
        dq = np.zeros(2)
        dq[k] = eps
        J_fd[:, k] = (foot_xz(q + dq) - foot_xz(q - dq)) / (2.0 * eps)
    assert np.allclose(J_fd, J_ana, atol=1e-7)

    # 真实地面反力 f_xz = [5.0, 35.0] N (作用于足端，向前 5 N、向上 35 N)
    # 静态下关节需输出力矩补偿外力: tau_ext = -J^T f_xz (或测得残差 tau_meas - tau_dyn = -J^T f_xz)
    f_true = np.array([5.0, 35.0], dtype=float)
    tau_ext = -J_ana.T @ f_true
    f_est = -np.linalg.solve(J_ana.T, tau_ext)
    assert np.allclose(f_est, f_true, atol=1e-12)
    assert np.linalg.norm(tau_ext) > 1.0  # 远超 1.0 N*m 触地阈值

    # 2. 广义动量残差观测器 (1-DoF 等效验证: 无加速度 d^2q/dt^2 仍可指数追踪外力矩)
    M_inertia = 0.05
    ko = 40.0  # 截止频率 40 rad/s
    dt_dob = 0.002
    r_dob = 0.0
    p_int = 0.0
    tau_cmd = 1.2
    tau_ext_true = -3.5
    qdot = 0.0
    for _ in range(150):  # 0.30 s -> exp(-40*0.3) < 1e-5
        qddot = (tau_cmd + tau_ext_true) / M_inertia
        qdot_next = qdot + qddot * dt_dob
        p_mom = M_inertia * qdot_next
        p_int += (tau_cmd + r_dob) * dt_dob
        r_dob = ko * (p_mom - p_int)
        qdot = qdot_next
    assert np.isclose(r_dob, tau_ext_true, atol=0.05)

    # 3. 双阈值迟滞与连续支撑权重平滑
    dt_ctrl = 0.002
    alpha_w = dt_ctrl / (0.015 + dt_ctrl)
    assert np.isclose(alpha_w, 2.0 / 17.0, atol=1e-12)
    c_i = float(np.clip(0.5 * 0.9 + 0.3 * 1.0 + 0.2 * 0.5, 0.0, 1.0))
    assert np.isclose(c_i, 0.85, atol=1e-12)
    w_k = alpha_w * c_i + (1.0 - alpha_w) * 0.20
    assert np.isclose(w_k, 0.276470588235, atol=1e-10)

    # 4. 刚体足端速度含 omega x p_i 杆臂校验
    omega_B = np.array([0.0, 1.0, 0.0])
    p_f_B = np.array([0.20, 0.14, -0.25])
    v_b_true_B = np.array([0.60, 0.0, 0.0])
    v_f_B = -v_b_true_B - np.cross(omega_B, p_f_B)
    assert np.allclose(np.cross(omega_B, p_f_B), [-0.25, 0.0, -0.20], atol=1e-12)
    assert np.allclose(v_f_B, [-0.35, 0.0, 0.20], atol=1e-12)
    assert np.allclose(-(v_f_B + np.cross(omega_B, p_f_B)), v_b_true_B, atol=1e-12)

    # 5. 18 维接触融合 KF 单步完整更新 + 逐腿 7x7 顺序更新 vs 28x28 批更新等价性
    dt_kf = 0.002
    A = np.eye(18)
    A[0:3, 3:6] = np.eye(3) * dt_kf
    B_u = np.zeros((18, 3))
    B_u[0:3, :] = 0.5 * (dt_kf**2) * np.eye(3)
    B_u[3:6, :] = dt_kf * np.eye(3)

    x_prev = np.zeros(18)
    x_prev[0:3] = [0.0, 0.0, 0.25]
    x_prev[3:6] = [0.30, 0.0, 0.0]
    p_hip_B = np.array(
        [
            [0.20, 0.14, -0.25],
            [0.20, -0.14, -0.25],
            [-0.20, 0.14, -0.25],
            [-0.20, -0.14, -0.25],
        ]
    )
    for leg in range(4):
        x_prev[6 + 3 * leg : 9 + 3 * leg] = x_prev[0:3] + p_hip_B[leg]

    P_prev = np.diag([0.001] * 3 + [0.01] * 3 + [0.0005] * 12)
    # 假设第 0, 3 腿支撑 (tau=1.0)，第 1, 2 腿摆动 (tau=0.0)
    taus = [1.0, 0.0, 0.0, 1.0]
    h_sus = 100.0
    sig_p, sig_v, sig_f = 0.02, 0.02, 0.002
    q_diag = [sig_p**2 * dt_kf] * 3 + [sig_v**2 * dt_kf] * 3
    for leg in range(4):
        qf = (sig_f**2) * dt_kf * (1.0 + (1.0 - taus[leg]) * h_sus)
        q_diag.extend([qf] * 3)
    Q = np.diag(q_diag)

    a_W = np.array([0.5, 0.0, 0.0])
    x_minus = A @ x_prev + B_u @ a_W
    P_minus = A @ P_prev @ A.T + Q

    # 构造四腿 7 维观测模型 C_i, z_i, R_i
    sig_zp, sig_zv, sig_zh = 0.005, 0.08, 0.005
    C_list, z_list, R_list = [], [], []
    v_true_meas = np.array([0.35, 0.0, 0.0])
    for leg in range(4):
        Ci = np.zeros((7, 18))
        Ci[0:3, 0:3] = -np.eye(3)
        Ci[0:3, 6 + 3 * leg : 9 + 3 * leg] = np.eye(3)
        Ci[3:6, 3:6] = np.eye(3)
        Ci[6, 6 + 3 * leg + 2] = 1.0

        zi = np.concatenate([p_hip_B[leg], v_true_meas, [0.0]])
        inf_s = 1.0 + (1.0 - taus[leg]) * (h_sus**2)
        ri_diag = [sig_zp**2] * 3 + [(sig_zv**2) * inf_s] * 3 + [(sig_zh**2) * inf_s]
        C_list.append(Ci)
        z_list.append(zi)
        R_list.append(np.diag(ri_diag))

    # 逐腿 7x7 顺序 Joseph 更新
    x_seq = x_minus.copy()
    P_seq = P_minus.copy()
    nis_leg0 = 0.0
    for leg in range(4):
        Ci, zi, Ri = C_list[leg], z_list[leg], R_list[leg]
        yi = zi - Ci @ x_seq
        Si = Ci @ P_seq @ Ci.T + Ri
        Ki = P_seq @ Ci.T @ np.linalg.inv(Si)
        if leg == 0:
            nis_leg0 = float(yi.T @ np.linalg.inv(Si) @ yi)
        x_seq = x_seq + Ki @ yi
        I_KC = np.eye(18) - Ki @ Ci
        P_seq = I_KC @ P_seq @ I_KC.T + Ki @ Ri @ Ki.T
        P_seq = 0.5 * (P_seq + P_seq.T)

    # 28x28 批更新对比
    C_batch = np.vstack(C_list)
    z_batch = np.concatenate(z_list)
    R_batch = np.block(
        [[R_list[i] if i == j else np.zeros((7, 7)) for j in range(4)] for i in range(4)]
    )
    S_batch = C_batch @ P_minus @ C_batch.T + R_batch
    K_batch = P_minus @ C_batch.T @ np.linalg.inv(S_batch)
    x_batch = x_minus + K_batch @ (z_batch - C_batch @ x_minus)
    I_KC_b = np.eye(18) - K_batch @ C_batch
    P_batch = I_KC_b @ P_minus @ I_KC_b.T + K_batch @ R_batch @ K_batch.T

    assert np.allclose(x_seq, x_batch, atol=1e-12)
    assert np.allclose(P_seq, P_batch, atol=1e-12)
    assert np.min(np.linalg.eigvalsh(P_seq)) > 0.0
    assert nis_leg0 < 14.07  # chi2_0.95(7) = 14.067
    # 支撑腿速度拉近 0.35，且摆动腿相对位置保持更新但世界速度未被摆动腿假观测拉偏
    assert x_seq[3] > x_minus[3]

    # 6. 多拍融合收敛校验: 存在 0.30 m/s^2 加速度偏置时，0.5 s (250 拍) 后纯 IMU 漂移 0.15 m/s，KF 抑制偏置
    x_kf = np.array([0.0, 0.0, 0.25] + [0.0] * 3 + list((np.array([0.0, 0.0, 0.25]) + p_hip_B).ravel()))
    P_kf = np.diag([0.01] * 3 + [0.05] * 3 + [0.01] * 12)
    v_imu_only = 0.0
    a_bias = 0.30
    v_step = 0.35
    for step in range(250):
        t_cur = (step + 1) * dt_kf
        v_imu_only += a_bias * dt_kf
        x_kf = A @ x_kf + B_u @ np.array([a_bias, 0.0, 0.0])
        P_kf = A @ P_kf @ A.T + Q
        for leg in range(4):
            Ci, Ri = C_list[leg], R_list[leg]
            # 支撑足踩在地面不动时，相对位置随机身前进向后扫动
            p_rel = p_hip_B[leg] - np.array([v_step * t_cur, 0.0, 0.0])
            zi = np.concatenate([p_rel, [v_step, 0.0, 0.0], [0.0]])
            yi = zi - Ci @ x_kf
            Si = Ci @ P_kf @ Ci.T + Ri
            Ki = P_kf @ Ci.T @ np.linalg.inv(Si)
            x_kf = x_kf + Ki @ yi
            I_KC = np.eye(18) - Ki @ Ci
            P_kf = 0.5 * (I_KC @ P_kf @ I_KC.T + Ki @ Ri @ Ki.T + (I_KC @ P_kf @ I_KC.T + Ki @ Ri @ Ki.T).T)

    assert np.isclose(v_imu_only, 0.15, atol=1e-12)
    assert abs(x_kf[3] - v_step) < 0.040  # 18D 无 b_a 状态下稳态偏置被有界抑制 (~0.036 m/s)
    assert abs(x_kf[2] - 0.25) < 0.005

    # 7. 若增广加速度计零偏状态 b_a (21 维 / ESKF 架构)，同偏置下稳态速度误差收敛至 < 0.002 m/s
    A_aug = np.eye(21)
    A_aug[0:3, 3:6] = np.eye(3) * dt_kf
    A_aug[0:3, 18:21] = -0.5 * (dt_kf**2) * np.eye(3)
    A_aug[3:6, 18:21] = -dt_kf * np.eye(3)
    Q_aug = np.diag(q_diag + [1e-2 * dt_kf] * 3)
    x_aug = np.zeros(21)
    x_aug[:18] = np.array([0.0, 0.0, 0.25] + [0.0] * 3 + list((np.array([0.0, 0.0, 0.25]) + p_hip_B).ravel()))
    P_aug = np.diag([0.01] * 3 + [0.05] * 3 + [0.01] * 12 + [0.2] * 3)
    for step in range(750):  # 1.5 s
        t_cur = (step + 1) * dt_kf
        x_aug = A_aug @ x_aug + np.concatenate([B_u @ np.array([a_bias, 0.0, 0.0]), np.zeros(3)])
        P_aug = A_aug @ P_aug @ A_aug.T + Q_aug
        for leg in range(4):
            Ci_aug = np.hstack([C_list[leg], np.zeros((7, 3))])
            Ri = R_list[leg]
            p_rel = p_hip_B[leg] - np.array([v_step * t_cur, 0.0, 0.0])
            zi = np.concatenate([p_rel, [v_step, 0.0, 0.0], [0.0]])
            yi = zi - Ci_aug @ x_aug
            Si = Ci_aug @ P_aug @ Ci_aug.T + Ri
            Ki = P_aug @ Ci_aug.T @ np.linalg.inv(Si)
            x_aug = x_aug + Ki @ yi
            I_KC = np.eye(21) - Ki @ Ci_aug
            P_aug = 0.5 * (I_KC @ P_aug @ I_KC.T + Ki @ Ri @ Ki.T + (I_KC @ P_aug @ I_KC.T + Ki @ Ri @ Ki.T).T)
    assert abs(x_aug[3] - v_step) < 0.002
    assert abs(x_aug[18] - a_bias) < 0.02


def test_opt_preintegration_residual_and_schur_fillin_svd() -> None:
    """验证 15 维 IMU 预积分残差与零偏雅可比补偿、星形因子图 Schur Fill-in、特征分解重构及 Huber IRLS 抗错误回环。"""
    def so3_log(R: np.ndarray) -> np.ndarray:
        tr = float(np.clip(0.5 * (np.trace(R) - 1.0), -1.0, 1.0))
        theta_n = float(np.arccos(tr))
        vee = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=float)
        if theta_n < 1e-12:
            return 0.5 * vee
        return (theta_n / (2.0 * np.sin(theta_n))) * vee

    def jr_so3(phi: np.ndarray) -> np.ndarray:
        ang = float(np.linalg.norm(phi))
        K = hat(phi)
        if ang < 1e-10:
            return np.eye(3) - 0.5 * K + (1.0 / 6.0) * (K @ K)
        return (
            np.eye(3)
            - ((1.0 - np.cos(ang)) / (ang**2)) * K
            + ((ang - np.sin(ang)) / (ang**3)) * (K @ K)
        )

    # 1. 15 维 IMU 预积分残差、离散协方差递推与零偏一阶雅可比补偿
    rng = np.random.default_rng(seed=21)
    g_w = np.array([0.0, 0.0, -9.81])
    dt = 0.01
    N_steps = 30
    total_dt = N_steps * dt

    ba_bar = np.array([0.02, -0.015, 0.03])
    bg_bar = np.array([-0.005, 0.008, -0.004])
    ba_true = ba_bar + np.array([0.012, -0.008, 0.010])
    bg_true = bg_bar + np.array([0.004, -0.003, 0.005])

    a_true_seq = rng.normal(loc=[0.5, -0.3, 9.81], scale=0.6, size=(N_steps, 3))
    w_true_seq = rng.normal(loc=[0.15, -0.1, 0.25], scale=0.08, size=(N_steps, 3))
    a_meas_seq = a_true_seq + ba_true
    w_meas_seq = w_true_seq + bg_true

    def run_preint(ba: np.ndarray, bg: np.ndarray, with_jac_cov: bool = False):
        dR = np.eye(3)
        dv = np.zeros(3)
        dp = np.zeros(3)
        J_R_bg = np.zeros((3, 3))
        J_v_ba = np.zeros((3, 3))
        J_v_bg = np.zeros((3, 3))
        J_p_ba = np.zeros((3, 3))
        J_p_bg = np.zeros((3, 3))
        Sigma = np.zeros((15, 15))
        Qn = np.diag([1e-4, 1e-4, 1e-4, 1e-5, 1e-5, 1e-5, 1e-6, 1e-6, 1e-6, 1e-7, 1e-7, 1e-7])

        for am, wm in zip(a_meas_seq, w_meas_seq):
            a_hat = am - ba
            w_hat = wm - bg
            dR_step = so3_exp(w_hat * dt)
            Jr_step = jr_so3(w_hat * dt)
            if with_jac_cov:
                # 15 维误差状态: [dtheta, dv, dp, dba, dbg]
                A = np.eye(15)
                A[0:3, 0:3] = dR_step.T
                A[0:3, 12:15] = -Jr_step * dt
                A[3:6, 0:3] = -dR @ hat(a_hat) * dt
                A[3:6, 9:12] = -dR * dt
                A[6:9, 0:3] = -0.5 * dR @ hat(a_hat) * (dt**2)
                A[6:9, 3:6] = np.eye(3) * dt
                A[6:9, 9:12] = -0.5 * dR * (dt**2)

                B = np.zeros((15, 12))
                B[0:3, 3:6] = -Jr_step * dt
                B[3:6, 0:3] = -dR * dt
                B[6:9, 0:3] = -0.5 * dR * (dt**2)
                B[9:12, 6:9] = np.eye(3) * dt
                B[12:15, 9:12] = np.eye(3) * dt
                Sigma = A @ Sigma @ A.T + B @ Qn @ B.T

                J_p_ba = J_p_ba + J_v_ba * dt - 0.5 * dR * (dt**2)
                J_p_bg = J_p_bg + J_v_bg * dt - 0.5 * dR @ hat(a_hat) @ J_R_bg * (dt**2)
                J_v_ba = J_v_ba - dR * dt
                J_v_bg = J_v_bg - dR @ hat(a_hat) @ J_R_bg * dt
                J_R_bg = dR_step.T @ J_R_bg - Jr_step * dt

            dp = dp + dv * dt + 0.5 * (dR @ a_hat) * (dt**2)
            dv = dv + (dR @ a_hat) * dt
            dR = dR @ dR_step
        return dR, dv, dp, J_R_bg, J_v_ba, J_v_bg, J_p_ba, J_p_bg, Sigma

    dR_bar, dv_bar, dp_bar, J_R_bg, J_v_ba, J_v_bg, J_p_ba, J_p_bg, Sigma_ij = run_preint(
        ba_bar, bg_bar, with_jac_cov=True
    )
    dR_true, dv_true, dp_true, *_ = run_preint(ba_true, bg_true, with_jac_cov=False)

    assert np.allclose(Sigma_ij, Sigma_ij.T, atol=1e-12)
    assert np.min(np.linalg.eigvalsh(Sigma_ij)) > 0.0

    # 1b. 单步逐块有限差分校验 5 块零偏雅可比 (J_R_bg, J_v_ba, J_v_bg, J_p_ba, J_p_bg) 及 15x15 (A_k, 15x12 B_k)
    #     选取第 5 步的非零状态与已有非零雅可比，确保递推中的所有交叉耦合项均被激活
    dR_k = np.eye(3)
    dv_k = np.zeros(3)
    dp_k = np.zeros(3)
    JR_k = np.zeros((3, 3))
    Jv_ba_k = np.zeros((3, 3))
    Jv_bg_k = np.zeros((3, 3))
    Jp_ba_k = np.zeros((3, 3))
    Jp_bg_k = np.zeros((3, 3))
    for k_idx in range(5):
        ak_p = a_meas_seq[k_idx] - ba_bar
        wk_p = w_meas_seq[k_idx] - bg_bar
        dRs = so3_exp(wk_p * dt)
        Jrs = jr_so3(wk_p * dt)
        Jp_ba_k = Jp_ba_k + Jv_ba_k * dt - 0.5 * dR_k * (dt**2)
        Jp_bg_k = Jp_bg_k + Jv_bg_k * dt - 0.5 * dR_k @ hat(ak_p) @ JR_k * (dt**2)
        Jv_ba_k = Jv_ba_k - dR_k * dt
        Jv_bg_k = Jv_bg_k - dR_k @ hat(ak_p) @ JR_k * dt
        JR_k = dRs.T @ JR_k - Jrs * dt
        dp_k = dp_k + dv_k * dt + 0.5 * (dR_k @ ak_p) * (dt**2)
        dv_k = dv_k + (dR_k @ ak_p) * dt
        dR_k = dR_k @ dRs

    a_k = a_meas_seq[5] - ba_bar
    w_k = w_meas_seq[5] - bg_bar
    dR_step_k = so3_exp(w_k * dt)
    Jr_step_k = jr_so3(w_k * dt)
    dp_next_nom = dp_k + dv_k * dt + 0.5 * (dR_k @ a_k) * (dt**2)
    dv_next_nom = dv_k + (dR_k @ a_k) * dt
    dR_next_nom = dR_k @ dR_step_k

    # 解析单步五块零偏雅可比更新
    Jp_ba_next = Jp_ba_k + Jv_ba_k * dt - 0.5 * dR_k * (dt**2)
    Jp_bg_next = Jp_bg_k + Jv_bg_k * dt - 0.5 * dR_k @ hat(a_k) @ JR_k * (dt**2)
    Jv_ba_next = Jv_ba_k - dR_k * dt
    Jv_bg_next = Jv_bg_k - dR_k @ hat(a_k) @ JR_k * dt
    JR_next = dR_step_k.T @ JR_k - Jr_step_k * dt

    def step_with_bias_delta(dba_v: np.ndarray, dbg_v: np.ndarray):
        dR_in = dR_k @ so3_exp(JR_k @ dbg_v)
        dv_in = dv_k + Jv_ba_k @ dba_v + Jv_bg_k @ dbg_v
        dp_in = dp_k + Jp_ba_k @ dba_v + Jp_bg_k @ dbg_v
        a_eff = a_k - dba_v
        w_eff = w_k - dbg_v
        dp_o = dp_in + dv_in * dt + 0.5 * (dR_in @ a_eff) * (dt**2)
        dv_o = dv_in + (dR_in @ a_eff) * dt
        dR_o = dR_in @ so3_exp(w_eff * dt)
        return dR_o, dv_o, dp_o

    eps_s = 1e-7
    for col in range(3):
        ed = np.zeros(3)
        ed[col] = eps_s
        Rp, vp, pp = step_with_bias_delta(np.zeros(3), ed)
        Rm, vm, pm = step_with_bias_delta(np.zeros(3), -ed)
        assert np.allclose(JR_next[:, col], (so3_log(dR_next_nom.T @ Rp) - so3_log(dR_next_nom.T @ Rm)) / (2.0 * eps_s), atol=1e-6)
        assert np.allclose(Jv_bg_next[:, col], (vp - vm) / (2.0 * eps_s), atol=1e-6)
        assert np.allclose(Jp_bg_next[:, col], (pp - pm) / (2.0 * eps_s), atol=1e-6)

        _, vp_a, pp_a = step_with_bias_delta(ed, np.zeros(3))
        _, vm_a, pm_a = step_with_bias_delta(-ed, np.zeros(3))
        assert np.allclose(Jv_ba_next[:, col], (vp_a - vm_a) / (2.0 * eps_s), atol=1e-6)
        assert np.allclose(Jp_ba_next[:, col], (pp_a - pm_a) / (2.0 * eps_s), atol=1e-6)

    # 解析单步误差传递阵 A_k (15x15) 与 B_k (15x12)
    A_k = np.eye(15)
    A_k[0:3, 0:3] = dR_step_k.T
    A_k[0:3, 12:15] = -Jr_step_k * dt
    A_k[3:6, 0:3] = -dR_k @ hat(a_k) * dt
    A_k[3:6, 9:12] = -dR_k * dt
    A_k[6:9, 0:3] = -0.5 * dR_k @ hat(a_k) * (dt**2)
    A_k[6:9, 3:6] = np.eye(3) * dt
    A_k[6:9, 9:12] = -0.5 * dR_k * (dt**2)

    B_k = np.zeros((15, 12))
    B_k[0:3, 3:6] = -Jr_step_k * dt
    B_k[3:6, 0:3] = -dR_k * dt
    B_k[6:9, 0:3] = -0.5 * dR_k * (dt**2)
    B_k[9:12, 6:9] = np.eye(3) * dt
    B_k[12:15, 9:12] = np.eye(3) * dt

    def step_err(eta_k: np.ndarray, noise_k: np.ndarray) -> np.ndarray:
        dth, dv_e, dp_e, dba_e, dbg_e = (
            eta_k[0:3],
            eta_k[3:6],
            eta_k[6:9],
            eta_k[9:12],
            eta_k[12:15],
        )
        na, ng, nba, nbg = noise_k[0:3], noise_k[3:6], noise_k[6:9], noise_k[9:12]
        dR_t = dR_k @ so3_exp(dth)
        dv_t = dv_k + dv_e
        dp_t = dp_k + dp_e
        a_eff = a_k - dba_e - na
        w_eff = w_k - dbg_e - ng
        dp_1 = dp_t + dv_t * dt + 0.5 * (dR_t @ a_eff) * (dt**2)
        dv_1 = dv_t + (dR_t @ a_eff) * dt
        dR_1 = dR_t @ so3_exp(w_eff * dt)
        return np.concatenate([
            so3_log(dR_next_nom.T @ dR_1),
            dv_1 - dv_next_nom,
            dp_1 - dp_next_nom,
            dba_e + nba * dt,
            dbg_e + nbg * dt,
        ])

    A_num = np.zeros((15, 15))
    for col in range(15):
        de = np.zeros(15)
        de[col] = eps_s
        A_num[:, col] = (step_err(de, np.zeros(12)) - step_err(-de, np.zeros(12))) / (2.0 * eps_s)
    B_num = np.zeros((15, 12))
    for col in range(12):
        dn = np.zeros(12)
        dn[col] = eps_s
        B_num[:, col] = (step_err(np.zeros(15), dn) - step_err(np.zeros(15), -dn)) / (2.0 * eps_s)

    assert np.allclose(A_num, A_k, atol=1e-6)
    assert np.allclose(B_num, B_k, atol=1e-6)

    # 用中心有限差分交叉校验零偏一阶雅可比 (J_R_bg, J_v_ba, J_v_bg, J_p_ba, J_p_bg)
    eps_b = 1e-6
    for col in range(3):
        eb = np.zeros(3)
        eb[col] = eps_b
        Rp, vp_b, pp_b, *_ = run_preint(ba_bar, bg_bar + eb, with_jac_cov=False)
        Rm, vm_b, pm_b, *_ = run_preint(ba_bar, bg_bar - eb, with_jac_cov=False)
        assert np.allclose(J_R_bg[:, col], so3_log(dR_bar.T @ Rp) / eps_b, atol=1e-5)
        assert np.allclose(J_v_bg[:, col], (vp_b - vm_b) / (2.0 * eps_b), atol=1e-6)
        assert np.allclose(J_p_bg[:, col], (pp_b - pm_b) / (2.0 * eps_b), atol=1e-6)

        _, vp_a, pp_a, *_ = run_preint(ba_bar + eb, bg_bar, with_jac_cov=False)
        _, vm_a, pm_a, *_ = run_preint(ba_bar - eb, bg_bar, with_jac_cov=False)
        assert np.allclose(J_v_ba[:, col], (vp_a - vm_a) / (2.0 * eps_b), atol=1e-6)
        assert np.allclose(J_p_ba[:, col], (pp_a - pm_a) / (2.0 * eps_b), atol=1e-6)

    # 在真值状态 (R_i, v_i, p_i, ba_true, bg_true) 下使用一阶雅可比补偿并构造 15 维残差
    Ri = so3_exp(np.array([0.2, -0.3, 0.5]))
    vi = np.array([1.2, -0.4, 0.1])
    pi = np.array([3.0, -2.0, 0.5])
    Rj = Ri @ dR_true
    vj = vi + g_w * total_dt + Ri @ dv_true
    pj = pi + vi * total_dt + 0.5 * g_w * (total_dt**2) + Ri @ dp_true

    dba = ba_true - ba_bar
    dbg = bg_true - bg_bar
    dR_corr = dR_bar @ so3_exp(J_R_bg @ dbg)
    dv_corr = dv_bar + J_v_ba @ dba + J_v_bg @ dbg
    dp_corr = dp_bar + J_p_ba @ dba + J_p_bg @ dbg

    # 验证真值处残差 (无补偿时存在显著零偏偏差；一阶补偿后误差缩小 2 个数量级以上)
    r_uncomp = np.concatenate([
        so3_log(dR_bar.T @ Ri.T @ Rj),
        Ri.T @ (vj - vi - g_w * total_dt) - dv_bar,
        Ri.T @ (pj - pi - vi * total_dt - 0.5 * g_w * (total_dt**2)) - dp_bar,
        np.zeros(6),
    ])
    r_comp = np.concatenate([
        so3_log(dR_corr.T @ Ri.T @ Rj),
        Ri.T @ (vj - vi - g_w * total_dt) - dv_corr,
        Ri.T @ (pj - pi - vi * total_dt - 0.5 * g_w * (total_dt**2)) - dp_corr,
        ba_true - ba_true,
        bg_true - bg_true,
    ])
    assert np.linalg.norm(r_comp) < 0.01 * np.linalg.norm(r_uncomp)
    assert np.linalg.norm(r_comp) < 1e-4

    # 使用真值零偏积分的测量值本身构造 15 维残差应严格为零
    r_exact = np.concatenate([
        so3_log(dR_true.T @ Ri.T @ Rj),
        Ri.T @ (vj - vi - g_w * total_dt) - dv_true,
        Ri.T @ (pj - pi - vi * total_dt - 0.5 * g_w * (total_dt**2)) - dp_true,
        np.zeros(6),
    ])
    assert np.allclose(r_exact, np.zeros(15), atol=1e-12)

    # 2. 星形因子图 Schur 补 Fill-in 与特征分解先验因子重构
    # 变量顺序 [x0, x1, x2, x3], 无直接 (x1, x3) 边 -> H[1,3]=H[3,1]=0
    H_star = np.zeros((4, 4))
    b_star = np.zeros(4)
    # 因子: x0 先验(w=10), (x0,x1)(w=4), (x1,x2)(w=5), (x2,x3)(w=5), 共视(x0,x2)(w=3), 共视(x0,x3)(w=6)
    H_star[0, 0] += 10.0
    for u, v, w, meas in [(0, 1, 4.0, 1.0), (1, 2, 5.0, 1.0), (2, 3, 5.0, 1.0), (0, 2, 3.0, 2.0), (0, 3, 6.0, 3.0)]:
        # r = xv - xu - meas -> J = [..., -1 at u, +1 at v]
        J = np.zeros(4)
        J[u], J[v] = -1.0, 1.0
        H_star += w * np.outer(J, J)
        b_star -= w * J * (-meas)

    assert H_star[1, 3] == 0.0 and H_star[3, 1] == 0.0
    Hmm = H_star[0:1, 0:1]
    Hmr = H_star[0:1, 1:4]
    Hrm = H_star[1:4, 0:1]
    Hrr = H_star[1:4, 1:4]
    H_prior = Hrr - Hrm @ np.linalg.solve(Hmm, Hmr)
    b_prior = b_star[1:4] - (Hrm @ np.linalg.solve(Hmm, b_star[0:1]))

    # 消去 x0 后，原本零元素的 (x1, x3) 对应 H_prior[0, 2] 严格非零 (Fill-in)
    assert abs(H_prior[0, 2]) > 0.5
    assert np.allclose(H_prior, H_prior.T, atol=1e-12)
    assert np.min(np.linalg.eigvalsh(H_prior)) > 0.0
    # 验证式 (2) 边际协方差恒等式 (H_prior)^-1 == (H^-1)_rr 与 H_prior <= H_rr
    H_star_inv = np.linalg.inv(H_star)
    assert np.allclose(np.linalg.inv(H_prior), H_star_inv[1:4, 1:4], atol=1e-12)
    assert np.min(np.linalg.eigvalsh(Hrr - H_prior)) >= -1e-12

    # 对称特征分解构造等价先验 Jacobian J_prior 与线性化初残差 e_prior0
    eigvals, eigvecs = np.linalg.eigh(0.5 * (H_prior + H_prior.T))
    sqrt_eig = np.sqrt(np.maximum(eigvals, 0.0))
    inv_sqrt_eig = np.where(eigvals > 1e-9, 1.0 / np.sqrt(np.maximum(eigvals, 1e-12)), 0.0)
    J_prior = np.diag(sqrt_eig) @ eigvecs.T
    e_prior0 = -(np.diag(inv_sqrt_eig) @ eigvecs.T) @ b_prior

    assert np.allclose(J_prior.T @ J_prior, H_prior, atol=1e-12)
    assert np.allclose(J_prior.T @ e_prior0, -b_prior, atol=1e-12)

    # 3. Huber 与 Cauchy IRLS 抑制错误回环野值 (x0=0 锚定, x1-x0=1, x2-x1=1, 错误回环 x2=6.0)
    # 普通 L2 解: [[2,-1],[-1,2]] [x1,x2] = [0, 7] -> x1=7/3≈2.333, x2=14/3≈4.667
    x_l2 = np.linalg.solve(np.array([[2.0, -1.0], [-1.0, 2.0]]), np.array([0.0, 7.0]))
    delta_huber = 0.5
    x_huber = np.array([1.0, 2.0])
    for _ in range(30):
        r_loop = x_huber[1] - 6.0
        w_loop = 1.0 if abs(r_loop) <= delta_huber else delta_huber / abs(r_loop)
        H_irls = np.array([[2.0, -1.0], [-1.0, 1.0 + w_loop]])
        b_irls = np.array([0.0, 1.0 + 6.0 * w_loop])
        x_huber = np.linalg.solve(H_irls, b_irls)

    # Huber 梯度有界 (恒拉 +0.5，两端弹簧串联等效刚度 0.5 -> 精准拉偏 +1.0 至 [1.5, 3.0])
    assert np.allclose(x_huber, [1.5, 3.0], atol=1e-12)
    odom_nom = np.array([1.0, 2.0])
    assert np.linalg.norm(x_huber - odom_nom) < 0.45 * np.linalg.norm(x_l2 - odom_nom)

    # Cauchy 核权重 w = 1 / (1 + (r/c)^2) 对极大野值梯度衰减趋零，几乎免疫错误回环
    c_cauchy = 0.5
    x_cauchy = np.array([1.0, 2.0])
    for _ in range(30):
        r_loop = x_cauchy[1] - 6.0
        w_loop = 1.0 / (1.0 + (r_loop / c_cauchy) ** 2)
        H_irls = np.array([[2.0, -1.0], [-1.0, 1.0 + w_loop]])
        b_irls = np.array([0.0, 1.0 + 6.0 * w_loop])
        x_cauchy = np.linalg.solve(H_irls, b_irls)
    assert np.linalg.norm(x_cauchy - odom_nom) < 0.06 * np.linalg.norm(x_l2 - odom_nom)


def test_lio_vio_geometry_woodbury_and_mahony_gating() -> None:
    """验证 Scan-to-Map 残差右扰动雅可比、走廊退化矩阵秩、FAST-LIO2 Woodbury 降维、VINS 重投影及 Mahony 动态门限/航向不可观。"""
    # 1. Scan-to-Map 点到平面残差右扰动雅可比校验: r_i = n_i^T (R p_i + t - q_i)
    R0 = so3_exp(np.array([0.15, -0.22, 0.45]))
    t0 = np.array([1.5, -0.8, 0.3])
    p_i = np.array([2.4, -1.1, 0.7])
    q_i = np.array([3.6, -1.2, 0.9])
    n_i = np.array([0.3, -0.8, 0.51961524227])
    n_i = n_i / np.linalg.norm(n_i)

    def plane_res(R_mat: np.ndarray, t_vec: np.ndarray) -> float:
        return float(n_i @ (R_mat @ p_i + t_vec - q_i))

    # 解析右扰动雅可比: dr/dt = n_i^T, dr/dtheta = -n_i^T R0 [p_i]_x
    J_t_ana = n_i
    J_theta_ana = -(n_i @ R0 @ hat(p_i))

    eps = 1e-7
    J_t_num = np.zeros(3)
    J_theta_num = np.zeros(3)
    for k in range(3):
        dk = np.zeros(3)
        dk[k] = eps
        J_t_num[k] = (plane_res(R0, t0 + dk) - plane_res(R0, t0 - dk)) / (2.0 * eps)
        J_theta_num[k] = (plane_res(R0 @ so3_exp(dk), t0) - plane_res(R0 @ so3_exp(-dk), t0)) / (2.0 * eps)

    assert np.allclose(J_t_num, J_t_ana, atol=1e-7)
    assert np.allclose(J_theta_num, J_theta_ana, atol=1e-7)

    # 2. 长直走廊几何退化 vs 三正交平面满秩
    normals_corridor = np.array([
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.8, 0.6],
        [0.0, -0.6, 0.8],
    ])
    H_tt_corr = normals_corridor.T @ normals_corridor
    evals_corr, evecs_corr = np.linalg.eigh(H_tt_corr)
    assert evals_corr[0] < 1e-12
    assert abs(abs(evecs_corr[0, 0]) - 1.0) < 1e-12  # 退化零空间完全沿着走廊 X 轴

    normals_corner = np.vstack([normals_corridor, [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]])
    H_tt_corner = normals_corner.T @ normals_corner
    assert np.min(np.linalg.eigvalsh(H_tt_corner)) > 1.0

    # 3. FAST-LIO2 Woodbury / Kalman 逆形式降维等价 (n=18, m=200)
    rng = np.random.default_rng(seed=99)
    n_state, m_obs = 18, 200
    A_tmp = rng.normal(size=(n_state, n_state))
    P = A_tmp @ A_tmp.T * 0.01 + 0.05 * np.eye(n_state)
    H = rng.normal(scale=0.5, size=(m_obs, n_state))
    r_diag = rng.uniform(0.01, 0.1, size=m_obs)
    R = np.diag(r_diag)
    R_inv = np.diag(1.0 / r_diag)

    S = H @ P @ H.T + R
    K_standard = P @ H.T @ np.linalg.inv(S)
    K_woodbury = np.linalg.solve(np.linalg.inv(P) + H.T @ R_inv @ H, H.T @ R_inv)
    assert np.allclose(K_woodbury, K_standard, atol=1e-11)

    # 4. VINS-Mono 针孔重投影残差 r = z_pixel - pi(T_CW P_W)
    T_WB = np.eye(4)
    T_WB[:3, :3] = so3_exp(np.array([0.05, -0.08, 0.3]))
    T_WB[:3, 3] = np.array([1.0, 0.5, 0.4])
    T_BC = np.eye(4)
    T_BC[:3, :3] = so3_exp(np.array([-1.5708, 0.0, -1.5708]))
    T_BC[:3, 3] = np.array([0.1, 0.0, 0.05])
    T_CW = np.linalg.inv(T_WB @ T_BC)

    fx, fy, cx, cy = 460.0, 460.0, 320.0, 240.0
    P_W = np.array([5.0, -0.6, 1.2, 1.0])

    def project(T_cw: np.ndarray) -> np.ndarray:
        P_c = (T_cw @ P_W)[:3]
        assert P_c[2] > 0.1
        return np.array([fx * (P_c[0] / P_c[2]) + cx, fy * (P_c[1] / P_c[2]) + cy])

    z_pixel = project(T_CW)
    r_vis_zero = z_pixel - project(T_CW)
    assert np.allclose(r_vis_zero, np.zeros(2), atol=1e-12)

    T_WB_pert = T_WB.copy()
    T_WB_pert[:3, 3] += np.array([0.0, 0.15, 0.0])
    r_vis_pert = z_pixel - project(np.linalg.inv(T_WB_pert @ T_BC))
    assert np.linalg.norm(r_vis_pert) > 5.0  # 米级位移微扰在像平面显式反映为数像素重投影残差

    # 5. Mahony 动态加速度门限保护 & 6 轴航向不可观 e^T v_g == 0
    g_val = 9.81
    dt = 0.002
    a_static = np.array([0.0, 0.0, g_val])
    a_surge = np.array([1.2 * g_val, 0.0, g_val])  # 急加速脉冲 ||a_m|| ≈ 1.56g

    def run_mahony_pulse(use_gating: bool) -> float:
        q = np.array([1.0, 0.0, 0.0, 0.0])
        bg = np.zeros(3)
        for step in range(400):
            acc = a_surge if 100 <= step < 250 else a_static
            acc_norm = float(np.linalg.norm(acc))
            R_est = quat_to_rot(q)
            v_g = R_est.T @ np.array([0.0, 0.0, 1.0])
            e = np.cross(acc / acc_norm, v_g)
            # 验证任意时刻误差矢量严格正交于估计重力方向 (无航向纠偏分量)
            assert abs(float(e @ v_g)) < 1e-12
            if use_gating and abs(acc_norm - g_val) > 0.15 * g_val:
                e = np.zeros(3)
            bg = bg - 2.0 * e * dt
            w_corr = np.zeros(3) - bg + 3.0 * e
            q = quat_mul(q, quat_exp(w_corr * dt))
            q /= np.linalg.norm(q)
        R_end = quat_to_rot(q)
        return float(abs(np.arcsin(-R_end[2, 0])))  # 俯仰角偏差 (rad)

    pitch_err_gated = run_mahony_pulse(use_gating=True)
    pitch_err_ungated = run_mahony_pulse(use_gating=False)
    assert pitch_err_gated < 1e-12
    assert pitch_err_ungated > np.deg2rad(5.0)



