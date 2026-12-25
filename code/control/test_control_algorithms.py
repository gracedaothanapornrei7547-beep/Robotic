"""五、控制理论与算法（PID/前馈、PD+G/CTC/OSC、阻抗/导纳/混控、VMC/Grasp、CARE/DARE、Convex MPC、WBC/HQP、NMPC/SQP）数值验证。"""

from __future__ import annotations

import numpy as np
from scipy.linalg import expm, solve_continuous_are, solve_discrete_are
from scipy.optimize import minimize

# ---------------------------------------------------------------------------
# 复用 2R 物理模型参数（对应 机械臂.md 第 7–12 章）
# ---------------------------------------------------------------------------
L1_2R, L2_2R = 0.5, 0.4
M1_2R, M2_2R = 2.0, 1.0
LC1_2R, LC2_2R = 0.25, 0.20
I1_2R = M1_2R * L1_2R**2 / 12.0
I2_2R = M2_2R * L2_2R**2 / 12.0
G_ACC = 9.81

A_2R = I1_2R + I2_2R + M1_2R * LC1_2R**2 + M2_2R * (L1_2R**2 + LC2_2R**2)
B_2R = M2_2R * L1_2R * LC2_2R
D_2R = I2_2R + M2_2R * LC2_2R**2


def dynamics_2r(q: np.ndarray, dq: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    q1, q2 = float(q[0]), float(q[1])
    dq1, dq2 = float(dq[0]), float(dq[1])
    c2, s2 = np.cos(q2), np.sin(q2)
    M = np.array([[A_2R + 2.0 * B_2R * c2, D_2R + B_2R * c2], [D_2R + B_2R * c2, D_2R]])
    C = np.array([[-B_2R * s2 * dq2, -B_2R * s2 * (dq1 + dq2)], [B_2R * s2 * dq1, 0.0]])
    G = np.array(
        [
            (M1_2R * LC1_2R + M2_2R * L1_2R) * G_ACC * np.cos(q1)
            + M2_2R * G_ACC * LC2_2R * np.cos(q1 + q2),
            M2_2R * G_ACC * LC2_2R * np.cos(q1 + q2),
        ]
    )
    return M, C, G


def jacobian_2r(q: np.ndarray) -> np.ndarray:
    q1, q2 = float(q[0]), float(q[1])
    s1, c1 = np.sin(q1), np.cos(q1)
    s12, c12 = np.sin(q1 + q2), np.cos(q1 + q2)
    return np.array(
        [
            [-L1_2R * s1 - L2_2R * s12, -L2_2R * s12],
            [L1_2R * c1 + L2_2R * c12, L2_2R * c12],
        ]
    )


def test_msd_pid_and_antiwindup() -> None:
    """验证 PID与前馈.md 第 6.7 节算例与第 9.4 节抗积分饱和。"""
    # 例 A: 3*ddq + 2*dq + 5*q = u + d, qd=2, dqd=1, ddqd=0.5
    u_ff = 3.0 * 0.5 + 2.0 * 1.0 + 5.0 * 2.0
    assert np.isclose(u_ff, 13.5)

    # 例 B: 2*ddq + 3*dq = u, Kp=50, Kd=10
    m, b, k, kp, kd = 2.0, 3.0, 0.0, 50.0, 10.0
    wn = np.sqrt((k + kp) / m)
    zeta = (b + kd) / (2.0 * np.sqrt(m * (k + kp)))
    ki_max = (b + kd) * (k + kp) / m
    assert np.isclose(wn, 5.0)
    assert np.isclose(zeta, 0.65)
    assert np.isclose(ki_max, 325.0)

    # 3阶闭环特征根验证：Ki < 325 稳定，Ki > 325 右半平面不稳定
    assert np.max(np.real(np.roots([m, b + kd, k + kp, 200.0]))) < 0.0
    assert np.max(np.real(np.roots([m, b + kd, k + kp, 360.0]))) > 0.0

    # 反计算抗积分饱和（Back-calculation）vs 无抗饱和对比
    def sim_pid(anti_windup: bool) -> tuple[float, float]:
        dt, u_lim, kb = 0.002, 15.0, 5.0
        q, dq, integ, q_prev = 0.0, 0.0, 0.0, 0.0
        qd, max_q, final_q = 1.0, 0.0, 0.0
        kp_s, ki_s, kd_s = 30.0, 35.0, 8.0
        for _ in range(3000):
            e = qd - q
            de_meas = -(q - q_prev) / dt
            q_prev = q
            integ += e * dt
            u_raw = kp_s * e + ki_s * integ + kd_s * de_meas
            u_sat = float(np.clip(u_raw, -u_lim, u_lim))
            if anti_windup:
                integ += kb * (u_sat - u_raw) * dt
            ddq = (u_sat - 1.5 * dq - 4.0 * q) / 1.0
            dq += ddq * dt
            q += dq * dt
            max_q = max(max_q, q)
            final_q = q
        return max_q, final_q

    os_no_aw, _ = sim_pid(False)
    os_aw, end_aw = sim_pid(True)
    assert os_no_aw > 1.15
    assert os_aw < 1.03
    assert os_aw < os_no_aw - 0.15
    assert abs(end_aw - 1.0) < 0.005


def test_2r_pdg_and_ctc() -> None:
    """验证 机械臂.md 第 7–8 章：PD+G 重力消除与 CTC 精确解耦算例。"""
    q0 = np.array([0.0, np.pi / 2.0])
    dq0 = np.zeros(2)
    M, C, G = dynamics_2r(q0, dq0)
    Minv = np.linalg.inv(M)
    assert np.allclose(Minv, [[2.4, -2.4], [-2.4, 21.15]], atol=1e-10)
    assert np.allclose(G, [9.81, 0.0], atol=1e-10)

    # 第 8.5 节算例：e = [0.1, 0]^T, de = 0, ddqd = 0, 已补偿 h
    e = np.array([0.1, 0.0])
    # 力矩 PD: tau_net = 10 * e -> ddq = M^-1 * [1, 0]^T = [2.4, -2.4]^T
    ddq_pd = Minv @ (10.0 * e)
    assert np.allclose(ddq_pd, [2.4, -2.4], atol=1e-10)

    # CTC: u = 10 * e = [1, 0]^T -> tau_net = M @ u = [0.47, 0.0533333]^T -> ddq = [1, 0]^T
    tau_ctc_net = M @ (10.0 * e)
    ddq_ctc = Minv @ tau_ctc_net
    assert np.allclose(tau_ctc_net, [0.47, 4.0 / 75.0], atol=1e-10)
    assert np.allclose(ddq_ctc, [1.0, 0.0], atol=1e-10)


def test_2r_osc_dynamic_consistent_nullspace() -> None:
    """验证 机械臂.md 第 9.6 节：Lambda, eta, OSC 力矩及动态一致零空间无加速度泄漏。"""
    q0 = np.array([0.0, np.pi / 2.0])
    dq0 = np.zeros(2)
    M, _, G = dynamics_2r(q0, dq0)
    Minv = np.linalg.inv(M)
    J = jacobian_2r(q0)
    assert np.allclose(J, [[-0.4, -0.4], [0.5, 0.0]], atol=1e-12)

    JM_inv = J @ Minv
    assert np.allclose(JM_inv, [[0.0, -7.5], [1.2, -1.2]], atol=1e-10)

    A_task = JM_inv @ J.T
    Lambda = np.linalg.inv(A_task)
    assert np.allclose(Lambda, np.diag([1.0 / 3.0, 5.0 / 3.0]), atol=1e-10)

    eta = Lambda @ (JM_inv @ G)
    assert np.allclose(eta, [0.0, 19.62], atol=1e-10)

    a_star = np.array([2.0, 1.0])  # ep=[0.02, 0.01], Kx=100I
    F = Lambda @ a_star + eta
    tau = J.T @ F
    ddq = Minv @ (tau - G)
    assert np.allclose(F, [2.0 / 3.0, 21.28666667], atol=1e-6)
    assert np.allclose(tau, [10.37666667, -0.26666667], atol=1e-6)
    assert np.allclose(ddq, [2.0, -7.0], atol=1e-10)
    assert np.allclose(J @ ddq, a_star, atol=1e-10)

    # 1D X-任务下比较普通运动学零空间 vs 动态一致零空间
    Jx = J[0:1, :]
    Lambda_x = np.linalg.inv(Jx @ Minv @ Jx.T)
    J_dag = np.linalg.pinv(Jx)
    N_k = np.eye(2) - J_dag @ Jx
    tau0 = np.array([1.0, 0.0])
    # 注意按原文 L1354：N_k @ tau0 = [0.5, -0.5]^T，产生加速度泄漏 3.75
    leak_geom = float((Jx @ Minv @ (N_k.T @ tau0))[0])
    assert np.isclose(leak_geom, 3.75, atol=1e-10)

    J_bar = Minv @ Jx.T @ Lambda_x
    N_dyn = np.eye(2) - J_bar @ Jx
    assert np.allclose(J_bar, [[0.0], [-2.5]], atol=1e-10)
    assert np.allclose(N_dyn, [[1.0, 0.0], [-1.0, 0.0]], atol=1e-10)
    assert np.allclose(Jx @ Minv @ N_dyn.T, 0.0, atol=1e-10)


def test_impedance_admittance_and_hybrid() -> None:
    """验证 机械臂.md 第 10–11 章：惯量整形阻抗、半隐式 Euler 导纳与正交选择矩阵。"""
    Lambda_x = 1.0 / 3.0
    Md, Dd, Kd, F_ext = 2.0, 40.0, 200.0, 10.0

    # 第 10.2 节：初始静止零偏差外力 10N，惯量整形 vs 未整形
    a_star = F_ext / Md
    F_cmd_minus_eta = Lambda_x * a_star - F_ext
    ddx_actual = (F_cmd_minus_eta + F_ext) / Lambda_x
    assert np.isclose(a_star, 5.0)
    assert np.isclose(F_cmd_minus_eta, -8.33333333, atol=1e-6)
    assert np.isclose(ddx_actual, 5.0)

    # 第 10.5 节：导纳半隐式 Euler 两步递推 (Ts=0.001)
    Ts, x, v = 0.001, 0.0, 0.0
    steps = []
    for _ in range(2):
        a = (F_ext - Dd * v - Kd * x) / Md
        v = v + a * Ts
        x = x + v * Ts
        steps.append((a, v, x))
    assert np.allclose(steps[0], [5.0, 0.005, 5e-6], atol=1e-12)
    assert np.allclose(steps[1], [4.8995, 0.0098995, 1.48995e-5], atol=1e-12)

    # 接触阻尼比: Ke = 10000, De = 0 -> zeta_c ≈ 0.140028
    Ke = 10000.0
    zeta_c = Dd / (2.0 * np.sqrt(Md * (Kd + Ke)))
    assert np.isclose(zeta_c, 40.0 / (2.0 * np.sqrt(20400.0)), atol=1e-8)
    assert 0.13 < zeta_c < 0.15

    # 第 11 章：法向 n，构造正交投影矩阵 Sf = n n^T, Sv = I - Sf
    n = np.array([1.0, 2.0, 2.0]) / 3.0
    Sf = np.outer(n, n)
    Sv = np.eye(3) - Sf
    assert np.allclose(Sv + Sf, np.eye(3))
    assert np.allclose(Sv @ Sf, np.zeros((3, 3)), atol=1e-12)
    assert np.allclose(Sf @ Sf, Sf)
    assert np.allclose(Sv @ Sv, Sv)


def test_quadruped_vmc_and_weighted_grasp_qp() -> None:
    """验证 十二并联腿四足机器人.md 第 5–6 章：6D VMC wrench 与支撑权重 Grasp 分配。"""
    # 四足站姿足端力臂 (FL, FR, RL, RR)
    feet = np.array(
        [
            [0.20, 0.15, -0.25],
            [0.20, -0.15, -0.25],
            [-0.20, 0.15, -0.25],
            [-0.20, -0.15, -0.25],
        ]
    )

    def skew(p: np.ndarray) -> np.ndarray:
        return np.array([[0, -p[2], p[1]], [p[2], 0, -p[0]], [-p[1], p[0], 0]], dtype=float)

    G = np.hstack([np.vstack([np.eye(3), skew(p)]) for p in feet])
    assert G.shape == (6, 12)

    # 全支撑 (w = [1, 1, 1, 1]) 对称站立对抗 120 N 重力 + 正滚转力矩
    w_des = np.array([0.0, 0.0, 120.0, 6.0, 0.0, 0.0])
    lam = 0.001
    D_reg = np.diag([lam, lam, lam, 10 * lam, 10 * lam, 10 * lam])

    def solve_wls(weights: list[float]) -> np.ndarray:
        W_inv = np.diag(np.repeat(weights, 3))
        F = W_inv @ G.T @ np.linalg.solve(G @ W_inv @ G.T + D_reg, w_des)
        return F.reshape(4, 3)

    F_all = solve_wls([1.0, 1.0, 1.0, 1.0])
    # 验证正则化加权闭式解引起的 Tikhonov 收缩（小力臂下 D[3,3]=0.01 约衰减 10% roll 力矩）
    w_actual = G @ F_all.ravel()
    assert np.isclose(w_actual[2], 120.0, atol=0.05)
    assert 5.35 < w_actual[3] < 5.50
    assert np.allclose(w_actual, (G @ G.T) @ np.linalg.solve(G @ G.T + D_reg, w_des), atol=1e-10)

    # 对角小跑切换：FR(1), RL(2) 进入摆动相 (w=0.05)，FL(0), RR(3) 稳定支撑 (w=1.0)
    F_trot = solve_wls([1.0, 0.05, 0.05, 1.0])
    assert F_trot[0, 2] > 60.0 and F_trot[3, 2] > 48.0
    assert F_trot[1, 2] < 0.0 and F_trot[2, 2] < 8.0
    # 投影 f_z >= 0 后造成 GF != w_des（正体现 6.4 节“投影后不重求解”残差）
    F_clamped = F_trot.copy()
    F_clamped[:, 2] = np.clip(F_clamped[:, 2], 0.0, 300.0)
    assert not np.allclose(G @ F_clamped.ravel(), G @ F_trot.ravel(), atol=1e-3)

    # 摩擦锥投影验证 (mu = 0.5, fz in [0, 300])
    mu = 0.5
    f_raw = np.array([80.0, 0.0, 100.0])
    fz = np.clip(f_raw[2], 0.0, 300.0)
    r_xy = np.hypot(f_raw[0], f_raw[1])
    if r_xy > mu * fz:
        scale = (mu * fz) / r_xy
        f_proj = np.array([f_raw[0] * scale, f_raw[1] * scale, fz])
    else:
        f_proj = f_raw
    assert np.isclose(np.hypot(f_proj[0], f_proj[1]), mu * f_proj[2])


def test_continuous_care_and_discrete_dare() -> None:
    """验证 LQR.md 第 10、11、14 章：连续 CARE 与六状态轮腿 1 ms 离散 DARE。"""
    # 1. 2-state 双积分器连续 LQR 解析与数值验证
    A2 = np.array([[0.0, 1.0], [0.0, 0.0]])
    B2 = np.array([[0.0], [1.0]])
    Q2 = np.diag([1.0, 0.0])
    R2 = np.array([[1.0]])
    P2 = solve_continuous_are(A2, B2, Q2, R2)
    K2 = np.linalg.solve(R2, B2.T @ P2)
    # 解析解：K = [1, sqrt(2)], 极点 -sqrt(2)/2 +- i*sqrt(2)/2
    assert np.allclose(K2, [[1.0, np.sqrt(2.0)]], atol=1e-10)
    assert np.max(np.real(np.linalg.eigvals(A2 - B2 @ K2))) < -0.7

    # 2. LQR.md 第 11 & 14 章 6 状态轮腿教学模型
    M0 = np.array([[29.044444, 3.44, 1.00], [3.44, 0.5584, 0.15], [1.00, 0.15, 0.55]])
    K_grav = np.diag([0.0, 33.712, 9.8])
    B_u = np.array([[16.666667, 0.0], [-1.0, 1.0], [0.0, -1.0]])
    D_mat = np.linalg.solve(M0, K_grav)
    E_mat = np.linalg.solve(M0, B_u)

    A = np.zeros((6, 6))
    B = np.zeros((6, 2))
    A[0, 1] = 1.0
    A[2, 3] = 1.0
    A[4, 5] = 1.0
    # 状态顺序 [theta, dtheta, s, ds, phi, dphi] 对应二阶行 [s(0), theta(1), phi(2)]
    A[1, [2, 0, 4]] = D_mat[1, :]
    A[3, [2, 0, 4]] = D_mat[0, :]
    A[5, [2, 0, 4]] = D_mat[2, :]
    B[1, :] = E_mat[1, :]
    B[3, :] = E_mat[0, :]
    B[5, :] = E_mat[2, :]

    assert np.isclose(A[1, 0], 226.198509, atol=1e-4)
    assert np.isclose(A[1, 4], -4.025242, atol=1e-4)

    # 增广矩阵指数精确 ZOH (Ts = 0.001)
    Ts = 0.001
    aug = np.zeros((8, 8))
    aug[:6, :6] = A
    aug[:6, 6:] = B
    M_exp = expm(aug * Ts)
    Ad = M_exp[:6, :6]
    Bd = M_exp[:6, 6:]
    assert np.isclose(Ad[0, 0], 1.00011310, atol=1e-6)
    assert np.isclose(Ad[1, 0], 0.22620705, atol=1e-5)

    Qc = np.diag([300.0, 20.0, 80.0, 10.0, 400.0, 20.0])
    Rc = np.diag([0.5, 0.5])
    Qd, Rd = Ts * Qc, Ts * Rc
    Pd = solve_discrete_are(Ad, Bd, Qd, Rd)
    Kd = np.linalg.solve(Rd + Bd.T @ Pd @ Bd, Bd.T @ Pd @ Ad)

    # 反向 Riccati 递推收敛到 DARE 解（最慢极点 0.998752 -> 需足够迭代步）
    P_rec = Qd.copy()
    for _ in range(15000):
        K_tmp = np.linalg.solve(Rd + Bd.T @ P_rec @ Bd, Bd.T @ P_rec @ Ad)
        P_rec = Qd + Ad.T @ P_rec @ Ad - Ad.T @ P_rec @ Bd @ K_tmp
    assert np.allclose(P_rec, Pd, atol=1e-6)

    e_k = np.array([0.01, 0.10, 0.02, 0.03, -0.01, -0.04])
    u_k = -Kd @ e_k
    assert np.allclose(u_k, [1.606483, -1.055498], atol=1e-4)
    assert np.max(np.abs(np.linalg.eigvals(Ad - Bd @ Kd))) < 1.0


def test_convex_mpc_3step_and_unconstrained_lqr() -> None:
    """验证 MPC WBC.md 第 6.8 与 6.10 节：三步稠密 MPC、KKT 上界激活、ADMM 与 Bellman 等价。"""
    Mp = np.ones((4, 1))
    Cp = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [1.0, 1.0, 1.0],
        ]
    )
    X_ref = np.array([0.0, 1.0, 2.0, 3.0])
    x0 = 0.0
    e = Mp[:, 0] * x0 - X_ref
    H = Cp.T @ Cp + np.eye(3)
    g = Cp.T @ e

    assert np.allclose(H, [[4, 2, 1], [2, 3, 1], [1, 1, 2]])
    assert np.allclose(g, [-6.0, -5.0, -3.0])

    # 无约束 QP
    U_free = -np.linalg.solve(H, g)
    assert np.allclose(U_free, np.array([12.0, 11.0, 8.0]) / 13.0)

    # 约束 QP (|uk| <= 0.8): ADMM (As=I, rho=1) 100 步收敛到 KKT 最优解 [0.8, 0.8, 0.7]
    za = np.zeros(3)
    y = np.zeros(3)
    H_rho = H + np.eye(3)
    for it in range(100):
        U = np.linalg.solve(H_rho, -g + za - y)
        za = np.clip(U + y, -0.8, 0.8)
        y = y + U - za
        if it == 0:
            assert np.allclose(U, np.array([35.0, 31.0, 21.0]) / 43.0)
    assert np.allclose(za, [0.8, 0.8, 0.7], atol=1e-8)
    assert np.allclose(y, [0.5, 0.3, 0.0], atol=1e-8)

    # 第 6.10 节：无约束零参考 N 步 MPC 首步与有限时域反向 Riccati 等价
    Ad_s, Bd_s, Q_s, R_s, Qf_s = 1.05, 0.25, 4.0, 0.5, 6.0
    P = Qf_s
    gains = []
    for _ in range(4):
        K_s = (Bd_s * P * Ad_s) / (R_s + Bd_s * P * Bd_s)
        P = Q_s + Ad_s * P * Ad_s - Ad_s * P * Bd_s * K_s
        gains.append(K_s)
    u0_riccati = -gains[-1] * 1.0

    # 稠密 QP 验证同一无约束问题 (x0=1, N=4)
    A_qp = np.array([Ad_s**k for k in range(5)]).reshape(-1, 1)
    B_qp = np.zeros((5, 4))
    for i in range(1, 5):
        for j in range(i):
            B_qp[i, j] = (Ad_s ** (i - 1 - j)) * Bd_s
    Q_bar = np.diag([Q_s, Q_s, Q_s, Q_s, Qf_s])
    R_bar = np.eye(4) * R_s
    U_mpc = -np.linalg.solve(B_qp.T @ Q_bar @ B_qp + R_bar, B_qp.T @ Q_bar @ A_qp[:, 0])
    assert np.isclose(U_mpc[0], u0_riccati, atol=1e-10)


def test_wbc_hqp_2r_and_quadruped() -> None:
    """验证 机械臂.md 第 12.5–12.6 节与 MPC WBC.md 第 7.6、7.9 节 WBC 与 HQP 算例。"""
    # 1. 2R 打磨受限 WBC 算例 (机械臂.md 12.5)
    M0, _, G0 = dynamics_2r(np.array([0.0, np.pi / 2.0]), np.zeros(2))
    # 法向向外 no = -n = [0, -1], Jc = no^T Jv = [-0.5, 0], lam_c = 5 N
    Jc = np.array([-0.5, 0.0])
    # a_1 = 0, -0.4 * a_2 = 2 -> a_2 = -5
    tau_unconstrained = M0 @ np.array([0.0, -5.0]) + G0 - Jc * 5.0
    assert np.allclose(tau_unconstrained, [12.04333333, -0.26666667], atol=1e-6)
    # 施加 |tau2| <= 0.2 Nm -> 0.0533333 * a_2 >= -0.2 -> a_2 >= -3.75
    a2_constrained = -0.2 / D_2R
    tau_constrained = M0 @ np.array([0.0, a2_constrained]) + G0 - Jc * 5.0
    assert np.isclose(a2_constrained, -3.75, atol=1e-8)
    assert np.allclose(tau_constrained, [12.11, -0.2], atol=1e-6)

    # 2. 冲突任务加权 compromise: w1=100, w2=1
    u_w = (100.0 - 1.0) / (100.0 + 1.0)
    assert np.isclose(u_w, 0.980198, atol=1e-6)

    # 3. 四足一维垂直 WBC 算例 (MPC WBC.md 7.6)
    # a_z = a_l = a, F = 40 + 3a, t = 30 + 3a; min 0.5*(a-1)^2 + 0.5*(3a)^2 -> a=0.1
    a_uncon = 0.1
    assert np.allclose([a_uncon, 40 + 3 * a_uncon, 30 + 3 * a_uncon], [0.1, 40.3, 30.3])
    # 上界 t <= 30.15 -> a <= 0.05 -> a = 0.05, F = 40.15, t = 30.15
    a_con = 0.05
    assert np.allclose([a_con, 40 + 3 * a_con, 30 + 3 * a_con], [0.05, 40.15, 30.15])

    # 4. 三级递归零空间逐矩阵验证 (MPC WBC.md 7.9)
    J_list = [np.array([[1.0, -1.0, 0.0]]), np.array([[1.0, 0.0, 0.0]]), np.array([[1.0, 0.0, -1.0]])]
    b_list = [0.0, 2.0, 1.0]
    x = np.zeros(3)
    N = np.eye(3)
    for Ji, bi in zip(J_list, b_list):
        K = Ji @ N
        K_pinv = np.linalg.pinv(K)
        x = x + N @ K_pinv @ (bi - Ji @ x)
        N = N - K_pinv @ K
    assert np.allclose(x, [2.0, 2.0, 1.0], atol=1e-10)
    assert np.allclose(N, np.zeros((3, 3)), atol=1e-10)


def test_nmpc_cmm_two_round_sqp() -> None:
    """验证 MPC WBC.md 第 8.8 节：CMM 滑动质量两轮 GN-SQP 与末端动量效应。"""
    # 0.5*(x1-2)^2 + 0.5*u^2 s.t. c = u^2 - x1 = 0, 0 <= u <= 1.3
    x1, u, lam = 1.0, 1.0, 0.0
    history = []
    for _ in range(15):
        G_res = np.array([x1 - 2.0 - lam, u + 2.0 * u * lam, u**2 - x1])
        Jc = np.array([[-1.0, 2.0 * u]])
        kkt = np.block([[np.eye(2), Jc.T], [Jc, np.zeros((1, 1))]])
        step = np.linalg.solve(kkt, -G_res)
        x1, u, lam = x1 + step[0], u + step[1], lam + step[2]
        history.append((x1, u, lam))

    assert np.allclose(history[0], [1.4, 1.2, -0.6], atol=1e-10)
    assert np.allclose(history[1], [1.49112426, 1.22130178, -0.50887574], atol=1e-6)
    assert np.allclose(history[-1], [1.5, np.sqrt(1.5), -0.5], atol=1e-9)

    z1 = -x1 / 8.0
    vb = -(u * u) / 4.0
    ab = -(u * u) / 4.0
    assert np.isclose(z1, -0.1875, atol=1e-9)
    assert np.isclose(vb, -0.375, atol=1e-9)
    assert np.isclose(ab, -0.375, atol=1e-9)
    # 检验 scipy.optimize.minimize 求解原 NLP 一致
    res = minimize(
        lambda z: 0.5 * (z[0] - 2.0) ** 2 + 0.5 * z[1] ** 2,
        x0=[1.0, 1.0],
        bounds=[(None, None), (0.0, 1.3)],
        constraints={"type": "eq", "fun": lambda z: z[1] ** 2 - z[0]},
        options={"ftol": 1e-12},
    )
    assert res.success and np.allclose(res.x, [1.5, np.sqrt(1.5)], atol=1e-6)
