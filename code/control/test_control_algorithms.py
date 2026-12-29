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
    # 1. 2-state 双积分器连续 LQR 解析、Lyapunov 恒等式与 Kalman 返回差验证
    def check_care_identities(
        A_sys: np.ndarray,
        B_sys: np.ndarray,
        Q_sys: np.ndarray,
        R_sys: np.ndarray,
        P_sys: np.ndarray,
        K_sys: np.ndarray,
        *,
        is_siso: bool = False,
    ) -> None:
        A_cl = A_sys - B_sys @ K_sys
        lyap_lhs = A_cl.T @ P_sys + P_sys @ A_cl
        lyap_rhs = -(Q_sys + K_sys.T @ R_sys @ K_sys)
        assert np.allclose(lyap_lhs, lyap_rhs, atol=1e-10)

        n_s, n_u = B_sys.shape
        I_n = np.eye(n_s, dtype=complex)
        I_u = np.eye(n_u, dtype=complex)
        for omega in (0.1, 1.0, 5.0, 20.0):
            s = 1j * omega
            res_pos = np.linalg.inv(s * I_n - A_sys)
            res_neg = np.linalg.inv(-s * I_n - A_sys)
            L_pos = K_sys @ res_pos @ B_sys
            L_neg = K_sys @ res_neg @ B_sys
            lhs = (I_u + L_neg).T @ R_sys @ (I_u + L_pos)
            rhs = R_sys + B_sys.T @ res_neg.T @ Q_sys @ res_pos @ B_sys
            assert np.allclose(lhs, rhs, atol=1e-10)
            # Hermitian PSD excess: [I + L(-jw)]^T R_c [I + L(jw)] >= R_c
            diff_herm = 0.5 * ((lhs - R_sys) + (lhs - R_sys).conj().T)
            assert float(np.min(np.linalg.eigvalsh(diff_herm))) >= -1e-11
            if is_siso:
                assert abs(1.0 + L_pos[0, 0]) >= 1.0 - 1e-12

    A2 = np.array([[0.0, 1.0], [0.0, 0.0]])
    B2 = np.array([[0.0], [1.0]])
    for q_val, r_val in ((100.0, 1.0), (1.0, 1.0), (0.04, 1.0), (100.0, 100.0)):
        Q2 = np.diag([q_val, 0.0])
        R2 = np.array([[r_val]])
        P2 = solve_continuous_are(A2, B2, Q2, R2)
        K2 = np.linalg.solve(R2, B2.T @ P2)
        ratio = q_val / r_val
        assert np.allclose(K2, [[np.sqrt(ratio), np.sqrt(2.0 * np.sqrt(ratio))]], atol=1e-10)
        assert np.max(np.real(np.linalg.eigvals(A2 - B2 @ K2))) < 0.0
        check_care_identities(A2, B2, Q2, R2, P2, K2, is_siso=True)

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
    Pc = solve_continuous_are(A, B, Qc, Rc)
    Kc = np.linalg.solve(Rc, B.T @ Pc)
    check_care_identities(A, B, Qc, Rc, Pc, Kc, is_siso=False)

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

    # Bellman 值函数恒等式: e_k^T P_d e_k = e_k^T Q_d e_k + (u_k^*)^T R_d u_k^* + (e_{k+1}^*)^T P_d e_{k+1}^*
    rng_dare = np.random.default_rng(123)
    for e_vec in [e_k] + [rng_dare.normal(scale=0.1, size=6) for _ in range(4)]:
        u_star = -Kd @ e_vec
        e_next = Ad @ e_vec + Bd @ u_star
        v_lhs = float(e_vec @ Pd @ e_vec)
        v_rhs = float(e_vec @ Qd @ e_vec + u_star @ Rd @ u_star + e_next @ Pd @ e_next)
        assert np.isclose(v_lhs, v_rhs, atol=1e-12)

    # 3. 离散LQR与DARE.md §3 倒立摆算例 (ddtheta = 20*theta + u, Ts = 0.10 s)
    Ap = np.array([[0.0, 1.0], [20.0, 0.0]])
    Bp = np.array([[0.0], [1.0]])
    Qcp = np.diag([400.0, 1.0])
    Rcp = np.array([[0.01]])
    Ts_p = 0.10
    aug_p = np.zeros((3, 3))
    aug_p[:2, :2] = Ap
    aug_p[:2, 2:] = Bp
    M_exp_p = expm(aug_p * Ts_p)
    Ad_p, Bd_p = M_exp_p[:2, :2], M_exp_p[:2, 2:]
    Pc_p = solve_continuous_are(Ap, Bp, Qcp, Rcp)
    Kc_p = np.linalg.solve(Rcp, Bp.T @ Pc_p)
    eigs_kc_p = np.linalg.eigvals(Ad_p - Bd_p @ Kc_p)
    assert np.max(np.abs(eigs_kc_p)) > 1.0
    assert np.isclose(np.min(np.real(eigs_kc_p)), -1.51356468, atol=1e-4)

    Qd_p, Rd_p = Ts_p * Qcp, Ts_p * Rcp
    Pd_p = solve_discrete_are(Ad_p, Bd_p, Qd_p, Rd_p)
    Kd_p = np.linalg.solve(Rd_p + Bd_p.T @ Pd_p @ Bd_p, Bd_p.T @ Pd_p @ Ad_p)
    eigs_kd_p = np.linalg.eigvals(Ad_p - Bd_p @ Kd_p)
    assert np.all(np.abs(eigs_kd_p) < 1.0)
    assert np.allclose(np.abs(eigs_kd_p), 0.32955278, atol=1e-4)
    for e_vec in (np.array([0.1, -0.2]), np.array([-0.05, 0.4])):
        u_star = -Kd_p @ e_vec
        e_next = Ad_p @ e_vec + Bd_p @ u_star
        assert np.isclose(
            float(e_vec @ Pd_p @ e_vec),
            float(e_vec @ Qd_p @ e_vec + u_star @ Rd_p @ u_star + e_next @ Pd_p @ e_next),
            atol=1e-12,
        )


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


def test_mpc_wbc_bridge_and_relaxed_barrier() -> None:
    """验证 MPC与WBC耦合架构及OCS2.md §3.3 贯穿算例与 NMPC与SQP.md §4.2 松弛障碍函数。"""
    # 1. 一维垂直伸缩腿 MPC->CMM->WBC->混合限幅->延迟外推贯穿算例
    m, g = 4.0, 10.0
    Ab, Aj = 4.0, -1.0
    h_com_d, vj_d, vj_prev, dt_wbc, F_d = 0.30, 0.40, 0.394, 0.002, 49.0

    ddq_j_d = (vj_d - vj_prev) / dt_wbc
    dh_G_d = F_d - m * g
    dz_d = (m * h_com_d - Aj * vj_d) / Ab
    ddz_d = (dh_G_d - Aj * ddq_j_d) / Ab
    ddz_naive = dh_G_d / Ab

    assert np.isclose(ddq_j_d, 3.0, atol=1e-10)
    assert np.isclose(dz_d, 0.40, atol=1e-10)
    assert np.isclose(ddz_d, 3.00, atol=1e-10)
    assert np.isclose(ddz_naive, 2.25, atol=1e-10)
    assert np.isclose((ddz_naive - ddz_d) / ddz_d, -0.25, atol=1e-10)

    # WBC 实测状态重分配 (t_max = 36.0 N)
    z_hat, dz_hat, t_max = 0.295, 0.35, 36.0
    t_uncon = 30.0 + 3.0 * ddz_d
    a_wbc = (t_max - 30.0) / 3.0
    F_wbc = 40.0 + 3.0 * a_wbc
    t_wbc = 30.0 + 3.0 * a_wbc
    assert np.isclose(t_uncon, 39.0, atol=1e-10)
    assert np.isclose(a_wbc, 2.0, atol=1e-10)
    assert np.isclose(F_wbc, 46.0, atol=1e-10)
    assert np.isclose(t_wbc, 36.0, atol=1e-10)

    # 底层混合阻尼溢出与末级限幅 (Kp=0, Kd=3.0 N*s/m)
    Kd = 3.0
    t_raw = t_wbc + Kd * (vj_d - dz_hat)
    t_cmd = min(t_raw, t_max)
    assert np.isclose(t_raw, 36.15, atol=1e-10)
    assert np.isclose(t_cmd, 36.0, atol=1e-10)

    # 8 ms 延迟前向状态外推
    tau_mpc = 0.008
    z_ext = z_hat + dz_hat * tau_mpc + 0.5 * a_wbc * tau_mpc**2
    v_ext = dz_hat + a_wbc * tau_mpc
    assert np.isclose(z_ext, 0.297864, atol=1e-9)
    assert np.isclose(v_ext, 0.366, atol=1e-9)

    # 2. RelaxedBarrierPenalty (mu=1.0, delta=0.25) C2 连续性与数值校验
    mu, delta = 1.0, 0.25

    def rbp(h: float) -> float:
        if h > delta:
            return float(-mu * np.log(h))
        return float(0.5 * mu * (((h - 2.0 * delta) / delta) ** 2 - 1.0) - mu * np.log(delta))

    def rbp_d1(h: float) -> float:
        return float(-mu / h) if h > delta else float(mu * (h - 2.0 * delta) / (delta**2))

    def rbp_d2(h: float) -> float:
        return float(mu / (h**2)) if h > delta else float(mu / (delta**2))

    assert np.isclose(rbp(1.0), 0.0, atol=1e-10)
    assert np.isclose(rbp(0.5), np.log(2.0), atol=1e-10)
    assert np.isclose(rbp(0.25), 1.3862943611, atol=1e-8)
    assert np.isclose(rbp(0.0), 2.8862943611, atol=1e-8)
    assert np.isclose(rbp(-0.25), 5.3862943611, atol=1e-8)
    # 衔接点 h=delta 左右 C2 连续
    eps = 1e-8
    assert np.isclose(rbp(delta + eps), rbp(delta - eps), atol=1e-6)
    assert np.isclose(rbp_d1(delta + eps), -4.0, atol=1e-6)
    assert np.isclose(rbp_d1(delta - eps), -4.0, atol=1e-6)
    assert np.isclose(rbp_d2(delta + eps), 16.0, atol=1e-5)
    assert np.isclose(rbp_d2(delta - eps), 16.0, atol=1e-5)


def test_vmc_leg_torque_and_constrained_grasp_qp() -> None:
    """验证 虚拟模型控制VMC与足力分配.md：单腿虚拟弹簧力矩符号与约束 Grasp QP 分配。"""
    # 1. 平面 2R 单腿 VMC 符号校验 (x=l1*sin(q1)+l2*sin(q1+q2), z=-l1*cos(q1)-l2*cos(q1+q2))
    l1, l2 = 0.25, 0.25
    q = np.array([-np.pi / 6.0, np.pi / 3.0])
    x = l1 * np.sin(q[0]) + l2 * np.sin(q[0] + q[1])
    z = -l1 * np.cos(q[0]) - l2 * np.cos(q[0] + q[1])
    assert np.allclose([x, z], [0.0, -0.25 * np.sqrt(3.0)], atol=1e-10)

    J = np.array(
        [
            [l1 * np.cos(q[0]) + l2 * np.cos(q[0] + q[1]), l2 * np.cos(q[0] + q[1])],
            [l1 * np.sin(q[0]) + l2 * np.sin(q[0] + q[1]), l2 * np.sin(q[0] + q[1])],
        ]
    )
    # 机身下沉导致足端相对位置误差 e_p = p_d - p = [-0.01, -0.02] m
    Kp_leg = np.diag([500.0, 800.0])
    e_p = np.array([-0.01, -0.02])
    f_foot_on_ground = Kp_leg @ e_p  # [-5, -16] N
    f_grf = -f_foot_on_ground  # [5, 16] N (地面对足端反作用力)
    tau_leg = J.T @ f_foot_on_ground
    assert np.allclose(tau_leg, -J.T @ f_grf, atol=1e-12)
    assert np.allclose(tau_leg, [-2.16506351, -3.08253175], atol=1e-6)

    # 2. 矢状面 2 腿手算算例：前足 (+0.20, -0.25), 后足 (-0.20, -0.25), w_d = [20, 120, 12]
    # f_Fz + f_Rz = 120, -0.25*(f_Fx + f_Rx) - 0.20*f_Fz + 0.20*f_Rz = 12 -> f_Rz = 102.5, f_Fz = 17.5
    f_Fz, f_Rz = 17.5, 102.5
    mu = 0.5
    assert np.isclose(mu * f_Fz, 8.75)
    assert np.isclose(mu * f_Rz, 51.25)
    assert 10.0 > mu * f_Fz  # 均分水平力 10 N 会在前足打滑

    # 3. 四足 3D 约束 Grasp QP vs 无约束最小范数 + 后置裁剪对比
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
    w_des = np.array([40.0, 0.0, 120.0, 16.0, 0.0, 0.0])
    mu_3d = 0.45

    f_min = G.T @ np.linalg.solve(G @ G.T, w_des)
    assert f_min.reshape(4, 3)[1, 2] < -9.0  # FR 出现负法向拉力 (-9.17 N)

    f_clamp = f_min.reshape(4, 3).copy()
    f_clamp[:, 2] = np.clip(f_clamp[:, 2], 0.0, 200.0)
    f_clamp[:, 0] = np.clip(f_clamp[:, 0], -mu_3d * f_clamp[:, 2], mu_3d * f_clamp[:, 2])
    f_clamp[:, 1] = np.clip(f_clamp[:, 1], -mu_3d * f_clamp[:, 2], mu_3d * f_clamp[:, 2])
    w_clamp = G @ f_clamp.ravel()
    assert np.allclose(w_clamp, [27.125, 0.0, 129.16666667, 14.625, 1.38541667, -1.93125], atol=1e-6)
    clamp_err = np.linalg.norm(w_clamp - w_des)
    assert clamp_err > 15.0

    W = np.diag([1.0, 1.0, 1.0, 10.0, 10.0, 10.0])
    cons = []
    for i in range(4):
        k = 3 * i
        cons.append({"type": "ineq", "fun": lambda f, k=k: f[k + 2]})
        cons.append({"type": "ineq", "fun": lambda f, k=k: 200.0 - f[k + 2]})
        cons.append({"type": "ineq", "fun": lambda f, k=k: mu_3d * f[k + 2] - f[k]})
        cons.append({"type": "ineq", "fun": lambda f, k=k: mu_3d * f[k + 2] + f[k]})
        cons.append({"type": "ineq", "fun": lambda f, k=k: mu_3d * f[k + 2] - f[k + 1]})
        cons.append({"type": "ineq", "fun": lambda f, k=k: mu_3d * f[k + 2] + f[k + 1]})

    res = minimize(
        lambda f: 0.5 * (G @ f - w_des) @ W @ (G @ f - w_des) + 0.5 * 1e-6 * (f @ f),
        f_clamp.ravel(),
        constraints=cons,
        method="SLSQP",
        options={"ftol": 1e-14, "maxiter": 500},
    )
    assert res.success
    f_qp = res.x.reshape(4, 3)
    qp_err = np.linalg.norm(G @ res.x - w_des)
    assert qp_err < 1e-3
    assert np.all(f_qp[:, 2] >= -1e-9)
    assert np.all(np.abs(f_qp[:, 0]) <= mu_3d * f_qp[:, 2] + 1e-8)
    assert np.all(np.abs(f_qp[:, 1]) <= mu_3d * f_qp[:, 2] + 1e-8)

    # 4. 单腿点接触秩亏验证：rank(A_1leg) = 3 < 6
    A_1leg = G[:, :3]
    assert np.linalg.matrix_rank(A_1leg) == 3


def test_ilqr_ddp_2step_and_pendulum() -> None:
    """验证 迭代LQR与微分动态规划iLQR.md：两步标量解析算例与单摆摆起 iLQR 收敛。"""
    # 1. 两步非线性标量算例: x_{k+1} = x_k + u_k - 0.2 * x_k^2
    def f_step(x: float, u: float) -> float:
        return x + u - 0.2 * x * x

    def cost_2step(u_seq: np.ndarray, x0: float = 1.0) -> float:
        xs = [x0]
        for uk in u_seq:
            xs.append(f_step(xs[-1], float(uk)))
        return 0.5 * (xs[0] ** 2 + xs[1] ** 2) + 0.5 * float(np.sum(u_seq**2)) + 2.0 * (xs[2] ** 2)

    x0 = 1.0
    u_nom = np.array([0.0, 0.0])
    xs_nom = np.array([x0, f_step(x0, 0.0), f_step(f_step(x0, 0.0), 0.0)])
    assert np.allclose(xs_nom, [1.0, 0.8, 0.672], atol=1e-12)
    J0 = cost_2step(u_nom)
    assert np.isclose(J0, 1.723168, atol=1e-10)

    def one_pass_2step(use_ddp: bool) -> tuple[np.ndarray, np.ndarray, float]:
        Vx, Vxx = 4.0 * xs_nom[-1], 4.0
        ks, Ks = [0.0, 0.0], [0.0, 0.0]
        for k in (1, 0):
            xk = float(xs_nom[k])
            A = 1.0 - 0.4 * xk
            B = 1.0
            Qx = xk + A * Vx
            Qu = float(u_nom[k]) + B * Vx
            Qxx = 1.0 + A * Vxx * A + (Vx * (-0.4) if use_ddp else 0.0)
            Qux = B * Vxx * A
            Quu = 1.0 + B * Vxx * B
            kk = -Qu / Quu
            Kk = -Qux / Quu
            ks[k], Ks[k] = kk, Kk
            Vx = Qx + Kk * Quu * kk + Kk * Qu + Qux * kk
            Vxx = Qxx + Kk * Quu * Kk + 2.0 * Kk * Qux
        x_new = [x0]
        u_new = []
        for k in (0, 1):
            uk = float(u_nom[k]) + ks[k] + Ks[k] * (x_new[-1] - float(xs_nom[k]))
            u_new.append(uk)
            x_new.append(f_step(x_new[-1], uk))
        return np.array(ks), np.array(Ks), cost_2step(np.array(u_new))

    k_gn, K_gn, J_gn = one_pass_2step(use_ddp=False)
    k_ddp, K_ddp, J_ddp = one_pass_2step(use_ddp=True)
    assert np.allclose(k_gn, [-0.49181661, -0.5376], atol=1e-6)
    assert np.allclose(K_gn, [-0.34682684, -0.544], atol=1e-6)
    assert np.isclose(J_gn, 0.70562678, atol=1e-6)
    assert np.allclose(k_ddp, [-0.90024667, -0.5376], atol=1e-6)
    assert J_ddp > J_gn  # DDP 无调节直接步长过冲

    # 2. 单摆摆起 iLQR (m=1, l=1, g=9.81, dt=0.05, N=50)
    m_p, l_p, g_p, dt, N = 1.0, 1.0, 9.81, 0.05, 50
    I_p = m_p * l_p**2

    def pend_step(x: np.ndarray, u: float) -> np.ndarray:
        th, om = float(x[0]), float(x[1])
        acc = (u - m_p * g_p * l_p * np.sin(th)) / I_p
        return np.array([th + dt * om + 0.5 * dt**2 * acc, om + dt * acc])

    def pend_jac(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        th = float(x[0])
        c = -(m_p * g_p * l_p / I_p) * np.cos(th)
        A = np.array([[1.0 + 0.5 * dt**2 * c, dt], [dt * c, 1.0]])
        B = np.array([[0.5 * dt**2 / I_p], [dt / I_p]])
        return A, B

    x_goal = np.array([np.pi, 0.0])
    Q = np.diag([2.0, 0.2])
    Qf = np.diag([80.0, 8.0])
    R = np.array([[0.05]])

    def eval_cost(xs: np.ndarray, us: np.ndarray) -> float:
        dx = xs[:-1] - x_goal
        dxf = xs[-1] - x_goal
        return float(
            0.5 * np.sum(np.einsum("ki,ij,kj->k", dx, Q, dx))
            + 0.5 * float(R[0, 0]) * np.sum(us**2)
            + 0.5 * (dxf @ Qf @ dxf)
        )

    x_init = np.array([0.0, 0.0])
    us = np.zeros((N, 1))
    xs = np.zeros((N + 1, 2))
    xs[0] = x_init
    for k in range(N):
        xs[k + 1] = pend_step(xs[k], float(us[k, 0]))
    J_cur = eval_cost(xs, us)
    J_start = J_cur

    mu_lm = 1e-4
    for _ in range(25):
        Vx = Qf @ (xs[-1] - x_goal)
        Vxx = Qf.copy()
        ks_p = np.zeros((N, 1))
        Ks_p = np.zeros((N, 1, 2))
        dV1, dV2 = 0.0, 0.0
        for k in range(N - 1, -1, -1):
            A, B = pend_jac(xs[k])
            lx = Q @ (xs[k] - x_goal)
            lu = R @ us[k]
            Qx = lx + A.T @ Vx
            Qu = lu + B.T @ Vx
            Qxx = Q + A.T @ Vxx @ A
            Qux = B.T @ Vxx @ A
            Quu = R + B.T @ Vxx @ B
            Quu_reg = Quu + mu_lm * np.eye(1)
            kk = -np.linalg.solve(Quu_reg, Qu)
            Kk = -np.linalg.solve(Quu_reg, Qux)
            ks_p[k], Ks_p[k] = kk, Kk
            dV1 += float(kk @ Qu)
            dV2 += float(0.5 * kk @ Quu @ kk)
            Vx = Qx + Kk.T @ Quu @ kk + Kk.T @ Qu + Qux.T @ kk
            Vxx = Qxx + Kk.T @ Quu @ Kk + Kk.T @ Qux + Qux.T @ Kk
            Vxx = 0.5 * (Vxx + Vxx.T)

        for alpha in (1.0, 0.5, 0.25, 0.125, 0.0625):
            xs_try = np.zeros_like(xs)
            us_try = np.zeros_like(us)
            xs_try[0] = x_init
            for k in range(N):
                us_try[k] = us[k] + alpha * ks_p[k] + Ks_p[k] @ (xs_try[k] - xs[k])
                xs_try[k + 1] = pend_step(xs_try[k], float(us_try[k, 0]))
            J_try = eval_cost(xs_try, us_try)
            expected = alpha * dV1 + alpha**2 * dV2
            if J_try < J_cur and (expected >= 0 or (J_try - J_cur) <= 1e-4 * expected):
                xs, us, J_cur = xs_try, us_try, J_try
                break

    assert J_cur < 0.2 * J_start
    assert abs(xs[-1, 0] - np.pi) < 0.01
    assert abs(xs[-1, 1]) < 0.02

    # 3. 含正则化 (mu > 0) 未消元式 (4) 核验：证明不能假设 Q_u + Q_uu k_k = 0
    # (a) 单步非线性算例 (N=1, f(x,u) = x + u - 0.2*u^2): alpha -> 0 方向导数与二阶曲率精确匹配 dV1, dV2
    def f_1step(x_v: float, u_v: float) -> float:
        return x_v + u_v - 0.2 * (u_v**2)

    def J_1step(u_v: float, x_init_1: float = 0.8) -> float:
        x1 = f_1step(x_init_1, u_v)
        return 0.5 * (x_init_1**2 + u_v**2) + 2.0 * (x1**2)

    u_bar_1 = 0.3
    x1_bar = f_1step(0.8, u_bar_1)
    Vx_1, Vxx_1 = 4.0 * x1_bar, 4.0
    fu_1, fuu_1 = 1.0 - 0.4 * u_bar_1, -0.4
    Qu_1 = u_bar_1 + fu_1 * Vx_1
    Quu_1 = 1.0 + fu_1 * Vxx_1 * fu_1 + Vx_1 * fuu_1
    mu_1 = 3.0
    k_1 = -Qu_1 / (Quu_1 + mu_1)
    dV1_1 = k_1 * Qu_1
    dV2_1 = 0.5 * k_1 * Quu_1 * k_1
    h_fd = 1e-5
    J0_1 = J_1step(u_bar_1)
    d1_fd = (J_1step(u_bar_1 + h_fd * k_1) - J_1step(u_bar_1 - h_fd * k_1)) / (2.0 * h_fd)
    d2_fd = 0.5 * (J_1step(u_bar_1 + h_fd * k_1) - 2.0 * J0_1 + J_1step(u_bar_1 - h_fd * k_1)) / (h_fd**2)
    assert np.isclose(dV1_1, d1_fd, atol=1e-6)
    assert np.isclose(dV2_1, d2_fd, atol=1e-6)
    assert abs(0.5 * k_1 * (Quu_1 + mu_1) * k_1 - d2_fd) > 0.1

    # (b) 多步式 (4) 未消元回传 (Quu + mu*I 与 Vxx + mu*I 两种注入方式) vs 消元错式对比
    for reg_mode in ("Quu", "Vxx"):
        for use_ddp_2 in (True, False):
            mu_reg = 2.0
            Vx_u, Vxx_u = 4.0 * xs_nom[-1], 4.0
            Vx_e, Vxx_e = Vx_u, Vxx_u
            Vx_a0 = Vx_u
            ks_u, Ks_u = [0.0, 0.0], [0.0, 0.0]
            dV1_u, dV2_u, dV1_e, dV2_e, dV1_a0 = 0.0, 0.0, 0.0, 0.0, 0.0
            for k in (1, 0):
                xk = float(xs_nom[k])
                A_k, B_k = 1.0 - 0.4 * xk, 1.0
                Qx_k = xk + A_k * Vx_u
                Qu_k = float(u_nom[k]) + B_k * Vx_u
                Qxx_k = 1.0 + A_k * Vxx_u * A_k + (Vx_u * (-0.4) if use_ddp_2 else 0.0)
                Qux_k = B_k * Vxx_u * A_k
                Quu_k = 1.0 + B_k * Vxx_u * B_k
                if reg_mode == "Quu":
                    Qux_reg, Quu_reg = Qux_k, Quu_k + mu_reg
                else:
                    Qux_reg = B_k * (Vxx_u + mu_reg) * A_k
                    Quu_reg = 1.0 + B_k * (Vxx_u + mu_reg) * B_k
                kk_u = -Qu_k / Quu_reg
                Kk_u = -Qux_reg / Quu_reg
                ks_u[k], Ks_u[k] = kk_u, Kk_u
                dV1_u += kk_u * Qu_k
                dV2_u += 0.5 * kk_u * Quu_k * kk_u
                # 未消元式 (4)
                Vx_u = Qx_k + Kk_u * Quu_k * kk_u + Kk_u * Qu_k + Qux_k * kk_u
                Vxx_u = Qxx_k + Kk_u * Quu_k * Kk_u + 2.0 * Kk_u * Qux_k
                # alpha -> 0 纯一阶方向灵敏度跟踪
                Qu_a0 = float(u_nom[k]) + B_k * Vx_a0
                dV1_a0 += kk_u * Qu_a0
                Vx_a0 = (xk + A_k * Vx_a0) + Kk_u * Qu_a0
                # 错用消元式 (假设 Qu + Quu*kk = 0)
                Qx_e, Qu_e = xk + A_k * Vx_e, float(u_nom[k]) + B_k * Vx_e
                Qxx_e = 1.0 + A_k * Vxx_e * A_k + (Vx_e * (-0.4) if use_ddp_2 else 0.0)
                Qux_e, Quu_e = B_k * Vxx_e * A_k, 1.0 + B_k * Vxx_e * B_k
                Quu_er = Quu_e + mu_reg if reg_mode == "Quu" else 1.0 + B_k * (Vxx_e + mu_reg) * B_k
                Qux_er = Qux_e if reg_mode == "Quu" else B_k * (Vxx_e + mu_reg) * A_k
                kk_e, Kk_e = -Qu_e / Quu_er, -Qux_er / Quu_er
                dV1_e += kk_e * Qu_e
                dV2_e += 0.5 * kk_e * Quu_er * kk_e
                Vx_e = Qx_e + Kk_e * Qu_e
                Vxx_e = Qxx_e + Kk_e * Qux_e

            def rollout_cl_2(alpha_v: float) -> float:
                x_new = [x0]
                u_new = []
                for idx in (0, 1):
                    uk = float(u_nom[idx]) + alpha_v * ks_u[idx] + Ks_u[idx] * (x_new[-1] - float(xs_nom[idx]))
                    u_new.append(uk)
                    x_new.append(f_step(x_new[-1], uk))
                return cost_2step(np.array(u_new))

            d1_cl = (rollout_cl_2(h_fd) - rollout_cl_2(-h_fd)) / (2.0 * h_fd)
            assert np.isclose(dV1_a0, d1_cl, atol=1e-6)
            if use_ddp_2:
                d2_cl = 0.5 * (rollout_cl_2(h_fd) - 2.0 * J0 + rollout_cl_2(-h_fd)) / (h_fd**2)
                # 完整 DDP 下式 (4) dV1 + dV2 精确还原闭合二阶展开预测，而消元错式严重失真
                assert np.isclose(dV1_u + dV2_u, d1_cl + d2_cl, atol=1e-6)
                assert abs((dV1_e + dV2_e) - (d1_cl + d2_cl)) > 0.15
