"""第八、九批工程实现与个人项目集合核心数值与机制验证测试。"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.linalg import expm, qr, solve_continuous_are, solve_discrete_are


# ---------------------------------------------------------------------------
# 1. 电机摩擦前馈最小二乘辨识与混合命令二次限幅
# ---------------------------------------------------------------------------
def test_motor_feedforward_lsq_and_torque_clip() -> None:
    rng = np.random.default_rng(seed=42)
    ks_true, kv_true, ka_true = 0.35, 0.082, 0.015

    vel = np.concatenate([np.linspace(-6.0, -0.5, 25), np.linspace(0.5, 6.0, 25)])
    acc = rng.normal(loc=0.0, scale=8.0, size=vel.shape)
    phi = np.column_stack([np.sign(vel), vel, acc])
    u_meas = phi @ np.array([ks_true, kv_true, ka_true])

    # QR 分解稳定求解最小二乘 Phi * theta = u_meas
    q_mat, r_mat = qr(phi, mode="economic")
    theta_hat = np.linalg.solve(r_mat, q_mat.T @ u_meas)
    assert np.allclose(theta_hat, [ks_true, kv_true, ka_true], rtol=1e-12, atol=1e-12)

    # 验证平滑库仑符号函数 tanh(v/eps) 在高速区趋近 sgn(v)，在零点严格连续为 0
    assert np.isclose(np.tanh(0.0 / 0.05), 0.0, atol=1e-15)
    assert np.isclose(np.tanh(5.0 / 0.05), 1.0, atol=1e-12)

    # 验证 MPC WBC.md §9.9 混合力矩叠加与二次限幅算例
    tau_wbc = 12.0
    v_des, v_meas, kd = 1.0, 0.5, 3.0
    tau_raw = tau_wbc + kd * (v_des - v_meas)
    assert np.isclose(tau_raw, 13.5, atol=1e-12)
    tau_cmd = float(np.clip(tau_raw, -13.0, 13.0))
    assert np.isclose(tau_cmd, 13.0, atol=1e-12)


# ---------------------------------------------------------------------------
# 2. 多频率 MRT 策略插值与差速底盘运动学前馈映射
# ---------------------------------------------------------------------------
def test_multirate_mrt_interpolation_and_diff_drive() -> None:
    # NMPC 离散节点间隔 15 ms，WBC 在 t = 8 ms 查询（alpha = 8 / 15）
    dt_node, t_query = 0.015, 0.008
    alpha = t_query / dt_node
    x0 = np.array([0.0, 0.0, 0.40, 0.20, 0.0, 0.0])
    x1 = np.array([0.015, 0.0, 0.40, 0.20, 0.0, -0.30])
    xd = (1.0 - alpha) * x0 + alpha * x1
    expected = x0 + (8.0 / 15.0) * (x1 - x0)
    assert np.allclose(xd, expected, atol=1e-12)

    # 差速底盘正逆运动学互逆校验
    r_wheel, track_width = 0.08, 0.46
    v_d, omega_d = 1.25, -0.80
    omega_r = (v_d + 0.5 * track_width * omega_d) / r_wheel
    omega_l = (v_d - 0.5 * track_width * omega_d) / r_wheel
    v_rec = 0.5 * r_wheel * (omega_r + omega_l)
    omega_rec = r_wheel * (omega_r - omega_l) / track_width
    assert np.isclose(v_rec, v_d, atol=1e-12)
    assert np.isclose(omega_rec, omega_d, atol=1e-12)


# ---------------------------------------------------------------------------
# 3. 自平衡单车 (TC264) 稳态转弯半径、1/v^2 增益调度、三环单拍算例、增广 Stanley 与 G1 八字
# ---------------------------------------------------------------------------
def test_bicycle_steady_turn_radius_and_stanley_yaw_interface() -> None:
    # (a) 16 组稳态最小转弯半径表 (g = 9.81)
    g_tbl = 9.81
    speeds = [1.0, 1.2, 1.5, 2.0]
    thetas_deg = [10.0, 15.0, 20.0, 25.0]
    expected_table = {
        10.0: [0.58, 0.83, 1.30, 2.31],
        15.0: [0.38, 0.55, 0.86, 1.52],
        20.0: [0.28, 0.40, 0.63, 1.12],
        25.0: [0.22, 0.31, 0.49, 0.87],
    }
    for th in thetas_deg:
        row = [(v**2) / (g_tbl * np.tan(np.deg2rad(th))) for v in speeds]
        assert np.allclose(row, expected_table[th], atol=0.01)

    # TC264 源码常数 (g = 9.80665, L = 0.205 m) 下三科目稳态倾角与运动学转角前馈
    g = 9.80665
    wheelbase_l = 0.205
    for v_turn, radius, lean_exp, sff_exp, lean_lim in [
        (1.25, 0.90, 10.04, 12.83, 16.0),  # 科目一
        (1.15, 0.78, 9.81, 14.73, 14.0),   # 科目二
        (1.20, 1.00, 8.35, 11.59, 15.0),   # 科目三
    ]:
        lean_deg = float(np.rad2deg(np.arctan((v_turn**2) / (g * radius))))
        steer_ff_deg = float(np.rad2deg(np.arctan(wheelbase_l / radius)))
        assert np.isclose(lean_deg, lean_exp, atol=0.01)
        assert np.isclose(steer_ff_deg, sff_exp, atol=0.01)
        assert lean_deg <= lean_lim

    # (b) 1/v^2 物理临界增益调度 (Subject_ApplySpeedGainSchedule)
    def gain_schedule(v_mps: float, margin: float = 2.7) -> tuple[float, float, float, float, float]:
        v_s = float(np.clip(abs(v_mps), 0.70, 3.00))
        k_crit = (g * wheelbase_l) / (v_s**2)
        k_loop_tgt = margin * k_crit
        t = float(np.clip((v_s - 0.80) / 1.80, 0.0, 1.0))
        ang_kp = 19.5 + t * (10.0 - 19.5)
        ang_kd = 16.0 + t * (12.0 - 16.0)
        gyro_kd = 0.55 + t * (0.40 - 0.55)
        gyro_kp = float(np.clip(k_loop_tgt / ang_kp, 0.055, 0.36))
        return k_crit, ang_kp, ang_kd, gyro_kp, gyro_kd

    kc_lo, akp_lo, akd_lo, gkp_lo, gkd_lo = gain_schedule(0.90)
    kc_s2, akp_s2, akd_s2, gkp_s2, gkd_s2 = gain_schedule(1.15)
    kc_hi, akp_hi, akd_hi, gkp_hi, gkd_hi = gain_schedule(2.60)
    assert np.isclose(kc_lo, 2.482, atol=0.002)
    assert np.isclose(akp_lo, 18.97, atol=0.01) and np.isclose(gkp_lo, 0.3532, atol=0.001)
    assert np.isclose(kc_s2, 1.520, atol=0.002)
    assert np.isclose(akp_s2, 17.65, atol=0.01) and np.isclose(gkp_s2, 0.2325, atol=0.001)
    assert np.isclose(kc_hi, 0.297, atol=0.002)
    assert np.isclose(akp_hi, 10.00, atol=0.01) and np.isclose(gkp_hi, 0.0803, atol=0.001)
    assert gkp_lo > gkp_s2 > gkp_hi
    assert akd_lo > akd_s2 > akd_hi and gkd_lo > gkd_s2 > gkd_hi

    # (c) Control_CombineLean + Angle_Loop_Control + Gyro_Loop_Control + SERVO_MOTOR_DUTY 单拍验算
    total_lean = float(np.clip(2.0 + 4.0, -16.0, 16.0))
    corrected = 7.0 - 5.0
    ang_err = total_lean - corrected
    target_rate = 10.5 * ang_err
    gyro_err = target_rate - 10.0
    gyro_out = -float(np.clip(0.08 * gyro_err, -30.0, 30.0))
    servo_angle = float(np.clip(gyro_out + 0.0 + 92.5, 37.5, 147.5))
    duty_f = (10000.0 / (1000.0 / 200.0)) * (0.5 + servo_angle / 90.0)
    assert np.isclose(total_lean, 6.0, atol=1e-12)
    assert np.isclose(corrected, 2.0, atol=1e-12)
    assert np.isclose(ang_err, 4.0, atol=1e-12)
    assert np.isclose(target_rate, 42.0, atol=1e-12)
    assert np.isclose(gyro_out, -2.56, atol=1e-12)
    assert np.isclose(servo_angle, 89.94, atol=1e-12)
    assert np.isclose(duty_f, 2998.6667, atol=1e-3) and int(duty_f) == 2998

    # (d) 增广 Stanley (k_s + k_v*|v|, min_speed_mps, 航向阻尼与双曲率前馈)
    def aug_stanley_corr(
        cross_err: float,
        v_mps: float,
        k: float,
        k_s: float,
        k_v: float,
        corr_lim_deg: float,
        ct_sign: float = -1.0,
        min_speed_mps: float = 0.35,
    ) -> float:
        v_abs = abs(v_mps)
        if v_abs < min_speed_mps:
            return 0.0
        denom = max(k_s + k_v * v_abs, 0.1)
        corr = ct_sign * float(np.rad2deg(np.arctan((k * cross_err) / denom)))
        return float(np.clip(corr, -corr_lim_deg, corr_lim_deg))

    assert aug_stanley_corr(0.25, 0.20, 0.65, 0.50, 1.20, 25.0) == 0.0
    assert np.isclose(aug_stanley_corr(0.25, 1.20, 0.65, 0.50, 1.20, 25.0), -4.79, atol=0.01)
    assert np.isclose(aug_stanley_corr(0.25, 1.20, 0.45, 0.55, 0.50, 22.0), -5.59, atol=0.01)
    assert np.isclose(aug_stanley_corr(0.25, 1.20, 0.22, 0.55, 0.80, 14.0), -2.09, atol=0.01)
    assert np.isclose(aug_stanley_corr(0.25, 1.20, 0.55, 0.55, 0.80, 24.0), -5.20, atol=0.01)

    # (e) 科目二 G1 切线圆弧八字几何与 Map_Nav 坡度水平投影
    d, r = 1.0, 0.78
    alpha = float(np.arcsin(r / d))
    assert np.isclose(np.rad2deg(alpha), 51.26, atol=0.01)
    assert np.isclose(d + r, 1.78, atol=1e-12) and (d + r) < 2.00
    t2 = np.array([-d + r * np.sin(alpha), -r * np.cos(alpha)])
    t3 = np.array([d - r * np.sin(alpha), r * np.cos(alpha)])
    assert np.isclose(float(np.linalg.norm(t3 - t2)), 1.25, atol=0.01)

    ds = 1.5 * 0.001
    ds_horiz = ds * float(np.cos(np.deg2rad(9.0)))
    assert np.isclose(ds_horiz, 0.001482, atol=1e-6)
    assert np.isclose(570.0 / 285.0, 2.00, atol=1e-12)

    # (f) uint32 单调 1ms 时基 g_sys_tick_ms 回绕安全差值 vs system_getval_ms() 42.95s 回绕
    u32_max = 0xFFFFFFFF
    assert ((0x00000010 - 0xFFFFFFF0) & u32_max) == 32
    seekfree_wrap_ms = (u32_max * 10e-9) * 1e3
    sys_tick_wrap_days = (u32_max + 1) / (1000.0 * 86400.0)
    assert np.isclose(seekfree_wrap_ms, 42949.67, atol=0.1)
    assert np.isclose(sys_tick_wrap_days, 49.71, atol=0.05)


# ---------------------------------------------------------------------------
# 4. 十二自由度并联腿 26->18 闭链投影、18-DoF 约化动力学、18 维 KF 与 SRBD-MPC / WeightedWbc ADMM
# ---------------------------------------------------------------------------
def _leg_closed_chain_ref(
    th3: float,
    th1: float,
    th2: float,
    w3: float,
    w1: float,
    w2: float,
    signs: tuple[float, float, float] = (1.0, -1.0, -1.0),
    hip_xy: tuple[float, float] = (0.201, 0.102),
) -> dict[str, np.ndarray]:
    l1, l2, l3, branch = 0.130, 0.160, 0.055, -1.0
    k_ext = (l2 + l3) / l2
    gamma = np.deg2rad(60.0)
    kx, kz = float(np.sin(gamma)), float(np.cos(gamma))

    r_OA = np.array([l1 * np.cos(th1), l1 * np.sin(th1)])
    r_OC = np.array([l1 * np.cos(th2), l1 * np.sin(th2)])
    d = float(np.clip(np.hypot(r_OA[0] - r_OC[0], r_OA[1] - r_OC[1]), 1e-4, 2.0 * l2 - 1e-4))
    h = float(np.sqrt(max(0.0, l2 * l2 - 0.25 * d * d)))
    m = 0.5 * (r_OA + r_OC)
    phi = float(np.arctan2(r_OC[1] - r_OA[1], r_OC[0] - r_OA[0]))
    r_OB = m + branch * h * np.array([-np.sin(phi), np.cos(phi)])
    r_AB = r_OB - r_OA
    r_CB = r_OB - r_OC
    r_OA_p = np.array([-r_OA[1], r_OA[0]])
    r_OC_p = np.array([-r_OC[1], r_OC[0]])
    r_AB_p = np.array([-r_AB[1], r_AB[0]])

    alpha1 = float(np.arctan2(r_AB[1], r_AB[0]))
    alpha2 = float(np.arctan2(r_CB[1], r_CB[0]))
    wrap = lambda x: float(np.arctan2(np.sin(x), np.cos(x)))
    q_p = np.array([wrap(alpha1 - th1), wrap(alpha2 - th2)])

    det_M = float(r_AB[0] * r_CB[1] - r_AB[1] * r_CB[0])
    inv_det = 1.0 / det_M
    J_alpha = np.array(
        [
            [-r_CB @ r_OA_p * inv_det, r_CB @ r_OC_p * inv_det],
            [-r_AB @ r_OA_p * inv_det, r_AB @ r_OC_p * inv_det],
        ]
    )
    J_pa = J_alpha - np.eye(2)
    w12 = np.array([w1, w2])
    dalpha = J_alpha @ w12
    dq_p = J_pa @ w12
    c_loop = (
        r_OA * (w1 * w1)
        + r_AB * (dalpha[0] ** 2)
        - r_OC * (w2 * w2)
        - r_CB * (dalpha[1] ** 2)
    )
    b_p = np.array([r_CB @ c_loop * inv_det, r_AB @ c_loop * inv_det])

    c, s = np.cos(th3), np.sin(th3)
    v = 1.0 - c
    R_th3 = np.array(
        [
            [c + kx * kx * v, -kz * s, kx * kz * v],
            [kz * s, c, -kx * s],
            [kx * kz * v, kx * s, c + kz * kz * v],
        ]
    )
    L_2d = r_OA + k_ext * r_AB
    p_loc = R_th3 @ np.array([L_2d[0], 0.0, L_2d[1]])
    v_L_2d = w1 * r_OA_p + k_ext * dalpha[0] * r_AB_p
    a_L_2d = -(w1 * w1) * r_OA + k_ext * (b_p[0] * r_AB_p - (dalpha[0] ** 2) * r_AB)
    u3 = np.array([kx, 0.0, kz])
    omega3 = w3 * u3
    rot_v = R_th3 @ np.array([v_L_2d[0], 0.0, v_L_2d[1]])
    rot_a = R_th3 @ np.array([a_L_2d[0], 0.0, a_L_2d[1]])
    v_loc = np.cross(omega3, p_loc) + rot_v
    a_drift_loc = np.cross(omega3, np.cross(omega3, p_loc)) + 2.0 * np.cross(omega3, rot_v) + rot_a

    J_a_11 = np.array([-l1 * np.sin(th1), l1 * np.cos(th1)])
    J_c_12 = np.array([-l1 * np.sin(th2), l1 * np.cos(th2)])
    N11 = float(r_AB @ J_a_11)
    N22 = float(r_CB @ J_c_12)
    Jk11 = np.array([r_CB[1] * inv_det * N11, -r_CB[0] * inv_det * N11])
    Jk12 = np.array([-r_AB[1] * inv_det * N22, r_AB[0] * inv_det * N22])
    dL1 = (1.0 - k_ext) * J_a_11 + k_ext * Jk11
    dL2 = k_ext * Jk12
    J_loc = np.column_stack(
        [
            np.cross(u3, p_loc),
            R_th3 @ np.array([dL1[0], 0.0, dL1[1]]),
            R_th3 @ np.array([dL2[0], 0.0, dL2[1]]),
        ]
    )

    s_vec = np.array(signs, dtype=float)
    p_body = s_vec * p_loc + np.array([hip_xy[0], hip_xy[1], 0.0])
    v_body = s_vec * v_loc
    a_drift_body = s_vec * a_drift_loc
    J_body = s_vec[:, None] * J_loc
    return {
        "r_OA": r_OA,
        "r_OC": r_OC,
        "alpha": np.array([alpha1, alpha2]),
        "dalpha": dalpha,
        "q_p": q_p,
        "dq_p": dq_p,
        "J_alpha": J_alpha,
        "J_pa": J_pa,
        "b_p": b_p,
        "R_th3": R_th3,
        "p_body": p_body,
        "v_body": v_body,
        "a_drift_body": a_drift_body,
        "J_body": J_body,
    }


def _skew3(v: np.ndarray) -> np.ndarray:
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]], dtype=float)


def _rot_y(ang: float) -> np.ndarray:
    c, s = np.cos(ang), np.sin(ang)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=float)


def _compute_18dof_reduced_dynamics(
    q_math: list[tuple[float, float, float]],
    dq_math: list[tuple[float, float, float]],
    p_b_w: np.ndarray = np.array([0.0, 0.0, 0.23]),
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray], list[np.ndarray], float]:
    l1, l2, l3 = 0.130, 0.160, 0.055
    gamma = np.deg2rad(60.0)
    u3_loc = np.array([np.sin(gamma), 0.0, np.cos(gamma)])
    g_w = np.array([0.0, 0.0, -9.81])
    base_mass = 9.60
    base_I = np.diag([0.085, 0.266, 0.338])
    m_oa, m_abl, m_oc, m_cb = 0.095, 0.175, 0.095, 0.115
    I_oa = np.array([1.0e-5, 2.09e-4, 2.18e-4])
    I_abl = np.array([2.0e-5, 6.80e-4, 6.95e-4])
    I_oc = np.array([1.0e-5, 2.09e-4, 2.18e-4])
    I_cb = np.array([1.3e-5, 3.94e-4, 4.06e-4])
    rotor_I = 0.0060
    cals = [
        ((+1.0, -1.0, -1.0), (+0.201, +0.102)),
        ((+1.0, +1.0, -1.0), (+0.201, -0.102)),
        ((-1.0, -1.0, -1.0), (-0.201, +0.102)),
        ((-1.0, +1.0, -1.0), (-0.201, -0.102)),
    ]

    M_bar = np.zeros((18, 18), dtype=float)
    h_bar = np.zeros(18, dtype=float)
    M_bar[:3, :3] += base_mass * np.eye(3)
    M_bar[3:6, 3:6] += base_I
    h_bar[:3] += base_mass * (-g_w)

    p_feet_w: list[np.ndarray] = []
    J_feet_w: list[np.ndarray] = []

    def add_link(
        mass: float,
        I_diag: np.ndarray,
        com_dist: float,
        p0: np.ndarray,
        Jp0: np.ndarray,
        vp0: np.ndarray,
        ap0: np.ndarray,
        phi: float,
        dphi: float,
        j_phi: np.ndarray,
        b_phi: float,
        R_th3: np.ndarray,
        s_vec: np.ndarray,
        hip_b: np.ndarray,
        w3: float,
        leg_col: int,
    ) -> None:
        cp, sp = np.cos(phi), np.sin(phi)
        d2 = np.array([cp, sp])
        dp2 = np.array([-sp, cp])
        rc2 = p0 + com_dist * d2
        vc2 = vp0 + (com_dist * dphi) * dp2
        Jc2 = Jp0 + np.outer(com_dist * dp2, j_phi)
        ac2 = ap0 + com_dist * (b_phi * dp2 - (dphi * dphi) * d2)
        rc_loc = R_th3 @ np.array([rc2[0], 0.0, rc2[1]])
        omega3 = w3 * u3_loc
        rot_v = R_th3 @ np.array([vc2[0], 0.0, vc2[1]])
        rot_a = R_th3 @ np.array([ac2[0], 0.0, ac2[1]])
        Jv_loc = np.column_stack(
            [
                np.cross(u3_loc, rc_loc),
                R_th3 @ np.array([Jc2[0, 0], 0.0, Jc2[1, 0]]),
                R_th3 @ np.array([Jc2[0, 1], 0.0, Jc2[1, 1]]),
            ]
        )
        ad_loc = np.cross(omega3, np.cross(omega3, rc_loc)) + 2.0 * np.cross(omega3, rot_v) + rot_a
        e_pl = R_th3 @ np.array([0.0, -1.0, 0.0])
        Jw_loc = np.column_stack([u3_loc, j_phi[0] * e_pl, j_phi[1] * e_pl])
        alpd_loc = b_phi * e_pl + np.cross(omega3, dphi * e_pl)
        om_loc = omega3 + dphi * e_pl

        det_S = float(s_vec[0] * s_vec[1] * s_vec[2])
        s_ps = det_S * s_vec
        p_cb = hip_b + s_vec * rc_loc
        S_diag = np.diag(s_vec)
        R_link = S_diag @ (R_th3 @ _rot_y(-phi)) @ S_diag
        I_w = R_link @ np.diag(I_diag) @ R_link.T

        Jv_w = np.zeros((3, 18))
        Jv_w[:, :3] = np.eye(3)
        Jv_w[:, 3:6] = -_skew3(p_cb)
        Jv_w[:, leg_col : leg_col + 3] = s_vec[:, None] * Jv_loc

        Jw_w = np.zeros((3, 18))
        Jw_w[:, 3:6] = np.eye(3)
        Jw_w[:, leg_col : leg_col + 3] = s_ps[:, None] * Jw_loc

        nonlocal M_bar, h_bar
        M_bar += mass * (Jv_w.T @ Jv_w) + Jw_w.T @ I_w @ Jw_w
        h_bar += Jv_w.T @ (mass * (s_vec * ad_loc - g_w))
        om_w = s_ps * om_loc
        h_bar += Jw_w.T @ (I_w @ (s_ps * alpd_loc) + np.cross(om_w, I_w @ om_w))

    for i, (signs, hip_xy) in enumerate(cals):
        th3, th1, th2 = q_math[i]
        w3, w1, w2 = dq_math[i]
        cc = _leg_closed_chain_ref(th3, th1, th2, w3, w1, w2, signs, hip_xy)
        s_vec = np.array(signs, dtype=float)
        hip_b = np.array([hip_xy[0], hip_xy[1], 0.0])
        leg_col = 6 + 3 * i
        z2 = np.zeros(2)
        zm2 = np.zeros((2, 2))
        e1 = np.array([1.0, 0.0])
        e2 = np.array([0.0, 1.0])

        r_OA = cc["r_OA"]
        r_OA_p = np.array([-r_OA[1], r_OA[0]])
        J_A = np.column_stack([r_OA_p, z2])
        r_OC = cc["r_OC"]
        r_OC_p = np.array([-r_OC[1], r_OC[0]])
        J_C = np.column_stack([z2, r_OC_p])

        add_link(m_oa, I_oa, 0.5 * l1, z2, zm2, z2, z2, th1, w1, e1, 0.0, cc["R_th3"], s_vec, hip_b, w3, leg_col)
        add_link(m_abl, I_abl, 0.5 * (l2 + l3), r_OA, J_A, w1 * r_OA_p, -(w1 * w1) * r_OA, cc["alpha"][0], cc["dalpha"][0], cc["J_alpha"][0], cc["b_p"][0], cc["R_th3"], s_vec, hip_b, w3, leg_col)
        add_link(m_oc, I_oc, 0.5 * l1, z2, zm2, z2, z2, th2, w2, e2, 0.0, cc["R_th3"], s_vec, hip_b, w3, leg_col)
        add_link(m_cb, I_cb, 0.5 * l2, r_OC, J_C, w2 * r_OC_p, -(w2 * w2) * r_OC, cc["alpha"][1], cc["dalpha"][1], cc["J_alpha"][1], cc["b_p"][1], cc["R_th3"], s_vec, hip_b, w3, leg_col)

        Jf = np.zeros((3, 18))
        Jf[:, :3] = np.eye(3)
        Jf[:, 3:6] = -_skew3(cc["p_body"])
        Jf[:, leg_col : leg_col + 3] = cc["J_body"]
        p_feet_w.append(p_b_w + cc["p_body"])
        J_feet_w.append(Jf)

    for k in range(6, 18):
        M_bar[k, k] += rotor_I
    M_bar = 0.5 * (M_bar + M_bar.T)
    total_mass = base_mass + 4.0 * (m_oa + m_abl + m_oc + m_cb)
    return M_bar, h_bar, p_feet_w, J_feet_w, total_mass


def _admm_qp_solve(
    P: np.ndarray,
    q: np.ndarray,
    A: np.ndarray,
    l: np.ndarray,
    u: np.ndarray,
    *,
    max_iter: int = 300,
    sigma: float = 1e-5,
    rho_ineq: float = 10.0,
    rho_eq: float = 200.0,
    alpha: float = 1.6,
    eps_abs: float = 1e-3,
    eps_rel: float = 1e-3,
) -> tuple[np.ndarray, bool]:
    n, m = P.shape[0], A.shape[0]
    rho = np.where(np.abs(u - l) < 1e-9, rho_eq, rho_ineq)
    H = 0.5 * (P + P.T) + sigma * np.eye(n) + A.T @ (rho[:, None] * A)
    H = 0.5 * (H + H.T)
    assert float(np.min(np.linalg.eigvalsh(H))) >= sigma - 1e-12
    x = np.zeros(n)
    z = np.zeros(m)
    y = np.zeros(m)
    solved = False
    for it in range(1, max_iter + 1):
        rhs = sigma * x - q + A.T @ (rho * z - y)
        x_tilde = np.linalg.solve(H, rhs)
        Ax = A @ x_tilde
        z_tilde = alpha * Ax + (1.0 - alpha) * z
        z = np.clip(z_tilde + y / rho, l, u)
        y = y + rho * (z_tilde - z)
        x = x_tilde
        if it == 1 or it % 10 == 0 or it == max_iter:
            rp = float(np.max(np.abs(Ax - z)))
            rd = float(np.max(np.abs(P @ x + q + A.T @ y)))
            ps = max(float(np.max(np.abs(Ax))), float(np.max(np.abs(z))), 1.0)
            ds = max(float(np.max(np.abs(P @ x))), float(np.max(np.abs(q))), float(np.max(np.abs(A.T @ y))), 1.0)
            if rp <= eps_abs + eps_rel * ps and rd <= eps_abs + eps_rel * ds:
                solved = True
                break
    return x, solved


def test_quadruped_closed_chain_projection_and_reduced_dynamics() -> None:
    eps = 1e-6
    th3, th1, th2 = 0.12, 0.65, 2.15
    w3, w1, w2 = 0.7, -1.2, 1.5
    cc = _leg_closed_chain_ref(th3, th1, th2, w3, w1, w2)

    p1p = _leg_closed_chain_ref(th3, th1 + eps, th2, 0.0, 0.0, 0.0)
    p1m = _leg_closed_chain_ref(th3, th1 - eps, th2, 0.0, 0.0, 0.0)
    p2p = _leg_closed_chain_ref(th3, th1, th2 + eps, 0.0, 0.0, 0.0)
    p2m = _leg_closed_chain_ref(th3, th1, th2 - eps, 0.0, 0.0, 0.0)
    J_pa_fd = np.column_stack([(p1p["q_p"] - p1m["q_p"]) / (2.0 * eps), (p2p["q_p"] - p2m["q_p"]) / (2.0 * eps)])
    assert np.allclose(cc["J_pa"], J_pa_fd, atol=1e-7)

    tp = _leg_closed_chain_ref(th3 + w3 * eps, th1 + w1 * eps, th2 + w2 * eps, w3, w1, w2)
    tm = _leg_closed_chain_ref(th3 - w3 * eps, th1 - w1 * eps, th2 - w2 * eps, w3, w1, w2)
    assert np.allclose(cc["b_p"], (tp["dq_p"] - tm["dq_p"]) / (2.0 * eps), atol=1e-6)
    assert np.allclose(cc["a_drift_body"], (tp["v_body"] - tm["v_body"]) / (2.0 * eps), atol=1e-6)

    q_stand = [(0.0, 0.65, 2.15)] * 4
    dq_zero = [(0.0, 0.0, 0.0)] * 4
    M_bar, h_bar, _, _, total_mass = _compute_18dof_reduced_dynamics(q_stand, dq_zero)
    assert np.isclose(total_mass, 11.52, atol=1e-12)
    assert np.allclose(M_bar, M_bar.T, atol=1e-12)
    assert float(np.min(np.linalg.eigvalsh(M_bar))) > 0.0
    assert np.all(np.isfinite(h_bar))

    # 1. 闭链动力学与MPC_WBC核心算法.md §1.4 FL 站立算例 (独立双圆求交 IK + detM/J_pa/b_p)
    def circle_intersections(center: np.ndarray, r0: float, rc: float) -> list[np.ndarray]:
        dist = float(np.linalg.norm(center))
        if dist < 1e-12 or dist > r0 + rc or dist < abs(r0 - rc):
            return []
        a = (r0 * r0 - rc * rc + dist * dist) / (2.0 * dist)
        h_sq = max(0.0, r0 * r0 - a * a)
        ex = center / dist
        ey = np.array([-ex[1], ex[0]])
        return [a * ex + np.sqrt(h_sq) * ey, a * ex - np.sqrt(h_sq) * ey]

    def five_bar_ik_local(p_d: np.ndarray) -> np.ndarray:
        l1_v, l2_v, l3_v = 0.130, 0.160, 0.055
        k_v = (l2_v + l3_v) / l2_v
        gam = np.deg2rad(60.0)
        kx_v, kz_v = float(np.sin(gam)), float(np.cos(gam))
        th3_cands = [
            float(np.arctan2(p_d[1], kz_v * p_d[0] - kx_v * p_d[2])),
            float(np.arctan2(-p_d[1], -(kz_v * p_d[0] - kx_v * p_d[2]))),
        ]
        best_q, best_cost = None, float("inf")
        for t3 in th3_cands:
            c3, s3 = np.cos(-t3), np.sin(-t3)
            v3 = 1.0 - c3
            R_inv = np.array(
                [
                    [c3 + kx_v * kx_v * v3, -kz_v * s3, kx_v * kz_v * v3],
                    [kz_v * s3, c3, -kx_v * s3],
                    [kx_v * kz_v * v3, kx_v * s3, c3 + kz_v * kz_v * v3],
                ]
            )
            p_loc = R_inv @ p_d
            L_tgt = np.array([p_loc[0], p_loc[2]])
            for A_pt in circle_intersections(L_tgt, l1_v, k_v * l2_v):
                t1 = float(np.arctan2(A_pt[1], A_pt[0]))
                B_pt = A_pt + (L_tgt - A_pt) / k_v
                for C_pt in circle_intersections(B_pt, l1_v, l2_v):
                    if float(np.linalg.norm(A_pt - C_pt)) < 1e-4:
                        continue
                    t2 = float(np.arctan2(C_pt[1], C_pt[0]))
                    cc_cand = _leg_closed_chain_ref(t3, t1, t2, 0.0, 0.0, 0.0, signs=(1.0, 1.0, 1.0), hip_xy=(0.0, 0.0))
                    err = float(np.linalg.norm(cc_cand["p_body"] - p_d)) + 10.0 * abs(float(p_loc[1]))
                    if err < best_cost:
                        best_cost = err
                        best_q = np.array([t3, t1, t2])
        assert best_q is not None
        return best_q

    p_fl_flu = np.array([0.0, 0.05, -0.23])
    S_fl = np.array([1.0, -1.0, -1.0])
    p_d_fl = S_fl * p_fl_flu
    assert np.allclose(p_d_fl, [0.0, -0.05, 0.23], atol=1e-12)
    q_fl = five_bar_ik_local(p_d_fl)
    assert np.allclose(np.rad2deg(q_fl), [14.091, 25.972, 137.474], atol=1e-3)

    cc_fl = _leg_closed_chain_ref(float(q_fl[0]), float(q_fl[1]), float(q_fl[2]), 0.5, 1.5, -1.0)
    r_AB_fl = 0.160 * np.array([np.cos(cc_fl["alpha"][0]), np.sin(cc_fl["alpha"][0])])
    r_CB_fl = 0.160 * np.array([np.cos(cc_fl["alpha"][1]), np.sin(cc_fl["alpha"][1])])
    det_M_fl = float(r_AB_fl[0] * r_CB_fl[1] - r_AB_fl[1] * r_CB_fl[0])
    assert np.isclose(det_M_fl, -0.025477, atol=1e-6)
    assert np.allclose(cc_fl["J_pa"], [[-0.8086, 0.8086], [0.8086, -0.8086]], atol=1e-4)
    assert np.allclose(cc_fl["b_p"], [-0.876883, 0.876883], atol=1e-6)

    # 2. FR (+1,+1,-1) & BL (-1,-1,-1) 伪向量叉乘恒等式与机身系 u_theta3^B 有限差分核对
    rng_ps = np.random.default_rng(99)
    gamma_60 = np.deg2rad(60.0)
    for signs_i, hip_i in (((1.0, 1.0, -1.0), (0.201, -0.102)), ((-1.0, -1.0, -1.0), (-0.201, 0.102))):
        sx, sy, sz = signs_i
        S_diag = np.diag(signs_i)
        det_S = sx * sy * sz
        assert det_S == -1.0
        for _ in range(5):
            a_v, b_v = rng_ps.normal(size=3), rng_ps.normal(size=3)
            assert np.allclose(np.cross(S_diag @ a_v, S_diag @ b_v), det_S * (S_diag @ np.cross(a_v, b_v)), atol=1e-12)

        u_th3_B = np.array([sy * sz * np.sin(gamma_60), 0.0, sx * sy * np.cos(gamma_60)])
        th3_t, th1_t, th2_t = 0.25, 0.55, 2.25
        cc_0 = _leg_closed_chain_ref(th3_t, th1_t, th2_t, 0.0, 0.0, 0.0, signs_i, hip_i)
        cc_p = _leg_closed_chain_ref(th3_t + eps, th1_t, th2_t, 0.0, 0.0, 0.0, signs_i, hip_i)
        cc_m = _leg_closed_chain_ref(th3_t - eps, th1_t, th2_t, 0.0, 0.0, 0.0, signs_i, hip_i)
        dp_fd = (cc_p["p_body"] - cc_m["p_body"]) / (2.0 * eps)
        R_body_p = S_diag @ cc_p["R_th3"] @ S_diag
        R_body_m = S_diag @ cc_m["R_th3"] @ S_diag
        R_body_0 = S_diag @ cc_0["R_th3"] @ S_diag
        dR_fd = (R_body_p - R_body_m) / (2.0 * eps)
        assert np.allclose(dR_fd @ R_body_0.T, _skew3(u_th3_B), atol=1e-8)
        assert np.allclose(dp_fd, np.cross(u_th3_B, cc_0["p_body"] - np.array([hip_i[0], hip_i[1], 0.0])), atol=1e-8)

    # 3. 显式 26->18 闭链雅可比正交性 J_loop @ T == 0 (物理环路位置约束与速度约束双重检验)
    q_legs_test = [(0.12, 0.65, 2.15), (-0.10, 0.60, 2.20), (0.05, 0.70, 2.10), (-0.08, 0.58, 2.22)]
    T_proj = np.zeros((26, 18))
    T_proj[:18, :18] = np.eye(18)
    J_loop_vel = np.zeros((8, 26))
    J_loop_pos = np.zeros((8, 26))
    for i, (t3_i, t1_i, t2_i) in enumerate(q_legs_test):
        cc_i = _leg_closed_chain_ref(t3_i, t1_i, t2_i, 0.0, 0.0, 0.0)
        a_col = 6 + 3 * i
        p_row = 18 + 2 * i
        T_proj[p_row : p_row + 2, a_col + 1 : a_col + 3] = cc_i["J_pa"]
        J_loop_vel[2 * i : 2 * i + 2, a_col + 1 : a_col + 3] = -cc_i["J_pa"]
        J_loop_vel[2 * i : 2 * i + 2, p_row : p_row + 2] = np.eye(2)

        rOA_i, rOC_i = cc_i["r_OA"], cc_i["r_OC"]
        rAB_i = 0.160 * np.array([np.cos(cc_i["alpha"][0]), np.sin(cc_i["alpha"][0])])
        rCB_i = 0.160 * np.array([np.cos(cc_i["alpha"][1]), np.sin(cc_i["alpha"][1])])
        perp = lambda v2: np.array([-v2[1], v2[0]])
        J_loop_pos[2 * i : 2 * i + 2, a_col + 1] = perp(rOA_i) + perp(rAB_i)
        J_loop_pos[2 * i : 2 * i + 2, a_col + 2] = -(perp(rOC_i) + perp(rCB_i))
        J_loop_pos[2 * i : 2 * i + 2, p_row] = perp(rAB_i)
        J_loop_pos[2 * i : 2 * i + 2, p_row + 1] = -perp(rCB_i)

    assert np.linalg.matrix_rank(T_proj) == 18
    assert np.linalg.matrix_rank(J_loop_vel) == 8
    assert np.linalg.matrix_rank(J_loop_pos) == 8
    assert np.allclose(J_loop_vel @ T_proj, 0.0, atol=1e-12)
    assert np.allclose(J_loop_pos @ T_proj, 0.0, atol=1e-12)


def test_quadruped_18dof_kf_and_admm_mpc_wbc() -> None:
    # 1. 18-DoF 逐腿 7x7 Joseph KF 收敛核验 (对应 wbc_verify [1/9])
    dt = 0.002
    hi = 100.0
    q_p, q_v, q_f = (0.02**2) * dt, (0.02**2) * dt, (0.002**2) * dt
    r_p, r_v, r_z = 0.005**2, 0.08**2, 0.005**2
    hip_xy = [(0.201, 0.102), (0.201, -0.102), (-0.201, 0.102), (-0.201, -0.102)]
    feet_b = [np.array([hx, hy, -0.23]) for hx, hy in hip_xy]
    vfeet_b = [np.array([-0.35, 0.0, 0.0])] * 4
    prob = [1.0, 0.0, 0.0, 1.0]

    x = np.zeros(18)
    x[:3] = [0.0, 0.0, 0.23]
    for i in range(4):
        x[6 + 3 * i : 9 + 3 * i] = x[:3] + feet_b[i]
    P = 0.01 * np.eye(18)
    A_kf = np.eye(18)
    A_kf[:3, 3:6] = dt * np.eye(3)

    for _ in range(250):
        x[:3] += x[3:6] * dt
        P = A_kf @ P @ A_kf.T
        for k in range(3):
            P[k, k] += q_p
            P[3 + k, 3 + k] += q_v
        for i in range(4):
            q_fi = q_f * (1.0 + (1.0 - prob[i]) * hi)
            idx = 6 + 3 * i
            for k in range(3):
                P[idx + k, idx + k] += q_fi
        for i in range(4):
            fidx = 6 + 3 * i
            C = np.zeros((7, 18))
            C[:3, :3] = -np.eye(3)
            C[:3, fidx : fidx + 3] = np.eye(3)
            C[3:6, 3:6] = np.eye(3)
            C[6, fidx + 2] = 1.0
            z = np.concatenate([feet_b[i], -vfeet_b[i], [0.0]])
            inflate = 1.0 + (1.0 - prob[i]) * (hi**2)
            R_m = np.diag([r_p, r_p, r_p, r_v * inflate, r_v * inflate, r_v * inflate, r_z * inflate])
            S = 0.5 * (C @ P @ C.T + R_m + (C @ P @ C.T + R_m).T)
            K = np.linalg.solve(S, (P @ C.T).T).T
            x += K @ (z - C @ x)
            IKC = np.eye(18) - K @ C
            P = IKC @ P @ IKC.T + K @ R_m @ K.T
            P = 0.5 * (P + P.T)

    assert abs(float(x[3]) - 0.35) < 0.02
    assert abs(float(x[2]) - 0.23) < 0.01

    # 2. 13 态 SRBD-MPC (H=8, 96x160) 与 30x38 WeightedWbc ADMM 校验
    q_stand = [(0.0, 0.65, 2.15)] * 4
    dq_zero = [(0.0, 0.0, 0.0)] * 4
    p_b = np.array([0.0, 0.0, 0.23])
    M_bar, h_bar, p_feet_w, J_feet_w, m = _compute_18dof_reduced_dynamics(q_stand, dq_zero, p_b)

    dt_m, H, nx, nu, nc = 0.03, 8, 13, 96, 160
    I_w_inv = np.diag(1.0 / np.array([0.145, 0.373, 0.450]))
    Ad = np.eye(nx)
    Ad[:3, 6:9] = dt_m * np.eye(3)
    Ad[3:6, 9:12] = dt_m * np.eye(3)
    Ad[11, 12] = dt_m
    Bd = np.zeros((nx, 12))
    for i in range(4):
        Bd[6:9, 3 * i : 3 * i + 3] = dt_m * I_w_inv @ _skew3(p_feet_w[i] - p_b)
        Bd[9:12, 3 * i : 3 * i + 3] = (dt_m / m) * np.eye(3)
    A_qp = np.zeros((nx * H, nx))
    B_qp = np.zeros((nx * H, nu))
    Ap = np.eye(nx)
    for k in range(H):
        Ap = Ad @ Ap
        A_qp[k * nx : (k + 1) * nx, :] = Ap
        for j in range(k + 1):
            B_qp[k * nx : (k + 1) * nx, j * 12 : (j + 1) * 12] = (
                Bd if j == k else Ad @ B_qp[(k - 1) * nx : k * nx, j * 12 : (j + 1) * 12]
            )
    q_diag = np.tile(np.array([65, 65, 25, 0, 0, 500, 3, 3, 3, 20, 20, 20, 0], dtype=float), H)
    r_diag = np.tile(np.array([1e-5, 1e-5, 2e-6], dtype=float), 4 * H)
    P_m = B_qp.T @ (q_diag[:, None] * B_qp) + np.diag(r_diag)
    x0 = np.array([0, 0, 0, 0, 0, 0.23, 0, 0, 0, 0, 0, 0, -9.81], dtype=float)
    X_ref = np.tile(x0, H)
    q_m = (q_diag[:, None] * B_qp).T @ (A_qp @ x0 - X_ref)
    A_m = np.zeros((nc, nu))
    l_m = np.zeros(nc)
    u_m = np.zeros(nc)
    mu = 0.70
    for k in range(H):
        for i in range(4):
            r0, c0 = (k * 4 + i) * 5, (k * 4 + i) * 3
            A_m[r0, c0 + 2] = 1.0
            l_m[r0], u_m[r0] = 0.0, 200.0
            for idx, (sgn, axis) in enumerate([(1.0, 0), (-1.0, 0), (1.0, 1), (-1.0, 1)], start=1):
                A_m[r0 + idx, c0 + axis] = sgn
                A_m[r0 + idx, c0 + 2] = -mu
                l_m[r0 + idx], u_m[r0 + idx] = -1e5, 0.0
    U_sol, mpc_ok = _admm_qp_solve(P_m, q_m, A_m, l_m, u_m, max_iter=300, sigma=1e-6, rho_ineq=1e-2, rho_eq=0.5, eps_abs=1e-2, eps_rel=1e-2)
    assert mpc_ok
    f_ref = U_sol[:12]
    # 前向欧拉 1 拍位置滞后 (pz[1] 不含 u[0]) 使 8 步有限时域首步合力略高于 mg (~120.1 N vs 113.0 N)
    assert np.allclose(f_ref[2::3], f_ref[2], atol=0.1)
    assert m * 9.81 <= float(np.sum(f_ref[2::3])) <= m * 9.81 + 10.0
    for i in range(4):
        fx, fy, fz = f_ref[3 * i : 3 * i + 3]
        assert 0.0 <= fz <= 200.0 and abs(fx) <= mu * fz + 1e-2 and abs(fy) <= mu * fz + 1e-2

    # 30x38 WeightedWbc 站立求解
    NX, NC = 30, 38
    J_c = np.vstack(J_feet_w)
    P_w = np.zeros((NX, NX))
    q_w = np.zeros(NX)
    for rows, w_vec in [((0, 3), np.array([560.0, 560.0, 800.0])), ((3, 6), np.full(3, 2000.0))]:
        J_t = np.zeros((3, NX))
        J_t[:, rows[0] : rows[1]] = np.eye(3)
        P_w += J_t.T @ (w_vec[:, None] * J_t)
    for i in range(4):
        J_t = np.zeros((3, NX))
        J_t[:, :18] = J_feet_w[i]
        P_w += 1.0e4 * (J_t.T @ J_t)
        fc = 18 + 3 * i
        for k, wf in enumerate((4.0, 4.0, 1.0)):
            P_w[fc + k, fc + k] += wf
            q_w[fc + k] -= wf * f_ref[3 * i + k]
    for k in range(18):
        P_w[k, k] += 1e-2

    A_w = np.zeros((NC, NX))
    l_w = np.zeros(NC)
    u_w = np.zeros(NC)
    A_w[:6, :18] = M_bar[:6, :]
    A_w[:6, 18:] = -J_c[:, :6].T
    l_w[:6] = u_w[:6] = -h_bar[:6]
    for i in range(4):
        r0, fc = 6 + 5 * i, 18 + 3 * i
        A_w[r0, fc + 2] = 1.0
        l_w[r0], u_w[r0] = 0.0, 300.0
        for idx, (sgn, axis) in enumerate([(1.0, 0), (-1.0, 0), (1.0, 1), (-1.0, 1)], start=1):
            A_w[r0 + idx, fc + axis] = sgn
            A_w[r0 + idx, fc + 2] = -mu
            l_w[r0 + idx], u_w[r0 + idx] = -1e6, 0.0
    M_a = M_bar[6:, :]
    neg_Jca_t = -J_c[:, 6:].T
    h_a = h_bar[6:]
    A_w[26:, :18] = M_a
    A_w[26:, 18:] = neg_Jca_t
    l_w[26:] = -17.0 - h_a
    u_w[26:] = 17.0 - h_a

    xw, wbc_ok = _admm_qp_solve(P_w, q_w, A_w, l_w, u_w, max_iter=300, sigma=1e-5, rho_ineq=10.0, rho_eq=200.0, eps_abs=1e-3, eps_rel=1e-3)
    assert wbc_ok
    f_w = xw[18:]
    tau_a = M_a @ xw[:18] + h_a + neg_Jca_t @ f_w
    assert np.isclose(float(np.sum(f_w[2::3])), m * 9.81, atol=0.5)
    assert float(np.max(np.abs(tau_a))) <= 17.0 + 1e-2
    for i in range(4):
        fx, fy, fz = f_w[3 * i : 3 * i + 3]
        assert fz >= -1e-2 and abs(fx) <= mu * max(fz, 0.0) + 1e-2 and abs(fy) <= mu * max(fz, 0.0) + 1e-2

    # 3. AdmmQpSolver H = P + sigma*I + A^T diag(rho) A 严格正定性 (含腾空 P=0 退化情形)
    sigma_t = 1e-5
    rho_w = np.where(np.abs(u_w - l_w) < 1e-9, 200.0, 10.0)
    H_wbc = 0.5 * (P_w + P_w.T) + sigma_t * np.eye(NX) + A_w.T @ (rho_w[:, None] * A_w)
    H_zero_P = sigma_t * np.eye(NX) + A_w.T @ (rho_w[:, None] * A_w)
    assert float(np.min(np.linalg.eigvalsh(H_wbc))) >= sigma_t - 1e-12
    assert float(np.min(np.linalg.eigvalsh(H_zero_P))) >= sigma_t - 1e-12

    # 4. WeightedWbc R_BW 偏航不变性检验 (置零机身 Pitch 权重下 90 deg 偏航不误关 Roll)
    W_ori = np.diag([2000.0, 0.0, 2000.0])
    err_roll_body = np.array([1.0, 0.0, 0.0])
    costs_rbw = []
    for psi in (0.0, 0.5 * np.pi, 0.92):
        c_p, s_p = np.cos(psi), np.sin(psi)
        R_WB = np.array([[c_p, -s_p, 0.0], [s_p, c_p, 0.0], [0.0, 0.0, 1.0]])
        R_BW = R_WB.T
        err_W = R_WB @ err_roll_body
        cost_rbw = float((R_BW @ err_W) @ W_ori @ (R_BW @ err_W))
        costs_rbw.append(cost_rbw)
        if np.isclose(psi, 0.5 * np.pi):
            cost_world_bug = float(err_W @ W_ori @ err_W)
            assert np.isclose(cost_world_bug, 0.0, atol=1e-12)
    assert np.allclose(costs_rbw, 2000.0, atol=1e-10)


# ---------------------------------------------------------------------------
# 5. 六状态轮腿静态平衡兼容条件与最小二乘非零残差
# ---------------------------------------------------------------------------
def test_wheel_leg_equilibrium_compatibility_and_lsq_residual() -> None:
    r = 1.0
    k_grav = np.diag([0.0, 10.0, 20.0])
    b_u = np.array([[1.0 / r, 0.0], [-1.0, 1.0], [0.0, -1.0]])
    b_0 = np.array([0.0, -2.0, 1.0])

    # LQR.md §7.4 A / B / C 三组兼容平衡解
    cases = [
        (np.array([0.0, 0.0, 0.05]), np.array([0.0, 2.0])),
        (np.array([0.0, 0.10, 0.0]), np.array([0.0, 1.0])),
        (np.array([0.0, 0.06, 0.02]), np.array([0.0, 1.4])),
    ]
    for q_d, u_d in cases:
        r_eq = k_grav @ q_d + b_u @ u_d + b_0
        assert np.allclose(r_eq, 0.0, atol=1e-12)

    # LQR.md §8.4 q_d = 0 时加权最小二乘折中与非零平衡残差
    q_d = np.zeros(3)
    w_mat = np.diag([r, 1.0, 1.0])
    b_tilde = w_mat @ b_u
    y_tilde = w_mat @ (-k_grav @ q_d - b_0)
    u_lsq, *_ = np.linalg.lstsq(b_tilde, y_tilde, rcond=None)
    assert np.allclose(u_lsq, [-1.0 / 3.0, 4.0 / 3.0], atol=1e-12)
    residual = b_tilde @ u_lsq - y_tilde
    assert np.allclose(residual, [-1.0 / 3.0, -1.0 / 3.0, -1.0 / 3.0], atol=1e-12)


# ---------------------------------------------------------------------------
# 6. 六状态轮腿附录 A 完整建模、精确 ZOH、DARE 与闭环特征值检验
# ---------------------------------------------------------------------------
def test_wheel_leg_full_model_zoh_dare_and_eigenvalues() -> None:
    mw, Iw, r = 0.6, 0.016, 0.06
    ml, Il, a = 4.0, 0.06, 0.11
    mb, Ib, L, b = 20.0, 0.5, 0.15, 0.05
    g, Ts = 9.8, 0.001

    me = mw + Iw / (r**2)
    assert np.isclose(me, 5.044444444, atol=1e-6)

    M0 = np.array(
        [
            [me + ml + mb, ml * a + mb * L, mb * b],
            [ml * a + mb * L, Il + ml * a * a + mb * L * L, mb * L * b],
            [mb * b, mb * L * b, Ib + mb * b * b],
        ]
    )
    Kg = np.diag([0.0, g * (ml * a + mb * L), g * mb * b])
    Bu = np.array([[1.0 / r, 0.0], [-1.0, 1.0], [0.0, -1.0]])

    D = np.linalg.solve(M0, Kg)
    E = np.linalg.solve(M0, Bu)

    A = np.zeros((6, 6))
    B = np.zeros((6, 2))
    A[0, 1] = A[2, 3] = A[4, 5] = 1.0
    A[1, 0], A[1, 4] = D[1, 1], D[1, 2]
    A[3, 0], A[3, 4] = D[0, 1], D[0, 2]
    A[5, 0], A[5, 4] = D[2, 1], D[2, 2]
    B[1, :], B[3, :], B[5, :] = E[1, :], E[0, :], E[2, :]

    assert np.allclose(D[:, 0], 0.0, atol=1e-12)
    assert np.isclose(A[1, 0], 226.198509, atol=1e-5)
    assert np.isclose(A[5, 4], 19.254495, atol=1e-5)
    assert np.isclose(B[1, 0], -19.718957, atol=1e-5)

    # 精确 ZOH 矩阵指数
    aug = np.zeros((8, 8))
    aug[:6, :6] = A
    aug[:6, 6:] = B
    exp_aug = expm(aug * Ts)
    Ad, Bd = exp_aug[:6, :6], exp_aug[:6, 6:]

    assert np.isclose(Ad[0, 0], 1.00011310, atol=1e-7)
    assert np.isclose(Ad[1, 0], 0.22620705, atol=1e-7)
    assert np.isclose(Bd[1, 0], -0.019719700, atol=1e-8)

    # 连续与离散 LQR
    Qc = np.diag([300.0, 20.0, 80.0, 10.0, 400.0, 20.0])
    Rc = np.diag([0.5, 0.5])
    Pc = solve_continuous_are(A, B, Qc, Rc)
    Kc = np.linalg.solve(Rc, B.T @ Pc)
    assert np.all(np.real(np.linalg.eigvals(A - B @ Kc)) < 0.0)

    Qd, Rd = Qc * Ts, Rc * Ts
    Pd = solve_discrete_are(Ad, Bd, Qd, Rd)
    Kd = np.linalg.solve(Rd + Bd.T @ Pd @ Bd, Bd.T @ Pd @ Ad)

    expected_Kd = np.array(
        [
            [-50.325723, -8.142296, -11.780815, -14.059375, -18.242661, -4.649377],
            [13.813084, 1.906854, 1.073186, 0.741066, -35.942516, -8.089034],
        ]
    )
    assert np.allclose(Kd, expected_Kd, atol=1e-5)

    error = np.array([0.01, 0.10, 0.02, 0.03, -0.01, -0.04])
    u_k = -Kd @ error
    assert np.allclose(u_k, [1.606483, -1.055498], atol=1e-5)

    eigs_cl = np.linalg.eigvals(Ad - Bd @ Kd)
    assert np.all(np.abs(eigs_cl) < 1.0)
    expected_eigs_sorted = np.sort(
        np.abs(
            [
                0.873792,
                0.985517,
                0.998752 + 0.001049j,
                0.998752 - 0.001049j,
                0.995829,
                0.995539,
            ]
        )
    )
    assert np.allclose(np.sort(np.abs(eigs_cl)), expected_eigs_sorted, atol=1e-5)


# ---------------------------------------------------------------------------
# 7. 统一 2R 基准与跨引擎一致性核验协议不变量
# ---------------------------------------------------------------------------
def _two_r_dynamics(q: np.ndarray, dq: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    l1, l2 = 0.5, 0.4
    m1, m2 = 2.0, 1.0
    lc1, lc2 = 0.25, 0.2
    i1, i2 = 1.0 / 24.0, 1.0 / 75.0
    g = 9.81

    q1, q2 = float(q[0]), float(q[1])
    dq1, dq2 = float(dq[0]), float(dq[1])
    c2, s2 = np.cos(q2), np.sin(q2)

    a = i1 + i2 + m1 * lc1**2 + m2 * (l1**2 + lc2**2)
    b = m2 * l1 * lc2
    d = i2 + m2 * lc2**2

    M = np.array([[a + 2.0 * b * c2, d + b * c2], [d + b * c2, d]])
    C = np.array([[-b * s2 * dq2, -b * s2 * (dq1 + dq2)], [b * s2 * dq1, 0.0]])
    G = np.array([(m1 * lc1 + m2 * l1) * g * np.cos(q1) + m2 * g * lc2 * np.cos(q1 + q2), m2 * g * lc2 * np.cos(q1 + q2)])
    J_p = np.array(
        [
            [-l1 * np.sin(q1) - l2 * np.sin(q1 + q2), -l2 * np.sin(q1 + q2)],
            [l1 * np.cos(q1) + l2 * np.cos(q1 + q2), l2 * np.cos(q1 + q2)],
        ]
    )
    return M, C, G, J_p


def test_ur5e_2r_baseline_and_cross_engine_consistency_checks() -> None:
    # 1. 机械臂.md §0.3 在 q = (0, pi/2), dq = 0 处的精确基线矩阵
    q_ref = np.array([0.0, 0.5 * np.pi])
    M, C, G, J_p = _two_r_dynamics(q_ref, np.zeros(2))
    assert np.allclose(M, [[0.47, 0.0533333], [0.0533333, 0.0533333]], atol=1e-6)
    assert np.allclose(G, [9.81, 0.0], atol=1e-6)
    assert np.allclose(J_p, [[-0.4, -0.4], [0.5, 0.0]], atol=1e-12)

    # 2. 五项跨引擎核验不变量
    l1, l2, m1, m2, lc1, lc2, g = 0.5, 0.4, 2.0, 1.0, 0.25, 0.2, 9.81
    fk = lambda qq: np.array([l1 * np.cos(qq[0]) + l2 * np.cos(qq[0] + qq[1]), l1 * np.sin(qq[0]) + l2 * np.sin(qq[0] + qq[1])])

    q = np.array([0.6, -1.1])
    dq = np.array([1.2, -0.7])
    M, C, G, J_p = _two_r_dynamics(q, dq)

    # (a) 有限差分 Jacobian 对齐
    eps = 1e-6
    j_fd = np.column_stack([(fk(q + np.array([eps, 0.0])) - fk(q - np.array([eps, 0.0]))) / (2.0 * eps), (fk(q + np.array([0.0, eps])) - fk(q - np.array([0.0, eps]))) / (2.0 * eps)])
    assert np.allclose(J_p, j_fd, atol=1e-8)

    # (b) M 对称正定 + 正逆动力学互逆 (ID vs FD)
    assert np.allclose(M, M.T, atol=1e-12)
    assert np.all(np.linalg.eigvalsh(M) > 0.0)
    tau = np.array([3.5, -1.2])
    ddq = np.linalg.solve(M, tau - C @ dq - G)
    tau_rec = M @ ddq + C @ dq + G
    assert np.allclose(tau_rec, tau, atol=1e-12)

    # (c) 零外力矩自由摆动 RK4 能量守恒（验证动力学方程自洽）
    def energy(qq: np.ndarray, dqq: np.ndarray) -> float:
        MM, _, _, _ = _two_r_dynamics(qq, dqq)
        kinetic = 0.5 * float(dqq @ MM @ dqq)
        potential = m1 * g * lc1 * np.sin(qq[0]) + m2 * g * (l1 * np.sin(qq[0]) + lc2 * np.sin(qq[0] + qq[1]))
        return kinetic + potential

    def rhs(state: np.ndarray) -> np.ndarray:
        qq, dqq = state[:2], state[2:]
        MM, CC, GG, _ = _two_r_dynamics(qq, dqq)
        ddqq = np.linalg.solve(MM, -(CC @ dqq + GG))
        return np.concatenate([dqq, ddqq])

    st = np.array([0.4, 0.5, 0.1, -0.2])
    e0 = energy(st[:2], st[2:])
    dt = 0.002
    for _ in range(500):
        k1 = rhs(st)
        k2 = rhs(st + 0.5 * dt * k1)
        k3 = rhs(st + 0.5 * dt * k2)
        k4 = rhs(st + dt * k3)
        st = st + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    e1 = energy(st[:2], st[2:])
    assert np.isclose(e1, e0, atol=1e-7)


# ---------------------------------------------------------------------------
# 8. 研究前沿：Sim2Real 延迟相位裕度侵蚀、在线 RLS 辨识与 ECBF-QP 安全滤镜
# ---------------------------------------------------------------------------
def test_frontier_sim2real_phase_margin_and_rls_id() -> None:
    # (a) 延迟相位裕度侵蚀核算：fc = 15 Hz, nominal PM = 45 deg
    f_c = 15.0
    pm_0 = 45.0
    t_d_max = pm_0 / (360.0 * f_c)
    assert np.isclose(t_d_max, 1.0 / 120.0, atol=1e-12)

    # 500 Hz WBC (Td = 2.5 ms) vs 50 Hz 未插值 RL (Td = 12.0 ms)
    pm_wbc = pm_0 - 360.0 * f_c * 0.0025
    pm_rl = pm_0 - 360.0 * f_c * 0.012
    assert np.isclose(pm_wbc, 31.50, atol=1e-12)
    assert np.isclose(pm_rl, -19.80, atol=1e-12)
    assert pm_wbc > 0.0 and pm_rl < 0.0

    # (b) 遗忘因子递推最小二乘 (RLS) 在线辨识有效负载质量与粘性阻尼 + Sherman-Morrison 批正则方程严格等价
    rng = np.random.default_rng(seed=7)
    lam = 0.98
    theta_true = np.array([2.25, 0.14])  # [delta_m (kg), b_visc (N*m*s/rad)]
    theta_hat = np.zeros(2)
    p0_cov = 100.0 * np.eye(2)
    p0_inv = np.linalg.inv(p0_cov)
    p_cov = p0_cov.copy()
    g_val, r_arm = 9.81, 0.45
    phis_hist: list[np.ndarray] = []
    ys_hist: list[float] = []

    for k in range(120):
        q = 0.6 * np.sin(0.15 * k)
        dq = 1.2 * np.cos(0.15 * k)
        phi = np.array([g_val * r_arm * np.cos(q), dq])
        y = float(phi @ theta_true + rng.normal(0.0, 0.02))
        phis_hist.append(phi)
        ys_hist.append(y)

        denom = lam + float(phi @ p_cov @ phi)
        gain = (p_cov @ phi) / denom
        theta_hat = theta_hat + gain * (y - float(phi @ theta_hat))
        p_cov = (np.eye(2) - np.outer(gain, phi)) @ p_cov / lam
        p_cov = 0.5 * (p_cov + p_cov.T)

        if k in (0, 5, 25, 119):
            info_batch = (lam ** (k + 1)) * p0_inv.copy()
            rhs_batch = np.zeros(2)
            for i in range(k + 1):
                w_i = lam ** (k - i)
                info_batch += w_i * np.outer(phis_hist[i], phis_hist[i])
                rhs_batch += w_i * phis_hist[i] * ys_hist[i]
            p_batch = np.linalg.inv(info_batch)
            theta_batch = p_batch @ rhs_batch
            assert np.allclose(p_cov, p_batch, atol=1e-10)
            assert np.allclose(theta_hat, theta_batch, atol=1e-10)

    assert np.allclose(theta_hat, theta_true, atol=0.03)
    assert float(np.min(np.linalg.eigvalsh(p_cov))) > 0.0


def test_frontier_ecbf_qp_safety_filter_and_rate_limit() -> None:
    # 双积分/单轴转动惯量模型 I * ddtheta = u, I = 0.5 kg*m^2 -> g2 = 1/I = 2.0
    inertia = 0.5
    g2 = 1.0 / inertia
    theta_max = 0.30
    alpha1, alpha2 = 4.0, 5.0
    u_min, u_max = -8.0, 8.0
    du_max = 2.0

    def solve_ecbf_scalar(
        theta: float, dtheta: float, u_nom: float, u_prev: float, p_delta: float = 1e4
    ) -> tuple[float, float, float]:
        # ECBF 约束: -g2 * u - (a1+a2)*dtheta + a1*a2*(theta_max - theta) + delta >= 0
        # 即 g2 * u <= (a1*a2)*(theta_max - theta) - (a1+a2)*dtheta + delta
        rhs_no_slack = (alpha1 * alpha2) * (theta_max - theta) - (alpha1 + alpha2) * dtheta
        u_cbf_max = rhs_no_slack / g2
        u_lo = max(u_min, u_prev - du_max)
        u_hi_rate = min(u_max, u_prev + du_max)

        if u_lo <= min(u_hi_rate, u_cbf_max):
            u_star = float(np.clip(u_nom, u_lo, min(u_hi_rate, u_cbf_max)))
            delta = 0.0
        else:
            # 速率下限 u_lo > u_cbf_max 时，松弛变量最小化激活：min 0.5*(u-u_nom)^2 + p_delta*(g2*u - rhs)^2
            # 近似大惩罚 p_delta -> u 贴紧 u_lo
            num = u_nom + 2.0 * p_delta * g2 * rhs_no_slack
            den = 1.0 + 2.0 * p_delta * (g2**2)
            u_star = float(np.clip(num / den, u_lo, u_hi_rate))
            delta = max(0.0, g2 * u_star - rhs_no_slack)
        return u_star, delta, u_cbf_max

    # 1. 工作算例点: x = (0.24 rad, 0.20 rad/s), u_nom = +3.0, u_prev = +1.5
    u_star, delta, u_cbf_max = solve_ecbf_scalar(0.24, 0.20, u_nom=3.0, u_prev=1.5)
    assert np.isclose(u_cbf_max, -0.30, atol=1e-12)
    assert np.isclose(u_star, -0.30, atol=1e-12)
    assert np.isclose(delta, 0.0, atol=1e-12)
    # 验证完整 KKT 条件: 平稳性 (u* - u_nom) + lam_cbf * g2 = 0 (注意 ECBF 写成 g2*u <= rhs)
    # 文档记法下 2*u <= -0.6 与 u <= -0.30 对应单轴乘子 lambda_cbf = u_nom - u* = 3.30
    lam_cbf_u = 3.0 - u_star
    assert np.isclose(lam_cbf_u, 3.30, atol=1e-12)
    assert lam_cbf_u > 0.0 and np.isclose(lam_cbf_u * (u_star - u_cbf_max), 0.0, atol=1e-12)

    # 2. 过紧速率限制诱发可行性冲突: u_prev = +2.5 -> u_lo = +0.50 > -0.30
    u_tight, delta_tight, _ = solve_ecbf_scalar(0.24, 0.20, u_nom=3.0, u_prev=2.5)
    assert np.isclose(u_tight, 0.50, atol=1e-4)
    assert np.isclose(delta_tight, 1.60, atol=1e-4)
    # 冲突算例 KKT 对偶校验: min 0.5*(u-u_nom)^2 + p_delta*delta^2 s.t. g2*u - delta <= rhs, u >= u_lo
    p_d_val = 1e4
    rhs_conflict = (alpha1 * alpha2) * (theta_max - 0.24) - (alpha1 + alpha2) * 0.20
    lam_cbf_c = 2.0 * p_d_val * delta_tight
    lam_rate_lo = (u_tight - 3.0) + lam_cbf_c * g2
    assert lam_cbf_c > 0.0 and lam_rate_lo > 0.0
    assert np.isclose(lam_cbf_c * (g2 * u_tight - delta_tight - rhs_conflict), 0.0, atol=1e-9)
    assert np.isclose(lam_rate_lo * (u_tight - 0.50), 0.0, atol=1e-6)

    # 3. 闭环前向不变性仿真 (t = 0..0.70 s, dt = 2 ms, 对抗性持续 u_nom = +3.0)
    th, dth, u_prev = 0.15, 0.45, 0.0
    dt = 0.002
    max_th = th
    for _ in range(350):
        u_cmd, d_slk, _ = solve_ecbf_scalar(th, dth, u_nom=3.0, u_prev=u_prev)
        assert d_slk == 0.0
        dth = dth + g2 * u_cmd * dt
        th = th + dth * dt
        u_prev = u_cmd
        max_th = max(max_th, th)
    assert max_th <= theta_max

