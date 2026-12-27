"""第八章（机器人工程与系统实现）补充数值与机制验证测试。"""

from __future__ import annotations

import numpy as np


def test_qdd_motor_voltage_circle_thermal_and_excitation_conditioning() -> None:
    # 1. 算例 1：Go2 量级 QDD 电压圆、弱磁与一阶 RC 热网络
    v_dc, p, psi_f, l_q, i_max, n_gear = 28.0, 21, 0.0045, 120e-6, 40.0, 6.33
    r_eq, r_th, c_th, dt_max = 0.15, 2.5, 40.0, 60.0

    v_max = v_dc / np.sqrt(3.0)
    k_t = 1.5 * p * psi_f
    tau_peak_j = n_gear * k_t * i_max
    w_base_j = v_max / (p * np.hypot(psi_f, l_q * i_max)) / n_gear
    w_noload_j = v_max / (p * psi_f) / n_gear

    assert np.isclose(v_max, 16.1658, atol=1e-3)
    assert np.isclose(k_t, 0.14175, atol=1e-6)
    assert np.isclose(tau_peak_j, 35.89, atol=0.02)
    assert np.isclose(w_base_j, 18.48, atol=0.02)
    assert np.isclose(w_noload_j, 27.02, atol=0.02)

    # 24 rad/s 无弱磁 vs 弱磁交点
    w_e = p * n_gear * 24.0
    iq_no_fw = np.sqrt((v_max / w_e) ** 2 - psi_f**2) / l_q
    tau_no_fw = n_gear * k_t * iq_no_fw
    assert np.isclose(iq_no_fw, 19.41, atol=0.03)
    assert np.isclose(tau_no_fw, 17.42, atol=0.03)

    # 弱磁两圆交点：id^2 + iq^2 = Imax^2 且 (id + psi_f/L)^2 + iq^2 = (Vmax/(we*L))^2
    r_v = v_max / (w_e * l_q)
    i_ch = psi_f / l_q
    id_fw = (r_v**2 - i_max**2 - i_ch**2) / (2.0 * i_ch)
    iq_fw = np.sqrt(i_max**2 - id_fw**2)
    tau_fw = n_gear * k_t * iq_fw
    assert np.isclose(id_fw, -16.31, atol=0.05)
    assert np.isclose(iq_fw, 36.52, atol=0.05)
    assert np.isclose(tau_fw, 32.77, atol=0.05)

    # 热网络连续力矩与 40A 耐受时间
    tau_th = r_th * c_th
    i_cont = np.sqrt(dt_max / (r_th * r_eq))
    tau_cont_j = n_gear * k_t * i_cont
    t_trip = -tau_th * np.log(1.0 - dt_max / (i_max**2 * r_eq * r_th))
    assert np.isclose(tau_th, 100.0, atol=1e-9)
    assert np.isclose(i_cont, 12.65, atol=0.01)
    assert np.isclose(tau_cont_j, 11.35, atol=0.02)
    assert np.isclose(t_trip, 10.54, atol=0.05)

    # 2. 算例 2：多频激励 vs 匀速采集的列归一化条件数
    t = np.linspace(0.0, 10.0, 2001)
    eps_v = 0.05
    theta_true = np.array([0.35, 0.082, 0.015])

    v_mf = 0.8 * np.cos(0.5 * t) + 0.5 * np.cos(1.5 * t + 0.7) + 0.3 * np.cos(4.0 * t + 1.3)
    a_mf = -0.4 * np.sin(0.5 * t) - 0.75 * np.sin(1.5 * t + 0.7) - 1.2 * np.sin(4.0 * t + 1.3)
    phi_mf = np.column_stack([np.tanh(v_mf / eps_v), v_mf, a_mf])
    col_norms = np.linalg.norm(phi_mf, axis=0)
    phi_mf_norm = phi_mf / col_norms
    cond_mf = float(np.linalg.cond(phi_mf_norm))
    assert np.isclose(cond_mf, 3.07, atol=0.05)

    u_mf = phi_mf @ theta_true
    theta_norm_hat, *_ = np.linalg.lstsq(phi_mf_norm, u_mf, rcond=None)
    theta_hat = theta_norm_hat / col_norms
    assert np.max(np.abs(theta_hat - theta_true)) < 1e-13

    v_const = np.where(np.sin(0.5 * np.pi * t) >= 0.0, 1.0, -1.0)
    a_const = 1e-4 * np.sin(3.0 * t)
    phi_bad = np.column_stack([np.tanh(v_const / eps_v), v_const, a_const])
    phi_bad_norm = phi_bad / np.linalg.norm(phi_bad, axis=0)
    assert float(np.linalg.cond(phi_bad_norm)) > 1e12


def test_wcrt_iteration_cliff_effect_and_phase_budget() -> None:
    def wcrt(periods: list[float], execs: list[float], idx: int) -> float:
        r_cur = execs[idx]
        for _ in range(100):
            r_next = execs[idx] + sum(
                np.ceil(r_cur / periods[j]) * execs[j] for j in range(idx)
            )
            if np.isclose(r_next, r_cur, atol=1e-12):
                return float(r_next)
            r_cur = float(r_next)
            if r_cur > periods[idx] * 2.0:
                return r_cur
        return r_cur

    periods = [1.0, 5.0, 10.0]
    assert np.isclose(wcrt(periods, [0.25, 1.2, 2.80], 2), 6.95, atol=1e-9)
    assert np.isclose(wcrt(periods, [0.25, 1.2, 4.50], 2), 9.40, atol=1e-9)
    assert np.isclose(wcrt(periods, [0.25, 1.2, 5.10], 2), 10.00, atol=1e-9)
    assert np.isclose(wcrt(periods, [0.25, 1.2, 5.15], 2), 11.75, atol=1e-9)

    # 15 deg 相位预算
    tau_d = 0.0023
    fc_max = (15.0 / 360.0) / tau_d
    assert np.isclose(fc_max, 18.116, atol=0.05)


def test_urdf_inertia_triangle_and_calibration_power() -> None:
    def inertia_valid(i1: float, i2: float, i3: float) -> bool:
        return (
            i1 > 0.0
            and i2 > 0.0
            and i3 > 0.0
            and (i1 + i2 >= i3)
            and (i2 + i3 >= i1)
            and (i3 + i1 >= i2)
        )

    assert not inertia_valid(0.01, 0.02, 0.05)
    assert inertia_valid(0.02, 0.05, 0.06)

    # 单一标定真源往返与功率守恒
    q0, s, n_gear = 0.25, -1.0, 6.33
    q_raw, dq_raw, tau_math = 1.45, 2.1, 8.5
    q_math = s * (q_raw - q0)
    q_raw_rt = q0 + s * q_math
    dq_math = s * dq_raw
    tau_motor = s * tau_math / n_gear
    omega_motor = n_gear * s * dq_math
    assert np.isclose(q_math, -1.20, atol=1e-12)
    assert np.isclose(q_raw_rt, q_raw, atol=1e-12)
    assert np.isclose(tau_motor * omega_motor, tau_math * dq_math, atol=1e-12)


def test_cross_engine_inertia_pd_stability_and_quaternion_swap() -> None:
    # 1. 惯量旋转 + 平行轴平移算例
    m = 2.0
    i_c = np.diag([0.02, 0.05, 0.06])
    r_z90 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    d = np.array([0.1, 0.0, 0.0])
    i_o = r_z90 @ i_c @ r_z90.T + m * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
    assert np.allclose(np.diag(i_o), [0.05, 0.04, 0.08], atol=1e-12)

    # 2. 显隐式 PD 特征根对比
    i_eff, kd = 0.02, 3.0
    a_15 = kd * 0.015 / i_eff
    a_2 = kd * 0.002 / i_eff
    assert np.isclose(1.0 - a_15, -1.25, atol=1e-12)
    assert np.isclose(1.0 / (1.0 + a_15), 1.0 / 3.25, atol=1e-12)
    assert np.isclose(1.0 - a_2, 0.70, atol=1e-12)
    assert np.isclose(1.0 / (1.0 + a_2), 1.0 / 1.30, atol=1e-12)

    # 3. 四元数分量序错位导致俯仰 30 deg 重力投影横向反号
    def gravity_body_from_wxyz(wxyz: np.ndarray) -> np.ndarray:
        w, x, y, z = wxyz
        return np.array(
            [
                -2.0 * (x * z - w * y),
                -2.0 * (y * z + w * x),
                -(1.0 - 2.0 * (x * x + y * y)),
            ]
        )

    th = np.deg2rad(30.0)
    q_wxyz = np.array([np.cos(0.5 * th), 0.0, np.sin(0.5 * th), 0.0])
    q_xyzw = np.array([0.0, np.sin(0.5 * th), 0.0, np.cos(0.5 * th)])
    gb_ok = gravity_body_from_wxyz(q_wxyz)
    gb_bad = gravity_body_from_wxyz(q_xyzw)
    assert np.allclose(gb_ok, [0.5, 0.0, -np.sqrt(3.0) / 2.0], atol=1e-4)
    assert np.allclose(gb_bad, [-0.5, 0.0, -np.sqrt(3.0) / 2.0], atol=1e-4)
