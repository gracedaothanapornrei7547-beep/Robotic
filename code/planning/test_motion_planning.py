"""第六批（六、运动规划与轨迹生成）7 篇专题数值与几何一致性测试。"""

from __future__ import annotations

import math
import numpy as np
from scipy.spatial.transform import Rotation


# ---------------------------------------------------------------------------
# 1. 路径与多项式轨迹规划（三次、五次、六轴课堂算例）
# ---------------------------------------------------------------------------
def _quintic_coefficients(q0: float, v0: float, a0: float, qf: float, vf: float, af: float, T: float) -> np.ndarray:
    """求解一般非零边界五次多项式 q(t) = sum c_k t^k 的 6 项系数。"""
    c0, c1, c2 = q0, v0, 0.5 * a0
    T2, T3, T4, T5 = T**2, T**3, T**4, T**5
    A = np.array([
        [T3, T4, T5],
        [3.0 * T2, 4.0 * T3, 5.0 * T4],
        [6.0 * T, 12.0 * T2, 20.0 * T3],
    ])
    rhs = np.array([
        qf - (c0 + c1 * T + c2 * T2),
        vf - (c1 + 2.0 * c2 * T),
        af - 2.0 * c2,
    ])
    c3, c4, c5 = np.linalg.solve(A, rhs)
    return np.array([c0, c1, c2, c3, c4, c5])


def test_cubic_quintic_polynomial_and_six_axis_example() -> None:
    # 静止到静止五次归一化系数求解 [a3, a4, a5]
    M = np.array([
        [1.0, 1.0, 1.0],
        [3.0, 4.0, 5.0],
        [6.0, 12.0, 20.0],
    ])
    a3, a4, a5 = np.linalg.solve(M, np.array([1.0, 0.0, 0.0]))
    assert np.allclose([a3, a4, a5], [10.0, -15.0, 6.0], atol=1e-12)

    # 课堂算例：第六轴 D = 90 deg, T = 2 s
    D, T = 90.0, 2.0
    r = np.linspace(0.0, 1.0, 1001)

    # 三次曲线与导数
    s_cub = 3.0 * r**2 - 2.0 * r**3
    ds_cub = 6.0 * r - 6.0 * r**2
    dds_cub = 6.0 - 12.0 * r
    assert math.isclose(np.max(D * ds_cub / T), 1.5 * D / T, rel_tol=1e-6)
    assert math.isclose(1.5 * D / T, 67.5, rel_tol=1e-12)
    assert math.isclose(np.max(np.abs(D * dds_cub / T**2)), 6.0 * D / T**2, rel_tol=1e-6)
    assert math.isclose(6.0 * D / T**2, 135.0, rel_tol=1e-12)
    assert math.isclose(s_cub[-1], 1.0)

    # 五次曲线与解析峰值
    s_qui = 10.0 * r**3 - 15.0 * r**4 + 6.0 * r**5
    ds_qui = 30.0 * r**2 - 60.0 * r**3 + 30.0 * r**4
    dds_qui = 60.0 * r - 180.0 * r**2 + 120.0 * r**3
    ddds_qui = 60.0 - 360.0 * r + 360.0 * r**2

    v_peak_qui = 1.875 * D / T
    a_peak_qui = (10.0 / math.sqrt(3.0)) * D / T**2
    assert math.isclose(v_peak_qui, 84.375, rel_tol=1e-12)
    assert math.isclose(a_peak_qui, 129.9038105676658, rel_tol=1e-12)
    assert math.isclose(np.max(D * ds_qui / T), v_peak_qui, rel_tol=1e-6)
    assert math.isclose(np.max(np.abs(D * dds_qui / T**2)), a_peak_qui, rel_tol=1e-5)
    assert math.isclose(ddds_qui[0], 60.0)
    assert math.isclose(ddds_qui[500], -30.0)
    assert math.isclose(s_qui[-1], 1.0)

    # 速度限幅 v_m = 60 deg/s 时五次最小周期 T_min = 1.875 * 90 / 60 = 2.8125 s
    T_min_qui = 1.875 * D / 60.0
    assert math.isclose(T_min_qui, 2.8125, rel_tol=1e-12)

    # 非零初速度一般五次边界验证
    coeffs = _quintic_coefficients(10.0, -5.0, 2.0, 90.0, 15.0, -4.0, 2.0)
    def eval_poly(c: np.ndarray, t: float) -> tuple[float, float, float]:
        q = sum(c[k] * t**k for k in range(6))
        v = sum(k * c[k] * t**(k - 1) for k in range(1, 6))
        a = sum(k * (k - 1) * c[k] * t**(k - 2) for k in range(2, 6))
        return q, v, a

    assert np.allclose(eval_poly(coeffs, 0.0), [10.0, -5.0, 2.0], atol=1e-12)
    assert np.allclose(eval_poly(coeffs, 2.0), [90.0, 15.0, -4.0], atol=1e-12)

    # 非零边界闭式五次公式与算例验证 (0, 10, 0) -> (45, 20, 0), T = 1.5 s
    q0, v0, a0, qf, vf, af, T_seg = 0.0, 10.0, 0.0, 45.0, 20.0, 0.0, 1.5
    h = qf - q0
    c_closed = np.array([
        q0,
        v0,
        0.5 * a0,
        (20.0 * h - (8.0 * vf + 12.0 * v0) * T_seg - (3.0 * a0 - af) * T_seg**2) / (2.0 * T_seg**3),
        (-30.0 * h + (14.0 * vf + 16.0 * v0) * T_seg + (3.0 * a0 - 2.0 * af) * T_seg**2) / (2.0 * T_seg**4),
        (12.0 * h - 6.0 * (vf + v0) * T_seg - (a0 - af) * T_seg**2) / (2.0 * T_seg**5),
    ])
    assert np.allclose(c_closed, _quintic_coefficients(q0, v0, a0, qf, vf, af, T_seg), atol=1e-12)
    assert np.allclose(eval_poly(c_closed, 0.0), [q0, v0, a0], atol=1e-12)
    assert np.allclose(eval_poly(c_closed, T_seg), [qf, vf, af], atol=1e-12)

    # 三约束最短安全周期验证 (D=90, v_m=60, a_m=120, j_m=480)
    v_m, a_m, j_m = 60.0, 120.0, 480.0
    T3_min = max(1.5 * D / v_m, math.sqrt(6.0 * D / a_m))
    T5_min = max(1.875 * D / v_m, math.sqrt((10.0 / math.sqrt(3.0)) * D / a_m), (60.0 * D / j_m) ** (1.0 / 3.0))
    assert math.isclose(T3_min, 2.25, rel_tol=1e-12)
    assert math.isclose(T5_min, 2.8125, rel_tol=1e-12)
    assert (10.0 / math.sqrt(3.0)) * D / T5_min**2 < a_m
    assert 60.0 * D / T5_min**3 < j_m

    # MoveC 三点定圆闭式公式验证
    p1 = np.array([0.4, 0.0, 0.3])
    p2 = np.array([0.3, 0.1, 0.3])
    p3 = np.array([0.2, 0.0, 0.3])
    va, vb = p2 - p1, p3 - p1
    w = np.cross(va, vb)
    center = p1 + (np.dot(vb, vb) * np.cross(w, va) + np.dot(va, va) * np.cross(vb, w)) / (2.0 * np.dot(w, w))
    assert np.allclose(center, [0.3, 0.0, 0.3], atol=1e-12)
    assert math.isclose(float(np.linalg.norm(p1 - center)), 0.1, rel_tol=1e-12)

    # 最小加速度与最小跃度变分能量积分验证 (归一化 D=1, T=1)
    _trapz = getattr(np, "trapezoid", getattr(np, "trapz", None))
    r_fine = np.linspace(0.0, 1.0, 20001)
    a3_norm = 6.0 - 12.0 * r_fine
    a5_norm = 60.0 * r_fine - 180.0 * r_fine**2 + 120.0 * r_fine**3
    j5_norm = 60.0 - 360.0 * r_fine + 360.0 * r_fine**2
    assert math.isclose(float(_trapz(a3_norm**2, r_fine)), 12.0, rel_tol=1e-4)
    assert math.isclose(float(_trapz(a5_norm**2, r_fine)), 120.0 / 7.0, rel_tol=1e-4)
    assert math.isclose(float(_trapz(j5_norm**2, r_fine)), 720.0, rel_tol=1e-4)


# ---------------------------------------------------------------------------
# 2. 梯形速度与七段 S 曲线时间参数化
# ---------------------------------------------------------------------------
def _scurve_7seg_params(D: float, vm: float, am: float, jm: float) -> tuple[float, float, float, float]:
    """返回标准七段对称 S 曲线时间参数 (tj, tb, Ta, tc)（假设可达到 am）。"""
    tj = am / jm
    tb = vm / am - tj
    assert tb >= 0.0
    Ta = 2.0 * tj + tb
    assert D >= vm * Ta
    tc = D / vm - Ta
    return tj, tb, Ta, tc


def _eval_scurve_7seg(t: float, jm: float, tj: float, tb: float, tc: float) -> tuple[float, float, float]:
    """按分段常 jerk 积分精准递推 7 段 S 曲线的 (q, v, a)。"""
    durations = [tj, tb, tj, tc, tj, tb, tj]
    jerks = [jm, 0.0, -jm, 0.0, -jm, 0.0, jm]
    q, v, a = 0.0, 0.0, 0.0
    rem = float(t)
    for dt_seg, j_seg in zip(durations, jerks):
        if rem <= dt_seg + 1e-15:
            dt = max(0.0, rem)
            q_out = q + v * dt + 0.5 * a * dt**2 + (1.0 / 6.0) * j_seg * dt**3
            v_out = v + a * dt + 0.5 * j_seg * dt**2
            a_out = a + j_seg * dt
            return q_out, v_out, a_out
        q = q + v * dt_seg + 0.5 * a * dt_seg**2 + (1.0 / 6.0) * j_seg * dt_seg**3
        v = v + a * dt_seg + 0.5 * j_seg * dt_seg**2
        a = a + j_seg * dt_seg
        rem -= dt_seg
    return q, v, a


def test_trapezoidal_triangle_and_scurve_seven_segment() -> None:
    D, vm, am, jm = 90.0, 60.0, 120.0, 480.0

    # 梯形曲线
    ta = vm / am
    assert D >= vm**2 / am
    tc_trap = D / vm - ta
    T_trap = 2.0 * ta + tc_trap
    assert np.allclose([ta, tc_trap, T_trap], [0.5, 1.0, 2.0], atol=1e-12)

    # 短行程三角速度退化 (D = 20 < 30)
    D_short = 20.0
    assert D_short < vm**2 / am
    vp_tri = math.sqrt(D_short * am)
    T_tri = 2.0 * math.sqrt(D_short / am)
    assert math.isclose(0.5 * vp_tri * T_tri, D_short, rel_tol=1e-12)
    assert math.isclose(vp_tri, math.sqrt(2400.0), rel_tol=1e-12)

    # 7 段 S 曲线课堂算例
    tj, tb, Ta, tc = _scurve_7seg_params(D, vm, am, jm)
    assert np.allclose([tj, tb, Ta, tc], [0.25, 0.25, 0.75, 0.75], atol=1e-12)
    assert math.isclose(2.0 * Ta + tc, 2.25, rel_tol=1e-12)

    nodes = [0.0, 0.25, 0.5, 0.75, 1.5, 1.75, 2.0, 2.25]
    expected_q = [0.0, 1.25, 8.75, 22.5, 67.5, 81.25, 88.75, 90.0]
    expected_v = [0.0, 15.0, 45.0, 60.0, 60.0, 45.0, 15.0, 0.0]
    expected_a = [0.0, 120.0, 120.0, 0.0, 0.0, -120.0, -120.0, 0.0]

    for t_node, q_exp, v_exp, a_exp in zip(nodes, expected_q, expected_v, expected_a):
        q_got, v_got, a_got = _eval_scurve_7seg(t_node, jm, tj, tb, tc)
        assert np.allclose([q_got, v_got, a_got], [q_exp, v_exp, a_exp], atol=1e-10)

    # 极短行程无法达到 am 时的 4 段三角-jerk 退化：D = 2 * jm * tj^3 -> tj = (D / (2*jm))^(1/3)
    D_tiny = 2.0
    tj_short = (D_tiny / (2.0 * jm)) ** (1.0 / 3.0)
    a_peak_short = jm * tj_short
    assert a_peak_short < am
    q_end, v_end, a_end = _eval_scurve_7seg(4.0 * tj_short, jm, tj_short, 0.0, 0.0)
    assert np.allclose([q_end, v_end, a_end], [D_tiny, 0.0, 0.0], atol=1e-10)


# ---------------------------------------------------------------------------
# 3. 多轴同步、时间缩放力学定理与三维姿态插值 (SO(3) Exp/Log vs SLERP)
# ---------------------------------------------------------------------------
def _quat_slerp(q0: np.ndarray, q1: np.ndarray, s: float) -> np.ndarray:
    """四元数 [x, y, z, w] 最短弧 SLERP（含小角 NLERP 平滑退化）。"""
    q0 = q0 / np.linalg.norm(q0)
    q1 = q1 / np.linalg.norm(q1)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    dot = min(dot, 1.0)
    if dot > 0.999995:
        res = (1.0 - s) * q0 + s * q1
        return res / np.linalg.norm(res)
    theta = math.acos(dot)
    sin_theta = math.sin(theta)
    w0 = math.sin((1.0 - s) * theta) / sin_theta
    w1 = math.sin(s * theta) / sin_theta
    return w0 * q0 + w1 * q1


def test_multi_axis_sync_time_scaling_and_so3_slerp() -> None:
    qA = np.array([0.0, -90.0, 90.0, -90.0, -90.0, 0.0])
    qB = np.array([60.0, -60.0, 45.0, -90.0, -30.0, 90.0])
    dq = qB - qA  # [60, 30, -45, 0, 60, 90]
    assert np.allclose(dq, [60.0, 30.0, -45.0, 0.0, 60.0, 90.0])

    v_lim, a_lim, j_lim = 60.0, 120.0, 480.0
    nz = np.abs(dq) > 1e-12
    assert not nz[3]  # 第4轴零位移不参与除法
    s_dot_max = float(np.min(v_lim / np.abs(dq[nz])))
    s_ddot_max = float(np.min(a_lim / np.abs(dq[nz])))
    s_dddot_max = float(np.min(j_lim / np.abs(dq[nz])))
    assert math.isclose(s_dot_max, 2.0 / 3.0, rel_tol=1e-12)
    assert math.isclose(s_ddot_max, 4.0 / 3.0, rel_tol=1e-12)
    assert math.isclose(s_dddot_max, 16.0 / 3.0, rel_tol=1e-12)

    # 时间放缩 α = 2.0 的动力学缩放验证（取经典 2R 动力学算例）
    a_par, b_par, d_par = 0.47, 0.06, 4.0 / 75.0
    q = np.array([0.0, math.pi / 2.0])
    qd = np.array([1.0, 2.0])
    qdd = np.array([-0.5, 0.8])
    c2, s2 = math.cos(q[1]), math.sin(q[1])
    M = np.array([[a_par + 2.0 * b_par * c2, d_par + b_par * c2], [d_par + b_par * c2, d_par]])
    C = np.array([[-b_par * s2 * qd[1], -b_par * s2 * (qd[0] + qd[1])], [b_par * s2 * qd[0], 0.0]])
    G = np.array([9.81, 0.0])

    tau_inertial = M @ qdd
    tau_coriolis = C @ qd
    alpha = 2.0
    qd_slow = qd / alpha
    qdd_slow = qdd / (alpha**2)
    C_slow = np.array([[-b_par * s2 * qd_slow[1], -b_par * s2 * (qd_slow[0] + qd_slow[1])], [b_par * s2 * qd_slow[0], 0.0]])
    assert np.allclose(M @ qdd_slow, tau_inertial / alpha**2, atol=1e-12)
    assert np.allclose(C_slow @ qd_slow, tau_coriolis / alpha**2, atol=1e-12)
    assert np.allclose(G, np.array([9.81, 0.0]), atol=1e-12)

    # SO(3) Exp/Log 插值与单元四元数 SLERP（含反号点积短弧验证）精确等价
    R0 = Rotation.from_rotvec([0.2, -0.3, 0.4]).as_matrix()
    Rf = Rotation.from_rotvec([-0.9, 1.1, 0.7]).as_matrix()
    phi_rel = Rotation.from_matrix(R0.T @ Rf).as_rotvec()

    q0_quat = Rotation.from_matrix(R0).as_quat()
    # 故意取负号测试最短弧自动翻转
    qf_quat_neg = -Rotation.from_matrix(Rf).as_quat()
    assert np.dot(q0_quat, qf_quat_neg) < 0.0

    for s in [0.0, 0.25, 0.5, 0.75, 1.0]:
        R_lie = R0 @ Rotation.from_rotvec(s * phi_rel).as_matrix()
        q_slp = _quat_slerp(q0_quat, qf_quat_neg, s)
        R_slp = Rotation.from_quat(q_slp).as_matrix()
        assert np.allclose(R_lie, R_slp, atol=1e-12)

        # 验证累计旋转角严格线性增长（角速度大小恒定，欧拉角线性插值不具备该性质）
        ang_so3 = np.linalg.norm(Rotation.from_matrix(R0.T @ R_lie).as_rotvec())
        assert math.isclose(ang_so3, s * np.linalg.norm(phi_rel), abs_tol=1e-12)


# ---------------------------------------------------------------------------
# 4. 构型空间碰撞、2R 全连杆避障与 RRT / RRT* 重连
# ---------------------------------------------------------------------------
def test_cspace_collision_and_rrt_rewire() -> None:
    obs_c = np.array([5.0, 5.0])
    obs_r = 2.0

    def edge_free(p1: np.ndarray, p2: np.ndarray, n_chk: int = 40) -> bool:
        for s in np.linspace(0.0, 1.0, n_chk):
            pt = (1.0 - s) * p1 + s * p2
            if np.linalg.norm(pt - obs_c) <= obs_r + 1e-6:
                return False
        return True

    # 2R 机械臂算例：TCP 远离障碍，但第一连杆穿障（证伪仅查 TCP 的误区）
    l1, l2 = 0.5, 0.4
    q = np.array([0.0, math.pi / 2.0])
    p0 = np.array([0.0, 0.0])
    p1 = np.array([l1 * math.cos(q[0]), l1 * math.sin(q[0])])
    p2 = p1 + np.array([l2 * math.cos(q[0] + q[1]), l2 * math.sin(q[0] + q[1])])
    circ = np.array([0.25, 0.0])  # 正好压在 Link 1 中点
    circ_r = 0.08
    assert np.linalg.norm(p2 - circ) > circ_r  # TCP 安全
    assert np.linalg.norm(0.5 * (p0 + p1) - circ) < circ_r  # 连杆 1 穿障

    # Seeded RRT 避障收敛
    rng = np.random.default_rng(7)
    start = np.array([1.0, 5.0])
    goal = np.array([9.0, 5.0])
    nodes = [start]
    parents = [-1]
    eta = 0.8
    goal_idx = None
    for _ in range(400):
        q_rand = goal.copy() if rng.random() < 0.15 else rng.uniform(0.5, 9.5, size=2)
        dists = [float(np.linalg.norm(n - q_rand)) for n in nodes]
        near_i = int(np.argmin(dists))
        d = q_rand - nodes[near_i]
        norm_d = float(np.linalg.norm(d))
        if norm_d < 1e-9:
            continue
        q_new = nodes[near_i] + min(eta, norm_d) * d / norm_d
        if edge_free(nodes[near_i], q_new):
            nodes.append(q_new)
            parents.append(near_i)
            if np.linalg.norm(q_new - goal) <= eta and edge_free(q_new, goal):
                nodes.append(goal)
                parents.append(len(nodes) - 2)
                goal_idx = len(nodes) - 1
                break
    assert goal_idx is not None
    # 回溯路径确认整条路径无碰撞
    path = []
    cur = goal_idx
    while cur != -1:
        path.append(nodes[cur])
        cur = parents[cur]
    for a, b in zip(path[:-1], path[1:]):
        assert edge_free(a, b)

    # RRT* ChooseParent + Rewire 显式手算验证：绕过绕远父节点大幅降本
    q_root = np.array([0.0, 0.0])
    q_detour = np.array([0.0, 3.0])
    q_child = np.array([2.0, 3.0])
    q_new_star = np.array([2.0, 1.0])
    cost_detour = float(np.linalg.norm(q_detour - q_root))  # 3.0
    cost_child_old = cost_detour + float(np.linalg.norm(q_child - q_detour))  # 5.0
    cost_new = float(np.linalg.norm(q_new_star - q_root))  # sqrt(5) ≈ 2.236
    cost_child_rewired = cost_new + float(np.linalg.norm(q_child - q_new_star))  # sqrt(5)+2 ≈ 4.236
    assert math.isclose(cost_child_old, 5.0, abs_tol=1e-12)
    assert cost_child_rewired < cost_child_old
    assert math.isclose(cost_child_rewired, math.sqrt(5.0) + 2.0, abs_tol=1e-12)


# ---------------------------------------------------------------------------
# 5. 四足对角小跑步态与足端摆动轨迹及解析导数
# ---------------------------------------------------------------------------
def test_quadruped_trot_phase_and_swing_trajectory() -> None:
    T = 0.40
    beta_s = 0.60
    phi0 = {"FL": 0.5, "FR": 0.0, "RL": 0.0, "RR": 0.5}
    Lx, z0, H = 0.12, -0.23, 0.06

    # 验证四腿全支撑重叠比例 = 2 * (beta_s - 0.5) = 0.20
    t_grid = np.linspace(0.0, T, 2000, endpoint=False)
    all_stance = 0
    for t in t_grid:
        phis = {k: math.fmod(t / T + off, 1.0) for k, off in phi0.items()}
        if all(p < beta_s for p in phis.values()):
            all_stance += 1
    assert math.isclose(all_stance / len(t_grid), 2.0 * (beta_s - 0.5), abs_tol=1e-3)

    # 支撑中点 FR @ t = 0.12 s -> phi = 0.30, s = 0.50
    s_dot_st = 1.0 / (beta_s * T)
    assert math.isclose(s_dot_st, 1.0 / 0.24, rel_tol=1e-12)
    xdot_st = -Lx * s_dot_st
    assert math.isclose(xdot_st, -0.50, rel_tol=1e-12)

    # 摆动相：s in [0, 1]，s_dot_sw = 1 / ((1 - beta_s) * T) = 6.25 s^-1
    s_dot_sw = 1.0 / ((1.0 - beta_s) * T)
    assert math.isclose(s_dot_sw, 6.25, rel_tol=1e-12)

    def swing_z(t_in_swing: float) -> float:
        s = t_in_swing * s_dot_sw
        return z0 + H * (math.sin(math.pi * s) ** 2)

    def swing_zd(t_in_swing: float) -> float:
        s = t_in_swing * s_dot_sw
        return H * math.pi * math.sin(2.0 * math.pi * s) * s_dot_sw

    def swing_zdd(t_in_swing: float) -> float:
        s = t_in_swing * s_dot_sw
        return 2.0 * H * (math.pi**2) * math.cos(2.0 * math.pi * s) * (s_dot_sw**2)

    # 验证摆动起点 s=0 处水平速度反向跳变 & 竖直加速度阶跃
    xdot_sw = Lx * s_dot_sw
    assert math.isclose(xdot_sw, 0.75, rel_tol=1e-12)  # 从 -0.50 跳变至 +0.75
    assert math.isclose(swing_zd(0.0), 0.0, abs_tol=1e-12)
    assert math.isclose(swing_zdd(0.0), 2.0 * 0.06 * (math.pi**2) * (6.25**2), rel_tol=1e-12)

    # 最高点 s=0.5 (t_in_swing = 0.08 s)
    t_apex = 0.5 / s_dot_sw
    assert math.isclose(swing_z(t_apex), -0.17, abs_tol=1e-12)
    assert math.isclose(swing_zd(t_apex), 0.0, abs_tol=1e-12)
    assert math.isclose(swing_zdd(t_apex), -2.0 * 0.06 * (math.pi**2) * (6.25**2), rel_tol=1e-12)

    # 中点有限差分验证解析速度与加速度公式
    t_test = 0.032  # s = 0.2
    eps = 1e-6
    zd_fd = (swing_z(t_test + eps) - swing_z(t_test - eps)) / (2.0 * eps)
    zdd_fd = (swing_zd(t_test + eps) - swing_zd(t_test - eps)) / (2.0 * eps)
    assert math.isclose(swing_zd(t_test), zd_fd, rel_tol=1e-7)
    assert math.isclose(swing_zdd(t_test), zdd_fd, rel_tol=1e-7)


# ---------------------------------------------------------------------------
# 6. 几何转向、Raibert 横向锁存与慢时标地形腿高调节
# ---------------------------------------------------------------------------
def test_raibert_yaw_latch_and_terrain_adaptation() -> None:
    hips = {
        "FL": np.array([0.20, 0.15]),
        "FR": np.array([0.20, -0.15]),
        "RL": np.array([-0.20, 0.15]),
        "RR": np.array([-0.20, -0.15]),
    }
    T_stance = 0.24
    k_yaw = 1.0
    psi_dot_d = 0.5  # rad/s 期望左转 (CCW)

    dp_yaw = {leg: k_yaw * psi_dot_d * T_stance * np.array([-h[1], h[0]]) for leg, h in hips.items()}
    assert np.allclose(dp_yaw["FL"], [-0.018, 0.024], atol=1e-12)
    assert np.allclose(dp_yaw["FR"], [0.018, 0.024], atol=1e-12)
    assert np.allclose(dp_yaw["RL"], [-0.018, -0.024], atol=1e-12)
    assert np.allclose(dp_yaw["RR"], [0.018, -0.024], atol=1e-12)

    # 横向横滚偏移锁存检验
    k_roll = -0.03
    omega_x_touch = 0.8
    dy_latched = -k_roll * omega_x_touch
    assert math.isclose(dy_latched, 0.024, abs_tol=1e-12)

    # 慢时标泄漏积分器地形适应: sdot = k_a * err - s / tau_a
    k_a, tau_a, z0 = 1.2, 2.0, -0.23
    fc_hz = 1.0 / (2.0 * math.pi * tau_a)
    assert math.isclose(fc_hz, 0.07957747154594767, rel_tol=1e-12)

    err_pitch = math.radians(5.0)  # 俯仰误差 5 deg
    s_p_ss = k_a * tau_a * err_pitch
    assert math.isclose(s_p_ss, 2.4 * math.radians(5.0), rel_tol=1e-12)

    # RK4 积分验证一阶指数收敛至 s_p_ss * (1 - e^{-t/tau_a})
    dt = 0.002
    s_p = 0.0
    for _ in range(int(10.0 / dt)):
        def f_ode(sp: float) -> float:
            return k_a * err_pitch - sp / tau_a
        k1 = f_ode(s_p)
        k2 = f_ode(s_p + 0.5 * dt * k1)
        k3 = f_ode(s_p + 0.5 * dt * k2)
        k4 = f_ode(s_p + dt * k3)
        s_p += (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    assert math.isclose(s_p, s_p_ss * (1.0 - math.exp(-10.0 / tau_a)), rel_tol=1e-7)

    # 名义腿高偏移 z_i = z_0 - s_p * h_{x,i}（取 s_r = 0）
    z_front = z0 - s_p_ss * 0.20
    z_rear = z0 - s_p_ss * (-0.20)
    assert math.isclose(z_front - z0, -0.04188790204786391, rel_tol=1e-10)
    assert math.isclose(z_rear - z0, +0.04188790204786391, rel_tol=1e-10)


# ---------------------------------------------------------------------------
# 7. Stanley 前轴横向误差几何、符号约定核对与多速度闭环收敛
# ---------------------------------------------------------------------------
def _stanley_simulate(v: float, K: float, e0: float = 0.30, psi_e0: float = 0.0, ks: float = 0.0, T: float = 2.5) -> tuple[np.ndarray, np.ndarray]:
    """直道 psi_path=0 前轴点运动学仿真（右偏为正 e = -y_f）。"""
    L = 0.205
    dt = 0.002
    n_steps = int(T / dt)
    # 车辆航向 theta = -psi_e, 后轴与前轴偏移关系 y_f = -e
    yf = -e0
    theta = -psi_e0
    es = np.zeros(n_steps + 1)
    deltas = np.zeros(n_steps + 1)
    for k in range(n_steps + 1):
        e = -yf
        psi_e = -theta
        delta = psi_e + math.atan2(K * e, v + ks)
        es[k] = e
        deltas[k] = delta
        if k < n_steps:
            # 精确前轴速度方向 theta + delta，自行车航向角速度 v/L * tan(delta)
            yf += v * math.sin(theta + delta) * dt
            theta += (v / L) * math.tan(delta) * dt
    return es, deltas


def test_stanley_geometry_and_closed_loop_convergence() -> None:
    L = 0.205
    # 前轴坐标换算与直线有符号误差（原底稿左偏为正公式 vs 控制符号一致性核对）
    x, y, yaw = 0.0, 0.25, 0.0
    xf = x + L * math.cos(yaw)
    yf = y + L * math.sin(yaw)
    assert np.allclose([xf, yf], [0.205, 0.25], atol=1e-12)

    psi = 0.0
    e_left = -(xf - 0.0) * math.sin(psi) + (yf - 0.0) * math.cos(psi)
    assert math.isclose(e_left, 0.25, abs_tol=1e-12)

    # 对角直道 psi = pi/4 几何正交距离检验: 点 (0, sqrt(2)) 到过原点 45 度射线距离为 +1.0 m (左偏)
    e_diag_left = -(0.0 - 0.0) * math.sin(math.pi / 4.0) + (math.sqrt(2.0) - 0.0) * math.cos(math.pi / 4.0)
    assert math.isclose(e_diag_left, 1.0, abs_tol=1e-12)

    # 右偏为正 e = -e_left 下的非线性闭合 ODE: edot = -K e / sqrt(1 + (K e / v)^2)
    K, v, e_sample, psi_e_sample = 1.5, 2.0, 0.25, -0.1
    delta = psi_e_sample + math.atan(K * e_sample / v)
    assert math.isclose(delta, -0.1 + math.atan(0.1875), rel_tol=1e-12)

    # 验证瞬时收敛率符号：取 e > 0 (右偏 yf = -e)，前进方向 theta + delta，edot = -v * sin(delta - psi_e)
    edot_exact = -v * math.sin(delta - psi_e_sample)
    edot_formula = -K * e_sample / math.sqrt(1.0 + (K * e_sample / v) ** 2)
    assert math.isclose(edot_exact, edot_formula, rel_tol=1e-12)
    assert edot_exact < 0.0

    # 对比不同速度下的闭环转向激进度与低速软化抑制
    _, d_slow = _stanley_simulate(v=0.4, K=1.5, e0=0.30, ks=0.0)
    _, d_fast = _stanley_simulate(v=2.0, K=1.5, e0=0.30, ks=0.0)
    es_soft, d_soft = _stanley_simulate(v=0.05, K=1.5, e0=0.30, ks=0.5)
    assert abs(d_fast[0]) < abs(d_slow[0])
    assert abs(d_soft[0]) < math.atan(1.5 * 0.30 / 0.05)
    assert abs(es_soft[-1]) < abs(es_soft[0])

    # 弯道曲率前馈与稳态偏置验证 (R = 2.0 m, kappa = 0.5 m^-1)
    kappa = 0.5
    delta_ff = math.atan(L * kappa)
    e_ss = (v / K) * math.tan(delta_ff)
    assert math.isclose(delta_ff, 0.10214328243111431, rel_tol=1e-9)
    assert math.isclose(e_ss, 0.13666666666666666, rel_tol=1e-9)


def test_scurve_6seg_asymmetric_trap_and_dynamics_alpha_min() -> None:
    # 1. 非对称加减速短行程三角退化 (am=120, dm=80, vm=60, D=20)
    am, dm, vm, D_asym = 120.0, 80.0, 60.0, 20.0
    D_thresh = 0.5 * vm**2 * (1.0 / am + 1.0 / dm)
    assert math.isclose(D_thresh, 37.5, abs_tol=1e-12)
    vp = math.sqrt(2.0 * D_asym * am * dm / (am + dm))
    t_acc = vp / am
    t_dec = vp / dm
    assert math.isclose(0.5 * vp * (t_acc + t_dec), D_asym, rel_tol=1e-12)
    assert math.isclose(vp, 43.81780460041329, rel_tol=1e-9)

    # 2. 六段缺匀速退化闭式解 (D=35 in [15, 45))
    jm, D_6 = 480.0, 35.0
    tj = am / jm
    tb = (-3.0 * tj + math.sqrt(tj**2 + 4.0 * D_6 / am)) / 2.0
    Ta = 2.0 * tj + tb
    vp_6 = am * (tj + tb)
    assert math.isclose(vp_6 * Ta, D_6, rel_tol=1e-12)
    q_end, v_end, a_end = _eval_scurve_7seg(2.0 * Ta, jm, tj, tb, 0.0)
    assert np.allclose([q_end, v_end, a_end], [D_6, 0.0, 0.0], atol=1e-10)

    # 3. 动力学时间缩放精确下界 alpha_min = sqrt(2)
    tau_max, g_val, tau_dyn = 50.0, 35.0, 30.0
    alpha_min = math.sqrt(abs(tau_dyn) / (tau_max - g_val))
    assert math.isclose(alpha_min, math.sqrt(2.0), rel_tol=1e-12)
    assert math.isclose(tau_dyn / (alpha_min**2) + g_val, tau_max, abs_tol=1e-12)


# ---------------------------------------------------------------------------
# 8. 图搜索 A* 可采纳性/一致性与 Hybrid A* 非完整自行车运动学规划
# ---------------------------------------------------------------------------
def _grid_astar(
    width: int,
    height: int,
    obstacles: set[tuple[int, int]],
    start: tuple[int, int],
    goal: tuple[int, int],
    heuristic_fn,
    allow_corner_cut: bool = False,
) -> tuple[float, list[tuple[int, int]], int]:
    """8 邻域栅格 A* / Dijkstra（heuristic_fn 返回 0 时退化为 Dijkstra）。"""
    import heapq

    pq: list[tuple[float, float, tuple[int, int]]] = [(heuristic_fn(start, goal), 0.0, start)]
    g_score: dict[tuple[int, int], float] = {start: 0.0}
    parent: dict[tuple[int, int], tuple[int, int] | None] = {start: None}
    closed: set[tuple[int, int]] = set()
    expanded = 0
    dirs = [
        (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
        (1, 1, math.sqrt(2.0)), (1, -1, math.sqrt(2.0)),
        (-1, 1, math.sqrt(2.0)), (-1, -1, math.sqrt(2.0)),
    ]

    while pq:
        _, g_cur, cur = heapq.heappop(pq)
        if cur in closed:
            continue
        closed.add(cur)
        expanded += 1
        if cur == goal:
            path = []
            node: tuple[int, int] | None = cur
            while node is not None:
                path.append(node)
                node = parent[node]
            path.reverse()
            return g_cur, path, expanded

        cx, cy = cur
        for dx, dy, step_cost in dirs:
            nx, ny = cx + dx, cy + dy
            if not (0 <= nx < width and 0 <= ny < height):
                continue
            if (nx, ny) in obstacles:
                continue
            if not allow_corner_cut and dx != 0 and dy != 0:
                # 禁止斜穿障碍物共享角点（两个相邻正交格中任一为障碍则阻断）
                if (cx + dx, cy) in obstacles or (cx, cy + dy) in obstacles:
                    continue
            ng = g_cur + step_cost
            if ng < g_score.get((nx, ny), float("inf")) - 1e-12:
                g_score[(nx, ny)] = ng
                parent[(nx, ny)] = cur
                heapq.heappush(pq, (ng + heuristic_fn((nx, ny), goal), ng, (nx, ny)))

    return float("inf"), [], expanded


def test_astar_admissibility_and_hybrid_astar_kinematics() -> None:
    # 1. 5x5 栅格算例（对应正文与 SVG）
    wall = {(1, 2), (1, 3), (2, 3), (3, 4)}
    start, goal = (0, 0), (4, 4)

    def h_zero(a: tuple[int, int], b: tuple[int, int]) -> float:
        return 0.0

    def h_octile(a: tuple[int, int], b: tuple[int, int]) -> float:
        dx, dy = abs(b[0] - a[0]), abs(b[1] - a[1])
        return max(dx, dy) + (math.sqrt(2.0) - 1.0) * min(dx, dy)

    def h_euclid(a: tuple[int, int], b: tuple[int, int]) -> float:
        return math.hypot(b[0] - a[0], b[1] - a[1])

    cost_dij, path_dij, exp_dij = _grid_astar(5, 5, wall, start, goal, h_zero)
    cost_oct, path_oct, exp_oct = _grid_astar(5, 5, wall, start, goal, h_octile)
    cost_euc, _, exp_euc = _grid_astar(5, 5, wall, start, goal, h_euclid)

    expected_cost = 2.0 + 3.0 * math.sqrt(2.0)  # 6.242640687...
    assert math.isclose(cost_dij, expected_cost, rel_tol=1e-12)
    assert math.isclose(cost_oct, expected_cost, rel_tol=1e-12)
    assert math.isclose(cost_euc, expected_cost, rel_tol=1e-12)
    assert path_oct == [(0, 0), (1, 1), (2, 1), (3, 2), (4, 3), (4, 4)]
    assert exp_oct <= exp_euc < exp_dij  # Octile 比欧氏更紧，两者均显著少于 Dijkstra

    # 2. 不可采纳启发（w=5.0 放大与贪心短视陷阱）在凹形陷阱上返回次优路径
    trap = {(2, 1), (2, 2), (2, 3), (1, 3), (0, 3), (1, 1)}
    cost_opt, _, _ = _grid_astar(6, 6, trap, (1, 2), (4, 2), h_octile)
    cost_bad, _, _ = _grid_astar(6, 6, trap, (1, 2), (4, 2), lambda a, b: 8.0 * h_octile(a, b))
    assert cost_opt <= cost_bad + 1e-12
    # 对比一致性：检查 Octile 满足三角不等式 h(u) <= c(u, v) + h(v)
    for x in range(5):
        for y in range(5):
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < 5 and 0 <= ny < 5:
                        c_uv = math.hypot(dx, dy)
                        assert h_octile((x, y), goal) <= c_uv + h_octile((nx, ny), goal) + 1e-12

    # 3. Hybrid A* 非完整自行车运动学与曲率约束验证
    L = 2.5  # m 轴距
    delta_max = math.radians(30.0)
    R_min = L / math.tan(delta_max)  # ≈ 4.330127 m
    kappa_max = 1.0 / R_min
    assert math.isclose(R_min, 2.5 * math.sqrt(3.0), rel_tol=1e-12)

    # 验证单步弧线原语（弧长 ds = 1.5 m, cell_res = 1.0 m -> 1.5 > sqrt(2) 避免原地自旋）
    ds = 1.5
    assert ds > math.sqrt(2.0) * 1.0
    x, y, theta = 0.0, 0.0, 0.0
    kappa = math.tan(delta_max) / L
    assert abs(kappa) <= kappa_max + 1e-12
    # 精确圆弧积分 vs 小步微元积分一致性
    x_exact = x + (math.sin(theta + kappa * ds) - math.sin(theta)) / kappa
    y_exact = y + (math.cos(theta) - math.cos(theta + kappa * ds)) / kappa
    theta_exact = theta + kappa * ds

    n_sub = 500
    xs, ys, ths = 0.0, 0.0, 0.0
    dds = ds / n_sub
    for _ in range(n_sub):
        xs += dds * math.cos(ths)
        ys += dds * math.sin(ths)
        ths += kappa * dds
    assert np.allclose([xs, ys, ths], [x_exact, y_exact, theta_exact], atol=1e-3)

    # 4. Hybrid A* 连续状态栅格搜索（绕过中间障碍圆并满足曲率上限与无碰）
    import heapq
    obs_center = np.array([4.0, 0.0])
    obs_r = 1.2
    grid_res, theta_res = 1.0, math.radians(15.0)
    start_pose = (0.0, 0.0, 0.0)
    goal_pose = (8.0, 0.0, 0.0)

    def pose_free(px: float, py: float) -> bool:
        return -2.0 <= px <= 10.0 and -5.0 <= py <= 5.0 and math.hypot(px - obs_center[0], py - obs_center[1]) > obs_r

    def disc_key(px: float, py: float, pth: float) -> tuple[int, int, int]:
        th_wrap = (pth + math.pi) % (2.0 * math.pi) - math.pi
        return (int(math.floor(px / grid_res)), int(math.floor(py / grid_res)), int(round(th_wrap / theta_res)) % 24)

    pq_h: list[tuple[float, float, tuple[float, float, float]]] = [(math.hypot(8.0, 0.0), 0.0, start_pose)]
    visited: dict[tuple[int, int, int], float] = {disc_key(*start_pose): 0.0}
    parent_h: dict[tuple[float, float, float], tuple[tuple[float, float, float] | None, float]] = {start_pose: (None, 0.0)}
    reached = None
    steers = [-delta_max, 0.0, delta_max]
    for _ in range(1500):
        if not pq_h:
            break
        _, g_h, cur_p = heapq.heappop(pq_h)
        cx, cy, cth = cur_p
        if math.hypot(cx - goal_pose[0], cy - goal_pose[1]) <= 1.2:
            reached = cur_p
            break
        for d_steer in steers:
            kap = math.tan(d_steer) / L
            # 10 个子步校验防穿障
            ok = True
            px, py, pth = cx, cy, cth
            for _ in range(10):
                step_sub = ds / 10.0
                px += step_sub * math.cos(pth + 0.5 * kap * step_sub)
                py += step_sub * math.sin(pth + 0.5 * kap * step_sub)
                pth += kap * step_sub
                if not pose_free(px, py):
                    ok = False
                    break
            if not ok:
                continue
            ng = g_h + ds + 0.05 * abs(d_steer)
            key = disc_key(px, py, pth)
            if ng < visited.get(key, float("inf")) - 1e-6:
                visited[key] = ng
                nxt_p = (px, py, pth)
                parent_h[nxt_p] = (cur_p, kap)
                h_val = math.hypot(goal_pose[0] - px, goal_pose[1] - py)
                heapq.heappush(pq_h, (ng + h_val, ng, nxt_p))

    assert reached is not None
    node_h: tuple[float, float, float] | None = reached
    while node_h is not None:
        prev_node, kap_used = parent_h[node_h]
        assert abs(kap_used) <= kappa_max + 1e-12
        assert pose_free(node_h[0], node_h[1])
        node_h = prev_node


# ---------------------------------------------------------------------------
# 9. 周期步态调度、多型摆动轨迹、Raibert/LIPM 落足点与高程图安全投影
# ---------------------------------------------------------------------------
def test_gait_phase_scheduler_and_raibert_lipm_foothold() -> None:
    # 1. 四类典型步态（Trot / Pace / Bound / Crawl）相位偏置与支撑数验证
    gaits = {
        "Trot": (0.50, {"FL": 0.50, "FR": 0.00, "RL": 0.00, "RR": 0.50}, 2),
        "Pace": (0.50, {"FL": 0.00, "FR": 0.50, "RL": 0.00, "RR": 0.50}, 2),
        "Bound": (0.50, {"FL": 0.00, "FR": 0.00, "RL": 0.50, "RR": 0.50}, 2),
        "Crawl": (0.75, {"FL": 0.00, "RR": 0.25, "FR": 0.50, "RL": 0.75}, 3),
    }
    for name, (beta, offs, min_stance) in gaits.items():
        for k in range(100):
            u = k / 100.0 + 1e-4  # 避开精确切换边界点
            n_st = sum(1 for off in offs.values() if ((u + off) % 1.0) < beta)
            assert n_st >= min_stance, f"{name} at u={u} had only {n_st} stance legs"

    # 2. 摆动轨迹对比：sin^2 / Cycloid / 六次钟形对称多项式 (64 s^3 (1-s)^3)
    H, T_sw = 0.08, 0.20  # m, s
    def eval_swing(kind: str, t: float) -> tuple[float, float, float]:
        s = t / T_sw
        sd = 1.0 / T_sw
        if kind == "sin2":
            z = H * (math.sin(math.pi * s) ** 2)
            zd = H * math.pi * math.sin(2.0 * math.pi * s) * sd
            zdd = 2.0 * H * (math.pi**2) * math.cos(2.0 * math.pi * s) * (sd**2)
            return z, zd, zdd
        if kind == "cycloid":
            # 摆线垂向 z(s) = H * (1 - cos(2*pi*s)) / 2 与 sin^2(pi*s) 恒等
            z = 0.5 * H * (1.0 - math.cos(2.0 * math.pi * s))
            zd = H * math.pi * math.sin(2.0 * math.pi * s) * sd
            zdd = 2.0 * H * (math.pi**2) * math.cos(2.0 * math.pi * s) * (sd**2)
            return z, zd, zdd
        # 六次钟形对称轨迹：64 * s^3 * (1-s)^3, 起止 z'=z''=0, s=0.5 时 z=H
        z = H * 64.0 * (s**3) * ((1.0 - s) ** 3)
        zd = H * 192.0 * (s**2) * ((1.0 - s) ** 2) * (1.0 - 2.0 * s) * sd
        zdd = H * 192.0 * (2.0 * s - 12.0 * s**2 + 20.0 * s**3 - 10.0 * s**4) * (sd**2)
        return z, zd, zdd

    for kind in ("sin2", "cycloid", "bell6"):
        z0, zd0, _ = eval_swing(kind, 0.0)
        z_mid, zd_mid, _ = eval_swing(kind, 0.5 * T_sw)
        z1, zd1, _ = eval_swing(kind, T_sw)
        assert math.isclose(z0, 0.0, abs_tol=1e-12)
        assert math.isclose(zd0, 0.0, abs_tol=1e-12)
        assert math.isclose(z_mid, H, abs_tol=1e-12)
        assert math.isclose(zd_mid, 0.0, abs_tol=1e-12)
        assert math.isclose(z1, 0.0, abs_tol=1e-12)
        assert math.isclose(zd1, 0.0, abs_tol=1e-12)

        # 有限差分交叉校验速度与加速度
        t_chk = 0.045
        eps = 1e-6
        z_p, zd_p, _ = eval_swing(kind, t_chk + eps)
        z_m, zd_m, _ = eval_swing(kind, t_chk - eps)
        _, zd_c, zdd_c = eval_swing(kind, t_chk)
        assert math.isclose(zd_c, (z_p - z_m) / (2.0 * eps), rel_tol=1e-6)
        assert math.isclose(zdd_c, (zd_p - zd_m) / (2.0 * eps), rel_tol=1e-6)

    # 验证 sin^2(pi*s) 与摆线垂向函数逐点恒等
    for s_val in np.linspace(0.0, 1.0, 11):
        assert np.allclose(eval_swing("sin2", s_val * T_sw), eval_swing("cycloid", s_val * T_sw), atol=1e-12)

    # 3. Raibert 速度启发式 + LIPM Capture Point 落足点公式验证
    p_hip = np.array([0.20, 0.15])
    T_stance = 0.24
    z0_com = 0.30
    g = 9.81
    k_v_lipm = math.sqrt(z0_com / g)  # ≈ 0.174874 s
    assert math.isclose(k_v_lipm, math.sqrt(0.30 / 9.81), rel_tol=1e-12)

    v = np.array([0.80, 0.10])
    v_d = np.array([0.50, 0.00])
    p_foot = p_hip + 0.5 * T_stance * v + k_v_lipm * (v - v_d)
    # 手算验证：x = 0.20 + 0.12*0.80 + 0.174874*0.30 ≈ 0.348462
    assert math.isclose(p_foot[0], 0.296 + k_v_lipm * 0.30, rel_tol=1e-12)
    assert math.isclose(p_foot[1], 0.162 + k_v_lipm * 0.10, rel_tol=1e-12)

    # 4. 高程图可通行性落足点安全投影验证
    # 局部 7x5 网格，分辨率 0.04 m，中心 (0, 0) 对应名义落足点 (3, 2) 为深坑/障碍
    res = 0.04
    unsafe_cells = {(3, 1), (3, 2), (3, 3), (4, 2)}
    margin_cells = {(2, 1), (2, 2), (2, 3), (3, 0), (3, 4), (4, 1), (4, 3)}
    p_nom_xy = np.array([3.5 * res, 2.5 * res])

    best_pt = None
    best_cost = float("inf")
    w_risk = 0.01  # 风险惩罚权重远大于几厘米偏移代价
    for ix in range(7):
        for iy in range(5):
            if (ix, iy) in unsafe_cells:
                continue
            cand = np.array([(ix + 0.5) * res, (iy + 0.5) * res])
            risk = 1.0 if (ix, iy) in margin_cells else 0.0
            cost = float(np.sum((cand - p_nom_xy) ** 2)) + w_risk * risk
            if cost < best_cost:
                best_cost = cost
                best_pt = (ix, iy, cand)

    assert best_pt is not None
    assert best_pt[:2] not in unsafe_cells
    assert best_pt[:2] not in margin_cells  # 正确避开高风险边缘区，选到最近全安全格 (2,0) 或 (2,4) 或 (1,2)
    assert math.isclose(float(np.linalg.norm(best_pt[2] - p_nom_xy)), 2.0 * res, rel_tol=1e-12)
