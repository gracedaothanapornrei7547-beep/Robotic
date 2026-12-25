#!/usr/bin/env python3
"""生成 12-DoF 并联五连杆四足（SRBD-MPC + 18-DoF 闭链约化动力学 WBC）9 张独立单主题矢量 SVG。

与三篇知识库专题严格 1 对 1 对应：
1. quadruped_platform_flu_topology.svg  -> 模块 1 §1 (FLU 俯视拓扑、11.52 kg 质量分解、7 包分层)
2. quadruped_500hz_architecture.svg     -> 模块 1 §4 (精确匹配 LeggedController::update() 因果流)
3. quadruped_rt_3slot_timing.svg        -> 模块 2 §2 (500 Hz 单拍 3-Slot 真实时间轴、41.7 Hz 分频与 MTTL v5)
4. quadruped_trot_raibert_2d.svg        -> 模块 2 §4 (Trot 10% 双支撑重叠、NumPy sin² 曲线、2D Raibert 与偏航差速)
5. quadruped_18dof_kf_pipeline.svg      -> 模块 2 §5.3 (18D KF 流程 + 真实 NumPy Joseph KF vx 阶跃收敛曲线)
6. quadruped_closed_chain_18dof_dyn.svg -> 模块 3 §2 (26->18 投影 T/b_t + 17 刚体/转子 M_bar/h_bar 分块)
7. quadruped_srbd_mpc_pipeline.svg      -> 模块 3 §3 (13 态 SRBD 凝聚 + 精确 t=0 H=8 接触表 + μ=0.70 摩擦锥)
8. quadruped_weighted_wbc_qp.svg        -> 模块 3 §4 (30x38 WBC 对数权重阶梯 + 38 行约束 + 逆动力学反解)
9. quadruped_admm_qp_solver.svg         -> 模块 3 §5 (ADMM 单次 LDLT 流程 + 真实 NumPy WBC/MPC 收敛曲线)

另保留并复核既有 2 张独立图：
- five_bar_closed_chain.svg             -> 模块 3 §1
- quadruped_contact_hysteresis.svg      -> 模块 2 §5.2
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

OUT_DIR = Path(__file__).resolve().parents[2] / "docs" / "assets" / "figures"
FONT_STACK = "'Noto Sans CJK SC', 'Microsoft YaHei', 'PingFang SC', 'Segoe UI', sans-serif"

COMMON_DEFS = """  <defs>
    <filter id="card-shadow" x="-4%" y="-6%" width="108%" height="118%">
      <feDropShadow dx="0" dy="1.5" stdDeviation="2" flood-color="#0f172a" flood-opacity="0.06" />
    </filter>
    <marker id="arr-gray" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.2" markerHeight="6.2" orient="auto-start-reverse"><path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#64748b"/></marker>
    <marker id="arr-blue" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.2" markerHeight="6.2" orient="auto-start-reverse"><path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#2563eb"/></marker>
    <marker id="arr-purple" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.2" markerHeight="6.2" orient="auto-start-reverse"><path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#6d28d9"/></marker>
    <marker id="arr-teal" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.2" markerHeight="6.2" orient="auto-start-reverse"><path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#0d9488"/></marker>
    <marker id="arr-amber" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.2" markerHeight="6.2" orient="auto-start-reverse"><path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#d97706"/></marker>
    <marker id="arr-red" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.2" markerHeight="6.2" orient="auto-start-reverse"><path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#dc2626"/></marker>
    <marker id="arr-dark" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.2" markerHeight="6.2" orient="auto-start-reverse"><path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#334155"/></marker>
  </defs>"""


# ---------------------------------------------------------------------------
# 与 C++ 代码 1:1 对齐的轻量 NumPy 运动学 / 动力学 / KF / ADMM / MPC / WBC 模型
# ---------------------------------------------------------------------------

L1, L2, L3 = 0.130, 0.160, 0.055
GAMMA = math.radians(60.0)
K_RATIO = (L2 + L3) / L2
BRANCH = -1.0
M_TOTAL = 11.52
GRAVITY = 9.81
HIP_XY = [
    (0.201, 0.102),   # FL
    (0.201, -0.102),  # FR
    (-0.201, 0.102),  # BL
    (-0.201, -0.102), # BR
]
LEG_SIGNS = [
    (1.0, -1.0, -1.0),   # FL: det = +1
    (1.0, 1.0, -1.0),    # FR: det = -1
    (-1.0, -1.0, -1.0),  # BL: det = -1
    (-1.0, 1.0, -1.0),   # BR: det = +1
]


def _skew(v: np.ndarray) -> np.ndarray:
    return np.array([
        [0.0, -v[2], v[1]],
        [v[2], 0.0, -v[0]],
        [-v[1], v[0], 0.0],
    ], dtype=float)


def _rot_y(ang: float) -> np.ndarray:
    c, s = math.cos(ang), math.sin(ang)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=float)


def _rot_z(ang: float) -> np.ndarray:
    c, s = math.cos(ang), math.sin(ang)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)


def _rodrigues_tilt(th3: float) -> np.ndarray:
    u = np.array([math.sin(GAMMA), 0.0, math.cos(GAMMA)])
    K = _skew(u)
    return np.eye(3) + math.sin(th3) * K + (1.0 - math.cos(th3)) * (K @ K)


def fk_2d(th1: float, th2: float) -> dict[str, float]:
    xa, za = L1 * math.cos(th1), L1 * math.sin(th1)
    xc, zc = L1 * math.cos(th2), L1 * math.sin(th2)
    d = max(1e-4, min(2.0 * L2 - 1e-4, math.hypot(xa - xc, za - zc)))
    h = math.sqrt(max(0.0, L2 * L2 - 0.25 * d * d))
    xm, zm = 0.5 * (xa + xc), 0.5 * (za + zc)
    phi = math.atan2(zc - za, xc - xa)
    nx, nz = -math.sin(phi), math.cos(phi)
    xb, zb = xm + BRANCH * h * nx, zm + BRANCH * h * nz
    xl, zl = xa + K_RATIO * (xb - xa), za + K_RATIO * (zb - za)
    return dict(xa=xa, za=za, xc=xc, zc=zc, xb=xb, zb=zb, xl=xl, zl=zl, d=d, h=h)


def solve_leg_ik_stand(des_x: float, des_y: float, des_z: float) -> tuple[float, float, float]:
    """针对局部站立点求解 (th3, th1, th2)。"""
    kx, kz = math.sin(GAMMA), math.cos(GAMMA)

    def circle_int(x0, z0, r0, x1, z1, r1):
        dx, dz = x1 - x0, z1 - z0
        d = math.hypot(dx, dz)
        if d > r0 + r1 + 1e-9 or d < abs(r0 - r1) - 1e-9 or d < 1e-12:
            return []
        a = (r0 * r0 - r1 * r1 + d * d) / (2.0 * d)
        h = math.sqrt(max(0.0, r0 * r0 - a * a))
        xm, zm = x0 + a * dx / d, z0 + a * dz / d
        rx, rz = -dz * (h / d), dx * (h / d)
        if h < 1e-12:
            return [(xm + rx, zm + rz)]
        return [(xm + rx, zm + rz), (xm - rx, zm - rz)]

    def oob(v, lo, hi):
        return max(0.0, lo - v) + max(0.0, v - hi)

    th1_lo, th1_hi = math.radians(-47.0), math.radians(80.0)
    th2_lo, th2_hi = math.radians(90.0), math.radians(154.49)
    th3_lo, th3_hi = math.radians(-60.0), math.radians(30.0)

    A_val, B_val = des_y, kz * des_x - kx * des_z
    best = None
    best_cost = 1e18
    for th3_c in (math.atan2(A_val, B_val), math.atan2(-A_val, -B_val)):
        q = _rodrigues_tilt(-th3_c) @ np.array([des_x, des_y, des_z])
        for ax, az in circle_int(0.0, 0.0, L1, q[0], q[2], L2 + L3):
            lam = L2 / (L2 + L3)
            bx, bz = ax + lam * (q[0] - ax), az + lam * (q[2] - az)
            for cx, cz in circle_int(0.0, 0.0, L1, bx, bz, L2):
                th1_c = math.atan2(az, ax)
                th2_c = math.atan2(cz, cx)
                f = fk_2d(th1_c, th2_c)
                pl = _rodrigues_tilt(th3_c) @ np.array([f["xl"], 0.0, f["zl"]])
                err = math.sqrt((pl[0] - des_x) ** 2 + (pl[1] - des_y) ** 2 + (pl[2] - des_z) ** 2)
                pen = oob(th1_c, th1_lo, th1_hi) + oob(th2_c, th2_lo, th2_hi) + oob(th3_c, th3_lo, th3_hi)
                cost = err + 10.0 * abs(q[1]) + 1000.0 * pen
                if cost < best_cost:
                    best_cost = cost
                    best = (th3_c, th1_c, th2_c)
    assert best is not None
    return best


def leg_closed_chain_stand(th3: float, th1: float, th2: float, w3=0.0, w1=0.0, w2=0.0):
    f = fk_2d(th1, th2)
    r_oa = np.array([f["xa"], f["za"]])
    r_oc = np.array([f["xc"], f["zc"]])
    r_ab = np.array([f["xb"] - f["xa"], f["zb"] - f["za"]])
    r_cb = np.array([f["xb"] - f["xc"], f["zb"] - f["zc"]])
    r_oa_p = np.array([-r_oa[1], r_oa[0]])
    r_oc_p = np.array([-r_oc[1], r_oc[0]])
    r_ab_p = np.array([-r_ab[1], r_ab[0]])
    alpha1 = math.atan2(r_ab[1], r_ab[0])
    alpha2 = math.atan2(r_cb[1], r_cb[0])
    det_m = r_ab[0] * r_cb[1] - r_ab[1] * r_cb[0]
    inv_d = 1.0 / det_m
    J_alpha = np.array([
        [-r_cb.dot(r_oa_p) * inv_d, r_cb.dot(r_oc_p) * inv_d],
        [-r_ab.dot(r_oa_p) * inv_d, r_ab.dot(r_oc_p) * inv_d],
    ])
    J_pa = J_alpha - np.eye(2)
    dalpha = J_alpha @ np.array([w1, w2])
    c_loop = r_oa * (w1 * w1) + r_ab * (dalpha[0] ** 2) - r_oc * (w2 * w2) - r_cb * (dalpha[1] ** 2)
    b_p = np.array([r_cb.dot(c_loop) * inv_d, r_ab.dot(c_loop) * inv_d])
    R_th3 = _rodrigues_tilt(th3)
    p_loc = R_th3 @ np.array([f["xl"], 0.0, f["zl"]])
    u = np.array([math.sin(GAMMA), 0.0, math.cos(GAMMA)])
    J_l_2d = np.column_stack([
        r_oa_p + K_RATIO * J_alpha[0, 0] * r_ab_p,
        K_RATIO * J_alpha[0, 1] * r_ab_p,
    ])
    J_loc = np.column_stack([
        np.cross(u, p_loc),
        R_th3 @ np.array([J_l_2d[0, 0], 0.0, J_l_2d[1, 0]]),
        R_th3 @ np.array([J_l_2d[0, 1], 0.0, J_l_2d[1, 1]]),
    ])
    return dict(f=f, alpha=(alpha1, alpha2), det_m=det_m, J_alpha=J_alpha, J_pa=J_pa, b_p=b_p,
                R_th3=R_th3, p_loc=p_loc, J_loc=J_loc)


def compute_stand_reduced_dynamics(q_math_legs: list[tuple[float, float, float]]):
    """计算静站 (R_wb = I, v=0) 时的 (M_bar, h_bar, J_c, p_foot_world)。"""
    M = np.zeros((18, 18))
    h = np.zeros(18)
    g_w = np.array([0.0, 0.0, -GRAVITY])
    u3 = np.array([math.sin(GAMMA), 0.0, math.cos(GAMMA)])

    # 机身
    Jv = np.zeros((3, 18))
    Jv[:, :3] = np.eye(3)
    Jw = np.zeros((3, 18))
    Jw[:, 3:6] = np.eye(3)
    I_base = np.diag([0.085, 0.266, 0.338])
    M += 9.60 * (Jv.T @ Jv) + Jw.T @ I_base @ Jw
    h += Jv.T @ (9.60 * (-g_w))

    links_spec = [
        ("oa",  0.095, np.array([1.0e-5, 2.09e-4, 2.18e-4]), 0.5 * L1),
        ("abl", 0.175, np.array([2.0e-5, 6.80e-4, 6.95e-4]), 0.5 * (L2 + L3)),
        ("oc",  0.095, np.array([1.0e-5, 2.09e-4, 2.18e-4]), 0.5 * L1),
        ("cb",  0.115, np.array([1.3e-5, 3.94e-4, 4.06e-4]), 0.5 * L2),
    ]
    J_c = np.zeros((12, 18))
    p_feet = []
    for i in range(4):
        th3, th1, th2 = q_math_legs[i]
        cc = leg_closed_chain_stand(th3, th1, th2)
        f = cc["f"]
        s_vec = np.array(LEG_SIGNS[i])
        det_s = float(np.prod(s_vec))
        S_diag = np.diag(s_vec)
        s_pseudo = det_s * s_vec
        hip = np.array([HIP_XY[i][0], HIP_XY[i][1], 0.0])
        R_th3 = cc["R_th3"]
        e_plane = R_th3 @ np.array([0.0, -1.0, 0.0])
        col0 = 6 + 3 * i

        r_oa = np.array([f["xa"], f["za"]])
        r_oc = np.array([f["xc"], f["zc"]])
        J_a = np.column_stack([np.array([-f["za"], f["xa"]]), np.zeros(2)])
        J_c0 = np.column_stack([np.zeros(2), np.array([-f["zc"], f["xc"]])])

        items = [
            (np.zeros(2), np.zeros((2, 2)), th1, np.array([1.0, 0.0])),
            (r_oa, J_a, cc["alpha"][0], cc["J_alpha"][0]),
            (np.zeros(2), np.zeros((2, 2)), th2, np.array([0.0, 1.0])),
            (r_oc, J_c0, cc["alpha"][1], cc["J_alpha"][1]),
        ]
        for (name, m_k, I_diag, l_com), (p0, Jp0, phi, j_phi) in zip(links_spec, items):
            d2 = np.array([math.cos(phi), math.sin(phi)])
            dp2 = np.array([-math.sin(phi), math.cos(phi)])
            rc2 = p0 + l_com * d2
            Jc2 = Jp0 + np.outer(l_com * dp2, j_phi)
            rc_loc = R_th3 @ np.array([rc2[0], 0.0, rc2[1]])
            Jv_loc = np.column_stack([
                np.cross(u3, rc_loc),
                R_th3 @ np.array([Jc2[0, 0], 0.0, Jc2[1, 0]]),
                R_th3 @ np.array([Jc2[0, 1], 0.0, Jc2[1, 1]]),
            ])
            Jw_loc = np.column_stack([u3, j_phi[0] * e_plane, j_phi[1] * e_plane])
            r_w = hip + s_vec * rc_loc
            Jv_b = S_diag @ Jv_loc
            Jw_b = np.diag(s_pseudo) @ Jw_loc
            R_w_link = S_diag @ (R_th3 @ _rot_y(-phi)) @ S_diag
            I_w = R_w_link @ np.diag(I_diag) @ R_w_link.T

            Jv_w = np.zeros((3, 18))
            Jv_w[:, :3] = np.eye(3)
            Jv_w[:, 3:6] = -_skew(r_w)
            Jv_w[:, col0:col0 + 3] = Jv_b
            Jw_w = np.zeros((3, 18))
            Jw_w[:, 3:6] = np.eye(3)
            Jw_w[:, col0:col0 + 3] = Jw_b
            M += m_k * (Jv_w.T @ Jv_w) + Jw_w.T @ I_w @ Jw_w
            h += Jv_w.T @ (m_k * (-g_w))

        r_f = hip + s_vec * cc["p_loc"]
        p_feet.append(np.array([0.0, 0.0, 0.23]) + r_f)
        J_c[3 * i:3 * i + 3, :3] = np.eye(3)
        J_c[3 * i:3 * i + 3, 3:6] = -_skew(r_f)
        J_c[3 * i:3 * i + 3, col0:col0 + 3] = S_diag @ cc["J_loc"]

    for k in range(6, 18):
        M[k, k] += 0.0060
    M = 0.5 * (M + M.T)
    return M, h, J_c, p_feet


def admm_solve_trace(
    P: np.ndarray,
    q: np.ndarray,
    A: np.ndarray,
    l: np.ndarray,
    u: np.ndarray,
    max_iter: int,
    sigma: float,
    rho_ineq: float,
    rho_eq: float,
    alpha: float,
    eps_abs: float,
    eps_rel: float,
    x0: np.ndarray | None = None,
    z0: np.ndarray | None = None,
    y0: np.ndarray | None = None,
):
    n, m = A.shape[1], A.shape[0]
    rho = np.where(np.abs(u - l) < 1e-9, rho_eq, rho_ineq)
    H = 0.5 * (P + P.T) + sigma * np.eye(n) + A.T @ (rho[:, None] * A)
    H = 0.5 * (H + H.T)
    L_chol = np.linalg.cholesky(H)

    def solve_H(rhs):
        tmp = np.linalg.solve(L_chol, rhs)
        return np.linalg.solve(L_chol.T, tmp)

    x = np.zeros(n) if x0 is None else x0.copy()
    z = np.zeros(m) if z0 is None else z0.copy()
    y = np.zeros(m) if y0 is None else y0.copy()
    iters, rps, rds = [], [], []
    solved = False
    for it in range(1, max_iter + 1):
        rhs = sigma * x - q + A.T @ (rho * z - y)
        xt = solve_H(rhs)
        Ax = A @ xt
        zt = alpha * Ax + (1.0 - alpha) * z
        z = np.clip(zt + y / rho, l, u)
        y = y + rho * (zt - z)
        x = xt

        rp = float(np.max(np.abs(Ax - z)))
        rd = float(np.max(np.abs(P @ x + q + A.T @ y)))
        ps = max(float(np.max(np.abs(Ax))), float(np.max(np.abs(z))), 1.0)
        ds = max(float(np.max(np.abs(P @ x))), float(np.max(np.abs(q))), float(np.max(np.abs(A.T @ y))), 1.0)
        iters.append(it)
        rps.append(rp)
        rds.append(rd)
        if (it == 1 or it % 10 == 0 or it == max_iter) and (
            rp <= eps_abs + eps_rel * ps and rd <= eps_abs + eps_rel * ds
        ):
            solved = True
            break
    return dict(x=x, z=z, y=y, solved=solved, iters=iters, rps=rps, rds=rds)


def run_18dof_kf_sim():
    """运行真实 18D 逐腿 7x7 Joseph KF 仿真：0..0.30s, vx 从 0 阶跃至 0.35 m/s, IMU 带 0.3 m/s² 偏置。"""
    dt = 0.002
    steps = 150  # 0.30 s
    R_wb = np.eye(3)
    p_foot_b = [
        np.array([0.201, 0.152, -0.23]),
        np.array([0.201, -0.152, -0.23]),
        np.array([-0.201, 0.152, -0.23]),
        np.array([-0.201, -0.152, -0.23]),
    ]
    x = np.zeros(18)
    x[2] = 0.23
    for i in range(4):
        x[6 + 3 * i:9 + 3 * i] = x[:3] + p_foot_b[i]
    P = np.eye(18) * 0.01
    hi = 100.0
    qp = (0.02 ** 2) * dt
    qv = (0.02 ** 2) * dt
    qf = (0.002 ** 2) * dt
    rp = 0.005 ** 2
    rv = 0.08 ** 2
    rz = 0.005 ** 2
    I18 = np.eye(18)

    ts = np.arange(steps + 1) * dt
    v_true = np.zeros(steps + 1)
    v_kf = np.zeros(steps + 1)
    v_imu = np.zeros(steps + 1)
    vx_imu = 0.0
    imu_bias = 0.30
    rng = np.random.default_rng(42)

    for k in range(1, steps + 1):
        vt = 0.35 if k >= 10 else 0.0
        a_true = (vt - (0.35 if k - 1 >= 10 else 0.0)) / dt
        a_meas = np.array([a_true + imu_bias, 0.0, 0.0])
        vx_imu += a_meas[0] * dt
        v_true[k] = vt
        v_imu[k] = vx_imu

        # predict
        x[:3] += x[3:6] * dt + 0.5 * a_meas * (dt * dt)
        x[3:6] += a_meas * dt
        A = np.eye(18)
        A[:3, 3:6] = dt * np.eye(3)
        P = A @ P @ A.T
        for j in range(3):
            P[j, j] += qp
            P[3 + j, 3 + j] += qv
        for i in range(4):
            idx = 6 + 3 * i
            for j in range(3):
                P[idx + j, idx + j] += qf  # all stance (trust=1)

        # sequential 7x7 Joseph update
        for i in range(4):
            fidx = 6 + 3 * i
            C = np.zeros((7, 18))
            C[:3, :3] = -np.eye(3)
            C[:3, fidx:fidx + 3] = np.eye(3)
            C[3:6, 3:6] = np.eye(3)
            C[6, fidx + 2] = 1.0
            vf_b = np.array([-vt, 0.0, 0.0]) + rng.normal(0.0, 0.005, 3)
            z = np.zeros(7)
            z[:3] = R_wb @ p_foot_b[i]
            z[3:6] = -R_wb @ vf_b
            z[6] = 0.0
            Rm = np.diag([rp, rp, rp, rv, rv, rv, rz])
            innov = z - C @ x
            PCt = P @ C.T
            S = 0.5 * (C @ PCt + Rm + (C @ PCt + Rm).T)
            K = np.linalg.solve(S, PCt.T).T
            x = x + K @ innov
            I_KC = I18 - K @ C
            P = I_KC @ P @ I_KC.T + K @ Rm @ K.T
            P = 0.5 * (P + P.T)
        v_kf[k] = x[3]
    return ts, v_true, v_kf, v_imu


def run_admm_traces():
    """真实求解站立态 30x38 WeightedWbc (冷/热启动) 与 96x160 SRBD-MPC QP。"""
    # FL/BL: body y=+0.05 (y_sign=-1, z_sign=-1 -> local (0, -0.05, +0.23))
    # FR/BR: body y=-0.05 (y_sign=+1, z_sign=-1 -> local (0, -0.05, +0.23))
    q_fl = solve_leg_ik_stand(0.0, -0.05, 0.23)
    q_fr = solve_leg_ik_stand(0.0, -0.05, 0.23)
    q_legs = [q_fl, q_fr, q_fl, q_fr]
    M, h, J_c, p_feet = compute_stand_reduced_dynamics(q_legs)

    # --- 1) WeightedWbc 30x38 ---
    NX, NC = 30, 38
    P = np.zeros((NX, NX))
    q = np.zeros(NX)

    def add_ls(J, b, w):
        wJ = w[:, None] * J
        P[:] += J.T @ wJ
        q[:] -= wJ.T @ b

    J_pos = np.zeros((3, NX))
    J_pos[:, :3] = np.eye(3)
    add_ls(J_pos, np.zeros(3), 800.0 * np.array([0.7, 0.7, 1.0]))
    J_ori = np.zeros((3, NX))
    J_ori[:, 3:6] = np.eye(3)
    add_ls(J_ori, np.zeros(3), np.full(3, 2000.0))
    for i in range(4):
        J_f = np.zeros((3, NX))
        J_f[:, :18] = J_c[3 * i:3 * i + 3, :]
        add_ls(J_f, np.zeros(3), np.full(3, 1.0e4))
    fz_ref = M_TOTAL * GRAVITY / 4.0
    for i in range(4):
        fc = 18 + 3 * i
        P[fc, fc] += 4.0
        P[fc + 1, fc + 1] += 4.0
        P[fc + 2, fc + 2] += 1.0
        q[fc + 2] -= 1.0 * fz_ref
    for k in range(18):
        P[k, k] += 1.0e-2

    A = np.zeros((NC, NX))
    l = np.zeros(NC)
    u = np.zeros(NC)
    A[:6, :18] = M[:6, :]
    A[:6, 18:] = -J_c[:, :6].T
    l[:6] = -h[:6]
    u[:6] = -h[:6]
    mu = 0.7
    for i in range(4):
        r0, fc = 6 + 5 * i, 18 + 3 * i
        A[r0, fc + 2] = 1.0; l[r0] = 0.0; u[r0] = 300.0
        A[r0 + 1, fc] = 1.0; A[r0 + 1, fc + 2] = -mu; l[r0 + 1] = -1e6; u[r0 + 1] = 0.0
        A[r0 + 2, fc] = -1.0; A[r0 + 2, fc + 2] = -mu; l[r0 + 2] = -1e6; u[r0 + 2] = 0.0
        A[r0 + 3, fc + 1] = 1.0; A[r0 + 3, fc + 2] = -mu; l[r0 + 3] = -1e6; u[r0 + 3] = 0.0
        A[r0 + 4, fc + 1] = -1.0; A[r0 + 4, fc + 2] = -mu; l[r0 + 4] = -1e6; u[r0 + 4] = 0.0
    A[26:, :18] = M[6:, :]
    A[26:, 18:] = -J_c[:, 6:].T
    l[26:] = -17.0 - h[6:]
    u[26:] = 17.0 - h[6:]

    wbc_cold = admm_solve_trace(P, q, A, l, u, 250, 1e-5, 10.0, 200.0, 1.6, 1e-3, 1e-3)
    # 下一拍微扰 (+0.5 N*m/s² 等效高度微调) 热启动
    q_next = q.copy()
    q_next[2] -= 800.0 * 0.12
    wbc_warm = admm_solve_trace(
        P, q_next, A, l, u, 250, 1e-5, 10.0, 200.0, 1.6, 1e-3, 1e-3,
        x0=wbc_cold["x"], z0=wbc_cold["z"], y0=wbc_cold["y"],
    )

    # --- 2) SRBD-MPC 96x160 静站 ---
    H, NX_S, NU, NY, NC_M = 8, 13, 96, 104, 160
    dt_m = 0.03
    I_w = np.diag([0.145, 0.373, 0.450])
    I_winv = np.linalg.inv(I_w)
    Ad = np.eye(NX_S)
    Ad[:3, 6:9] = dt_m * np.eye(3)
    Ad[3:6, 9:12] = dt_m * np.eye(3)
    Ad[11, 12] = dt_m
    Bd = np.zeros((NX_S, 12))
    pos_b = np.array([0.0, 0.0, 0.23])
    for i in range(4):
        Bd[6:9, 3 * i:3 * i + 3] = I_winv @ _skew(p_feet[i] - pos_b) * dt_m
        Bd[9:12, 3 * i:3 * i + 3] = (dt_m / M_TOTAL) * np.eye(3)
    x0 = np.zeros(NX_S)
    x0[5] = 0.23
    x0[12] = -GRAVITY
    Xref = np.tile(x0, H)
    Aqp = np.zeros((NY, NX_S))
    Bqp = np.zeros((NY, NU))
    Apow = np.eye(NX_S)
    for k in range(H):
        Apow = Ad @ Apow
        Aqp[k * NX_S:(k + 1) * NX_S, :] = Apow
        for j in range(k + 1):
            if j == k:
                Bqp[k * NX_S:(k + 1) * NX_S, j * 12:(j + 1) * 12] = Bd
            else:
                Bqp[k * NX_S:(k + 1) * NX_S, j * 12:(j + 1) * 12] = (
                    Ad @ Bqp[(k - 1) * NX_S:k * NX_S, j * 12:(j + 1) * 12]
                )
    q_w = np.array([65, 65, 25, 0, 0, 500, 3, 3, 3, 20, 20, 20, 0], dtype=float)
    Qbig = np.tile(q_w, H)
    QB = Qbig[:, None] * Bqp
    Pm = Bqp.T @ QB
    for k in range(H):
        for i in range(4):
            c0 = (k * 4 + i) * 3
            Pm[c0, c0] += 1.0e-5
            Pm[c0 + 1, c0 + 1] += 1.0e-5
            Pm[c0 + 2, c0 + 2] += 2.0e-6
    qm = QB.T @ (Aqp @ x0 - Xref)
    Am = np.zeros((NC_M, NU))
    lm = np.zeros(NC_M)
    um = np.zeros(NC_M)
    for k in range(H):
        for i in range(4):
            r0 = (k * 4 + i) * 5
            c0 = (k * 4 + i) * 3
            Am[r0, c0 + 2] = 1.0; lm[r0] = 0.0; um[r0] = 200.0
            Am[r0 + 1, c0] = 1.0; Am[r0 + 1, c0 + 2] = -mu; lm[r0 + 1] = -1e5; um[r0 + 1] = 0.0
            Am[r0 + 2, c0] = -1.0; Am[r0 + 2, c0 + 2] = -mu; lm[r0 + 2] = -1e5; um[r0 + 2] = 0.0
            Am[r0 + 3, c0 + 1] = 1.0; Am[r0 + 3, c0 + 2] = -mu; lm[r0 + 3] = -1e5; um[r0 + 3] = 0.0
            Am[r0 + 4, c0 + 1] = -1.0; Am[r0 + 4, c0 + 2] = -mu; lm[r0 + 4] = -1e5; um[r0 + 4] = 0.0
    mpc_res = admm_solve_trace(Pm, qm, Am, lm, um, 200, 1e-6, 1e-2, 0.5, 1.6, 1e-2, 1e-2)
    f0_sum = float(np.sum([mpc_res["x"][3 * i + 2] for i in range(4)]))
    return dict(
        q_fl=q_fl,
        cc_fl=leg_closed_chain_stand(*q_fl),
        cc_fl_vel=leg_closed_chain_stand(*q_fl, w3=0.5, w1=1.5, w2=-1.0),
        eig_min=float(np.min(np.linalg.eigvalsh(M))),
        wbc_cold=wbc_cold,
        wbc_warm=wbc_warm,
        wbc_fz=float(np.sum([wbc_cold["x"][18 + 3 * i + 2] for i in range(4)])),
        mpc=mpc_res,
        mpc_f0_sum=f0_sum,
    )


# ---------------------------------------------------------------------------
# 9 张 SVG 构建函数
# ---------------------------------------------------------------------------

def build_platform_flu_topology_svg() -> str:
    """1. 920x440: 模块 1 §1 — FLU 俯视四髋 CAN/ID/镜像符号拓扑 + 11.52 kg 质量分解与 7 包分层。"""
    # 按 11.52 kg 真实比例绘水平堆叠条 (width=352, x0=494)
    total_w = 352.0
    parts = [
        ("铝框架", 2.86, "#3b82f6"),
        ("12×RS02", 5.24, "#6d28d9"),
        ("电控", 1.50, "#0d9488"),
        ("16连杆", 1.92, "#d97706"),
    ]
    bars = []
    cur_x = 494.0
    for name, kg, color in parts:
        w = total_w * (kg / M_TOTAL)
        bars.append(f'<rect x="{cur_x:.1f}" y="84" width="{w:.1f}" height="32" rx="2" fill="{color}" />')
        if w >= 54:
            bars.append(
                f'<text x="{cur_x + w / 2:.1f}" y="105" text-anchor="middle" font-size="12" font-weight="700" fill="#ffffff">{kg:.2f}</text>'
            )
        cur_x += w
    bars_svg = "\n  ".join(bars)

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 440" width="920" height="440" font-family="{FONT_STACK}">
{COMMON_DEFS}
  <rect x="4" y="4" width="912" height="432" rx="12" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5" />
  <line x1="460" y1="20" x2="460" y2="404" stroke="#cbd5e1" stroke-width="1.2" stroke-dasharray="5,5" />

  <!-- LEFT: FLU TOP VIEW -->
  <text x="232" y="36" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">1. FLU 俯视机身、四髋 CAN 与镜像符号</text>

  <!-- Axes (+X up=Forward, +Y left=Left) -->
  <line x1="232" y1="216" x2="232" y2="66" stroke="#dc2626" stroke-width="2" marker-end="url(#arr-red)" />
  <text x="242" y="76" font-size="12" font-weight="700" fill="#dc2626">+X 前</text>
  <line x1="232" y1="216" x2="72" y2="216" stroke="#0d9488" stroke-width="2" marker-end="url(#arr-teal)" />
  <text x="48" y="204" font-size="12" font-weight="700" fill="#0f766e">+Y 左</text>
  <circle cx="232" cy="216" r="10" fill="#ffffff" stroke="#2563eb" stroke-width="1.6" />
  <circle cx="232" cy="216" r="3" fill="#2563eb" />
  <text x="252" y="232" font-size="12" font-weight="700" fill="#1e40af">+Z 朝外</text>

  <!-- Body rectangle centered at (232,216) -->
  <rect x="164" y="132" width="136" height="168" rx="14" fill="#e2e8f0" fill-opacity="0.55" stroke="#475569" stroke-width="1.8" />
  <text x="232" y="196" text-anchor="middle" font-size="12" font-weight="700" fill="#334155">CoM (0,0,0)</text>
  <text x="232" y="256" text-anchor="middle" font-size="12" fill="#475569">402 × 204 mm</text>

  <!-- 4 Hip cards -->
  <!-- FL: +X,+Y (top-left) -->
  <circle cx="164" cy="132" r="6" fill="#2563eb" />
  <rect x="26" y="76" width="124" height="68" rx="6" fill="#eff6ff" stroke="#2563eb" stroke-width="1.2" />
  <text x="88" y="96" text-anchor="middle" font-size="12" font-weight="700" fill="#1e40af">FL · can5 (3-1.4)</text>
  <text x="88" y="114" text-anchor="middle" font-size="12" fill="#334155">ID (4,5,6)</text>
  <text x="88" y="133" text-anchor="middle" font-size="12" font-weight="600" fill="#1e40af">det S = +1</text>

  <!-- FR: +X,-Y (top-right) -->
  <circle cx="300" cy="132" r="6" fill="#d97706" />
  <rect x="314" y="76" width="126" height="68" rx="6" fill="#fef3c7" stroke="#d97706" stroke-width="1.2" />
  <text x="377" y="96" text-anchor="middle" font-size="12" font-weight="700" fill="#92400e">FR · can3 (3-1.3)</text>
  <text x="377" y="114" text-anchor="middle" font-size="12" fill="#334155">ID (1,2,3)</text>
  <text x="377" y="133" text-anchor="middle" font-size="12" font-weight="700" fill="#b45309">det S = −1</text>

  <!-- BL: -X,+Y (bottom-left) -->
  <circle cx="164" cy="300" r="6" fill="#d97706" />
  <rect x="26" y="294" width="124" height="68" rx="6" fill="#fef3c7" stroke="#d97706" stroke-width="1.2" />
  <text x="88" y="314" text-anchor="middle" font-size="12" font-weight="700" fill="#92400e">BL · can7 (3-2.4)</text>
  <text x="88" y="332" text-anchor="middle" font-size="12" fill="#334155">ID (7,8,9)</text>
  <text x="88" y="351" text-anchor="middle" font-size="12" font-weight="700" fill="#b45309">det S = −1</text>

  <!-- BR: -X,-Y (bottom-right) -->
  <circle cx="300" cy="300" r="6" fill="#2563eb" />
  <rect x="314" y="294" width="126" height="68" rx="6" fill="#eff6ff" stroke="#2563eb" stroke-width="1.2" />
  <text x="377" y="314" text-anchor="middle" font-size="12" font-weight="700" fill="#1e40af">BR · can6 (3-2.3)</text>
  <text x="377" y="332" text-anchor="middle" font-size="12" fill="#334155">ID (11,10,12)</text>
  <text x="377" y="351" text-anchor="middle" font-size="12" font-weight="600" fill="#1e40af">det S = +1</text>

  <text x="232" y="388" text-anchor="middle" font-size="12" fill="#475569">髋距 (±0.201, ±0.102) m · ID 序 (θ₃, θ₁, θ₂)</text>

  <!-- RIGHT: MASS BREAKDOWN & 7-PKG LAYERING -->
  <text x="690" y="36" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">2. 11.52 kg 质量分解与 7 包工程分层</text>

  <rect x="484" y="54" width="406" height="104" rx="8" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.1" />
  <text x="494" y="75" font-size="12" font-weight="700" fill="#0f172a">整机总质量 = 机身 9.60 kg + 4×4 连杆 1.92 kg</text>
  {bars_svg}
  <text x="494" y="138" font-size="12" font-weight="600" fill="#2563eb">■ 铝架 2.86</text>
  <text x="588" y="138" font-size="12" font-weight="600" fill="#6d28d9">■ RS02 5.24</text>
  <text x="688" y="138" font-size="12" font-weight="600" fill="#0f766e">■ 电控 1.50</text>
  <text x="782" y="138" font-size="12" font-weight="600" fill="#b45309">■ 腿杆 1.92</text>
  <text x="687" y="153" text-anchor="middle" font-size="12" fill="#64748b">单位: kg (SRBD 惯量 0.145/0.373/0.450 kg·m²)</text>

  <!-- 7-Package dependency stack -->
  <text x="486" y="182" font-size="12.5" font-weight="700" fill="#0f172a">7 个 ROS 2 包依赖分层（实时核零堆 / 零 DDS）</text>

  <rect x="484" y="192" width="406" height="34" rx="6" fill="#0f172a" />
  <text x="687" y="214" text-anchor="middle" font-size="12" font-weight="700" fill="#ffffff">legged_controllers (编排 / 预设 / bridge 独立进程)</text>

  <line x1="600" y1="226" x2="600" y2="238" stroke="#64748b" stroke-width="1.3" marker-end="url(#arr-gray)" />
  <line x1="774" y1="226" x2="774" y2="238" stroke="#64748b" stroke-width="1.3" marker-end="url(#arr-gray)" />

  <rect x="484" y="241" width="128" height="36" rx="6" fill="#ede9fe" stroke="#6d28d9" stroke-width="1.1" />
  <text x="548" y="264" text-anchor="middle" font-size="12" font-weight="700" fill="#4c1d95">legged_wbc</text>
  <rect x="622" y="241" width="132" height="36" rx="6" fill="#ccfbf1" stroke="#0d9488" stroke-width="1.1" />
  <text x="688" y="264" text-anchor="middle" font-size="12" font-weight="700" fill="#0f766e">estimation</text>
  <rect x="764" y="241" width="126" height="36" rx="6" fill="#fef3c7" stroke="#d97706" stroke-width="1.1" />
  <text x="827" y="264" text-anchor="middle" font-size="12" font-weight="700" fill="#92400e">legged_hw</text>

  <line x1="600" y1="277" x2="600" y2="291" stroke="#64748b" stroke-width="1.3" marker-end="url(#arr-gray)" />
  <line x1="774" y1="277" x2="774" y2="291" stroke="#64748b" stroke-width="1.3" marker-end="url(#arr-gray)" />

  <rect x="484" y="294" width="406" height="34" rx="6" fill="#dbeafe" stroke="#2563eb" stroke-width="1.1" />
  <text x="687" y="316" text-anchor="middle" font-size="12" font-weight="700" fill="#1e40af">legged_interface (标定 / 运动学 / 动力学 / MPC / 规划)</text>

  <line x1="687" y1="328" x2="687" y2="342" stroke="#64748b" stroke-width="1.3" marker-end="url(#arr-gray)" />

  <rect x="484" y="345" width="248" height="34" rx="6" fill="#f1f5f9" stroke="#64748b" stroke-width="1.1" />
  <text x="608" y="367" text-anchor="middle" font-size="12" font-weight="700" fill="#334155">legged_common (ADMM / ABI)</text>
  <rect x="742" y="345" width="148" height="34" rx="6" fill="#f1f5f9" stroke="#94a3b8" stroke-width="1.1" />
  <text x="816" y="367" text-anchor="middle" font-size="12" font-weight="600" fill="#475569">description</text>

  <text x="460" y="424" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">蓝框 leg_sign 行列式为 +1，琥珀框 FR/BL 行列式为 −1；DDS 通信被隔离在独立桥接进程</text>
</svg>
"""


def build_architecture_svg() -> str:
    """2. 1040x540: 模块 1 §4 — 严格对齐 LeggedController::update() 因果顺序的闭环架构图。"""
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1040 540" width="1040" height="540" font-family="{FONT_STACK}">
{COMMON_DEFS}
  <rect x="4" y="4" width="1032" height="532" rx="12" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.4" />

  <text x="28" y="34" font-size="18" font-weight="700" fill="#0f172a">十二自由度并联腿四足 · 500 Hz / 41.7 Hz 精确因果闭环</text>
  <text x="1012" y="34" text-anchor="end" font-size="12" fill="#64748b">严格对齐 LeggedController::update() 步骤 ①→⑦</text>
  <line x1="28" y1="48" x2="1012" y2="48" stroke="#cbd5e1" stroke-width="1.2" />

  <!-- LANE 1: COMMAND & PLANNING (steps 1-3) -->
  <rect x="28" y="64" width="800" height="86" rx="8" fill="#ffffff" stroke="#e2e8f0" stroke-width="1" />
  <rect x="28" y="64" width="5" height="86" rx="2" fill="#2563eb" />
  <text x="44" y="100" font-size="13" font-weight="700" fill="#1e40af">01 规划通路</text>
  <text x="44" y="121" font-size="12" fill="#64748b">步骤 ①→③</text>

  <g filter="url(#card-shadow)">
    <rect x="148" y="74" width="150" height="66" rx="7" fill="#ffffff" stroke="#cbd5e1" stroke-width="1" />
    <rect x="148" y="74" width="150" height="3.5" rx="1.5" fill="#2563eb" />
  </g>
  <text x="223" y="99" text-anchor="middle" font-size="13" font-weight="700" fill="#0f172a">① 双源指令仲裁</text>
  <text x="223" y="121" text-anchor="middle" font-size="12" fill="#475569">SBUS / 48B SHM</text>

  <line x1="298" y1="107" x2="318" y2="107" stroke="#2563eb" stroke-width="1.6" marker-end="url(#arr-blue)" />

  <g filter="url(#card-shadow)">
    <rect x="322" y="74" width="150" height="66" rx="7" fill="#ffffff" stroke="#cbd5e1" stroke-width="1" />
    <rect x="322" y="74" width="150" height="3.5" rx="1.5" fill="#2563eb" />
  </g>
  <text x="397" y="99" text-anchor="middle" font-size="13" font-weight="700" fill="#0f172a">②a Raibert 锁存</text>
  <text x="397" y="121" text-anchor="middle" font-size="12" fill="#475569">Δvx, Δvy, ωx 偏移</text>

  <line x1="472" y1="107" x2="492" y2="107" stroke="#2563eb" stroke-width="1.6" marker-end="url(#arr-blue)" />

  <g filter="url(#card-shadow)">
    <rect x="496" y="74" width="150" height="66" rx="7" fill="#ffffff" stroke="#cbd5e1" stroke-width="1" />
    <rect x="496" y="74" width="150" height="3.5" rx="1.5" fill="#2563eb" />
  </g>
  <text x="571" y="99" text-anchor="middle" font-size="13" font-weight="700" fill="#0f172a">②b Trot 轨迹生成</text>
  <text x="571" y="121" text-anchor="middle" font-size="12" fill="#475569">偏航差速 + sin²</text>

  <line x1="646" y1="107" x2="666" y2="107" stroke="#2563eb" stroke-width="1.6" marker-end="url(#arr-blue)" />

  <g filter="url(#card-shadow)">
    <rect x="670" y="74" width="148" height="66" rx="7" fill="#ffffff" stroke="#cbd5e1" stroke-width="1" />
    <rect x="670" y="74" width="148" height="3.5" rx="1.5" fill="#2563eb" />
  </g>
  <text x="744" y="99" text-anchor="middle" font-size="13" font-weight="700" fill="#0f172a">③ 闭链 IK 软监督</text>
  <text x="744" y="121" text-anchor="middle" font-size="12" fill="#475569">th2≤152° · raw_cmd</text>

  <line x1="818" y1="107" x2="852" y2="107" stroke="#2563eb" stroke-width="1.8" marker-end="url(#arr-blue)" />

  <!-- KF feedback UP to Raibert (between lane 1 & lane 2: y=150..186) -->
  <path d="M 744 195 L 744 168 L 397 168 L 397 143" fill="none" stroke="#6d28d9" stroke-width="1.5" stroke-dasharray="5,3" marker-end="url(#arr-purple)" />
  <rect x="478" y="156" width="190" height="22" rx="11" fill="#f5f3ff" stroke="#8b5cf6" stroke-width="1" />
  <text x="573" y="171" text-anchor="middle" font-size="12" font-weight="700" fill="#4c1d95">上一拍 v_b, ω_x (供 Raibert)</text>

  <!-- LANE 2: ESTIMATION (steps 4-5) -->
  <rect x="28" y="186" width="800" height="86" rx="8" fill="#ffffff" stroke="#e2e8f0" stroke-width="1" />
  <rect x="28" y="186" width="5" height="86" rx="2" fill="#0d9488" />
  <text x="44" y="222" font-size="13" font-weight="700" fill="#0f766e">02 估计通路</text>
  <text x="44" y="243" font-size="12" fill="#64748b">步骤 ④→⑤</text>

  <g filter="url(#card-shadow)">
    <rect x="148" y="196" width="150" height="66" rx="7" fill="#ffffff" stroke="#cbd5e1" stroke-width="1" />
    <rect x="148" y="196" width="150" height="3.5" rx="1.5" fill="#0d9488" />
  </g>
  <text x="223" y="221" text-anchor="middle" font-size="13" font-weight="700" fill="#0f172a">电机 + H30 IMU</text>
  <text x="223" y="243" text-anchor="middle" font-size="12" fill="#475569">raw→math · FLU</text>

  <line x1="298" y1="229" x2="318" y2="229" stroke="#0d9488" stroke-width="1.6" marker-end="url(#arr-teal)" />

  <g filter="url(#card-shadow)">
    <rect x="322" y="196" width="150" height="66" rx="7" fill="#ffffff" stroke="#cbd5e1" stroke-width="1" />
    <rect x="322" y="196" width="150" height="3.5" rx="1.5" fill="#0d9488" />
  </g>
  <text x="397" y="221" text-anchor="middle" font-size="13" font-weight="700" fill="#0f172a">④a FK 与雅可比</text>
  <text x="397" y="243" text-anchor="middle" font-size="12" fill="#475569">measure_foot()</text>

  <line x1="472" y1="229" x2="492" y2="229" stroke="#0d9488" stroke-width="1.6" marker-end="url(#arr-teal)" />

  <g filter="url(#card-shadow)">
    <rect x="496" y="196" width="150" height="66" rx="7" fill="#ffffff" stroke="#cbd5e1" stroke-width="1" />
    <rect x="496" y="196" width="150" height="3.5" rx="1.5" fill="#0d9488" />
  </g>
  <text x="571" y="221" text-anchor="middle" font-size="13" font-weight="700" fill="#0f172a">④b/⑤ 触地与 LPF</text>
  <text x="571" y="243" text-anchor="middle" font-size="12" fill="#475569">c_i, 迟滞, w_i</text>

  <line x1="646" y1="229" x2="666" y2="229" stroke="#0d9488" stroke-width="1.6" marker-end="url(#arr-teal)" />

  <g filter="url(#card-shadow)">
    <rect x="670" y="196" width="148" height="66" rx="7" fill="#ffffff" stroke="#cbd5e1" stroke-width="1" />
    <rect x="670" y="196" width="148" height="3.5" rx="1.5" fill="#0d9488" />
  </g>
  <text x="744" y="221" text-anchor="middle" font-size="13" font-weight="700" fill="#0f172a">④c 18D Joseph KF</text>
  <text x="744" y="243" text-anchor="middle" font-size="12" fill="#475569">零延迟门控 · 7×7</text>

  <!-- INTER-LANE CORRIDOR (y=272..348) -->
  <!-- w_i ONLY goes to WeightedWbc (x=571) and kd(w_i) (x=852), NEVER into ReducedDynamics! -->
  <path d="M 571 262 L 571 356" fill="none" stroke="#0d9488" stroke-width="1.7" stroke-dasharray="5,3" marker-end="url(#arr-teal)" />
  <path d="M 571 294 L 852 294" fill="none" stroke="#0d9488" stroke-width="1.7" stroke-dasharray="5,3" marker-end="url(#arr-teal)" />
  <circle cx="571" cy="294" r="3.4" fill="#0d9488" />
  <rect x="626" y="282" width="150" height="22" rx="11" fill="#f0fdfa" stroke="#0d9488" stroke-width="1.1" />
  <text x="701" y="297" text-anchor="middle" font-size="12" font-weight="700" fill="#0f766e">w_i (仅 WBC / 阻尼)</text>

  <!-- KF state bus -> ReducedDynamics (x=223), SRBD-MPC (x=397), WeightedWbc (x=554) -->
  <path d="M 744 262 L 744 326 L 223 326 L 223 356" fill="none" stroke="#6d28d9" stroke-width="1.6" stroke-dasharray="5,3" marker-end="url(#arr-purple)" />
  <line x1="397" y1="326" x2="397" y2="356" stroke="#6d28d9" stroke-width="1.6" stroke-dasharray="5,3" marker-end="url(#arr-purple)" />
  <line x1="554" y1="326" x2="554" y2="356" stroke="#6d28d9" stroke-width="1.6" stroke-dasharray="5,3" marker-end="url(#arr-purple)" />
  <circle cx="397" cy="326" r="3.2" fill="#6d28d9" />
  <circle cx="554" cy="326" r="3.2" fill="#6d28d9" />
  <rect x="246" y="314" width="194" height="22" rx="11" fill="#f5f3ff" stroke="#8b5cf6" stroke-width="1.1" />
  <text x="343" y="329" text-anchor="middle" font-size="12" font-weight="700" fill="#4c1d95">p_b, v_b, R_wb, ω_b (ENU)</text>

  <!-- LANE 3: DYNAMICS FIRST -> MPC -> WBC -> TORQUE (step 6) -->
  <rect x="28" y="348" width="800" height="88" rx="8" fill="#ffffff" stroke="#e2e8f0" stroke-width="1" />
  <rect x="28" y="348" width="5" height="88" rx="2" fill="#6d28d9" />
  <text x="44" y="385" font-size="13" font-weight="700" fill="#4c1d95">03 优化力控</text>
  <text x="44" y="406" font-size="12" fill="#64748b">步骤 ⑥</text>

  <!-- 18D ReducedDynamics FIRST -->
  <g filter="url(#card-shadow)">
    <rect x="148" y="360" width="150" height="64" rx="7" fill="#ffffff" stroke="#cbd5e1" stroke-width="1" />
    <rect x="148" y="360" width="150" height="3.5" rx="1.5" fill="#6d28d9" />
  </g>
  <text x="223" y="383" text-anchor="middle" font-size="12.5" font-weight="700" fill="#0f172a">⑥a 18D 约化动力学</text>
  <text x="223" y="401" text-anchor="middle" font-size="12" fill="#4c1d95">500 Hz · 17 刚体</text>
  <text x="223" y="417" text-anchor="middle" font-size="12" fill="#64748b">p_f, M̄, h̄, J_c, J̇_c v</text>

  <!-- p_foot_world arrow -> MPC -->
  <line x1="298" y1="392" x2="318" y2="392" stroke="#d97706" stroke-width="1.6" marker-end="url(#arr-amber)" />
  <!-- Direct arc M̄, h̄, J_c -> WeightedWbc underneath -->
  <path d="M 223 424 L 223 442 L 571 442 L 571 427" fill="none" stroke="#6d28d9" stroke-width="1.5" marker-end="url(#arr-purple)" />
  <rect x="330" y="432" width="134" height="19" rx="9" fill="#f5f3ff" stroke="#8b5cf6" stroke-width="1" />
  <text x="397" y="446" text-anchor="middle" font-size="12" font-weight="600" fill="#4c1d95">M̄, h̄, J_c, J̇_c v</text>

  <!-- SRBD-MPC SECOND -->
  <g filter="url(#card-shadow)">
    <rect x="322" y="360" width="150" height="64" rx="7" fill="#ffffff" stroke="#cbd5e1" stroke-width="1" />
    <rect x="322" y="360" width="150" height="3.5" rx="1.5" fill="#d97706" />
  </g>
  <text x="397" y="383" text-anchor="middle" font-size="12.5" font-weight="700" fill="#0f172a">⑥b SRBD-MPC</text>
  <text x="397" y="401" text-anchor="middle" font-size="12" fill="#92400e">41.7 Hz (÷12 保持)</text>
  <text x="397" y="417" text-anchor="middle" font-size="12" fill="#64748b">96×160 → f_ref</text>

  <line x1="472" y1="392" x2="492" y2="392" stroke="#d97706" stroke-width="1.6" marker-end="url(#arr-amber)" />

  <!-- WeightedWbc THIRD -->
  <g filter="url(#card-shadow)">
    <rect x="496" y="360" width="150" height="64" rx="7" fill="#ffffff" stroke="#cbd5e1" stroke-width="1" />
    <rect x="496" y="360" width="150" height="3.5" rx="1.5" fill="#6d28d9" />
  </g>
  <text x="571" y="383" text-anchor="middle" font-size="12.5" font-weight="700" fill="#0f172a">⑥c WeightedWbc</text>
  <text x="571" y="401" text-anchor="middle" font-size="12" fill="#4c1d95">30×38 · ADMM 热启</text>
  <text x="571" y="417" text-anchor="middle" font-size="12" fill="#64748b">摩擦锥 + ±17 Nm</text>

  <line x1="646" y1="392" x2="666" y2="392" stroke="#6d28d9" stroke-width="1.6" marker-end="url(#arr-purple)" />

  <!-- Inverse dynamics recovery FOURTH -->
  <g filter="url(#card-shadow)">
    <rect x="670" y="360" width="148" height="64" rx="7" fill="#ffffff" stroke="#cbd5e1" stroke-width="1" />
    <rect x="670" y="360" width="148" height="3.5" rx="1.5" fill="#6d28d9" />
  </g>
  <text x="744" y="383" text-anchor="middle" font-size="12.5" font-weight="700" fill="#0f172a">⑥d 反解 τ_a / 兜底</text>
  <text x="744" y="401" text-anchor="middle" font-size="12" fill="#4c1d95">M_a v̇+h_a−J_caᵀ f</text>
  <text x="744" y="417" text-anchor="middle" font-size="12" fill="#64748b">失败退重力 PD</text>

  <line x1="818" y1="392" x2="852" y2="392" stroke="#6d28d9" stroke-width="1.8" marker-end="url(#arr-purple)" />

  <!-- RIGHT PANEL: STEP 7 OUTPUT -->
  <g filter="url(#card-shadow)">
    <rect x="856" y="64" width="156" height="372" rx="10" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.2" />
  </g>
  <path d="M 856 74 Q 856 64 866 64 L 1002 64 Q 1012 64 1012 74 L 1012 122 L 856 122 Z" fill="#0f172a" />
  <text x="934" y="90" text-anchor="middle" font-size="14" font-weight="700" fill="#ffffff">⑦ 12×RS02 下发</text>
  <text x="934" y="110" text-anchor="middle" font-size="12" fill="#cbd5e1">3-Slot · 667 μs</text>

  <rect x="868" y="138" width="132" height="52" rx="6" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1" />
  <circle cx="881" cy="156" r="3.5" fill="#2563eb" />
  <text x="891" y="160" font-size="12" font-weight="700" fill="#1e40af">q_des 保底</text>
  <text x="891" y="180" font-size="12" fill="#64748b">WBC 正常 kp=0</text>

  <rect x="868" y="200" width="132" height="52" rx="6" fill="#f0fdfa" stroke="#0d9488" stroke-width="1" />
  <circle cx="881" cy="218" r="3.5" fill="#0d9488" />
  <text x="891" y="222" font-size="12" font-weight="700" fill="#0f766e">阻尼 kd(w_i)</text>
  <text x="891" y="242" font-size="12" fill="#64748b">0.15 ~ 0.30</text>

  <rect x="868" y="262" width="132" height="52" rx="6" fill="#f5f3ff" stroke="#8b5cf6" stroke-width="1" />
  <circle cx="881" cy="280" r="3.5" fill="#6d28d9" />
  <text x="891" y="284" font-size="12" font-weight="700" fill="#4c1d95">τ_ff 前馈力矩</text>
  <text x="891" y="304" font-size="12" fill="#64748b">dir 映射 ±17 Nm</text>

  <rect x="868" y="324" width="132" height="52" rx="6" fill="#fef3c7" stroke="#d97706" stroke-width="1" />
  <circle cx="881" cy="342" r="3.5" fill="#d97706" />
  <text x="891" y="346" font-size="12" font-weight="700" fill="#92400e">CAN SafeHold</text>
  <text x="891" y="366" font-size="12" fill="#64748b">0.1s 锁 / 3s 停</text>

  <text x="934" y="408" text-anchor="middle" font-size="12" font-weight="600" fill="#475569">MTTL v5 遥测</text>

  <!-- FEEDBACK BAR -->
  <line x1="934" y1="436" x2="934" y2="466" stroke="#334155" stroke-width="1.6" marker-end="url(#arr-dark)" />
  <rect x="148" y="470" width="864" height="44" rx="8" fill="#e2e8f0" stroke="#94a3b8" stroke-width="1.2" />
  <text x="580" y="497" text-anchor="middle" font-size="13" font-weight="700" fill="#0f172a">4 路 1 Mbps USB-CAN 反馈 (can5/3/7/6) + H30 IMU (460800) → 下一拍 2 ms 闭环</text>
  <path d="M 148 492 L 16 492 L 16 229 L 26 229" fill="none" stroke="#334155" stroke-width="1.6" stroke-dasharray="5,3" marker-end="url(#arr-dark)" />
</svg>
"""


def build_rt_3slot_timing_svg() -> str:
    """3. 920x440: 模块 2 §2 — 纯 §2 实时时序（无 S0/S1 碰撞、修正 2dt/3 标签）+ 41.7 Hz 分频 + MTTL v5 SPSC。"""
    # 0..2000 us -> x=40..420 (width=380 -> 0.19 px/us)
    # read: 0..70 us -> x=40..53.3
    # update(): 70..330 us -> x=53.3..102.7 (MPC tick ext: ..490 us -> x=133.1)
    # S0 (th3): immediately after update() -> x=104..116 (gap to 667 us = x=166.7!)
    # S1 (th1): at 667 us -> x=166.7..178.7 (gap to 1333 us = x=293.3!)
    # S2 (th2): at 1333 us -> x=293.3..305.3 (gap to 2000 us = x=420!)
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 440" width="920" height="440" font-family="{FONT_STACK}">
{COMMON_DEFS}
  <rect x="4" y="4" width="912" height="432" rx="12" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5" />
  <line x1="460" y1="20" x2="460" y2="404" stroke="#cbd5e1" stroke-width="1.2" stroke-dasharray="5,5" />

  <!-- LEFT: 500 Hz SINGLE-TICK TIMELINE -->
  <text x="232" y="36" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">1. 500 Hz 单拍 2000 μs 与 3-Slot 时序</text>

  <rect x="28" y="54" width="404" height="46" rx="7" fill="#eff6ff" stroke="#2563eb" stroke-width="1.2" />
  <text x="230" y="74" text-anchor="middle" font-size="12.5" font-weight="700" fill="#1e40af">SCHED_FIFO(80) · mlockall · CPU 3 绑核</text>
  <text x="230" y="92" text-anchor="middle" font-size="12" fill="#334155">CLOCK_MONOTONIC + TIMER_ABSTIME</text>

  <!-- Axis ticks -->
  <line x1="40" y1="204" x2="436" y2="204" stroke="#334155" stroke-width="1.5" marker-end="url(#arr-dark)" />
  <line x1="40" y1="198" x2="40" y2="210" stroke="#334155" stroke-width="1.4" />
  <line x1="166.7" y1="198" x2="166.7" y2="210" stroke="#d97706" stroke-width="1.4" />
  <line x1="293.3" y1="198" x2="293.3" y2="210" stroke="#d97706" stroke-width="1.4" />
  <line x1="420" y1="198" x2="420" y2="210" stroke="#334155" stroke-width="1.4" />
  <text x="40" y="226" text-anchor="middle" font-size="12" fill="#475569">0</text>
  <text x="166.7" y="226" text-anchor="middle" font-size="12" font-weight="700" fill="#92400e">667 μs</text>
  <text x="293.3" y="226" text-anchor="middle" font-size="12" font-weight="700" fill="#92400e">1333 μs</text>
  <text x="412" y="226" text-anchor="middle" font-size="12" fill="#475569">2000</text>

  <!-- Vertical slot guides -->
  <line x1="166.7" y1="126" x2="166.7" y2="198" stroke="#d97706" stroke-width="1.2" stroke-dasharray="4,3" />
  <line x1="293.3" y1="126" x2="293.3" y2="198" stroke="#d97706" stroke-width="1.2" stroke-dasharray="4,3" />
  <line x1="420" y1="126" x2="420" y2="198" stroke="#64748b" stroke-width="1.1" stroke-dasharray="3,3" />

  <!-- Read + Compute + MPC dashed envelope -->
  <rect x="40" y="138" width="14" height="50" rx="3" fill="#0d9488" />
  <rect x="56" y="138" width="48" height="50" rx="3" fill="#6d28d9" />
  <rect x="104" y="138" width="28" height="50" rx="3" fill="#ede9fe" stroke="#6d28d9" stroke-width="1" stroke-dasharray="3,2" />

  <!-- S0 right after update(), clear sleep gap before S1, clear sleep gap before S2 -->
  <rect x="105" y="138" width="11" height="50" rx="2" fill="#2563eb" />
  <rect x="119" y="152" width="45" height="22" rx="3" fill="#e2e8f0" />
  <rect x="166.7" y="138" width="11" height="50" rx="2" fill="#2563eb" />
  <rect x="181" y="152" width="109" height="22" rx="3" fill="#e2e8f0" />
  <rect x="293.3" y="138" width="11" height="50" rx="2" fill="#2563eb" />
  <rect x="307.5" y="152" width="109" height="22" rx="3" fill="#e2e8f0" />

  <!-- Labels above bars (spaced cleanly) -->
  <text x="47" y="128" text-anchor="middle" font-size="12" font-weight="600" fill="#0f766e">读</text>
  <text x="80" y="128" text-anchor="middle" font-size="12" font-weight="700" fill="#4c1d95">计算</text>
  <text x="111" y="128" text-anchor="middle" font-size="12" font-weight="700" fill="#1e40af">S0</text>
  <text x="172" y="128" text-anchor="middle" font-size="12" font-weight="700" fill="#1e40af">S1</text>
  <text x="299" y="128" text-anchor="middle" font-size="12" font-weight="700" fill="#1e40af">S2</text>

  <!-- Sleep labels -->
  <text x="141.5" y="167" text-anchor="middle" font-size="12" fill="#475569">休眠</text>
  <text x="235.5" y="167" text-anchor="middle" font-size="12" fill="#475569">休眠至 2dt/3</text>
  <text x="362" y="167" text-anchor="middle" font-size="12" fill="#475569">休眠至 dt</text>
  <text x="230" y="246" text-anchor="middle" font-size="12" fill="#64748b">虚线框示意第 0 拍含 MPC（示意比例，非实测值）</text>

  <!-- Detail cards -->
  <rect x="28" y="260" width="404" height="66" rx="7" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.1" />
  <text x="42" y="282" font-size="12" font-weight="700" fill="#0f172a">3-Slot 分片发包 (write_slot)</text>
  <text x="42" y="302" font-size="12" fill="#1e40af">S0: 4腿θ₃ ｜ S1: +667μs θ₁ ｜ S2: +1333μs θ₂</text>
  <text x="42" y="319" font-size="12" fill="#475569">单拍总线帧分散为 3 波，削平 USB-CAN 峰流</text>

  <rect x="28" y="336" width="404" height="58" rx="7" fill="#fef3c7" stroke="#d97706" stroke-width="1.1" />
  <text x="42" y="357" font-size="12" font-weight="700" fill="#92400e">主循环超限监控指标</text>
  <text x="42" y="379" font-size="12" fill="#78350f">over_slot &gt; 667 μs · over_2slot &gt; 1333 μs</text>

  <!-- RIGHT: MULTI-RATE & MTTL v5 SPSC -->
  <text x="690" y="36" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">2. 41.7 Hz 分频与无锁遥测队列</text>

  <!-- Multi-rate bar -->
  <rect x="484" y="54" width="406" height="122" rx="8" fill="#fef3c7" stroke="#d97706" stroke-width="1.2" />
  <text x="687" y="77" text-anchor="middle" font-size="12.5" font-weight="700" fill="#92400e">SRBD-MPC 分频复用 (update_div = 12)</text>
  <rect x="502" y="92" width="42" height="32" rx="4" fill="#d97706" />
  <text x="523" y="113" text-anchor="middle" font-size="12" font-weight="700" fill="#ffffff">M</text>
  <rect x="548" y="92" width="324" height="32" rx="4" fill="#fde68a" stroke="#d97706" stroke-width="1" />
  <text x="710" y="113" text-anchor="middle" font-size="12" font-weight="600" fill="#92400e">11 拍零阶保持复用 f_ref_world</text>
  <text x="687" y="145" text-anchor="middle" font-size="12" fill="#78350f">每 24 ms 求解 1 次 (96×160 QP)</text>
  <text x="687" y="165" text-anchor="middle" font-size="12" fill="#78350f">均摊预算: t_dyn + t_wbc + t_mpc/12 ≤ 2000 μs</text>

  <!-- SPSC Ring Buffer diagram -->
  <rect x="484" y="192" width="406" height="202" rx="8" fill="#f5f3ff" stroke="#8b5cf6" stroke-width="1.2" />
  <text x="687" y="216" text-anchor="middle" font-size="12.5" font-weight="700" fill="#4c1d95">MTTL v5 无锁 SPSC 环形遥测 (16 MB)</text>

  <rect x="502" y="232" width="112" height="58" rx="6" fill="#0f172a" />
  <text x="558" y="256" text-anchor="middle" font-size="12" font-weight="700" fill="#ffffff">500 Hz RT</text>
  <text x="558" y="276" text-anchor="middle" font-size="12" fill="#cbd5e1">仅 memcpy</text>

  <line x1="614" y1="261" x2="636" y2="261" stroke="#6d28d9" stroke-width="1.6" marker-end="url(#arr-purple)" />

  <rect x="640" y="232" width="96" height="58" rx="6" fill="#ede9fe" stroke="#6d28d9" stroke-width="1.2" />
  <text x="688" y="256" text-anchor="middle" font-size="12" font-weight="700" fill="#4c1d95">65536 槽</text>
  <text x="688" y="276" text-anchor="middle" font-size="12" fill="#4c1d95">× 256 B</text>

  <line x1="736" y1="261" x2="758" y2="261" stroke="#6d28d9" stroke-width="1.6" marker-end="url(#arr-purple)" />

  <rect x="762" y="232" width="110" height="58" rx="6" fill="#0d9488" />
  <text x="817" y="256" text-anchor="middle" font-size="12" font-weight="700" fill="#ffffff">写盘线程</text>
  <text x="817" y="276" text-anchor="middle" font-size="12" fill="#ccfbf1">1MB 全缓冲</text>

  <text x="502" y="316" font-size="12" fill="#334155">• 文件头: 32 B ("MTTL", v5, 256 B, rate_x100)</text>
  <text x="502" y="339" font-size="12" fill="#334155">• 内存序: head_ release / tail_ acquire</text>
  <text x="502" y="362" font-size="12" fill="#334155">• 满队列不阻塞: 丢弃并累加 dropped_</text>
  <text x="502" y="384" font-size="12" fill="#4c1d95">• 满容量可存约 131 s 500 Hz 连续波形</text>

  <text x="460" y="424" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">绝对定时与 3-Slot 削平总线瞬态峰值；SPSC 环形缓冲彻底隔离磁盘 I/O 抖动</text>
</svg>
"""


def build_trot_raibert_2d_svg() -> str:
    """4. 920x440: 模块 2 §4 — Trot 10% 重叠 + NumPy 真实 sin² 曲线 + 2D Raibert 补偿框与偏航差速。"""
    # Left top: Trot phase bar (T=0.40s, beta=0.60, FL/BR offset=0.5, FR/BL offset=0.0)
    # x = 44..420 (width=376 -> 1.0 phase = 376 px)
    px0, pw = 44.0, 376.0
    # Overlaps: [0, 0.1] and [0.5, 0.6]
    ov1 = f'<rect x="{px0:.1f}" y="76" width="{0.1*pw:.1f}" height="62" fill="#fef3c7" stroke="#d97706" stroke-width="0.9" stroke-dasharray="3,2" />'
    ov2 = f'<rect x="{px0+0.5*pw:.1f}" y="76" width="{0.1*pw:.1f}" height="62" fill="#fef3c7" stroke="#d97706" stroke-width="0.9" stroke-dasharray="3,2" />'
    # FL/BR stance: [0.0, 0.1] and [0.5, 1.0]
    fl_bars = (
        f'<rect x="{px0:.1f}" y="82" width="{0.1*pw:.1f}" height="20" rx="3" fill="#2563eb" />'
        f'<rect x="{px0+0.1*pw:.1f}" y="82" width="{0.4*pw:.1f}" height="20" rx="3" fill="#e2e8f0" />'
        f'<rect x="{px0+0.5*pw:.1f}" y="82" width="{0.5*pw:.1f}" height="20" rx="3" fill="#2563eb" />'
    )
    # FR/BL stance: [0.0, 0.6]
    fr_bars = (
        f'<rect x="{px0:.1f}" y="112" width="{0.6*pw:.1f}" height="20" rx="3" fill="#0d9488" />'
        f'<rect x="{px0+0.6*pw:.1f}" y="112" width="{0.4*pw:.1f}" height="20" rx="3" fill="#e2e8f0" />'
    )

    # Left bottom: NumPy real sin^2(pi*sp), vz(sp), az(sp) for sp in [0, 1]
    # flat: T=0.40, beta=0.60, H=0.06 -> sp_dot = 1/(0.40*0.40) = 6.25 s^-1
    sp = np.linspace(0.0, 1.0, 121)
    H = 0.06
    sp_dot = 1.0 / (0.40 * 0.40)
    z_sw = H * (np.sin(math.pi * sp) ** 2)                    # 0 .. 0.06 m
    vz = H * math.pi * np.sin(2.0 * math.pi * sp) * sp_dot     # -1.178 .. +1.178 m/s
    az = 2.0 * H * (math.pi ** 2) * np.cos(2.0 * math.pi * sp) * (sp_dot ** 2)  # -46.26 .. +46.26

    gx0, gw = 54.0, 366.0
    # z curve in y=220..274 (0 -> 274, 0.06 -> 220)
    def poly(arr, y_mid, y_half, vmax):
        pts = [f"{gx0 + s * gw:.1f},{y_mid - (v / vmax) * y_half:.1f}" for s, v in zip(sp, arr)]
        return " ".join(pts)

    z_pts = " ".join(f"{gx0 + s * gw:.1f},{266.0 - (v / 0.06) * 44.0:.1f}" for s, v in zip(sp, z_sw))
    vz_pts = poly(vz, 314.0, 26.0, 1.25)
    az_pts = poly(az, 358.0, 24.0, 50.0)

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 440" width="920" height="440" font-family="{FONT_STACK}">
{COMMON_DEFS}
  <rect x="4" y="4" width="912" height="432" rx="12" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5" />
  <line x1="460" y1="20" x2="460" y2="404" stroke="#cbd5e1" stroke-width="1.2" stroke-dasharray="5,5" />

  <!-- LEFT: TROT PHASE & REAL SIN^2 CURVES -->
  <text x="232" y="36" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">1. Trot 双支撑重叠与 sin² 摆动解析曲线</text>

  <text x="44" y="68" font-size="12" font-weight="700" fill="#0f172a">T=0.40 s, βs=0.60（金框 = 10%×2 四腿重叠）</text>
  {ov1}
  {ov2}
  {fl_bars}
  {fr_bars}
  <text x="120" y="96" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">FL/BR 摆动</text>
  <text x="326" y="96" text-anchor="middle" font-size="12" font-weight="700" fill="#ffffff">FL/BR 支撑</text>
  <text x="157" y="126" text-anchor="middle" font-size="12" font-weight="700" fill="#ffffff">FR/BL 支撑</text>
  <text x="345" y="126" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">FR/BL 摆动</text>
  <text x="44" y="156" text-anchor="middle" font-size="12" fill="#475569">0.0</text>
  <text x="81.6" y="156" text-anchor="middle" font-size="12" font-weight="600" fill="#b45309">0.1</text>
  <text x="232" y="156" text-anchor="middle" font-size="12" fill="#475569">0.5</text>
  <text x="269.6" y="156" text-anchor="middle" font-size="12" font-weight="600" fill="#b45309">0.6</text>
  <text x="415" y="156" text-anchor="middle" font-size="12" fill="#475569">1.0</text>

  <!-- Curves panel -->
  <rect x="28" y="172" width="404" height="222" rx="8" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.1" />
  <text x="42" y="193" font-size="12" font-weight="700" fill="#0f172a">摆动垂向解析曲线 (H=60 mm, ṡp=6.25 s⁻¹)</text>

  <!-- z_sw -->
  <line x1="{gx0:.1f}" y1="266" x2="{gx0+gw:.1f}" y2="266" stroke="#cbd5e1" stroke-width="1" />
  <polyline points="{z_pts}" fill="none" stroke="#2563eb" stroke-width="2.4" />
  <text x="58" y="216" font-size="12" font-weight="700" fill="#1e40af">z: 0 → +60 mm</text>

  <!-- vz -->
  <line x1="{gx0:.1f}" y1="314" x2="{gx0+gw:.1f}" y2="314" stroke="#cbd5e1" stroke-width="1" stroke-dasharray="3,2" />
  <polyline points="{vz_pts}" fill="none" stroke="#0d9488" stroke-width="2.2" />
  <text x="58" y="294" font-size="12" font-weight="700" fill="#0f766e">vz: ±1.18 m/s (两端为 0)</text>

  <!-- az -->
  <line x1="{gx0:.1f}" y1="358" x2="{gx0+gw:.1f}" y2="358" stroke="#cbd5e1" stroke-width="1" stroke-dasharray="3,2" />
  <polyline points="{az_pts}" fill="none" stroke="#dc2626" stroke-width="2.2" />
  <circle cx="{gx0:.1f}" cy="{358.0 - (46.26/50.0)*24.0:.1f}" r="3.5" fill="#dc2626" />
  <circle cx="{gx0+gw:.1f}" cy="{358.0 - (46.26/50.0)*24.0:.1f}" r="3.5" fill="#dc2626" />
  <text x="237" y="348" text-anchor="middle" font-size="12" font-weight="700" fill="#991b1b">az 峰值 ±46.3 m/s²</text>
  <text x="237" y="387" text-anchor="middle" font-size="12" fill="#475569">边界 sp=0⁺,1⁻ 处跳变 +46.3 → WBC 须喂前馈</text>

  <!-- RIGHT: 2D RAIBERT & YAW DIFF STEP (FLU TOP VIEW) -->
  <text x="690" y="36" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">2. 2D Raibert 捕获盒与偏航差速步幅</text>

  <!-- FLU inset box -->
  <rect x="484" y="54" width="406" height="224" rx="8" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.1" />
  <text x="500" y="75" font-size="12" font-weight="700" fill="#0f172a">单足落脚点俯视 (FLU: +X 向上, +Y 向左)</text>

  <!-- Axes centered at (640, 178) -->
  <line x1="640" y1="256" x2="640" y2="92" stroke="#64748b" stroke-width="1.2" marker-end="url(#arr-gray)" />
  <line x1="762" y1="178" x2="508" y2="178" stroke="#64748b" stroke-width="1.2" marker-end="url(#arr-gray)" />
  <text x="650" y="102" font-size="12" font-weight="700" fill="#475569">+X</text>
  <text x="504" y="168" font-size="12" font-weight="700" fill="#475569">+Y</text>

  <!-- Raibert clamp box: ±40 mm (Y: horizontal, 1.5 px/mm -> ±60px) x ±35 mm (X: vertical -> ±52.5px) -->
  <rect x="580" y="126" width="120" height="104" rx="4" fill="#dbeafe" fill-opacity="0.55" stroke="#2563eb" stroke-width="1.6" stroke-dasharray="5,3" />
  <text x="640" y="120" text-anchor="middle" font-size="12" font-weight="700" fill="#1e40af">±35 mm (Δx 限幅)</text>
  <text x="708" y="198" font-size="12" font-weight="700" fill="#1e40af">±40 mm</text>
  <text x="708" y="216" font-size="12" fill="#1e40af">(Δy 限幅)</text>

  <!-- Nominal foot point & compensated offset vector -->
  <circle cx="640" cy="178" r="4.5" fill="#475569" />
  <line x1="640" y1="178" x2="682" y2="142" stroke="#d97706" stroke-width="2.4" marker-end="url(#arr-amber)" />
  <circle cx="682" cy="142" r="5" fill="#d97706" />
  <text x="716" y="138" font-size="12" font-weight="700" fill="#92400e">前冲+右倾</text>
  <text x="716" y="156" font-size="12" fill="#92400e">前右移接住</text>

  <!-- Yaw tangential vector annotation -->
  <path d="M 526 244 A 24 24 0 0 1 552 222" fill="none" stroke="#6d28d9" stroke-width="2" marker-end="url(#arr-purple)" />
  <text x="586" y="264" font-size="12" font-weight="700" fill="#4c1d95">ωz×r_hip 差速步幅</text>

  <!-- Equations & Latch box -->
  <rect x="484" y="290" width="406" height="104" rx="8" fill="#f5f3ff" stroke="#8b5cf6" stroke-width="1.2" />
  <text x="498" y="313" font-size="12" font-weight="700" fill="#4c1d95">二维捕获点律 (TouchdownLatch 抬脚沿锁存)</text>
  <text x="498" y="336" font-size="12" fill="#334155">• Δx = clip(0.08·(vx − vx_cmd), ±0.035) m</text>
  <text x="498" y="359" font-size="12" fill="#334155">• Δy = clip(−0.03·ωx + 0.06·(vy − vy_cmd), ±0.04)</text>
  <text x="498" y="382" font-size="12" fill="#4c1d95">• 支撑与摆动段同步平移，不改变单步行程</text>

  <text x="460" y="424" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">sin² 起止零速软着陆；Raibert 在 stance→swing 上升沿锁存防高频抖腿</text>
</svg>
"""


def build_18dof_kf_pipeline_svg() -> str:
    """5. 920x440: 模块 2 §5.3 — 18D KF 数据流 + 真实 NumPy Joseph KF vx 阶跃收敛对比图。"""
    ts, v_true, v_kf, v_imu = run_18dof_kf_sim()
    # Plot box: x=520..872 (t=0..0.30s), y=268 (v=0) .. 104 (v=0.45 m/s)
    px0, pw = 520.0, 352.0
    py0, ph, vmax = 268.0, 164.0, 0.45

    def to_poly(arr):
        return " ".join(
            f"{px0 + (t / 0.30) * pw:.1f},{py0 - (min(vmax, max(-0.02, v)) / vmax) * ph:.1f}"
            for t, v in zip(ts, arr)
        )

    true_pts = to_poly(v_true)
    kf_pts = to_poly(v_kf)
    imu_pts = to_poly(v_imu)
    y_035 = py0 - (0.35 / vmax) * ph

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 440" width="920" height="440" font-family="{FONT_STACK}">
{COMMON_DEFS}
  <rect x="4" y="4" width="912" height="432" rx="12" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5" />
  <line x1="460" y1="20" x2="460" y2="404" stroke="#cbd5e1" stroke-width="1.2" stroke-dasharray="5,5" />

  <!-- LEFT: 18D KF PIPELINE -->
  <text x="232" y="36" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">1. 18 维接触融合 KF 递推流程</text>

  <rect x="28" y="54" width="404" height="54" rx="7" fill="#f0fdfa" stroke="#0d9488" stroke-width="1.2" />
  <text x="230" y="76" text-anchor="middle" font-size="12.5" font-weight="700" fill="#0f766e">x = [p_b, v_b, p_f0, p_f1, p_f2, p_f3] ∈ R¹⁸</text>
  <text x="230" y="96" text-anchor="middle" font-size="12" fill="#334155">外参 q_wb = q_wi ⊗ q_bi* (强制 w ≥ 0)</text>

  <line x1="230" y1="108" x2="230" y2="124" stroke="#0d9488" stroke-width="1.6" marker-end="url(#arr-teal)" />

  <rect x="28" y="128" width="404" height="56" rx="7" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.1" />
  <text x="230" y="150" text-anchor="middle" font-size="12" font-weight="700" fill="#0f172a">步骤 1：去重力运动学预测 (a_m = R_wb·a − g)</text>
  <text x="230" y="172" text-anchor="middle" font-size="12" fill="#475569">摆动足 Q_f 膨胀: 1 + (1−trust)·100</text>

  <line x1="230" y1="184" x2="230" y2="200" stroke="#d97706" stroke-width="1.6" marker-end="url(#arr-amber)" />

  <rect x="28" y="204" width="404" height="52" rx="7" fill="#fef3c7" stroke="#d97706" stroke-width="1.2" />
  <text x="230" y="226" text-anchor="middle" font-size="12" font-weight="700" fill="#92400e">零延迟摆动切断 (防 20 ms 滞后拖低 v_x)</text>
  <text x="230" y="246" text-anchor="middle" font-size="12" fill="#78350f">!is_stance → trust=0 ｜ 过渡 ≤ 0.3c</text>

  <line x1="230" y1="256" x2="230" y2="272" stroke="#6d28d9" stroke-width="1.6" marker-end="url(#arr-purple)" />

  <rect x="28" y="276" width="196" height="114" rx="7" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.1" />
  <text x="126" y="298" text-anchor="middle" font-size="12" font-weight="700" fill="#0f172a">三类量测与膨胀</text>
  <text x="40" y="322" font-size="12" fill="#0f766e">1. p_fi − p_b = R p_bi</text>
  <text x="40" y="341" font-size="12" fill="#64748b">   (始终可信不膨胀)</text>
  <text x="40" y="362" font-size="12" fill="#2563eb">2. v_b = −R(v+ω×p)</text>
  <text x="40" y="381" font-size="12" fill="#6d28d9">3. p_fz = 0 (×10⁴)</text>

  <rect x="236" y="276" width="196" height="114" rx="7" fill="#f5f3ff" stroke="#8b5cf6" stroke-width="1.2" />
  <text x="334" y="298" text-anchor="middle" font-size="12" font-weight="700" fill="#4c1d95">逐腿 7×7 Joseph</text>
  <text x="248" y="322" font-size="12" fill="#334155">等价 28×28 批更新</text>
  <text x="248" y="344" font-size="12" fill="#334155">LDLT 求 S⁻¹ (降 16×)</text>
  <text x="248" y="366" font-size="12" fill="#4c1d95">(I−KC)P(I−KC)ᵀ</text>
  <text x="248" y="383" font-size="12" fill="#4c1d95">  + K R Kᵀ (保 PSD)</text>

  <!-- RIGHT: REAL NUMPY 18D KF STEP RESPONSE -->
  <text x="690" y="36" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">2. 实算 vx 阶跃收敛 vs 纯 IMU 漂移</text>

  <rect x="484" y="54" width="406" height="252" rx="8" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.1" />
  <text x="687" y="76" text-anchor="middle" font-size="12" font-weight="700" fill="#0f172a">vx: 0 → 0.35 m/s (dt=2 ms, IMU 偏置 0.3 m/s²)</text>

  <!-- Grid -->
  <line x1="{px0:.1f}" y1="{py0:.1f}" x2="{px0+pw:.1f}" y2="{py0:.1f}" stroke="#475569" stroke-width="1.4" />
  <line x1="{px0:.1f}" y1="{py0:.1f}" x2="{px0:.1f}" y2="{py0-ph:.1f}" stroke="#475569" stroke-width="1.4" />
  <line x1="{px0:.1f}" y1="{y_035:.1f}" x2="{px0+pw:.1f}" y2="{y_035:.1f}" stroke="#cbd5e1" stroke-width="1" stroke-dasharray="4,3" />
  <text x="512" y="{py0+4:.1f}" text-anchor="end" font-size="12" fill="#475569">0</text>
  <text x="512" y="{y_035+4:.1f}" text-anchor="end" font-size="12" fill="#475569">0.35</text>
  <text x="512" y="{py0-ph+6:.1f}" text-anchor="end" font-size="12" fill="#475569">0.45</text>
  <text x="{px0:.1f}" y="288" text-anchor="middle" font-size="12" fill="#475569">0</text>
  <text x="{px0+pw/3:.1f}" y="288" text-anchor="middle" font-size="12" fill="#475569">0.10</text>
  <text x="{px0+2*pw/3:.1f}" y="288" text-anchor="middle" font-size="12" fill="#475569">0.20</text>
  <text x="{px0+pw:.1f}" y="288" text-anchor="middle" font-size="12" fill="#475569">0.30 s</text>

  <!-- Curves -->
  <polyline points="{true_pts}" fill="none" stroke="#64748b" stroke-width="1.8" stroke-dasharray="5,3" />
  <polyline points="{imu_pts}" fill="none" stroke="#dc2626" stroke-width="2" />
  <polyline points="{kf_pts}" fill="none" stroke="#0d9488" stroke-width="2.6" />

  <!-- Legend -->
  <rect x="650" y="210" width="212" height="50" rx="5" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1" />
  <text x="662" y="229" font-size="12" font-weight="700" fill="#0f766e">━ 18D KF (约 20 ms 收敛)</text>
  <text x="662" y="250" font-size="12" font-weight="700" fill="#991b1b">━ 纯 IMU 积分 (线性漂移)</text>

  <!-- Output summary card -->
  <rect x="484" y="318" width="406" height="72" rx="8" fill="#eff6ff" stroke="#2563eb" stroke-width="1.2" />
  <text x="687" y="342" text-anchor="middle" font-size="12.5" font-weight="700" fill="#1e40af">向 4 路下游同步输出无漂移状态</text>
  <text x="687" y="366" text-anchor="middle" font-size="12" fill="#334155">Raibert · 18D 动力学 · SRBD-MPC · WeightedWbc</text>
  <text x="687" y="384" text-anchor="middle" font-size="12" fill="#475569">t=0.30 s 时 IMU 已漂移 +0.09 m/s，KF 稳贴真值</text>

  <text x="460" y="424" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">右图曲线由脚本实时运行 18 维 Joseph KF 产生，直接验证零漂移锚定效果</text>
</svg>
"""


def build_closed_chain_18dof_dyn_svg() -> str:
    """6. 920x440: 模块 3 §2 — 独立 26→18 切空间投影与 17 刚体/转子约化动力学分块图。"""
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 440" width="920" height="440" font-family="{FONT_STACK}">
{COMMON_DEFS}
  <rect x="4" y="4" width="912" height="432" rx="12" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5" />
  <line x1="460" y1="20" x2="460" y2="404" stroke="#cbd5e1" stroke-width="1.2" stroke-dasharray="5,5" />

  <!-- LEFT: 26 -> 18 PROJECTION -->
  <text x="232" y="36" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">1. 26→18 切空间投影与虚功消元</text>

  <rect x="28" y="54" width="404" height="58" rx="8" fill="#eff6ff" stroke="#2563eb" stroke-width="1.2" />
  <text x="230" y="77" text-anchor="middle" font-size="12.5" font-weight="700" fill="#1e40af">树状坐标 q_26 = [p_b, θ_b, q_a(12), q_p(8)]</text>
  <text x="230" y="99" text-anchor="middle" font-size="12" fill="#334155">闭链约束: r_OA+r_AB = r_OC+r_CB</text>

  <line x1="230" y1="112" x2="230" y2="132" stroke="#6d28d9" stroke-width="1.6" marker-end="url(#arr-purple)" />

  <rect x="28" y="136" width="166" height="128" rx="8" fill="#f5f3ff" stroke="#8b5cf6" stroke-width="1.2" />
  <text x="111" y="159" text-anchor="middle" font-size="12" font-weight="700" fill="#4c1d95">投影阵 T (26×18)</text>
  <rect x="44" y="170" width="134" height="44" rx="4" fill="#ffffff" stroke="#8b5cf6" stroke-width="1" />
  <text x="111" y="197" text-anchor="middle" font-size="12.5" font-weight="700" fill="#0f172a">I_18 (独立)</text>
  <rect x="44" y="218" width="134" height="36" rx="4" fill="#ede9fe" stroke="#6d28d9" stroke-width="1" />
  <text x="111" y="241" text-anchor="middle" font-size="12" font-weight="600" fill="#4c1d95">0 | diag(J_pa,i)</text>

  <rect x="208" y="136" width="224" height="128" rx="8" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.2" />
  <text x="320" y="160" text-anchor="middle" font-size="12" font-weight="700" fill="#0f172a">一/二阶约束关系</text>
  <text x="222" y="186" font-size="12" fill="#334155">v_26 = T · v_18</text>
  <text x="222" y="210" font-size="12" fill="#334155">v̇_26 = T · v̇_18 + b_t</text>
  <text x="222" y="234" font-size="12" fill="#4c1d95">b_t = [0_18 ; b_p,0..3]</text>
  <text x="222" y="254" font-size="12" fill="#64748b">|det M| ≥ 10⁻⁶</text>

  <line x1="230" y1="264" x2="230" y2="284" stroke="#0d9488" stroke-width="1.6" marker-end="url(#arr-teal)" />

  <rect x="28" y="288" width="404" height="104" rx="8" fill="#f0fdfa" stroke="#0d9488" stroke-width="1.3" />
  <text x="230" y="313" text-anchor="middle" font-size="12.5" font-weight="700" fill="#0f766e">Jourdain / d'Alembert 虚功消去内约束</text>
  <text x="230" y="339" text-anchor="middle" font-size="12" fill="#0f172a">J_loop · T ≡ 0 ⇒ δv₁₈ᵀ Tᵀ J_loopᵀ λ = 0</text>
  <text x="230" y="364" text-anchor="middle" font-size="12" fill="#334155">无需求解 8 个被动拉格朗日乘子 λ</text>
  <text x="230" y="384" text-anchor="middle" font-size="12" fill="#0f766e">M̄ = Tᵀ M_26 T 严格对称正定 (SPD)</text>

  <!-- RIGHT: 17-BODY ACCUMULATION & BLOCK SPLIT -->
  <text x="690" y="36" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">2. 四级累加链与浮动基/驱动分块</text>

  <!-- 4-stage chain -->
  <rect x="484" y="54" width="84" height="58" rx="6" fill="#eff6ff" stroke="#2563eb" stroke-width="1.1" />
  <text x="526" y="79" text-anchor="middle" font-size="12" font-weight="700" fill="#1e40af">2D 平面</text>
  <text x="526" y="99" text-anchor="middle" font-size="12" fill="#475569">r_c, J_c</text>

  <line x1="568" y1="83" x2="585" y2="83" stroke="#64748b" stroke-width="1.4" marker-end="url(#arr-gray)" />

  <rect x="589" y="54" width="86" height="58" rx="6" fill="#ede9fe" stroke="#6d28d9" stroke-width="1.1" />
  <text x="632" y="79" text-anchor="middle" font-size="12" font-weight="700" fill="#4c1d95">局部 3D</text>
  <text x="632" y="99" text-anchor="middle" font-size="12" fill="#475569">R_θ3, −Y</text>

  <line x1="675" y1="83" x2="692" y2="83" stroke="#64748b" stroke-width="1.4" marker-end="url(#arr-gray)" />

  <rect x="696" y="54" width="90" height="58" rx="6" fill="#fef3c7" stroke="#d97706" stroke-width="1.1" />
  <text x="741" y="79" text-anchor="middle" font-size="12" font-weight="700" fill="#92400e">机身 FLU</text>
  <text x="741" y="99" text-anchor="middle" font-size="12" fill="#78350f">det(S)·S</text>

  <line x1="786" y1="83" x2="803" y2="83" stroke="#64748b" stroke-width="1.4" marker-end="url(#arr-gray)" />

  <rect x="807" y="54" width="83" height="58" rx="6" fill="#ccfbf1" stroke="#0d9488" stroke-width="1.1" />
  <text x="848" y="79" text-anchor="middle" font-size="12" font-weight="700" fill="#0f766e">世界系</text>
  <text x="848" y="99" text-anchor="middle" font-size="12" fill="#0f766e">R_wb</text>

  <!-- Body/Link/Rotor sum -->
  <rect x="484" y="128" width="406" height="90" rx="8" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.1" />
  <text x="687" y="151" text-anchor="middle" font-size="12" font-weight="700" fill="#0f172a">17 刚体 + 12 转子解析累加 (11.52 kg)</text>
  <text x="498" y="176" font-size="12" fill="#334155">• 机身 9.60 kg + 4×(OA+ABL+OC+CB) 1.92 kg</text>
  <text x="498" y="199" font-size="12" fill="#4c1d95">• 主动索引 6..17 叠加 I_r·N² = 0.0060 kg·m²</text>

  <!-- Matrix Block Split M_bar vdot + h_bar = ... -->
  <text x="486" y="242" font-size="12.5" font-weight="700" fill="#0f172a">最终 18 行分块 (直供 WeightedWbc)</text>

  <rect x="484" y="252" width="406" height="60" rx="7" fill="#ede9fe" stroke="#6d28d9" stroke-width="1.3" />
  <text x="500" y="276" font-size="12" font-weight="700" fill="#4c1d95">[0..5] 浮动基 (未驱动 · 6 等式硬约束)</text>
  <text x="500" y="299" font-size="12" fill="#0f172a">M_f v̇₁₈ + h_f = J_cfᵀ f_c</text>

  <rect x="484" y="322" width="406" height="70" rx="7" fill="#f0fdfa" stroke="#0d9488" stroke-width="1.3" />
  <text x="500" y="346" font-size="12" font-weight="700" fill="#0f766e">[6..17] 主动关节 (12 限幅与反解)</text>
  <text x="500" y="369" font-size="12" fill="#0f172a">M_a v̇₁₈ + h_a = τ_a + J_caᵀ f_c</text>
  <text x="500" y="386" font-size="12" fill="#475569">镜像 FR/BL 惯量 S_i R_loc S_i 保 det=+1</text>

  <text x="460" y="424" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">显式注入闭链二阶偏置 b_p，无需拉格朗日乘子即导出精确 18 维对称正定动力学</text>
</svg>
"""


def build_srbd_mpc_pipeline_svg(mpc_f0_sum: float) -> str:
    """7. 920x440: 模块 3 §3 — 独立 13 态 SRBD-MPC（代码精确 t=0 H=8 接触表 + μ=0.70 摩擦锥）。"""
    # Exact contact table from srbd_mpc.cpp: ((tk/0.40 + offset) % 1.0) < 0.60, t_trot=0, dt=0.03
    bars = []
    bx0, bw, gap = 46.0, 39.0, 6.0
    for k in range(8):
        tk = k * 0.03
        fl_st = ((tk / 0.40 + 0.5) % 1.0) < 0.60
        fr_st = ((tk / 0.40 + 0.0) % 1.0) < 0.60
        x = bx0 + k * (bw + gap)
        fl_fill = "#2563eb" if fl_st else "#e2e8f0"
        fr_fill = "#0d9488" if fr_st else "#e2e8f0"
        bars.append(f'<rect x="{x:.1f}" y="276" width="{bw:.1f}" height="22" rx="3" fill="{fl_fill}" />')
        bars.append(f'<rect x="{x:.1f}" y="304" width="{bw:.1f}" height="22" rx="3" fill="{fr_fill}" />')
        lbl_col = "#b45309" if (fl_st and fr_st) else "#475569"
        bars.append(f'<text x="{x + bw/2:.1f}" y="344" text-anchor="middle" font-size="12" font-weight="600" fill="{lbl_col}">k={k}</text>')
    bars_svg = "\n  ".join(bars)

    # Exact mu=0.70 friction cone polygon (fz: 0..200 N, fx: -140..+140 N)
    mu = 0.70
    cx, by = 626.0, 238.0
    sx, sz = 0.62, 0.68
    fz_max = 200.0
    fx_max = mu * fz_max  # 140 N
    cone_pts = (
        f"{cx:.1f},{by:.1f} "
        f"{cx - fx_max*sx:.1f},{by - fz_max*sz:.1f} "
        f"{cx + fx_max*sx:.1f},{by - fz_max*sz:.1f}"
    )
    y_f0 = by - (mpc_f0_sum / 4.0) * sz

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 440" width="920" height="440" font-family="{FONT_STACK}">
{COMMON_DEFS}
  <rect x="4" y="4" width="912" height="432" rx="12" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5" />
  <line x1="460" y1="20" x2="460" y2="404" stroke="#cbd5e1" stroke-width="1.2" stroke-dasharray="5,5" />

  <!-- LEFT: 13-STATE CONDENSING + EXACT t=0 CONTACT TABLE -->
  <text x="232" y="36" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">1. 13 态凝聚模型与 t=0 接触表</text>

  <rect x="28" y="54" width="404" height="58" rx="8" fill="#fef3c7" stroke="#d97706" stroke-width="1.2" />
  <text x="230" y="77" text-anchor="middle" font-size="12.5" font-weight="700" fill="#92400e">x = [φ, θ, ψ, p₃, ω₃, v₃, −g] ∈ R¹³</text>
  <text x="230" y="99" text-anchor="middle" font-size="12" fill="#334155">增广 −g 消仿射偏置 · I_w = R_z I_b R_zᵀ</text>

  <line x1="230" y1="112" x2="230" y2="128" stroke="#d97706" stroke-width="1.6" marker-end="url(#arr-amber)" />

  <rect x="28" y="132" width="404" height="90" rx="8" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.1" />
  <text x="230" y="155" text-anchor="middle" font-size="12" font-weight="700" fill="#0f172a">前向欧拉凝聚 (Δt=0.03 s, H=8, 0.24 s)</text>
  <text x="230" y="181" text-anchor="middle" font-size="12.5" font-weight="700" fill="#4c1d95">X = A_qp·x₀ + B_qp·U  (U ∈ R⁹⁶)</text>
  <text x="230" y="206" text-anchor="middle" font-size="12" fill="#475569">B_qp 下三角 (104×96) · px/py 权重置 0</text>

  <!-- Exact contact table -->
  <rect x="28" y="236" width="404" height="156" rx="8" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.1" />
  <text x="46" y="259" font-size="12" font-weight="700" fill="#0f172a">t=0 精确接触表 (k·0.03/0.40+offset mod 1 &lt; 0.6)</text>
  {bars_svg}
  <text x="46" y="366" font-size="12" font-weight="700" fill="#1e40af">■ FL/BR (+0.5)</text>
  <text x="174" y="366" font-size="12" font-weight="700" fill="#0f766e">■ FR/BL (0.0)</text>
  <text x="304" y="366" font-size="12" fill="#64748b">□ 摆动锁 0</text>
  <text x="46" y="384" font-size="12" fill="#b45309">k=0, 1, 7 为四腿重叠支撑；k=2..6 为双腿支撑</text>

  <!-- RIGHT: FRICTION CONE & FORWARD-EULER LAG -->
  <text x="690" y="36" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">2. 四棱摩擦锥与一步滞后特性</text>

  <rect x="484" y="54" width="406" height="218" rx="8" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.1" />
  <text x="626" y="76" text-anchor="middle" font-size="12" font-weight="700" fill="#0f172a">支撑锥 (μ=0.70, fz∈[0, 200] N)</text>
  <polygon points="{cone_pts}" fill="#dbeafe" fill-opacity="0.72" stroke="#2563eb" stroke-width="1.8" />
  <line x1="518" y1="{by:.1f}" x2="736" y2="{by:.1f}" stroke="#334155" stroke-width="1.3" marker-end="url(#arr-dark)" />
  <line x1="{cx:.1f}" y1="{by:.1f}" x2="{cx:.1f}" y2="88" stroke="#334155" stroke-width="1.3" marker-end="url(#arr-dark)" />
  <line x1="{cx - fx_max*sx:.1f}" y1="{by - fz_max*sz:.1f}" x2="{cx + fx_max*sx:.1f}" y2="{by - fz_max*sz:.1f}" stroke="#d97706" stroke-width="1.4" stroke-dasharray="4,3" />
  <circle cx="{cx:.1f}" cy="{y_f0:.1f}" r="4.8" fill="#dc2626" />
  <text x="742" y="{by+4:.1f}" font-size="12" fill="#334155">fx</text>
  <text x="{cx+8:.1f}" y="94" font-size="12" fill="#334155">fz</text>
  <text x="752" y="132" font-size="12" font-weight="600" fill="#92400e">fz=200 N</text>
  <text x="752" y="152" font-size="12" fill="#92400e">fx=±140 N</text>
  <text x="752" y="206" font-size="12" font-weight="700" fill="#991b1b">● 单腿解</text>
  <text x="752" y="226" font-size="12" font-weight="700" fill="#991b1b">{mpc_f0_sum/4.0:.2f} N</text>
  <text x="626" y="258" text-anchor="middle" font-size="12" fill="#1e40af">|fx|, |fy| ≤ 0.70·fz</text>

  <rect x="484" y="286" width="406" height="106" rx="8" fill="#f5f3ff" stroke="#8b5cf6" stroke-width="1.2" />
  <text x="498" y="309" font-size="12" font-weight="700" fill="#4c1d95">QP 规模与前向欧拉 1 拍滞后</text>
  <text x="498" y="332" font-size="12" fill="#334155">• 96 变量 × 160 约束 (每步每腿 5 行)</text>
  <text x="498" y="355" font-size="12" fill="#991b1b">• 静站 Σfz* = {mpc_f0_sum:.2f} N (vs mg = 113.01 N)</text>
  <text x="498" y="378" font-size="12" fill="#0f766e">• 截首步 u₀* 供 12 拍 WBC 复用</text>

  <text x="460" y="424" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">pz,1 不含 u₀ 产生 1 拍滞后使首步略高于 mg，由下层 500 Hz WBC 精确消化</text>
</svg>
"""


def build_weighted_wbc_qp_svg() -> str:
    """8. 920x440: 模块 3 §4 — 独立 30×38 WeightedWbc（对数权重阶梯 + 38 行约束 + 反解 τ_a）。"""
    # Log10-scaled task bars: [0.01, 1, 4, 500, 800, 2000, 10000] mapped over log10 [-2..4] -> span=6
    items = [
        ("1. 支撑零滑移 10⁴·w_i", 1.0e4, "#dbeafe", "#2563eb", "#1e40af"),
        ("2. 姿态 SO(3) 2000 (机身系)", 2.0e3, "#ede9fe", "#6d28d9", "#4c1d95"),
        ("3. 质心加速度 800·[0.7,0.7,1]", 8.0e2, "#ccfbf1", "#0d9488", "#0f766e"),
        ("4. 摆动足加速度 500 (+前馈)", 5.0e2, "#fef3c7", "#d97706", "#92400e"),
        ("5a. 力跟踪 w_xy=4 / w_z=1", 4.0, "#f1f5f9", "#64748b", "#334155"),
        ("5b. 加速度正则 0.01", 1.0e-2, "#f8fafc", "#94a3b8", "#475569"),
    ]
    bars = []
    y0 = 152
    max_w = 398.0
    for idx, (lbl, val, bg, stroke, txt_c) in enumerate(items):
        y = y0 + idx * 38
        frac = (math.log10(val) - (-2.0)) / 6.0  # 0..1
        w = max(24.0, max_w * frac)
        bars.append(f'<rect x="30" y="{y}" width="{w:.1f}" height="28" rx="4" fill="{bg}" stroke="{stroke}" stroke-width="1.2" />')
        bars.append(f'<text x="38" y="{y + 19}" font-size="12" font-weight="600" fill="{txt_c}">{lbl}</text>')
    bars_svg = "\n  ".join(bars)

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 440" width="920" height="440" font-family="{FONT_STACK}">
{COMMON_DEFS}
  <rect x="4" y="4" width="912" height="432" rx="12" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5" />
  <line x1="460" y1="20" x2="460" y2="404" stroke="#cbd5e1" stroke-width="1.2" stroke-dasharray="5,5" />

  <!-- LEFT: 30D VARS & LOG-SCALE WEIGHT LADDER -->
  <text x="232" y="36" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">1. 消元决策变量与对数权重阶梯</text>

  <rect x="30" y="54" width="400" height="60" rx="8" fill="#f5f3ff" stroke="#8b5cf6" stroke-width="1.2" />
  <text x="230" y="78" text-anchor="middle" font-size="12.5" font-weight="700" fill="#4c1d95">x = [ v̇₁₈ ; f_c^W ] ∈ R³⁰ (消去 τ_a)</text>
  <text x="230" y="100" text-anchor="middle" font-size="12" fill="#334155">LDLT 复杂度降为 (30/42)³ ≈ 0.36×</text>

  <text x="30" y="140" font-size="12" font-weight="700" fill="#0f172a">5 项软任务对数权重比例 (log₁₀: 10⁻² → 10⁴)</text>
  {bars_svg}

  <text x="30" y="394" font-size="12" fill="#64748b">说明：w_xy=4 与 w_z=1、正则 0.01 均按真实 log₁₀ 比例绘制</text>

  <!-- RIGHT: 38 HARD CONSTRAINTS & TORQUE EXTRACTION -->
  <text x="690" y="36" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">2. 38 行硬约束与逆动力学反解</text>

  <rect x="484" y="54" width="406" height="64" rx="7" fill="#ffffff" stroke="#6d28d9" stroke-width="1.3" />
  <text x="498" y="79" font-size="12" font-weight="700" fill="#4c1d95">[0..5] 浮动基动力学等式 (6 行 · ρ=200)</text>
  <text x="498" y="102" font-size="12" fill="#0f172a">M_f v̇₁₈ − J_cfᵀ f_c = −h_f</text>

  <rect x="484" y="130" width="406" height="64" rx="7" fill="#ffffff" stroke="#d97706" stroke-width="1.3" />
  <text x="498" y="155" font-size="12" font-weight="700" fill="#92400e">[6..25] 摩擦锥与摆动锁零 (20 行 · ρ=10)</text>
  <text x="498" y="178" font-size="12" fill="#0f172a">|fx|,|fy| ≤ μ·fz · fz ∈ [0, 300] N</text>

  <rect x="484" y="206" width="406" height="64" rx="7" fill="#ffffff" stroke="#0d9488" stroke-width="1.3" />
  <text x="498" y="231" font-size="12" font-weight="700" fill="#0f766e">[26..37] 电机峰值硬限幅 (12 行 · ρ=10)</text>
  <text x="498" y="254" font-size="12" fill="#0f172a">|M_a v̇₁₈ + h_a − J_caᵀ f_c| ≤ 17 N·m</text>

  <line x1="687" y1="270" x2="687" y2="290" stroke="#6d28d9" stroke-width="1.8" marker-end="url(#arr-purple)" />

  <rect x="484" y="294" width="406" height="98" rx="8" fill="#0f172a" />
  <text x="687" y="319" text-anchor="middle" font-size="12.5" font-weight="700" fill="#ffffff">逆动力学反解与双层兜底</text>
  <text x="687" y="344" text-anchor="middle" font-size="12" font-weight="700" fill="#a7f3d0">τ_a = M_a v̇₁₈* + h_a − J_caᵀ f_c*</text>
  <text x="687" y="366" text-anchor="middle" font-size="12" fill="#cbd5e1">正常: kp=0, kd∈[0.15, 0.30] (放行 pr&lt;0.05)</text>
  <text x="687" y="384" text-anchor="middle" font-size="12" fill="#fde68a">异常: 切回重力前馈 + PD (20, 1.5)</text>

  <text x="460" y="424" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">姿态任务左乘 R_bw 严格解耦 R/P/Y；单 QP 内统筹零滑移、摩擦锥与 ±17 N·m 限幅</text>
</svg>
"""


def build_admm_qp_solver_svg(trace: dict) -> str:
    """9. 920x440: 模块 3 §5 — 独立 ADMM 流程 + 真实 NumPy WBC(冷/热)与 MPC 收敛曲线。"""
    wc = trace["wbc_cold"]
    ww = trace["wbc_warm"]
    mp = trace["mpc"]

    # Plot box: x=528..872 (iter 0..max_x), y=92 (10^2) .. 292 (10^-4)
    max_x = max(max(wc["iters"]), max(mp["iters"]), 30)
    px0, pw = 528.0, 344.0
    py_top, ph = 92.0, 200.0
    lo_log, hi_log = -4.0, 2.5

    def curve_pts(iters, vals):
        pts = []
        for it, v in zip(iters, vals):
            lv = max(lo_log, min(hi_log, math.log10(max(v, 1e-12))))
            x = px0 + (it / max_x) * pw
            y = py_top + ((hi_log - lv) / (hi_log - lo_log)) * ph
            pts.append(f"{x:.1f},{y:.1f}")
        return " ".join(pts)

    wc_pts = curve_pts(wc["iters"], wc["rps"])
    ww_pts = curve_pts(ww["iters"], ww["rps"])
    mp_pts = curve_pts(mp["iters"], mp["rps"])
    y_1e3 = py_top + ((hi_log - (-3.0)) / (hi_log - lo_log)) * ph
    y_1e2 = py_top + ((hi_log - (-2.0)) / (hi_log - lo_log)) * ph

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 440" width="920" height="440" font-family="{FONT_STACK}">
{COMMON_DEFS}
  <rect x="4" y="4" width="912" height="432" rx="12" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5" />
  <line x1="460" y1="20" x2="460" y2="404" stroke="#cbd5e1" stroke-width="1.2" stroke-dasharray="5,5" />

  <!-- LEFT: ADMM SINGLE-LDLT LOOP -->
  <text x="232" y="36" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">1. AdmmQpSolver&lt;N,M&gt; 单次 LDLT 循环</text>

  <rect x="28" y="54" width="404" height="58" rx="8" fill="#ede9fe" stroke="#6d28d9" stroke-width="1.2" />
  <text x="230" y="77" text-anchor="middle" font-size="12" font-weight="700" fill="#4c1d95">① 仅分解一次 (O(N³)): |u_i−l_i|&lt;10⁻⁹ → ρ_eq</text>
  <text x="230" y="99" text-anchor="middle" font-size="12" fill="#0f172a">H = P + σI + Aᵀ diag(ρ) A ≻ 0 (LDLT)</text>

  <line x1="230" y1="112" x2="230" y2="128" stroke="#6d28d9" stroke-width="1.6" marker-end="url(#arr-purple)" />

  <rect x="28" y="132" width="404" height="52" rx="7" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.2" />
  <text x="230" y="154" text-anchor="middle" font-size="12" font-weight="700" fill="#0f172a">② x-子问题回代 (O(N²))</text>
  <text x="230" y="174" text-anchor="middle" font-size="12" fill="#334155">H x̃ = σx − q + Aᵀ(ρ⊙z − y)</text>

  <line x1="230" y1="184" x2="230" y2="200" stroke="#2563eb" stroke-width="1.6" marker-end="url(#arr-blue)" />

  <rect x="28" y="204" width="404" height="52" rx="7" fill="#eff6ff" stroke="#2563eb" stroke-width="1.2" />
  <text x="230" y="226" text-anchor="middle" font-size="12" font-weight="700" fill="#1e40af">③ 过松弛 (α=1.6) 与盒式闭式投影</text>
  <text x="230" y="246" text-anchor="middle" font-size="12" fill="#334155">z̃ = αAx̃ + (1−α)z · z ← clip(z̃+y⊘ρ, l, u)</text>

  <line x1="230" y1="256" x2="230" y2="272" stroke="#0d9488" stroke-width="1.6" marker-end="url(#arr-teal)" />

  <rect x="28" y="276" width="404" height="52" rx="7" fill="#f0fdfa" stroke="#0d9488" stroke-width="1.2" />
  <text x="230" y="298" text-anchor="middle" font-size="12" font-weight="700" fill="#0f766e">④ 对偶上升与每 10 步 ℓ∞ 判据</text>
  <text x="230" y="318" text-anchor="middle" font-size="12" fill="#334155">y ← y + ρ⊙(z̃ − z) · 检验 r_p, r_d</text>

  <rect x="28" y="342" width="404" height="50" rx="7" fill="#fef3c7" stroke="#d97706" stroke-width="1.1" />
  <text x="230" y="364" text-anchor="middle" font-size="12" font-weight="700" fill="#92400e">跨帧热启动：缓存 (x, z, y) 供下一拍复用</text>
  <text x="230" y="383" text-anchor="middle" font-size="12" fill="#78350f">模式切换/复位调用 reset() 清空历史态</text>

  <!-- RIGHT: REAL NUMPY RESIDUAL CONVERGENCE -->
  <text x="690" y="36" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">2. 实算原始残差 ‖Ax−z‖∞ 收敛曲线</text>

  <rect x="484" y="54" width="406" height="268" rx="8" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.1" />
  <text x="687" y="76" text-anchor="middle" font-size="12" font-weight="700" fill="#0f172a">log₁₀(r_p) vs 迭代步 (站立态真实 QP)</text>

  <!-- Axes & tol lines -->
  <line x1="{px0:.1f}" y1="{py_top+ph:.1f}" x2="{px0+pw:.1f}" y2="{py_top+ph:.1f}" stroke="#475569" stroke-width="1.4" />
  <line x1="{px0:.1f}" y1="{py_top+ph:.1f}" x2="{px0:.1f}" y2="{py_top:.1f}" stroke="#475569" stroke-width="1.4" />
  <line x1="{px0:.1f}" y1="{y_1e2:.1f}" x2="{px0+pw:.1f}" y2="{y_1e2:.1f}" stroke="#d97706" stroke-width="1" stroke-dasharray="4,3" />
  <line x1="{px0:.1f}" y1="{y_1e3:.1f}" x2="{px0+pw:.1f}" y2="{y_1e3:.1f}" stroke="#6d28d9" stroke-width="1" stroke-dasharray="4,3" />

  <text x="520" y="{py_top+8:.1f}" text-anchor="end" font-size="12" fill="#475569">10²</text>
  <text x="520" y="{y_1e2+4:.1f}" text-anchor="end" font-size="12" fill="#92400e">10⁻²</text>
  <text x="520" y="{y_1e3+4:.1f}" text-anchor="end" font-size="12" fill="#4c1d95">10⁻³</text>
  <text x="520" y="{py_top+ph+2:.1f}" text-anchor="end" font-size="12" fill="#475569">10⁻⁴</text>

  <text x="{px0:.1f}" y="311" text-anchor="middle" font-size="12" fill="#475569">0</text>
  <text x="{px0+pw/2:.1f}" y="311" text-anchor="middle" font-size="12" fill="#475569">{max_x//2}</text>
  <text x="{px0+pw:.1f}" y="311" text-anchor="middle" font-size="12" fill="#475569">{max_x} 步</text>

  <!-- Real curves -->
  <polyline points="{wc_pts}" fill="none" stroke="#6d28d9" stroke-width="2.2" />
  <polyline points="{ww_pts}" fill="none" stroke="#0d9488" stroke-width="2.3" />
  <polyline points="{mp_pts}" fill="none" stroke="#d97706" stroke-width="2.2" stroke-dasharray="5,3" />

  <!-- Stats summary card -->
  <rect x="484" y="332" width="406" height="60" rx="8" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.1" />
  <text x="498" y="355" font-size="12" font-weight="700" fill="#4c1d95">━ WBC 冷 ({len(wc['iters'])}步)</text>
  <text x="632" y="355" font-size="12" font-weight="700" fill="#0f766e">━ WBC 热 ({len(ww['iters'])}步)</text>
  <text x="762" y="355" font-size="12" font-weight="700" fill="#b45309">┄ MPC ({len(mp['iters'])}步)</text>
  <text x="687" y="379" text-anchor="middle" font-size="12" fill="#475569">门限: MPC ε=10⁻² ｜ WBC ε=10⁻³ (纯 Eigen 零堆)</text>

  <text x="460" y="424" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">右图曲线由 Python 复现 AdmmQpSolver 实算得到；仅一次 LDLT 分解保障毫秒级确定耗时</text>
</svg>
"""


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    trace = run_admm_traces()
    q_fl = trace["q_fl"]
    cc = trace["cc_fl"]
    cc_v = trace["cc_fl_vel"]
    print("=== Numerical Anchors (for Markdown sync) ===")
    print(f"stand body (0, +0.05, -0.23) -> local (0, -0.05, +0.23): th3={math.degrees(q_fl[0]):.3f} deg, th1={math.degrees(q_fl[1]):.3f} deg, th2={math.degrees(q_fl[2]):.3f} deg")
    print(f"d={cc['f']['d']:.6f} m, h={cc['f']['h']:.6f} m, det_M={cc['det_m']:.6f}")
    print(f"B=({cc['f']['xb']:.6f}, {cc['f']['zb']:.6f}), L2D=({cc['f']['xl']:.6f}, {cc['f']['zl']:.6f})")
    print(f"J_pa=\n{cc['J_pa']}")
    print(f"b_p (w3=0.5, w1=1.5, w2=-1.0)=({cc_v['b_p'][0]:.6f}, {cc_v['b_p'][1]:.6f})")
    print(f"ReducedDynamics M_bar lambda_min={trace['eig_min']:.6f}")
    print(f"WBC cold: solved={trace['wbc_cold']['solved']} iters={len(trace['wbc_cold']['iters'])} sum_fz={trace['wbc_fz']:.2f} N")
    print(f"WBC warm: solved={trace['wbc_warm']['solved']} iters={len(trace['wbc_warm']['iters'])}")
    print(f"MPC:      solved={trace['mpc']['solved']} iters={len(trace['mpc']['iters'])} sum_f0z={trace['mpc_f0_sum']:.2f} N")

    files = {
        "quadruped_platform_flu_topology.svg": build_platform_flu_topology_svg(),
        "quadruped_500hz_architecture.svg": build_architecture_svg(),
        "quadruped_rt_3slot_timing.svg": build_rt_3slot_timing_svg(),
        "quadruped_trot_raibert_2d.svg": build_trot_raibert_2d_svg(),
        "quadruped_18dof_kf_pipeline.svg": build_18dof_kf_pipeline_svg(),
        "quadruped_closed_chain_18dof_dyn.svg": build_closed_chain_18dof_dyn_svg(),
        "quadruped_srbd_mpc_pipeline.svg": build_srbd_mpc_pipeline_svg(trace["mpc_f0_sum"]),
        "quadruped_weighted_wbc_qp.svg": build_weighted_wbc_qp_svg(),
        "quadruped_admm_qp_solver.svg": build_admm_qp_solver_svg(trace),
    }
    for name, content in files.items():
        path = OUT_DIR / name
        path.write_text(content, encoding="utf-8")
        print(f"wrote {path.name}")


if __name__ == "__main__":
    main()
