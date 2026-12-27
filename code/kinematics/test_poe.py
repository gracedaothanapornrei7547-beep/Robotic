"""旋量理论与指数积（PoE）正运动学及 Space/Body 雅可比数值验证。

统一使用线量在前的 6D 旋量约定 S = [v; omega] in R^6（与 Ch01 李代数及 Pinocchio 一致）。
"""

from __future__ import annotations

import numpy as np

from test_fk_ik import fk_2r_pose, ur5e_nominal_fk
from test_jacobian import jacobian_2r


def skew(w: np.ndarray) -> np.ndarray:
    """三维向量反对称矩阵 [w]_x。"""
    wx, wy, wz = float(w[0]), float(w[1]), float(w[2])
    return np.array(
        [[0.0, -wz, wy], [wz, 0.0, -wx], [-wy, wx, 0.0]],
        dtype=float,
    )


def unskew(mat: np.ndarray) -> np.ndarray:
    """反对称矩阵逆映射 (mat)^v。"""
    return np.array([mat[2, 1], mat[0, 2], mat[1, 0]], dtype=float)


def so3_exp(omega: np.ndarray, theta: float) -> np.ndarray:
    """Rodrigues 公式计算 SO(3) 指数映射 exp([omega]_x * theta)。"""
    w = np.asarray(omega, dtype=float)
    w_hat = skew(w)
    return np.eye(3) + np.sin(theta) * w_hat + (1.0 - np.cos(theta)) * (w_hat @ w_hat)


def so3_log(rot: np.ndarray) -> np.ndarray:
    """SO(3) 对数映射，返回旋转向量 phi = omega * theta。"""
    trace = float(np.trace(rot))
    cos_theta = float(np.clip(0.5 * (trace - 1.0), -1.0, 1.0))
    theta = float(np.arccos(cos_theta))
    if theta < 1e-12:
        return 0.5 * unskew(rot - rot.T)
    if np.pi - theta < 1e-6:
        # 近 pi 退化分支
        eigvals, eigvecs = np.linalg.eig(rot)
        idx = int(np.argmin(np.abs(eigvals - 1.0)))
        axis = np.real(eigvecs[:, idx])
        axis /= np.linalg.norm(axis)
        return theta * axis
    return (theta / (2.0 * np.sin(theta))) * unskew(rot - rot.T)


def se3_exp(screw: np.ndarray, theta: float) -> np.ndarray:
    """SE(3) 指数映射 exp([S] * theta)，其中 screw = [v; omega]。"""
    s = np.asarray(screw, dtype=float)
    v, w = s[:3], s[3:]
    w_norm = float(np.linalg.norm(w))
    t = np.eye(4, dtype=float)
    if w_norm < 1e-12:
        # 纯移动（棱柱）关节
        t[:3, 3] = v * theta
        return t
    w_unit = w / w_norm
    ang = theta * w_norm
    v_unit = v / w_norm
    w_hat = skew(w_unit)
    rot = so3_exp(w_unit, ang)
    g_mat = (
        np.eye(3) * ang
        + (1.0 - np.cos(ang)) * w_hat
        + (ang - np.sin(ang)) * (w_hat @ w_hat)
    )
    t[:3, :3] = rot
    t[:3, 3] = g_mat @ v_unit
    return t


def se3_inv(t: np.ndarray) -> np.ndarray:
    """SE(3) 齐次矩阵精确逆。"""
    r = t[:3, :3]
    p = t[:3, 3]
    t_inv = np.eye(4, dtype=float)
    t_inv[:3, :3] = r.T
    t_inv[:3, 3] = -r.T @ p
    return t_inv


def se3_log_vec(t: np.ndarray) -> np.ndarray:
    """SE(3) 对数映射返回 6D 旋量 [rho; phi]（仅用于小扰动有限差分校验）。"""
    r = t[:3, :3]
    p = t[:3, 3]
    phi = so3_log(r)
    theta = float(np.linalg.norm(phi))
    if theta < 1e-12:
        return np.concatenate([p, phi])
    w_unit = phi / theta
    w_hat = skew(w_unit)
    cot_half = 1.0 / np.tan(0.5 * theta)
    g_inv = (
        np.eye(3) / theta
        - 0.5 * w_hat
        + (1.0 / theta - 0.5 * cot_half) * (w_hat @ w_hat)
    )
    v = g_inv @ p
    return np.concatenate([v * theta, phi])


def adjoint(t: np.ndarray) -> np.ndarray:
    """SE(3) 伴随矩阵 Ad_T（线量在前: [v; omega]）。"""
    r = t[:3, :3]
    p = t[:3, 3]
    adj = np.zeros((6, 6), dtype=float)
    adj[:3, :3] = r
    adj[:3, 3:] = skew(p) @ r
    adj[3:, 3:] = r
    return adj


def screw_revolute(omega: np.ndarray, q_point: np.ndarray) -> np.ndarray:
    """构造单位转动旋量 S = [-omega x q_point; omega]。"""
    w = np.asarray(omega, dtype=float)
    w = w / np.linalg.norm(w)
    q_pt = np.asarray(q_point, dtype=float)
    v = -np.cross(w, q_pt)
    return np.concatenate([v, w])


def poe_fk_space(
    m_home: np.ndarray, s_list: np.ndarray, theta: np.ndarray
) -> np.ndarray:
    """空间系指数积正运动学 T(theta) = exp([S_1]th_1)...exp([S_n]th_n) M。"""
    t = np.eye(4, dtype=float)
    for i in range(len(theta)):
        t = t @ se3_exp(s_list[:, i], float(theta[i]))
    return t @ m_home


def poe_fk_body(
    m_home: np.ndarray, b_list: np.ndarray, theta: np.ndarray
) -> np.ndarray:
    """体坐标系指数积正运动学 T(theta) = M exp([B_1]th_1)...exp([B_n]th_n)。"""
    t = m_home.copy()
    for i in range(len(theta)):
        t = t @ se3_exp(b_list[:, i], float(theta[i]))
    return t


def space_jacobian(s_list: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """计算 6 x n 空间雅可比矩阵 J_s(theta)。"""
    n = len(theta)
    js = np.zeros((6, n), dtype=float)
    t = np.eye(4, dtype=float)
    for i in range(n):
        if i == 0:
            js[:, 0] = s_list[:, 0]
        else:
            t = t @ se3_exp(s_list[:, i - 1], float(theta[i - 1]))
            js[:, i] = adjoint(t) @ s_list[:, i]
    return js


def body_jacobian(b_list: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """计算 6 x n 体雅可比矩阵 J_b(theta)。"""
    n = len(theta)
    jb = np.zeros((6, n), dtype=float)
    t = np.eye(4, dtype=float)
    for i in range(n - 1, -1, -1):
        if i == n - 1:
            jb[:, n - 1] = b_list[:, n - 1]
        else:
            t = t @ se3_exp(b_list[:, i + 1], -float(theta[i + 1]))
            jb[:, i] = adjoint(t) @ b_list[:, i]
    return jb


def _build_2r_poe(l1: float = 0.5, l2: float = 0.4) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    m_home = np.array(
        [[1.0, 0.0, 0.0, l1 + l2], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
        dtype=float,
    )
    z = np.array([0.0, 0.0, 1.0])
    s1 = screw_revolute(z, np.array([0.0, 0.0, 0.0]))
    s2 = screw_revolute(z, np.array([l1, 0.0, 0.0]))
    s_list = np.column_stack([s1, s2])
    adj_m_inv = adjoint(se3_inv(m_home))
    b_list = adj_m_inv @ s_list
    return m_home, s_list, b_list


def _build_ur5e_poe() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """由 UR5e 零位各关节轴与原点直接构造空间/体旋量表（无需逐连杆建 DH 随体系）。"""
    d1 = 0.1625
    a2 = -0.425
    a3 = -0.3922
    d4 = 0.1333
    d5 = 0.0997
    d6 = 0.0996
    # 零位法兰姿态 R_6 = Rx(+90 deg), p_6 = [-0.8172, -0.2329, 0.0628]
    m_home = np.array(
        [
            [1.0, 0.0, 0.0, a2 + a3],
            [0.0, 0.0, -1.0, -(d4 + d6)],
            [0.0, 1.0, 0.0, d1 - d5],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    # 零位下各关节转轴方向与轴上一点（直接从机构几何读出）
    axes = [
        np.array([0.0, 0.0, 1.0]),   # J1: z0
        np.array([0.0, -1.0, 0.0]),  # J2: Rx(90)*z = -y
        np.array([0.0, -1.0, 0.0]),  # J3: Rx(90)*z = -y
        np.array([0.0, -1.0, 0.0]),  # J4: Rx(90)*z = -y
        np.array([0.0, 0.0, -1.0]),  # J5: Rx(180)*z = -z
        np.array([0.0, -1.0, 0.0]),  # J6: Rx(90)*z = -y
    ]
    points = [
        np.array([0.0, 0.0, 0.0]),
        np.array([0.0, 0.0, d1]),
        np.array([a2, 0.0, d1]),
        np.array([a2 + a3, 0.0, d1]),
        np.array([a2 + a3, -d4, d1]),
        np.array([a2 + a3, -d4, d1 - d5]),
    ]
    s_list = np.column_stack([screw_revolute(w, pt) for w, pt in zip(axes, points)])
    b_list = adjoint(se3_inv(m_home)) @ s_list
    return m_home, s_list, b_list


def test_2r_poe_fk_and_jacobians_match_dh_and_fd() -> None:
    l1, l2 = 0.5, 0.4
    m_home, s_list, b_list = _build_2r_poe(l1, l2)
    q_ex = np.deg2rad([90.0, -90.0])

    t_space = poe_fk_space(m_home, s_list, q_ex)
    t_body = poe_fk_body(m_home, b_list, q_ex)
    pos_dh, rot_dh = fk_2r_pose(q_ex, l1, l2)

    assert np.allclose(t_space[:3, 3], pos_dh, atol=1e-12)
    assert np.allclose(t_space[:3, :3], rot_dh, atol=1e-12)
    assert np.allclose(t_body, t_space, atol=1e-12)

    js = space_jacobian(s_list, q_ex)
    jb = body_jacobian(b_list, q_ex)
    assert np.allclose(js, adjoint(t_space) @ jb, atol=1e-12)

    # 转换到 LOCAL_WORLD_ALIGNED 线速度块: v_e = v_s - [p_e]_x omega_s
    pe = t_space[:3, 3]
    j_lwa_v = js[:3, :] - skew(pe) @ js[3:, :]
    assert np.allclose(j_lwa_v[:2, :], jacobian_2r(q_ex, l1, l2), atol=1e-12)
    assert np.allclose(j_lwa_v[2, :], 0.0, atol=1e-12)

    # 多随机构型对比 DH FK 与中心有限差分
    rng = np.random.default_rng(seed=101)
    eps = 1e-6
    for _ in range(15):
        q = rng.uniform(-np.pi, np.pi, size=2)
        t_s = poe_fk_space(m_home, s_list, q)
        t_b = poe_fk_body(m_home, b_list, q)
        p_dh, r_dh = fk_2r_pose(q, l1, l2)
        assert np.allclose(t_s[:3, 3], p_dh, atol=1e-12)
        assert np.allclose(t_s[:3, :3], r_dh, atol=1e-12)
        assert np.allclose(t_s, t_b, atol=1e-12)

        js_q = space_jacobian(s_list, q)
        jb_q = body_jacobian(b_list, q)
        assert np.allclose(js_q, adjoint(t_s) @ jb_q, atol=1e-12)

        # 有限差分校验: exp([xi]) T(q) ≈ T(q + eps*e_i) 与 T(q) exp([xi_b]) ≈ T(q + eps*e_i)
        for i in range(2):
            dq = np.zeros(2)
            dq[i] = eps
            t_p = poe_fk_space(m_home, s_list, q + dq)
            t_m = poe_fk_space(m_home, s_list, q - dq)
            xi_s_fd = se3_log_vec(t_p @ se3_inv(t_m)) / (2.0 * eps)
            xi_b_fd = se3_log_vec(se3_inv(t_m) @ t_p) / (2.0 * eps)
            assert np.allclose(js_q[:, i], xi_s_fd, atol=1e-8)
            assert np.allclose(jb_q[:, i], xi_b_fd, atol=1e-8)


def test_ur5e_6dof_poe_matches_dh_and_jacobians_match_fd() -> None:
    m_home, s_list, b_list = _build_ur5e_poe()
    # 零位检验
    assert np.allclose(poe_fk_space(m_home, s_list, np.zeros(6)), ur5e_nominal_fk(np.zeros(6)), atol=1e-12)

    rng = np.random.default_rng(seed=202)
    eps = 1e-6
    for _ in range(20):
        q = rng.uniform(-np.pi, np.pi, size=6)
        t_dh = ur5e_nominal_fk(q)
        t_space = poe_fk_space(m_home, s_list, q)
        t_body = poe_fk_body(m_home, b_list, q)
        assert np.allclose(t_space, t_dh, atol=1e-12)
        assert np.allclose(t_body, t_dh, atol=1e-12)

        js = space_jacobian(s_list, q)
        jb = body_jacobian(b_list, q)
        assert np.allclose(js, adjoint(t_space) @ jb, atol=1e-12)

        for i in range(6):
            dq = np.zeros(6)
            dq[i] = eps
            t_p = poe_fk_space(m_home, s_list, q + dq)
            t_m = poe_fk_space(m_home, s_list, q - dq)
            xi_s_fd = se3_log_vec(t_p @ se3_inv(t_m)) / (2.0 * eps)
            xi_b_fd = se3_log_vec(se3_inv(t_m) @ t_p) / (2.0 * eps)
            assert np.allclose(js[:, i], xi_s_fd, atol=1e-8)
            assert np.allclose(jb[:, i], xi_b_fd, atol=1e-8)
