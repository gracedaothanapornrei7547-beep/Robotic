"""一、数学基础（矩阵伪逆零空间、矩阵求导、SO(3)/SE(3) 扰动、ZOH 离散化、WLS/KF 同源性与卡方检验）数值验证。"""

from __future__ import annotations

import numpy as np
from scipy.linalg import expm
from scipy.stats import chi2


def hat(w: np.ndarray) -> np.ndarray:
    """三维向量反对称算子 [w]_x，满足 [w]_x v = w × v。"""
    wx, wy, wz = float(w[0]), float(w[1]), float(w[2])
    return np.array(
        [[0.0, -wz, wy], [wz, 0.0, -wx], [-wy, wx, 0.0]],
        dtype=float,
    )


def vee(S: np.ndarray) -> np.ndarray:
    """反对称矩阵逆映射 (S)^v。"""
    return np.array([S[2, 1], S[0, 2], S[1, 0]], dtype=float)


def so3_exp(theta_vec: np.ndarray) -> np.ndarray:
    """SO(3) Rodrigues 指数映射 Exp([theta]_x)。"""
    theta = float(np.linalg.norm(theta_vec))
    K = hat(theta_vec)
    if theta < 1e-6:
        t2 = theta * theta
        return (
            np.eye(3)
            + (1.0 - t2 / 6.0 + (t2 * t2) / 120.0) * K
            + (0.5 - t2 / 24.0 + (t2 * t2) / 720.0) * (K @ K)
        )
    return (
        np.eye(3)
        + (np.sin(theta) / theta) * K
        + ((1.0 - np.cos(theta)) / (theta**2)) * (K @ K)
    )


def so3_log(R: np.ndarray) -> np.ndarray:
    """SO(3) 对数映射 Log(R)^v，返回旋转矢量 theta。"""
    cos_t = np.clip(0.5 * (np.trace(R) - 1.0), -1.0, 1.0)
    theta = float(np.arccos(cos_t))
    if theta < 1e-6:
        v = vee(0.5 * (R - R.T))
        s = float(np.linalg.norm(v))
        if s < 1e-15:
            return v
        return (1.0 + (s * s) / 6.0) * v
    return (theta / (2.0 * np.sin(theta))) * vee(R - R.T)


def so3_left_jacobian(phi: np.ndarray) -> np.ndarray:
    """SO(3) 左雅可比 J_l(phi)。"""
    theta = float(np.linalg.norm(phi))
    K = hat(phi)
    if theta < 1e-6:
        t2 = theta * theta
        c1 = 0.5 - t2 / 24.0 + (t2 * t2) / 720.0
        c2 = 1.0 / 6.0 - t2 / 120.0 + (t2 * t2) / 5040.0
    else:
        c1 = (1.0 - np.cos(theta)) / (theta**2)
        c2 = (theta - np.sin(theta)) / (theta**3)
    return np.eye(3) + c1 * K + c2 * (K @ K)


def so3_right_jacobian(phi: np.ndarray) -> np.ndarray:
    """SO(3) 右雅可比 J_r(phi) = J_l(-phi)。"""
    return so3_left_jacobian(-phi)


def so3_right_jacobian_inv(phi: np.ndarray) -> np.ndarray:
    """SO(3) 右雅可比逆 J_r^{-1}(phi)。"""
    theta = float(np.linalg.norm(phi))
    K = hat(phi)
    if theta < 1e-6:
        t2 = theta * theta
        c2 = 1.0 / 12.0 + t2 / 720.0
    else:
        c2 = 1.0 / (theta**2) - (1.0 + np.cos(theta)) / (2.0 * theta * np.sin(theta))
    return np.eye(3) + 0.5 * K + c2 * (K @ K)


def se3_hat(xi: np.ndarray) -> np.ndarray:
    """SE(3) 帽算子 xi^，采用先线后角顺序 xi = [rho^T, theta^T]^T。"""
    M = np.zeros((4, 4), dtype=float)
    M[:3, :3] = hat(xi[3:6])
    M[:3, 3] = xi[:3]
    return M


def se3_exp(xi: np.ndarray) -> np.ndarray:
    """SE(3) 指数映射 Exp(xi^)。"""
    rho, theta = xi[:3], xi[3:6]
    T = np.eye(4, dtype=float)
    T[:3, :3] = so3_exp(theta)
    T[:3, 3] = so3_left_jacobian(theta) @ rho
    return T


def se3_adjoint(T: np.ndarray) -> np.ndarray:
    """SE(3) 伴随矩阵 Ad_T（先线后角顺序）。"""
    R = T[:3, :3]
    t = T[:3, 3]
    Ad = np.zeros((6, 6), dtype=float)
    Ad[:3, :3] = R
    Ad[:3, 3:] = hat(t) @ R
    Ad[3:, 3:] = R
    return Ad


def zoh_discretize(
    Ac: np.ndarray, Bc: np.ndarray, dt: float
) -> tuple[np.ndarray, np.ndarray]:
    """利用 Van Loan 增广矩阵指数一次性精确计算 ZOH 离散矩阵 (Ad, Bd)。"""
    n, m = Ac.shape[0], Bc.shape[1]
    aug = np.zeros((n + m, n + m), dtype=float)
    aug[:n, :n] = Ac
    aug[:n, n:] = Bc
    exp_aug = expm(aug * dt)
    return exp_aug[:n, :n], exp_aug[:n, n:]


def test_block_matrix_and_convexity() -> None:
    A = np.array([[1.0, 2.0], [0.0, 1.0]])
    x = np.array([2.0, 3.0])
    assert np.allclose(A @ x, [8.0, 3.0], atol=1e-12)

    # 非对称二次型等价对称化验证: x^T H x = x^T H_s x
    H_asym = np.array([[3.0, 4.0], [-2.0, 1.0]])
    H_sym = 0.5 * (H_asym + H_asym.T)
    assert np.isclose(float(x @ H_asym @ x), float(x @ H_sym @ x), atol=1e-12)

    # 凸性恒等式: (1-t)f(x) + t f(y) - f(x_t) = 0.5 * t(1-t) (y-x)^T H (y-x)
    H = np.array([[2.0, 1.0], [1.0, 4.0]])
    g = np.array([-1.0, 2.0])
    y = np.array([-1.5, 4.0])
    f = lambda v: 0.5 * float(v @ H @ v) + float(g @ v)
    for t in [0.0, 0.25, 0.5, 0.8, 1.0]:
        x_t = (1.0 - t) * x + t * y
        lhs = (1.0 - t) * f(x) + t * f(y) - f(x_t)
        rhs = 0.5 * t * (1.0 - t) * float((y - x) @ H @ (y - x))
        assert np.isclose(lhs, rhs, atol=1e-12)

    # 半正定零曲率方向: H = diag(2, 0), d = [0, 1]^T
    H_psd = np.diag([2.0, 0.0])
    d_zero = np.array([0.0, 1.0])
    assert np.isclose(float(d_zero @ H_psd @ d_zero), 0.0, atol=1e-12)


def test_pseudoinverse_and_nullspace() -> None:
    J1 = np.array([[1.0, -1.0]])
    J1_pinv = J1.T @ np.linalg.inv(J1 @ J1.T)
    assert np.allclose(J1_pinv, [[0.5], [-0.5]], atol=1e-12)

    P1 = J1_pinv @ J1
    N1 = np.eye(2) - P1
    assert np.allclose(N1, [[0.5, 0.5], [0.5, 0.5]], atol=1e-12)

    # 零空间与正交投影基本性质
    assert np.allclose(J1 @ N1, np.zeros((1, 2)), atol=1e-12)
    assert np.allclose(P1 @ P1, P1, atol=1e-12)
    assert np.allclose(N1 @ N1, N1, atol=1e-12)
    assert np.allclose(P1 @ N1, np.zeros((2, 2)), atol=1e-12)

    v = np.array([3.0, -1.0])
    assert np.allclose(P1 @ v + N1 @ v, v, atol=1e-12)
    assert np.isclose(float((P1 @ v) @ (N1 @ v)), 0.0, atol=1e-12)

    # 一般秩亏 2x3 矩阵的 SVD Moore-Penrose 伪逆验证
    J_def = np.array([[1.0, 2.0, -1.0], [2.0, 4.0, -2.0]])
    U, s, Vt = np.linalg.svd(J_def, full_matrices=False)
    s_inv = np.array([1.0 / si if si > 1e-10 else 0.0 for si in s])
    J_svd_pinv = Vt.T @ np.diag(s_inv) @ U.T
    assert np.allclose(J_def @ J_svd_pinv @ J_def, J_def, atol=1e-12)
    assert np.allclose(J_svd_pinv @ J_def @ J_svd_pinv, J_svd_pinv, atol=1e-12)

    # 阻尼伪逆不再满足严格零空间保护 J1 @ N_dls != 0
    gamma = 0.2
    J1_dls = J1.T @ np.linalg.inv(J1 @ J1.T + gamma * np.eye(1))
    N1_dls = np.eye(2) - J1_dls @ J1
    assert np.linalg.norm(J1 @ N1_dls) > 1e-2


def test_matrix_calculus_and_taylor() -> None:
    H = np.array([[2.0, 1.0], [1.0, 4.0]])
    g = np.array([-1.0, 2.0])
    x = np.array([1.0, 2.0])
    grad = H @ x + g
    assert np.allclose(grad, [3.0, 11.0], atol=1e-12)

    # f(x) = [x1^2 + x2, x1 * x2]^T 线性近似与二阶余项比较
    f_vec = lambda z: np.array([z[0] ** 2 + z[1], z[0] * z[1]])
    x0 = np.array([2.0, 1.0])
    dx = np.array([0.1, -0.2])
    Jf = np.array([[2.0 * x0[0], 1.0], [x0[1], x0[0]]])
    assert np.allclose(Jf, [[4.0, 1.0], [1.0, 2.0]], atol=1e-12)
    assert np.allclose(Jf @ dx, [0.2, -0.3], atol=1e-12)
    true_diff = f_vec(x0 + dx) - f_vec(x0)
    assert np.allclose(true_diff, [0.21, -0.32], atol=1e-12)
    assert np.allclose(true_diff - Jf @ dx, [0.01, -0.02], atol=1e-12)

    # 精确二阶 Taylor: f = x1^2 + 2*x1*x2 + 3*x2^2
    f_quad = lambda z: z[0] ** 2 + 2.0 * z[0] * z[1] + 3.0 * z[1] ** 2
    xq = np.array([1.0, 2.0])
    dq = np.array([0.1, -0.2])
    grad_q = np.array([2.0 * xq[0] + 2.0 * xq[1], 2.0 * xq[0] + 6.0 * xq[1]])
    H_q = np.array([[2.0, 2.0], [2.0, 6.0]])
    assert np.isclose(f_quad(xq), 17.0)
    assert np.allclose(grad_q, [6.0, 14.0])
    assert np.isclose(float(grad_q @ dq), -2.2)
    assert np.isclose(0.5 * float(dq @ H_q @ dq), 0.09)
    assert np.isclose(f_quad(xq + dq), 14.89, atol=1e-12)

    # 验证 d(A^{-1}) = -A^{-1} (dA) A^{-1}
    A_of_q = lambda s: np.array([[2.0 + s, 0.5 * np.sin(s)], [0.3, 1.5 + 0.4 * s]])
    s0, eps = 0.4, 1e-6
    A0 = A_of_q(s0)
    dA = (A_of_q(s0 + eps) - A_of_q(s0 - eps)) / (2.0 * eps)
    dA_inv_num = (np.linalg.inv(A_of_q(s0 + eps)) - np.linalg.inv(A_of_q(s0 - eps))) / (
        2.0 * eps
    )
    dA_inv_ana = -np.linalg.inv(A0) @ dA @ np.linalg.inv(A0)
    assert np.allclose(dA_inv_num, dA_inv_ana, atol=1e-7)


def test_so3_se3_and_point_to_plane_jacobian() -> None:
    a = np.array([1.0, 0.0, 0.0])
    b = np.array([0.0, 0.0, 2.0])
    assert np.allclose(hat(a) @ b, np.cross(a, b))
    assert np.allclose(hat(a) @ b, [0.0, -2.0, 0.0])

    # Exp 与一阶近似 I + [delta]_x 正交性误差对比
    dtheta = np.array([0.08, -0.05, 0.12])
    R_exact = so3_exp(dtheta)
    R_approx = np.eye(3) + hat(dtheta)
    assert np.allclose(R_exact.T @ R_exact, np.eye(3), atol=1e-12)
    assert np.isclose(np.linalg.det(R_exact), 1.0, atol=1e-12)
    assert np.linalg.norm(R_approx.T @ R_approx - np.eye(3)) > 1e-2
    assert np.allclose(so3_log(R_exact), dtheta, atol=1e-12)

    # 惯量张量旋转变换: I_B = diag(1, 2, 3), yaw=90 deg -> I_W = diag(2, 1, 3)
    I_B = np.diag([1.0, 2.0, 3.0])
    Rz90 = so3_exp(np.array([0.0, 0.0, np.pi / 2.0]))
    assert np.allclose(Rz90 @ I_B @ Rz90.T, np.diag([2.0, 1.0, 3.0]), atol=1e-12)

    # 右扰动点到平面残差 Jacobian: J = n^T [R, -R [p]_x]
    R = so3_exp(np.array([0.3, -0.2, 0.5]))
    t = np.array([1.2, -0.4, 0.8])
    p_i = np.array([0.7, -0.3, 0.5])
    q_i = np.array([1.5, -0.2, 1.1])
    n_i = np.array([1.0, -2.0, 2.0]) / 3.0

    r0 = float(n_i @ (R @ p_i + t - q_i))
    J_ana = n_i @ np.hstack([R, -R @ hat(p_i)])

    # 用机体系右扰动 [delta_rho_B, delta_theta_B]: T^+ = T Exp(dxi^), p_W^+ = R Exp(dth) p_i + t + R * delta_rho_B
    # 注意: 右扰动平移定义 t^+ = t + R * drho_B（对应 J_t = n^T R）或世界系平移 t + dt（若用 R 在最左乘 R[p]_x）
    J_num = np.zeros(6)
    eps = 1e-7
    for idx in range(3):
        drho = np.zeros(3)
        drho[idx] = eps
        r_plus = float(n_i @ (R @ p_i + (t + R @ drho) - q_i))
        r_minus = float(n_i @ (R @ p_i + (t - R @ drho) - q_i))
        J_num[idx] = (r_plus - r_minus) / (2.0 * eps)

        dth = np.zeros(3)
        dth[idx] = eps
        r_plus = float(n_i @ (R @ so3_exp(dth) @ p_i + t - q_i))
        r_minus = float(n_i @ (R @ so3_exp(-dth) @ p_i + t - q_i))
        J_num[3 + idx] = (r_plus - r_minus) / (2.0 * eps)

    assert np.allclose(J_num, J_ana, atol=1e-7)
    assert np.isfinite(r0)

    # ZYX 欧拉角速率逆映射验证: R = Rz(psi) Ry(theta) Rx(phi), omega^W = E_W * dTheta
    phi, theta, psi = 0.25, -0.35, 0.8
    dphi, dtheta_e, dpsi = 0.4, -0.2, 0.7
    Rz = so3_exp(np.array([0.0, 0.0, psi]))
    Ry = so3_exp(np.array([0.0, theta, 0.0]))
    Rx = so3_exp(np.array([phi, 0.0, 0.0]))
    ex, ey, ez = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])
    E_W = np.column_stack([Rz @ Ry @ ex, Rz @ ey, ez])
    omega_W = E_W @ np.array([dphi, dtheta_e, dpsi])
    w_rot = Rz.T @ omega_W
    dphi_rec = w_rot[0] / np.cos(theta)
    dtheta_rec = w_rot[1]
    dpsi_rec = w_rot[2] + np.sin(theta) * dphi_rec
    assert np.allclose([dphi_rec, dtheta_rec, dpsi_rec], [dphi, dtheta_e, dpsi], atol=1e-12)
    # 核对泊松关系: R_dot = [omega_W]_x R
    eps_t = 1e-7
    R_0 = Rz @ Ry @ Rx
    R_p = (
        so3_exp(np.array([0.0, 0.0, psi + eps_t * dpsi]))
        @ so3_exp(np.array([0.0, theta + eps_t * dtheta_e, 0.0]))
        @ so3_exp(np.array([phi + eps_t * dphi, 0.0, 0.0]))
    )
    R_m = (
        so3_exp(np.array([0.0, 0.0, psi - eps_t * dpsi]))
        @ so3_exp(np.array([0.0, theta - eps_t * dtheta_e, 0.0]))
        @ so3_exp(np.array([phi - eps_t * dphi, 0.0, 0.0]))
    )
    assert np.allclose((R_p - R_m) / (2.0 * eps_t), hat(omega_W) @ R_0, atol=1e-7)


def test_zoh_vs_euler_discretization() -> None:
    Ac = np.array([[0.0, 1.0], [0.0, 0.0]])
    Bc = np.array([[0.0], [1.0]])
    dt = 0.1
    Ad_zoh, Bd_zoh = zoh_discretize(Ac, Bc, dt)
    assert np.allclose(Ad_zoh, [[1.0, 0.1], [0.0, 1.0]], atol=1e-12)
    assert np.allclose(Bd_zoh, [[0.005], [0.1]], atol=1e-12)

    x0 = np.array([0.0, 1.0])
    u0 = np.array([2.0])
    x_zoh = Ad_zoh @ x0 + Bd_zoh @ u0
    x_euler = (np.eye(2) + dt * Ac) @ x0 + (dt * Bc) @ u0
    assert np.allclose(x_zoh, [0.11, 1.2], atol=1e-12)
    assert np.allclose(x_euler, [0.10, 1.2], atol=1e-12)

    # 阻尼振子特征值映射检验: |eig(Ad_zoh)| < 1 严格等价 Re(eig(Ac)) < 0，过大 dt 时 Euler 可失稳
    Ac_osc = np.array([[0.0, 1.0], [-100.0, -2.0]])
    Bc_osc = np.array([[0.0], [1.0]])
    dt_large = 0.25
    Ad_osc, _ = zoh_discretize(Ac_osc, Bc_osc, dt_large)
    Ad_eul_osc = np.eye(2) + dt_large * Ac_osc
    assert np.max(np.abs(np.linalg.eigvals(Ad_osc))) < 1.0
    assert np.max(np.abs(np.linalg.eigvals(Ad_eul_osc))) > 1.0


def test_wls_kf_equivalence_and_chi2() -> None:
    # 1. 一维先验 2.5 (P^-=0.04) + 观测 3.0 (R=0.01) 三条路线同源性
    L = np.array([[1.0], [1.0]])
    b = np.array([2.5, 3.0])
    W = np.diag([25.0, 100.0])
    H_wls = L.T @ W @ L
    rhs = L.T @ W @ b
    x_wls = float((rhs / H_wls)[0, 0])
    assert np.isclose(float(H_wls[0, 0]), 125.0)
    assert np.isclose(float(rhs[0]), 362.5)
    assert np.isclose(x_wls, 2.9, atol=1e-12)
    assert np.isclose(1.0 / float(H_wls[0, 0]), 0.008, atol=1e-12)

    # 增量 GN 从 x0 = 2.5 出发
    r0 = L[:, 0] * 2.5 - b
    g0 = L.T @ W @ r0
    assert np.allclose(r0, [0.0, -0.5])
    assert np.isclose(float(g0[0]), -50.0)
    dx = -float(g0[0]) / float(H_wls[0, 0])
    assert np.isclose(dx, 0.4)
    assert np.isclose(2.5 + dx, 2.9)

    # KF 增益路线
    P_minus, R_meas = 0.04, 0.01
    K_kf = P_minus / (P_minus + R_meas)
    assert np.isclose(K_kf, 0.8)
    x_kf = 2.5 + K_kf * (3.0 - 2.5)
    P_post = (1.0 - K_kf) * P_minus
    assert np.isclose(x_kf, 2.9)
    assert np.isclose(P_post, 0.008)

    # 2. 多维 Woodbury 恒等式检验: (P^-1 + H^T R^-1 H)^-1 H^T R^-1 == P H^T (H P H^T + R)^-1
    P_m = np.array([[0.25, 0.05], [0.05, 0.16]])
    H_m = np.array([[1.0, 0.4], [0.0, 1.0]])
    R_m = np.array([[0.09, 0.01], [0.01, 0.04]])
    K_info = np.linalg.inv(np.linalg.inv(P_m) + H_m.T @ np.linalg.inv(R_m) @ H_m) @ (
        H_m.T @ np.linalg.inv(R_m)
    )
    K_gain = P_m @ H_m.T @ np.linalg.inv(H_m @ P_m @ H_m.T + R_m)
    assert np.allclose(K_info, K_gain, atol=1e-12)

    # 3. 1D NIS 与 Cholesky 白化、卡方门限
    y_1d = 10.0 - 10.9
    S_1d = 0.04 + 0.09
    nis_1d = (y_1d**2) / S_1d
    assert np.isclose(nis_1d, 0.81 / 0.13, atol=1e-12)
    assert np.isclose(nis_1d, 6.23076923, atol=1e-6)

    for df, expected in [(1, 3.84), (2, 5.99), (3, 7.81), (6, 12.59)]:
        assert np.isclose(float(chi2.ppf(0.95, df)), expected, atol=0.01)

    S_2d = np.array([[0.25, 0.08], [0.08, 0.16]])
    y_2d = np.array([0.4, -0.3])
    L_chol = np.linalg.cholesky(S_2d)
    w_white = np.linalg.solve(L_chol, y_2d)
    assert np.isclose(float(y_2d @ np.linalg.inv(S_2d) @ y_2d), float(w_white @ w_white), atol=1e-12)


def test_so3_se3_jacobians_bch_and_wrench() -> None:
    # 1. Rodrigues 幂次循环律 U^3 = -U 与矩阵指数级数收敛验证
    u_hat = np.array([2.0, -1.0, 2.0]) / 3.0
    U = hat(u_hat)
    U2 = U @ U
    assert np.allclose(U2, np.outer(u_hat, u_hat) - np.eye(3), atol=1e-12)
    assert np.allclose(U @ U2, -U, atol=1e-12)
    assert np.allclose(U2 @ U2, -U2, atol=1e-12)
    assert np.allclose((U2 @ U2) @ U, U, atol=1e-12)

    for theta in (0.0, 1e-8, 0.75, 2.1):
        R_rod = so3_exp(theta * u_hat)
        R_expm = expm(theta * U)
        assert np.linalg.norm(R_expm - R_rod, ord="fro") < 1e-12

        # 截断级数 sum_{k=0}^{25} (theta*U)^k / k! 收敛至 Rodrigues 闭合解
        R_series = np.eye(3)
        term = np.eye(3)
        for k in range(1, 26):
            term = term @ (theta * U) / float(k)
            R_series = R_series + term
        assert np.linalg.norm(R_series - R_rod, ord="fro") < 1e-12

    # 2. 左右雅可比 Jl / Jr / Jr^{-1} 与 12 项幂级数、对称恒等式及 BCH 有限差分核验
    def jl_series_12(phi: np.ndarray) -> np.ndarray:
        K = hat(phi)
        acc = np.eye(3)
        term = np.eye(3)
        for k in range(1, 13):
            term = term @ K / float(k + 1)
            acc = acc + term
        return acc

    phis = [
        np.array([0.3, -0.4, 0.5]),
        np.array([-0.5, 0.25, 0.45]),
        np.array([1e-8, -2e-8, 1.5e-8]),
        np.zeros(3),
    ]
    for phi in phis:
        Jl = so3_left_jacobian(phi)
        Jr = so3_right_jacobian(phi)
        Jr_inv = so3_right_jacobian_inv(phi)
        R_phi = so3_exp(phi)

        assert np.allclose(Jl, jl_series_12(phi), atol=1e-12)
        assert np.allclose(Jr, jl_series_12(-phi), atol=1e-12)
        assert np.allclose(Jr, R_phi.T @ Jl, atol=1e-12)
        assert np.allclose(Jr @ Jr_inv, np.eye(3), atol=1e-12)
        assert np.allclose(Jr_inv @ Jr, np.eye(3), atol=1e-12)

    # BCH 有限差分与 O(||delta_phi||^2) 截断阶检验（常规角与小角 theta -> 0）
    for phi_test, is_small in (
        (np.array([0.3, -0.4, 0.5]), False),
        (np.array([1e-8, -2e-8, 1.5e-8]), True),
    ):
        Jr = so3_right_jacobian(phi_test)
        Jr_inv = so3_right_jacobian_inv(phi_test)
        R_phi = so3_exp(phi_test)

        eps = 1e-6
        J_bch_inv_fd = np.zeros((3, 3))
        J_bch_fwd_fd = np.zeros((3, 3))
        for idx in range(3):
            e_i = np.zeros(3)
            e_i[idx] = eps
            lp = so3_log(R_phi @ so3_exp(e_i))
            lm = so3_log(R_phi @ so3_exp(-e_i))
            J_bch_inv_fd[:, idx] = (lp - lm) / (2.0 * eps)

            fp = so3_log(R_phi.T @ so3_exp(phi_test + e_i))
            fm = so3_log(R_phi.T @ so3_exp(phi_test - e_i))
            J_bch_fwd_fd[:, idx] = (fp - fm) / (2.0 * eps)

        assert np.allclose(J_bch_inv_fd, Jr_inv, atol=1e-7)
        assert np.allclose(J_bch_fwd_fd, Jr, atol=1e-7)

        eta = np.array([1.0, -2.0, 1.5])
        d1 = 1e-3 * eta
        d2 = 0.5 * d1
        err_inv_1 = float(np.linalg.norm(so3_log(R_phi @ so3_exp(d1)) - (phi_test + Jr_inv @ d1)))
        err_inv_2 = float(np.linalg.norm(so3_log(R_phi @ so3_exp(d2)) - (phi_test + Jr_inv @ d2)))
        err_fwd_1 = float(
            np.linalg.norm(so3_exp(phi_test + d1) - R_phi @ so3_exp(Jr @ d1), ord="fro")
        )
        err_fwd_2 = float(
            np.linalg.norm(so3_exp(phi_test + d2) - R_phi @ so3_exp(Jr @ d2), ord="fro")
        )
        assert err_inv_1 < 1e-5 and err_fwd_1 < 1e-5
        if not is_small:
            # 二阶余项随步长减半呈 ~1/4 衰减
            assert np.isclose(err_inv_2 / err_inv_1, 0.25, rtol=0.05)
            assert np.isclose(err_fwd_2 / err_fwd_1, 0.25, rtol=0.05)

    # 算例 D 数值验证
    phi_d = np.array([0.3, -0.4, 0.5])
    dphi_d = np.array([1e-4, -2e-4, 1.5e-4])
    bch_exact = so3_log(so3_exp(phi_d) @ so3_exp(dphi_d))
    bch_pred = phi_d + so3_right_jacobian_inv(phi_d) @ dphi_d
    assert np.linalg.norm(bch_exact - bch_pred) < 2e-9

    # 3. SE(3) 矩阵指数 Exp(dxi^) 与 scipy.linalg.expm 分块核验（含右上块 J_l(dtheta) @ drho）
    xis = [
        np.array([0.4, -0.7, 1.1, 0.3, -0.4, 0.5]),
        np.array([0.2, -0.1, 0.3, 1e-8, -2e-8, 1.5e-8]),
    ]
    for xi in xis:
        drho, dtheta = xi[:3], xi[3:6]
        T_ana = se3_exp(xi)
        T_expm = expm(se3_hat(xi))
        assert np.allclose(T_expm, T_ana, atol=1e-12)
        assert np.allclose(T_expm[:3, 3], so3_left_jacobian(dtheta) @ drho, atol=1e-12)
        assert np.allclose(T_expm[3, :], [0.0, 0.0, 0.0, 1.0], atol=1e-12)

    # 4. 伴随变换与力旋量对偶变换验证: f_B^T v_B = f_A^T (Ad_{T_AB} v_B)
    T_AB = se3_exp(np.array([1.0, -0.5, 2.0, 0.3, -0.4, 0.5]))
    T_BA = np.linalg.inv(T_AB)
    Ad_AB = se3_adjoint(T_AB)
    Ad_BA = se3_adjoint(T_BA)

    v_B = np.array([0.6, -0.3, 1.2, -0.4, 0.9, 0.2])
    f_A = np.array([12.0, -5.0, 8.0, 1.5, -2.2, 0.7])

    # 伴随矩阵与群共轭 (T_AB v_B^ T_AB^{-1})^v 一致性
    conj_hat = T_AB @ se3_hat(v_B) @ T_BA
    assert np.allclose(conj_hat, se3_hat(Ad_AB @ v_B), atol=1e-12)

    v_A = Ad_AB @ v_B
    f_B = Ad_AB.T @ f_A  # A -> B
    assert np.isclose(float(f_B @ v_B), float(f_A @ (Ad_AB @ v_B)), atol=1e-12)
    assert np.isclose(float(f_B @ v_B), float(f_A @ v_A), atol=1e-12)

    # B -> A 逆转置等价性: f_A = Ad_{T_AB}^{-T} f_B = Ad_{T_BA}^T f_B
    f_A_via_invT = np.linalg.inv(Ad_AB).T @ f_B
    f_A_via_BA = Ad_BA.T @ f_B
    assert np.allclose(np.linalg.inv(Ad_AB).T, Ad_BA.T, atol=1e-12)
    assert np.allclose(f_A_via_invT, f_A, atol=1e-12)
    assert np.allclose(f_A_via_BA, f_A, atol=1e-12)
