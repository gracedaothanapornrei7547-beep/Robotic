"""三、数值优化与求解器（GN/LM、QP KKT、两轮 GN-SQP、ADMM/OSQP、IPM 中心路径、Active Set）数值验证。"""

from __future__ import annotations

import numpy as np


def test_gn_vs_exact_newton_and_lm() -> None:
    # r(z) = z^2 - 2, J(z) = 0.5 * r(z)^2, z0 = 1
    z0 = 1.0
    r0 = z0**2 - 2.0
    Jr0 = 2.0 * z0
    grad0 = Jr0 * r0
    H_gn = Jr0**2
    H_exact = Jr0**2 + r0 * 2.0
    assert np.isclose(r0, -1.0)
    assert np.isclose(Jr0, 2.0)
    assert np.isclose(grad0, -2.0)
    assert np.isclose(H_gn, 4.0)
    assert np.isclose(H_exact, 2.0)
    assert np.isclose(-grad0 / H_gn, 0.5)
    assert np.isclose(-grad0 / H_exact, 1.0)

    # 2D 非线性最小二乘 LM 阻尼迭代收敛: r(x) = [x1^2 + x2 - 2, x1 - x2]
    x = np.array([0.2, 1.5])
    lam = 1e-2
    for _ in range(15):
        r = np.array([x[0] ** 2 + x[1] - 2.0, x[0] - x[1]])
        J = np.array([[2.0 * x[0], 1.0], [1.0, -1.0]])
        H = J.T @ J
        g = J.T @ r
        cost_cur = 0.5 * float(r @ r)
        dx = -np.linalg.solve(H + lam * np.eye(2), g)
        x_try = x + dx
        r_try = np.array([x_try[0] ** 2 + x_try[1] - 2.0, x_try[0] - x_try[1]])
        if 0.5 * float(r_try @ r_try) < cost_cur:
            x = x_try
            lam = max(lam * 0.3, 1e-9)
        else:
            lam *= 5.0
    assert np.allclose(x, [1.0, 1.0], atol=1e-8)


def test_qp_kkt_examples() -> None:
    # 1. 等式约束 QP: min x^2 + y^2 s.t. x + y = 2 -> 0.5 * x^T (2I) x, A_e = [1, 1], b = 2
    H_eq = 2.0 * np.eye(2)
    A_eq = np.array([[1.0, 1.0]])
    kkt_mat = np.block([[H_eq, A_eq.T], [A_eq, np.zeros((1, 1))]])
    sol = np.linalg.solve(kkt_mat, np.array([0.0, 0.0, 2.0]))
    assert np.allclose(sol, [1.0, 1.0, -2.0], atol=1e-12)

    # 2. 不等式约束 KKT 验证: min 0.5*(x-3)^2 s.t. x <= 2
    # x = 2 激活 -> x - 3 + eta = 0 => eta = 1 >= 0, 互补松弛 eta*(x-2) = 0
    x_act = 2.0
    eta_act = 3.0 - x_act
    assert eta_act > 0.0 and np.isclose(eta_act * (x_act - 2.0), 0.0)
    # x = 1 未激活 -> eta = 0, 但梯度 x - 3 = -2 != 0
    assert not np.isclose(1.0 - 3.0 + 0.0, 0.0)

    # 3. 2D 不等式 QP: min 0.5*(x1^2 + x2^2) - 3*x1 - 2*x2 s.t. x1 + x2 <= 3, x1, x2 >= 0
    # 尝试激活 x1 + x2 = 3: x1 = 3 - eta, x2 = 2 - eta -> 5 - 2*eta = 3 => eta = 1 -> x=[2, 1]
    assert np.isclose((3.0 - 1.0) + (2.0 - 1.0), 3.0)


def test_two_round_gn_sqp() -> None:
    # 03_数值优化与求解器: 两轮 SQP 原课程完整算例
    # min 0.5*(x1 - 2)^2 + 0.5*u^2  s.t.  c(x1, u) = u^2 - x1 = 0, H_GN = I_2, alpha = 1
    def residual_G(x1: float, u: float, lam: float) -> np.ndarray:
        return np.array([x1 - 2.0 - lam, u + 2.0 * u * lam, u**2 - x1], dtype=float)

    x1, u, lam = 1.0, 1.0, 0.0
    G0 = residual_G(x1, u, lam)
    assert np.allclose(G0, [-1.0, 1.0, 0.0], atol=1e-12)

    # 第一轮
    Jc0 = np.array([[-1.0, 2.0 * u]])
    kkt0 = np.block([[np.eye(2), Jc0.T], [Jc0, np.zeros((1, 1))]])
    step0 = np.linalg.solve(kkt0, -G0)
    assert np.allclose(step0, [0.4, 0.2, -0.6], atol=1e-12)
    x1 += step0[0]
    u += step0[1]
    lam += step0[2]
    assert np.allclose([x1, u, lam], [1.4, 1.2, -0.6], atol=1e-12)

    G1 = residual_G(x1, u, lam)
    assert np.allclose(G1, [0.0, -0.24, 0.04], atol=1e-12)

    # 第二轮: 6.76 * du = 0.144
    Jc1 = np.array([[-1.0, 2.0 * u]])
    kkt1 = np.block([[np.eye(2), Jc1.T], [Jc1, np.zeros((1, 1))]])
    step1 = np.linalg.solve(kkt1, -G1)
    assert np.allclose(step1, [0.09112426, 0.02130178, 0.09112426], atol=1e-6)
    x1 += step1[0]
    u += step1[1]
    lam += step1[2]
    assert np.allclose([x1, u, lam], [1.49112426, 1.22130178, -0.50887574], atol=1e-6)

    G2 = residual_G(x1, u, lam)
    assert np.allclose(G2, [0.0, -0.02168018, 0.00045379], atol=1e-6)

    # 继续迭代收敛至正分支 (1.5, sqrt(1.5), -0.5)
    for _ in range(15):
        G_cur = residual_G(x1, u, lam)
        Jc_cur = np.array([[-1.0, 2.0 * u]])
        kkt_cur = np.block([[np.eye(2), Jc_cur.T], [Jc_cur, np.zeros((1, 1))]])
        step = np.linalg.solve(kkt_cur, -G_cur)
        x1, u, lam = x1 + step[0], u + step[1], lam + step[2]
    assert np.allclose([x1, u, lam], [1.5, np.sqrt(1.5), -0.5], atol=1e-9)


def test_admm_scalar_qp() -> None:
    # min 0.5*(x-3)^2 s.t. x <= 2, rho = 1, za0 = 0, y0 = 0
    za, y = 0.0, 0.0
    history = []
    for _ in range(5):
        x = (3.0 + za - y) / 2.0
        za = min(x + y, 2.0)
        y = y + x - za
        history.append((x, za, y, x - za))

    expected = [
        (1.5, 1.5, 0.0, 0.0),
        (2.25, 2.0, 0.25, 0.25),
        (2.375, 2.0, 0.625, 0.375),
        (2.1875, 2.0, 0.8125, 0.1875),
        (2.09375, 2.0, 0.90625, 0.09375),
    ]
    assert np.allclose(history, expected, atol=1e-12)

    for _ in range(60):
        x = (3.0 + za - y) / 2.0
        za = min(x + y, 2.0)
        y = y + x - za
    assert np.allclose([x, za, y], [2.0, 2.0, 1.0], atol=1e-9)


def test_ipm_central_path_and_newton() -> None:
    # 1. 中心路径解析解 x(mu) = (5 - sqrt(1 + 4*mu)) / 2
    for mu, x_exp, s_exp, eta_exp in [
        (2.0, 1.0, 1.0, 2.0),
        (0.75, 1.5, 0.5, 1.5),
        (0.11, 1.9, 0.1, 1.1),
        (0.0101, 1.99, 0.01, 1.01),
    ]:
        x_mu = 0.5 * (5.0 - np.sqrt(1.0 + 4.0 * mu))
        assert np.isclose(x_mu, x_exp, atol=1e-12)
        assert np.isclose(2.0 - x_mu, s_exp, atol=1e-12)
        assert np.isclose(3.0 - x_mu, eta_exp, atol=1e-12)

    # 2. 两轮固定目标 mu = 0.75 牛顿修正 (从 w = [1, 2, 1]^T 出发)
    w = np.array([1.0, 2.0, 1.0])  # [x, eta, s]
    mu_target = 0.75

    def ipm_sys(wv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        xv, etav, sv = float(wv[0]), float(wv[1]), float(wv[2])
        G = np.array([xv - 3.0 + etav, xv + sv - 2.0, sv * etav - mu_target])
        J = np.array([[1.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, sv, etav]])
        return G, J

    # 第 1 轮
    G0, J0 = ipm_sys(w)
    assert np.allclose(G0, [0.0, 0.0, 1.25], atol=1e-12)
    dw0 = np.linalg.solve(J0, -G0)
    assert np.allclose(dw0, [5.0 / 12.0, -5.0 / 12.0, -5.0 / 12.0], atol=1e-12)
    w = w + dw0
    assert np.allclose(w, [17.0 / 12.0, 19.0 / 12.0, 7.0 / 12.0], atol=1e-12)

    # 第 2 轮
    G1, J1 = ipm_sys(w)
    assert np.allclose(G1, [0.0, 0.0, 25.0 / 144.0], atol=1e-12)
    dw1 = np.linalg.solve(J1, -G1)
    assert np.allclose(dw1, [25.0 / 312.0, -25.0 / 312.0, -25.0 / 312.0], atol=1e-12)
    w = w + dw1
    assert np.allclose(w, [467.0 / 312.0, 469.0 / 312.0, 157.0 / 312.0], atol=1e-12)
    G2, _ = ipm_sys(w)
    assert np.isclose(G2[2], (25.0 / 312.0) ** 2, atol=1e-12)


def test_active_set_kkt() -> None:
    # 激活 x <= 2 -> KKT 矩阵 [[1, 1], [1, 0]] [x, eta]^T = [3, 2]^T
    sol_upper = np.linalg.solve(np.array([[1.0, 1.0], [1.0, 0.0]]), np.array([3.0, 2.0]))
    assert np.allclose(sol_upper, [2.0, 1.0], atol=1e-12)
    assert sol_upper[1] >= 0.0  # 对偶可行，接受

    # 误将下界 x >= 0 (-x <= 0) 设为活动约束 -> x=0, eta=-3 < 0，违反对偶可行性
    sol_lower = np.linalg.solve(np.array([[1.0, -1.0], [-1.0, 0.0]]), np.array([3.0, 0.0]))
    assert np.allclose(sol_lower, [0.0, -3.0], atol=1e-12)
    assert sol_lower[1] < 0.0


def test_socp_vs_friction_pyramid() -> None:
    mu = 0.6
    fz = 100.0
    r_cone = mu * fz
    r_inscribed = r_cone / np.sqrt(2.0)
    r_circumscribed_diag = np.sqrt(2.0) * r_cone

    assert np.isclose(r_cone, 60.0, atol=1e-12)
    assert np.isclose(r_inscribed, 42.42640687, atol=1e-6)
    assert np.isclose(1.0 - r_inscribed / r_cone, 1.0 - 1.0 / np.sqrt(2.0), atol=1e-12)
    assert np.isclose((2.0 * r_inscribed) ** 2 / (np.pi * r_cone**2), 2.0 / np.pi, atol=1e-12)
    assert np.isclose(r_circumscribed_diag, 84.85281374, atol=1e-6)
    assert np.isclose(r_circumscribed_diag / r_cone - 1.0, np.sqrt(2.0) - 1.0, atol=1e-12)


def test_qp_kkt_licq_duality_and_convexity() -> None:
    # 1. 多激活不等式 QP 在 LICQ 下的可行方向隔离与互补松弛验证
    # min 0.5*||U||^2 + g^T U, g = [-4, -1.5]^T
    # s.t. a1^T U = U1 + U2 <= 3 (激活), a2^T U = U1 - U2 <= 1 (激活), a3^T U = -U2 <= 0 (未激活)
    H = np.eye(2)
    g = np.array([-4.0, -1.5])
    A_i = np.array([[1.0, 1.0], [1.0, -1.0], [0.0, -1.0]])
    d = np.array([3.0, 1.0, 0.0])
    U_star = np.array([2.0, 1.0])
    eta_star = np.array([1.25, 0.75, 0.0])

    # 检验五条 KKT 条件
    grad_star = H @ U_star + g
    assert np.allclose(grad_star + A_i.T @ eta_star, np.zeros(2), atol=1e-12)
    assert np.all(A_i @ U_star - d <= 1e-12)
    assert np.all(eta_star >= 0.0)
    assert np.allclose(eta_star * (A_i @ U_star - d), np.zeros(3), atol=1e-12)

    # LICQ 隔离方向: A_act v = [-1, 0]^T 仅激活第 1 条向域内微移，孤立验证 eta_1 > 0
    A_act = A_i[:2, :]
    assert np.linalg.matrix_rank(A_act) == 2
    v = np.linalg.solve(A_act, np.array([-1.0, 0.0]))
    assert np.isclose(float(A_i[0] @ v), -1.0, atol=1e-12)
    assert np.isclose(float(A_i[1] @ v), 0.0, atol=1e-12)
    assert np.all(A_i @ (U_star + 0.1 * v) - d <= 1e-12)  # 微小步长仍可行
    # 其余激活项 a2^T v = 0 严格消去，仅剩 grad^T v = -eta_1 (a1^T v) = eta_1 > 0
    assert np.isclose(float(grad_star @ v), float(-eta_star[0] * (A_i[0] @ v)), atol=1e-12)
    assert float(grad_star @ v) == eta_star[0] and eta_star[0] > 0.0

    # 2. 式 (7) 显式拉格朗日对偶函数验证算例 A / B / C 零对偶间隙 (< 1e-12)
    def dual_val(
        H_m: np.ndarray,
        g_v: np.ndarray,
        A_e: np.ndarray,
        b_v: np.ndarray,
        A_in: np.ndarray,
        d_v: np.ndarray,
        lam_v: np.ndarray,
        eta_v: np.ndarray,
    ) -> float:
        w = g_v + A_e.T @ lam_v + A_in.T @ eta_v
        return float(-0.5 * (w @ np.linalg.solve(H_m, w)) - b_v @ lam_v - d_v @ eta_v)

    def primal_val(H_m: np.ndarray, g_v: np.ndarray, U_v: np.ndarray) -> float:
        return float(0.5 * (U_v @ H_m @ U_v) + g_v @ U_v)

    # 算例 A: min x^2 + y^2 s.t. x + y = 2
    H_a = 2.0 * np.eye(2)
    g_a = np.zeros(2)
    Ae_a = np.array([[1.0, 1.0]])
    b_a = np.array([2.0])
    Ai_empty = np.zeros((0, 2))
    d_empty = np.zeros(0)
    U_a = np.array([1.0, 1.0])
    lam_a = np.array([-2.0])
    p_a = primal_val(H_a, g_a, U_a)
    d_a = dual_val(H_a, g_a, Ae_a, b_a, Ai_empty, d_empty, lam_a, np.zeros(0))
    assert np.isclose(p_a - d_a, 0.0, atol=1e-12)

    # 算例 B: min 0.5*(x-3)^2 s.t. x <= 2 (去常数项 4.5 与带常数项口径均严格零间隙)
    H_b = np.array([[1.0]])
    g_b = np.array([-3.0])
    Ae_b_empty = np.zeros((0, 1))
    b_b_empty = np.zeros(0)
    Ai_b = np.array([[1.0]])
    d_b = np.array([2.0])
    U_b = np.array([2.0])
    eta_b = np.array([1.0])
    p_b = primal_val(H_b, g_b, U_b)
    d_b_val = dual_val(H_b, g_b, Ae_b_empty, b_b_empty, Ai_b, d_b, np.zeros(0), eta_b)
    assert np.isclose(p_b - d_b_val, 0.0, atol=1e-12)
    assert np.isclose(p_b + 4.5, 0.5, atol=1e-12)

    # 算例 C: min 0.5*(x1^2+x2^2) - 3*x1 - 2*x2 s.t. x1+x2<=3, x1>=0, x2>=0
    H_c = np.eye(2)
    g_c = np.array([-3.0, -2.0])
    Ae_c_empty = np.zeros((0, 2))
    b_c_empty = np.zeros(0)
    Ai_c = np.array([[1.0, 1.0], [-1.0, 0.0], [0.0, -1.0]])
    d_c = np.array([3.0, 0.0, 0.0])
    U_c = np.array([2.0, 1.0])
    eta_c = np.array([1.0, 0.0, 0.0])
    p_c = primal_val(H_c, g_c, U_c)
    d_c_val = dual_val(H_c, g_c, Ae_c_empty, b_c_empty, Ai_c, d_c, np.zeros(0), eta_c)
    assert np.isclose(p_c, -5.5, atol=1e-12)
    assert np.isclose(p_c - d_c_val, 0.0, atol=1e-12)

    # 多激活算例也验证零对偶间隙
    p_licq = primal_val(H, g, U_star)
    d_licq = dual_val(H, g, Ae_c_empty, b_c_empty, A_i, d, np.zeros(0), eta_star)
    assert np.isclose(p_licq - d_licq, 0.0, atol=1e-12)

    # 3. 凸 QP 充分性恒等式验证:
    # J(U) - J(U*) = -eta^T (A_i U - d) + 0.5*(U - U*)^T H (U - U*) >= 0
    rng = np.random.default_rng(42)
    for _ in range(50):
        # 在可行域 (算例 C 与多激活 QP) 内随机采样可行点
        U_rand_c = rng.uniform(0.0, 1.5, size=2)
        if np.all(Ai_c @ U_rand_c <= d_c):
            lhs = primal_val(H_c, g_c, U_rand_c) - p_c
            rhs = float(-eta_c @ (Ai_c @ U_rand_c - d_c)) + 0.5 * float(
                (U_rand_c - U_c) @ H_c @ (U_rand_c - U_c)
            )
            assert np.isclose(lhs, rhs, atol=1e-12)
            assert lhs >= -1e-12

        U_rand_licq = np.array([rng.uniform(0.0, 1.5), rng.uniform(0.6, 1.2)])
        if np.all(A_i @ U_rand_licq <= d):
            lhs_l = primal_val(H, g, U_rand_licq) - p_licq
            rhs_l = float(-eta_star @ (A_i @ U_rand_licq - d)) + 0.5 * float(
                (U_rand_licq - U_star) @ H @ (U_rand_licq - U_star)
            )
            assert np.isclose(lhs_l, rhs_l, atol=1e-12)
            assert lhs_l >= -1e-12


def test_osqp_quasi_definite_kkt_ruiz_farkas() -> None:
    # 1. 准定 KKT 系统式 (6) 与直接正规方程等价性验证 (含半正定奇异 H)
    H = np.array([[2.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.5]])  # 半正定且秩亏
    g = np.array([-1.0, 0.5, -2.0])
    A_s = np.array(
        [
            [1.0, 1.0, 0.0],
            [0.0, 1.0, -1.0],
            [1.0, 0.0, 1.0],
            [0.5, -0.5, 1.0],
        ]
    )
    sigma = 1e-6
    rho = 0.5
    n, m = H.shape[0], A_s.shape[0]
    U_prev = np.array([0.4, -0.2, 0.7])
    z_prev = np.array([0.3, -0.5, 1.0, 0.2])
    lam_prev = np.array([0.1, -0.3, 0.4, -0.2])
    y_prev = lam_prev / rho

    kkt_qd = np.block([[H + sigma * np.eye(n), A_s.T], [A_s, -(1.0 / rho) * np.eye(m)]])
    rhs_qd = np.concatenate([sigma * U_prev - g, z_prev - (1.0 / rho) * lam_prev])
    sol_qd = np.linalg.solve(kkt_qd, rhs_qd)
    U_tilde_qd = sol_qd[:n]
    nu_qd = sol_qd[n:]
    z_tilde_from_nu = z_prev + (1.0 / rho) * (nu_qd - lam_prev)

    normal_mat = H + sigma * np.eye(n) + rho * (A_s.T @ A_s)
    normal_rhs = sigma * U_prev - g + rho * (A_s.T @ (z_prev - y_prev))
    U_tilde_norm = np.linalg.solve(normal_mat, normal_rhs)

    assert np.allclose(U_tilde_qd, U_tilde_norm, atol=1e-12)
    assert np.allclose(A_s @ U_tilde_qd, z_tilde_from_nu, atol=1e-12)

    # 2. 过松弛 ADMM (alpha = 1.6) 复算 §4 6 轮表并验证收敛至 [2.0, 2.0, 1.0]
    alpha = 1.6
    za, y = 0.0, 0.0
    over_hist = []
    for _ in range(6):
        x = (3.0 + za - y) / 2.0
        z_hat = alpha * x + (1.0 - alpha) * za
        za = min(z_hat + y, 2.0)
        y = y + z_hat - za
        r_pri = x - za
        over_hist.append((x, y, r_pri))

    expected_6 = [
        (1.50000, 0.40000, -0.50000),
        (2.30000, 0.88000, 0.30000),
        (2.06000, 0.97600, 0.06000),
        (2.01200, 0.99520, 0.01200),
        (2.00240, 0.99904, 0.00240),
        (2.00048, 0.99981, 0.00048),
    ]
    assert np.allclose(over_hist, expected_6, atol=1e-5)

    for _ in range(40):
        x = (3.0 + za - y) / 2.0
        z_hat = alpha * x + (1.0 - alpha) * za
        za = min(z_hat + y, 2.0)
        y = y + z_hat - za
    assert np.allclose([x, za, y], [2.0, 2.0, 1.0], atol=1e-9)

    # 3. 每步迭代严格验证近端耦合对偶残差恒等式:
    # H U^{j+1} + g + A_s^T lam_a^{j+1} = -rho A_s^T (z_a^{j+1} - z_a^j) - sigma (U^{j+1} - U^j)
    l_box = np.array([-0.5, -1.0, -2.0, -0.3])
    r_box = np.array([1.2, 0.8, 1.5, 0.9])
    sigma_reg = 0.05
    rho_reg = 1.2
    U_cur = np.zeros(n)
    z_cur = np.zeros(m)
    y_cur = np.zeros(m)
    kkt_sys = np.block(
        [[H + sigma_reg * np.eye(n), A_s.T], [A_s, -(1.0 / rho_reg) * np.eye(m)]]
    )
    for _ in range(15):
        lam_cur = rho_reg * y_cur
        rhs = np.concatenate([sigma_reg * U_cur - g, z_cur - (1.0 / rho_reg) * lam_cur])
        sol = np.linalg.solve(kkt_sys, rhs)
        U_nxt = sol[:n]
        z_nxt = np.clip(A_s @ U_nxt + y_cur, l_box, r_box)
        y_nxt = y_cur + (A_s @ U_nxt - z_nxt)
        lam_nxt = rho_reg * y_nxt

        lhs_dual = H @ U_nxt + g + A_s.T @ lam_nxt
        rhs_dual = -rho_reg * (A_s.T @ (z_nxt - z_cur)) - sigma_reg * (U_nxt - U_cur)
        assert np.allclose(lhs_dual, rhs_dual, atol=1e-12)
        U_cur, z_cur, y_cur = U_nxt, z_nxt, y_nxt

    # 3b. 过松弛 (alpha = 1.6) 与近端 sigma > 0 耦合时的逐轮对偶残差恒等式回归:
    # H U^{j+1} + g + A_s^T lam_a^{j+1} = -rho A_s^T(z_a^{j+1}-z_a^j) - rho(1-alpha) A_s^T(z_tilde^{j+1}-z_a^j) - sigma(U^{j+1}-U^j)
    alpha_or = 1.6
    U_or = np.zeros(n)
    z_or = np.zeros(m)
    lam_or = np.zeros(m)
    for _ in range(15):
        rhs_or = np.concatenate([sigma_reg * U_or - g, z_or - (1.0 / rho_reg) * lam_or])
        sol_or = np.linalg.solve(kkt_sys, rhs_or)
        U_or_nxt = sol_or[:n]
        z_tilde_nxt = A_s @ U_or_nxt
        z_hat_nxt = alpha_or * z_tilde_nxt + (1.0 - alpha_or) * z_or
        z_or_nxt = np.clip(z_hat_nxt + (1.0 / rho_reg) * lam_or, l_box, r_box)
        lam_or_nxt = lam_or + rho_reg * (z_hat_nxt - z_or_nxt)

        lhs_or = H @ U_or_nxt + g + A_s.T @ lam_or_nxt
        rhs_or_dual = (
            -rho_reg * (A_s.T @ (z_or_nxt - z_or))
            - rho_reg * (1.0 - alpha_or) * (A_s.T @ (z_tilde_nxt - z_or))
            - sigma_reg * (U_or_nxt - U_or)
        )
        assert np.allclose(lhs_or, rhs_or_dual, atol=1e-12)
        U_or, z_or, lam_or = U_or_nxt, z_or_nxt, lam_or_nxt

    # 4. Ruiz 对角平衡化 kappa(S H S) = 1 与不可行盒式 QP 的 Farkas 原始不可行证书验证
    H_ill = np.diag([1e4, 1e-2])
    assert np.isclose(np.linalg.cond(H_ill), 1e6, rtol=1e-12)
    S_ruiz = np.diag(1.0 / np.sqrt(np.max(np.abs(H_ill), axis=1)))
    H_scaled = S_ruiz @ H_ill @ S_ruiz
    assert np.allclose(H_scaled, np.eye(2), atol=1e-12)
    assert np.isclose(np.linalg.cond(H_scaled), 1.0, atol=1e-12)

    # 不可行盒式 QP: U1 + U2 <= 1 且 U1 >= 2, U2 >= 2 (可行域为空)
    H_inf = np.eye(2)
    g_inf = np.zeros(2)
    A_inf = np.array([[1.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    l_inf = np.array([-10.0, 2.0, 2.0])
    r_inf = np.array([1.0, 10.0, 10.0])
    rho_inf = 1.0
    mat_inf = H_inf + rho_inf * (A_inf.T @ A_inf)
    z_inf = np.zeros(3)
    y_inf = np.zeros(3)
    delta_y = np.zeros(3)
    for _ in range(80):
        U_inf = np.linalg.solve(mat_inf, -g_inf + rho_inf * (A_inf.T @ (z_inf - y_inf)))
        z_inf = np.clip(A_inf @ U_inf + y_inf, l_inf, r_inf)
        y_nxt_inf = y_inf + (A_inf @ U_inf - z_inf)
        delta_y = y_nxt_inf - y_inf
        y_inf = y_nxt_inf

    # Farkas 原始不可行证书: A_s^T delta_y == 0 且 r^T [delta_y]_+ + l^T [delta_y]_- < 0
    assert np.linalg.norm(A_inf.T @ delta_y, ord=np.inf) < 1e-9
    farkas_val = float(
        r_inf @ np.maximum(delta_y, 0.0) + l_inf @ np.minimum(delta_y, 0.0)
    )
    assert farkas_val < -0.5

