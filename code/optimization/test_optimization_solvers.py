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

