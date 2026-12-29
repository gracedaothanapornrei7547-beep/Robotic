"""第七批（七、机器人学习与强化学习）核心算法、梯度路径与数值手算单元测试。"""

from __future__ import annotations

import math
import numpy as np
from scipy.integrate import quad


# ---------------------------------------------------------------------------
# 1. TD 误差与 GAE 边界双开关 (b_t, c_t)
# ---------------------------------------------------------------------------
def _compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    next_values: np.ndarray,
    bootstrap_mask: np.ndarray,
    continue_mask: np.ndarray,
    gamma: float = 0.99,
    lam: float = 0.95,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """按附录 B 双开关 (b_t, c_t) 计算 TD 误差、原始 GAE 与 Critic 回报目标。"""
    n = len(rewards)
    deltas = rewards + gamma * bootstrap_mask * next_values - values
    adv = np.zeros(n)
    gae = 0.0
    for t in reversed(range(n)):
        gae = deltas[t] + gamma * lam * continue_mask[t] * gae
        adv[t] = gae
    ret_target = adv + values
    return deltas, adv, ret_target


def test_td_error_and_gae_boundary_switches() -> None:
    # 第 1.4 节单步 TD 手算例: V_old(x_t)=50, r=-2, V_old(x_{t+1})=60, gamma=0.9 => delta=+2
    delta_1 = -2.0 + 0.9 * 60.0 - 50.0
    assert math.isclose(delta_1, 2.0, abs_tol=1e-12)

    # 3 步轨迹比较真终止 vs 外加时间截断
    r = np.array([1.0, 1.0, 2.0])
    v = np.array([10.0, 11.0, 12.0])
    v_next = np.array([11.0, 12.0, 20.0])  # t=2 时最后重置前状态估计为 20.0
    gamma, lam = 0.9, 0.8

    # 情况 A：第 2 步真摔倒终止 (b_2=0, c_2=0)
    d_term, a_term, ret_term = _compute_gae(
        r, v, v_next, np.array([1.0, 1.0, 0.0]), np.array([1.0, 1.0, 0.0]), gamma, lam
    )
    assert math.isclose(d_term[2], 2.0 - 12.0, abs_tol=1e-12)
    assert math.isclose(a_term[2], -10.0, abs_tol=1e-12)
    assert math.isclose(ret_term[2], 2.0, abs_tol=1e-12)

    # 情况 B：外加时间上限截断 (b_2=1 bootstrap 下一估值, 但 c_2=0 不跨回合接力)
    d_trunc, a_trunc, ret_trunc = _compute_gae(
        r, v, v_next, np.array([1.0, 1.0, 1.0]), np.array([1.0, 1.0, 0.0]), gamma, lam
    )
    assert math.isclose(d_trunc[2], 2.0 + 0.9 * 20.0 - 12.0, abs_tol=1e-12)
    assert math.isclose(d_trunc[2], 8.0, abs_tol=1e-12)
    # 回看 t=1 时，c_1=1 正常传递 t=2 截断优势，未污染其他回合
    assert math.isclose(a_trunc[1], d_trunc[1] + gamma * lam * a_trunc[2], abs_tol=1e-12)
    assert np.allclose(ret_trunc, a_trunc + v)


# ---------------------------------------------------------------------------
# 2. PPO-Clip 目标截断与零梯度平台
# ---------------------------------------------------------------------------
def _ppo_actor_loss_scalar(rho: float, adv: float, eps: float = 0.2) -> float:
    rho_c = min(max(rho, 1.0 - eps), 1.0 + eps)
    return -min(rho * adv, rho_c * adv)


def test_ppo_clip_surrogate_and_zero_gradient_plateau() -> None:
    eps = 0.2
    # 正优势 A=+1.0：rho 从 1.0->1.2 目标减小(收益增), 超出 1.2 后完全变平
    assert math.isclose(_ppo_actor_loss_scalar(1.0, 1.0, eps), -1.0)
    assert math.isclose(_ppo_actor_loss_scalar(1.2, 1.0, eps), -1.2)
    assert math.isclose(_ppo_actor_loss_scalar(2.0, 1.0, eps), -1.2)
    assert math.isclose(_ppo_actor_loss_scalar(0.6, 1.0, eps), -0.6)  # 低于 0.8 时仍拉回

    # 负优势 A=-1.0：rho 减小(<1) 降低动作倾向，低于 1-eps=0.8 后进入平顶不再激励继续拉低
    assert math.isclose(_ppo_actor_loss_scalar(1.0, -1.0, eps), 1.0)
    assert math.isclose(_ppo_actor_loss_scalar(0.8, -1.0, eps), 0.8)
    assert math.isclose(_ppo_actor_loss_scalar(0.4, -1.0, eps), 0.8)
    assert math.isclose(_ppo_actor_loss_scalar(1.4, -1.0, eps), 1.4)


def test_ppo_k3_kl_and_gaussian_closed_form() -> None:
    """验证 PPO算法原理与更新.md §4.2 单样本数值例、得分函数零均值与 k3 KL 无偏性。"""
    def gauss_log_prob(a: float, mu: float, std: float) -> float:
        return -0.5 * (((a - mu) / std) ** 2 + 2.0 * math.log(std) + math.log(2.0 * math.pi))

    # 1. §4.2 单样本全链路数值例
    a_t, mu_old, std = 0.8, 0.0, 1.0
    mu_1, mu_2 = 0.275, 0.50
    v_val, ret_val, adv_val, eps, c_v, c_h = 1.6, 2.0, 1.0, 0.2, 0.5, 0.01

    lp_old = gauss_log_prob(a_t, mu_old, std)
    assert math.isclose(lp_old, -1.2389, abs_tol=1e-4)
    assert math.isclose(math.exp(lp_old), 0.2897, abs_tol=1e-4)

    lp_1 = gauss_log_prob(a_t, mu_1, std)
    rho_1 = math.exp(lp_1 - lp_old)
    l_actor_1 = _ppo_actor_loss_scalar(rho_1, adv_val, eps)
    l_v = (v_val - ret_val) ** 2
    entropy_val = 0.5 * (1.0 + math.log(2.0 * math.pi * (std**2)))
    l_rl_1 = l_actor_1 + c_v * l_v - c_h * entropy_val
    d_l_actor_d_mu_1 = -rho_1 * adv_val * (a_t - mu_1) / (std**2)
    k3_1 = (rho_1 - 1.0) - (lp_1 - lp_old)

    assert math.isclose(lp_1, -1.0568, abs_tol=1e-4)
    assert math.isclose(rho_1, 1.1998, abs_tol=1e-4)
    assert math.isclose(l_actor_1, -1.1998, abs_tol=1e-4)
    assert math.isclose(l_v, 0.1600, abs_tol=1e-12)
    assert math.isclose(entropy_val, 1.4189, abs_tol=1e-4)
    assert math.isclose(l_rl_1, -1.1340, abs_tol=1e-4)
    assert math.isclose(d_l_actor_d_mu_1, -0.6299, abs_tol=1e-4)
    assert math.isclose(k3_1, 0.0177, abs_tol=1e-4)

    # 有限差分核对 dL_actor/dmu 在 mu_1 处与平台区 mu_2 处
    h_fd = 1e-6
    d_fd_1 = (
        _ppo_actor_loss_scalar(math.exp(gauss_log_prob(a_t, mu_1 + h_fd, std) - lp_old), adv_val, eps)
        - _ppo_actor_loss_scalar(math.exp(gauss_log_prob(a_t, mu_1 - h_fd, std) - lp_old), adv_val, eps)
    ) / (2.0 * h_fd)
    assert math.isclose(d_fd_1, d_l_actor_d_mu_1, abs_tol=1e-7)

    lp_2 = gauss_log_prob(a_t, mu_2, std)
    rho_2 = math.exp(lp_2 - lp_old)
    l_actor_2 = _ppo_actor_loss_scalar(rho_2, adv_val, eps)
    k3_2 = (rho_2 - 1.0) - (lp_2 - lp_old)
    d_fd_2 = (
        _ppo_actor_loss_scalar(math.exp(gauss_log_prob(a_t, mu_2 + h_fd, std) - lp_old), adv_val, eps)
        - _ppo_actor_loss_scalar(math.exp(gauss_log_prob(a_t, mu_2 - h_fd, std) - lp_old), adv_val, eps)
    ) / (2.0 * h_fd)
    assert math.isclose(lp_2, -0.9639, abs_tol=1e-4)
    assert math.isclose(rho_2, 1.3165, abs_tol=1e-4)
    assert math.isclose(l_actor_2, -1.2000, abs_tol=1e-12)
    assert math.isclose(d_fd_2, 0.0, abs_tol=1e-12)
    assert math.isclose(k3_2, 0.0415, abs_tol=1e-4)

    # 2. k3(rho) = (rho - 1) - log(rho) >= 0 恒非负性
    for rho_val in np.logspace(-3.0, 2.0, 50):
        assert (float(rho_val) - 1.0) - math.log(float(rho_val)) >= -1e-15

    # 3. 1D 高斯得分函数零均值 E[d/dmu log pi(a)] = 0 与 E_{pi_old}[k3] = D_KL(pi_old || pi_theta)
    for m_old, s_old, m_new, s_new in (
        (0.0, 1.0, 0.4, 1.3),
        (-0.5, 0.8, 0.3, 1.5),
        (1.2, 1.1, 0.9, 0.7),
    ):
        score_mean, _ = quad(
            lambda a: (1.0 / (math.sqrt(2.0 * math.pi) * s_new))
            * math.exp(-0.5 * ((a - m_new) / s_new) ** 2)
            * ((a - m_new) / (s_new**2)),
            m_new - 15.0 * s_new,
            m_new + 15.0 * s_new,
        )
        assert math.isclose(score_mean, 0.0, abs_tol=1e-12)

        kl_exact = math.log(s_new / s_old) + (s_old**2 + (m_old - m_new) ** 2) / (2.0 * (s_new**2)) - 0.5
        k3_exp, _ = quad(
            lambda a: (1.0 / (math.sqrt(2.0 * math.pi) * s_old))
            * math.exp(-0.5 * ((a - m_old) / s_old) ** 2)
            * (
                (math.exp(gauss_log_prob(a, m_new, s_new) - gauss_log_prob(a, m_old, s_old)) - 1.0)
                - (gauss_log_prob(a, m_new, s_new) - gauss_log_prob(a, m_old, s_old))
            ),
            m_old - 15.0 * s_old,
            m_old + 15.0 * s_old,
        )
        assert math.isclose(k3_exp, kl_exact, abs_tol=1e-10)


# ---------------------------------------------------------------------------
# 3. 位置型四足 PD 控制链 + HiMLoco Sinkhorn 双向原型交叉熵
# ---------------------------------------------------------------------------
def _sinkhorn(logits: np.ndarray, temp: float = 0.1, n_iters: int = 5) -> np.ndarray:
    """简化 SwAV Sinkhorn 软均衡分配矩阵 Q (shape: B x K, 每行和为 1)。"""
    B, K = logits.shape
    Q = np.exp((logits - np.max(logits)) / temp).T  # K x B
    Q /= np.sum(Q)
    for _ in range(n_iters):
        Q /= np.sum(Q, axis=1, keepdims=True)
        Q /= K
        Q /= np.sum(Q, axis=0, keepdims=True)
        Q /= B
    Q *= B
    return Q.T  # 每行(样本)之和为 1


def test_pd_position_torque_and_him_swav_loss() -> None:
    # 12 维动作到 PD 力矩
    q_default = np.tile([0.0, 0.8, -1.5], 4)
    q = q_default.copy()
    qd = np.zeros(12)
    alpha = 0.25
    kp, kd = 20.0, 0.5
    # 零动作严格输出默认站姿且静平衡零误差力矩为零
    a_zero = np.zeros(12)
    q_des_0 = q_default + alpha * a_zero
    assert np.allclose(q_des_0, q_default)
    assert np.allclose(kp * (q_des_0 - q) - kd * qd, 0.0)

    a_step = np.ones(12) * 0.4
    tau = kp * (q_default + alpha * a_step - q) - kd * (np.ones(12) * 2.0)
    assert np.allclose(tau, 20.0 * 0.1 - 1.0)

    # Sinkhorn + 双向原型损失 L_swap = -0.5 * mean(Q_s log P_n + Q_n log P_s)
    rng = np.random.default_rng(11)
    B, K = 32, 8
    logits_s = rng.normal(0.0, 0.5, size=(B, K))
    logits_n_aligned = logits_s + rng.normal(0.0, 0.02, size=(B, K))
    logits_n_random = rng.normal(0.0, 0.5, size=(B, K))

    def softmax(x: np.ndarray) -> np.ndarray:
        e = np.exp(x - np.max(x, axis=1, keepdims=True))
        return e / np.sum(e, axis=1, keepdims=True)

    def swap_loss(ls: np.ndarray, ln: np.ndarray) -> float:
        Qs = _sinkhorn(ls, temp=0.1, n_iters=6)
        Qn = _sinkhorn(ln, temp=0.1, n_iters=6)
        assert np.allclose(np.sum(Qs, axis=1), 1.0, atol=1e-4)
        Ps = np.clip(softmax(ls / 0.1), 1e-12, 1.0)
        Pn = np.clip(softmax(ln / 0.1), 1e-12, 1.0)
        return float(-0.5 * np.mean(Qs * np.log(Pn) + Qn * np.log(Ps)))

    loss_aligned = swap_loss(logits_s, logits_n_aligned)
    loss_random = swap_loss(logits_s, logits_n_random)
    assert loss_aligned < loss_random


# ---------------------------------------------------------------------------
# 4. MoE 软融合与两种负载均衡公式 L_B = K^2 L_A + 1 恒等验证
# ---------------------------------------------------------------------------
def test_moe_soft_fusion_and_load_balance_identity() -> None:
    K = 8
    # 软融合权重示例 [0.6, 0.3, 0.08, 0.02, 0...]
    w = np.array([0.6, 0.3, 0.08, 0.02, 0.0, 0.0, 0.0, 0.0])
    assert math.isclose(np.sum(w), 1.0)
    rng = np.random.default_rng(42)
    experts = rng.normal(size=(K, 32))
    z_raw = w @ experts
    z_S = z_raw / np.linalg.norm(z_raw)
    assert math.isclose(np.linalg.norm(z_S), 1.0, abs_tol=1e-12)

    # 随机 5 组批次门控平均权重检验代数恒等式 L_B = K^2 * L_A + 1
    for _ in range(5):
        logits = rng.normal(scale=1.5, size=(64, K))
        probs = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        probs /= np.sum(probs, axis=1, keepdims=True)
        w_bar = np.mean(probs, axis=0)
        L_A = float(np.mean((w_bar - 1.0 / K) ** 2))
        L_B = float(K * np.sum(w_bar**2))
        assert math.isclose(L_B, (K**2) * L_A + 1.0, abs_tol=1e-12)

        # 验证偏导数尺度严格相差 K^2 = 64 倍
        grad_A = (2.0 / K) * (w_bar - 1.0 / K)
        grad_B = 2.0 * K * w_bar
        # 注意 sum w_bar = 1 加上单纯形切空间投影后梯度比例严格 = K^2 = 64
        proj_A = grad_A - np.mean(grad_A)
        proj_B = grad_B - np.mean(grad_B)
        assert np.allclose(proj_B, (K**2) * proj_A, atol=1e-12)

    # 完全均衡时 L_A = 0, L_B = 1
    w_uni = np.full(K, 1.0 / K)
    assert math.isclose(float(np.mean((w_uni - 1.0 / K) ** 2)), 0.0, abs_tol=1e-15)
    assert math.isclose(float(K * np.sum(w_uni**2)), 1.0, abs_tol=1e-15)


# ---------------------------------------------------------------------------
# 5. DreamWaQ 重参数化反向传播手算、对角高斯 KL 与 AdaBoot
# ---------------------------------------------------------------------------
def test_dreamwaq_reparam_backprop_kl_and_adaboot() -> None:
    # 第 7.5 节手算教学算例
    mu, sigma, eps = 1.0, 0.5, 0.2
    w, y = 2.0, 3.0
    z = mu + sigma * eps
    y_hat = w * z
    L = (y_hat - y) ** 2
    assert math.isclose(z, 1.1, abs_tol=1e-12)
    assert math.isclose(y_hat, 2.2, abs_tol=1e-12)
    assert math.isclose(L, 0.64, abs_tol=1e-12)

    dL_dyhat = 2.0 * (y_hat - y)
    dL_dw = dL_dyhat * z
    dL_dz = dL_dyhat * w
    dL_dmu = dL_dz
    dL_dsigma = dL_dz * eps
    ell = math.log(sigma**2)
    dL_dell = 0.5 * dL_dz * sigma * eps
    w_new = w - 0.01 * dL_dw

    assert math.isclose(dL_dyhat, -1.6, abs_tol=1e-12)
    assert math.isclose(dL_dw, -1.76, abs_tol=1e-12)
    assert math.isclose(dL_dz, -3.2, abs_tol=1e-12)
    assert math.isclose(dL_dmu, -3.2, abs_tol=1e-12)
    assert math.isclose(dL_dsigma, -0.64, abs_tol=1e-12)
    assert math.isclose(dL_dell, -0.16, abs_tol=1e-12)
    assert math.isclose(w_new, 2.0176, abs_tol=1e-12)

    # 有限差分核对重参数化梯度
    h = 1e-6
    def fwd(m: float, s: float, w_v: float) -> float:
        return (w_v * (m + s * eps) - y) ** 2

    assert math.isclose((fwd(mu + h, sigma, w) - fwd(mu - h, sigma, w)) / (2 * h), dL_dmu, rel_tol=1e-7)
    assert math.isclose((fwd(mu, sigma + h, w) - fwd(mu, sigma - h, w)) / (2 * h), dL_dsigma, rel_tol=1e-7)
    assert math.isclose((fwd(mu, math.exp(0.5 * (ell + h)), w) - fwd(mu, math.exp(0.5 * (ell - h)), w)) / (2 * h), dL_dell, rel_tol=1e-7)
    assert math.isclose((fwd(mu, sigma, w + h) - fwd(mu, sigma, w - h)) / (2 * h), dL_dw, rel_tol=1e-7)

    # 对角高斯 KL
    def kl_std_normal(m: float, s: float) -> float:
        return 0.5 * (m**2 + s**2 - math.log(s**2) - 1.0)

    assert math.isclose(kl_std_normal(0.0, 1.0), 0.0, abs_tol=1e-15)
    assert kl_std_normal(1.0, 0.5) > 0.8

    # AdaBoot p_boot = 1 - tanh(CV)
    p_low_cv = 1.0 - math.tanh(0.1)
    p_high_cv = 1.0 - math.tanh(1.0)
    assert math.isclose(p_low_cv, 0.9003320053750443, abs_tol=1e-6)
    assert math.isclose(p_high_cv, 0.23840584404423515, abs_tol=1e-6)
    assert p_low_cv > p_high_cv


# ---------------------------------------------------------------------------
# 6. DreamWaQ++ HEM SE(3) 对齐、PointNet tanh 置信滤波与自适应 beta
# ---------------------------------------------------------------------------
def test_dreamwaq_pp_hem_filter_and_contrastive_beta() -> None:
    # HEM SE(3) 包含旋转+平移（区分单纯仅做平移的误差）
    ang = math.radians(30.0)
    R_delta = np.array([[math.cos(ang), -math.sin(ang), 0.0], [math.sin(ang), math.cos(ang), 0.0], [0.0, 0.0, 1.0]])
    t_delta = np.array([0.2, 0.0, 0.0])
    p_prev = np.array([1.0, 0.5, -0.2])
    p_aligned_se3 = R_delta @ p_prev + t_delta
    p_pure_trans = p_prev + t_delta
    assert np.linalg.norm(p_aligned_se3 - p_pure_trans) > 0.4

    # PointNet 置信过滤 C(P) = psi * (1 - tanh(sigma))
    psi = np.array([2.0, 2.0])
    sig = np.array([0.0, 2.0])  # 低方差可靠点 vs 高波动点
    C = psi * (1.0 - np.tanh(sig))
    assert math.isclose(C[0], 2.0, abs_tol=1e-12)
    assert math.isclose(C[1], 2.0 * (1.0 - math.tanh(2.0)), abs_tol=1e-12)
    assert C[1] < 0.08 < C[0]

    # 自适应 beta: 重建差太大 (L_rec > tau_rec) -> beta 下降放开表示空间; 反之上调正则
    beta, eta_b, tau_rec = 0.05, 0.5, 0.10
    beta_high_err = float(np.clip(beta * math.exp(eta_b * (tau_rec - 0.50)), 1e-4, 1.0))
    beta_low_err = float(np.clip(beta * math.exp(eta_b * (tau_rec - 0.02)), 1e-4, 1.0))
    assert beta_high_err < beta < beta_low_err


# ---------------------------------------------------------------------------
# 7. AMP LSGAN 风格奖励与指数奖励区分度分析
# ---------------------------------------------------------------------------
def test_amp_lsgan_reward_blend_and_exp_tracking_snr() -> None:
    def style_reward(d: float) -> float:
        return max(0.0, 1.0 - 0.25 * ((d - 1.0) ** 2))

    # 原论文表算例: d=+1 -> 1.0, d=0 -> 0.75, d=-1 -> 0.0, d=3 -> 0.0 (非负输出)
    assert math.isclose(style_reward(1.0), 1.0)
    assert math.isclose(style_reward(0.0), 0.75)
    assert math.isclose(style_reward(-1.0), 0.0)
    assert math.isclose(style_reward(-2.5), 0.0)

    # 总奖励对比：僵硬高任务分(0.9, 0.2) vs 自然协调(0.85, 0.9)
    r_stiff = 0.5 * 0.9 + 0.5 * 0.2
    r_nat = 0.5 * 0.85 + 0.5 * 0.9
    assert math.isclose(r_stiff, 0.55)
    assert math.isclose(r_nat, 0.875)
    assert r_nat > r_stiff

    # 指数跟踪奖励在高误差区极平坦（信噪差弱，而非可微反传穿环境梯度）
    sigma_v = 0.05
    r_close_a = math.exp(-(0.1**2) / sigma_v)
    r_close_b = math.exp(-(0.2**2) / sigma_v)
    r_far_a = math.exp(-(1.0**2) / sigma_v)
    r_far_b = math.exp(-(1.1**2) / sigma_v)
    assert (r_close_a - r_close_b) > 0.35
    assert abs(r_far_a - r_far_b) < 1e-8


# ---------------------------------------------------------------------------
# 8. 行为克隆 MSE 多峰均值坍缩 vs DDPM 反向去噪分叉与 ACT 时间集成
# ---------------------------------------------------------------------------
def test_multimodal_mse_averaging_vs_ddpm_denoising_and_act_ensemble() -> None:
    rng = np.random.default_rng(2026)

    # 双峰专家动作分布: 50% 左绕行 a=-1.0 + eps, 50% 右绕行 a=+1.0 + eps
    n_samples = 4000
    modes = rng.choice([-1.0, 1.0], size=n_samples)
    actions = modes + rng.normal(0.0, 0.1, size=n_samples)

    # MSE 最优恒定预测 = 条件期望 E[a|o] ≈ 0.0，恰好落入中央碰撞区 [-0.35, 0.35]
    a_mse = float(np.mean(actions))
    assert abs(a_mse) < 0.05
    assert abs(a_mse) < 0.35  # 落入障碍碰撞禁区

    # 验证 DDPM 前向加噪方差守恒: Var(a_k) = abar_k * Var(a_0) + (1 - abar_k)
    K_steps = 40
    betas = np.linspace(0.015, 0.16, K_steps)
    alphas = 1.0 - betas
    abar = np.cumprod(alphas)
    a0_bimodal = rng.choice([-1.0, 1.0], size=2000)
    k_mid = 15
    noise = rng.normal(0.0, 1.0, size=2000)
    ak = math.sqrt(abar[k_mid]) * a0_bimodal + math.sqrt(1.0 - abar[k_mid]) * noise
    # Var(a0) = 1.0 -> Var(ak) 理论上恒等于 abar[k] * 1 + (1 - abar[k]) = 1.0
    assert math.isclose(float(np.var(ak)), 1.0, abs_tol=0.12)

    # 使用双峰专家精确后验得分函数 (E[a0|a_k] = tanh(a_k * sqrt(abar) / (1 - abar))) 执行 DDIM 反向去噪
    def ddim_denoise(a_init: float) -> float:
        a = a_init
        for idx in range(K_steps - 1, -1, -1):
            ab_t = float(abar[idx])
            ab_prev = float(abar[idx - 1]) if idx > 0 else 1.0
            m = math.sqrt(ab_t)
            v = max(1.0 - ab_t, 1e-6)
            x0_hat = math.tanh((a * m) / v)
            eps_hat = (a - m * x0_hat) / math.sqrt(v)
            a = math.sqrt(ab_prev) * x0_hat + math.sqrt(max(1.0 - ab_prev, 1e-8)) * eps_hat
        return a

    # 从对称初始噪声采样去噪，均收敛至 +1 或 -1 合法模态，避开 [-0.35, 0.35] 无效中区
    inits = [-1.5, -0.7, -0.2, 0.2, 0.7, 1.5]
    finals = [ddim_denoise(v0) for v0 in inits]
    assert all(abs(abs(vf) - 1.0) < 0.02 for vf in finals)
    assert finals[2] < -0.98 and finals[3] > 0.98

    # ACT 指数时间集成权重归一化与抖动方差衰减
    m_decay = 0.01
    k_hist = 4
    raw_w = np.array([math.exp(-m_decay * i) for i in range(k_hist)])
    w = raw_w / np.sum(raw_w)
    assert math.isclose(float(np.sum(w)), 1.0, abs_tol=1e-12)
    # 独立预测方差 sigma^2 经时间集成后方差严格缩小为 sum(w_i^2) * sigma^2 < 0.3 * sigma^2
    var_ratio = float(np.sum(w**2))
    assert var_ratio < 0.30

