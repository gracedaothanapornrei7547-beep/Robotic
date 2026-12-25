# PPO 算法原理与裁剪更新

!!! abstract "本章定位"
    **学这一章到底干什么**：上一章已经帮我们给每一步试错动作算出了原始优势 $\widehat A_t^{\mathrm{raw}}$ 和价值回归目标 $\widehat R_t$，但真正落地更新神经网络时，立刻面临两个核心障碍——物理碰撞仿真器本身不可微，无法直接对环境求导；且大规模并行采样代价高昂，单步更新后丢弃样本效率太低，连跑多轮又极易拉崩策略。本章聚焦解决 **PPO 如何绕开不可微物理引擎求导，并在安全信赖域内多轮复用同一批采样数据**。
    **全章推进主线**：
    1. 先把网络拆成 Actor + $V$-Critic，把无梯度采样与重前向更新彻底解耦。
    2. 用策略梯度定理证明“物理转移概率导数严格归零”，打通策略网络的反向传播。
    3. 依次引入概率密度比 $\rho_t(\theta)$、PPO-Clip 裁剪与 $k_3$ KL 监控，实现安全多轮复用。
    4. 拼出完整复合损失、对角高斯闭式熵与单样本手算验算，落到标准 `Iteration / Epoch` 训练循环。
    **前置知识**：[MDP、Bellman 方程与 GAE 优势估计](../1.强化学习基础/MDP与Bellman与GAE.md)

## 1. 为什么拆成“双闭环”与“Actor + V-Critic”架构

上一章已经通过 GAE 为每一步动作算出了评价信号 $\widehat A_t^{\mathrm{raw}}$ 与 $\widehat R_t$。但在把它们真正喂给优化器之前，必须先解决两个架构级问题：**网络该怎么分工？数据采集与梯度更新为什么不能混在同一张计算图里？**

### 1.1 为什么用 Actor + V-Critic（而不是只学 Q 函数）

在 12 自由度连续关节控制中，动作空间是 $\mathbb{R}^{12}$ 的连续向量，无法像离散游戏那样遍历所有动作去求 $\arg\max_a Q(s, a)$。因此 PPO 将决策与评价解耦为两个职责独立的网络：

1. **Actor $\pi_\theta(\cdot \mid u_t)$（负责直接输出控制动作分布）**：接收策略允许使用的输入 $u_t$（例如本体观测 $o_t$ 或历史编码特征），在连续控制中输出对角高斯分布 $\mathcal{N}\big(\mu_\theta(u_t),\; \operatorname{diag}(\sigma^2)\big)$——均值 $\mu_\theta$ 代表当前首选关节偏移量，标准差 $\sigma$ 控制探索摆幅。训练期按分布随机采样以探索更好步态，真机部署期通常直接输出均值动作。
2. **$V$-Critic $V_\phi(x_t)$（负责给当前局面估基准分）**：仅在训练阶段运行，基于训练期能访问的丰富状态 $x_t$（可包含特权真值）预测期望累计回报。它要干的事情只有两件：给 GAE 提供自举估值 $V_{\mathrm{old}}$，并作为基线压低策略梯度方差。**状态价值 Critic 从不给单个候选动作打分，也不输出任何关节目标角或力矩指令，真机部署时彻底剥离**。

### 1.2 为什么要把采样闭环与参数更新闭环彻底隔离

并行 GPU 仿真一次要推进数千个环境几十步，如果边采样边保留 PyTorch 计算图，显存会瞬间爆炸；更关键的是，采样阶段只需要收集环境交互事实，真正更新参数时 $\theta$ 会在多个 Mini-Batch 里连续变化，旧采样阶段保存的特征早已脱离最新参数。因此工程上必须先跑一条**无梯度 Rollout 采样链**把经验固化进缓存，再在更新阶段用最新参数重前向建图：

```mermaid
flowchart TD
    O["当前策略输入 u_t"] --> A["Actor 输出动作均值与标准差"]
    A --> S["按分布采样执行动作 a_t"]
    S --> PD["关节位置目标与 PD 力矩"]
    PD --> ENV["物理机器人与地面交互"]
    ENV --> R["奖励 r_t 与下一观测及 done"]
    R --> BUF["写入 Rollout 采样缓存 (no_grad)"]
    A -->|"记录旧 log-prob"| BUF
    X["训练期 Critic 输入 x_t"] --> C["Critic 预测 V_old"]
    C --> BUF
```

## 2. 物理环境不可微怎么办：策略梯度定理

把采样和更新拆开后，立刻撞上强化学习最核心的数学难题：**MuJoCo / Isaac Lab 物理引擎里充满刚体碰撞、摩擦切换与关节硬限位，状态转移过程本质上不可微，根本无法直接求 $\frac{\partial s_{t+1}}{\partial \theta}$，那神经网络参数 $\theta$ 究竟靠什么反向传播？**

为了彻底绕开对物理引擎求导，模型无关强化学习引入了**策略梯度定理（Policy Gradient Theorem / 对数概率梯度技巧）**。它的核心思路不再去追问“改一点 $\theta$ 会把下一拍物理位置推歪几毫米”，而是退一步问：“既然某条动作已经试出来了且结果比平均好（$\widehat A_t > 0$），我只要顺着策略网络自身的可微路径，提高以后再遇到同类状态时输出该动作的概率密度不就行了吗？”

### 2.1 策略梯度定理完整推导（环境导数如何严格归零）

设一条完整交互轨迹为 $\tau = (s_0, a_0, r_0, \ldots, s_T)$。由马尔可夫性，轨迹在策略参数 $\theta$ 下的联合概率密度等于初始分布、策略分布与物理环境转移概率的连乘积：

$$
P(\tau \mid \theta) = \rho_0(s_0) \prod_{t=0}^{T-1} \pi_\theta(a_t \mid s_t)\, P(s_{t+1} \mid s_t, a_t)
$$

优化目标是最大化期望轨迹回报 $J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}[R(\tau)] = \int R(\tau) P(\tau \mid \theta)\,d\tau$。对 $\theta$ 求梯度，依次将梯度移入积分内、代入对数导数恒等式 $\nabla_\theta P(\tau \mid \theta) = P(\tau \mid \theta)\nabla_\theta \log P(\tau \mid \theta)$ 并写回期望形式：

$$
\begin{aligned}
\nabla_\theta J(\theta) &= \int R(\tau)\,\nabla_\theta P(\tau \mid \theta)\,d\tau \\
&= \int R(\tau)\,P(\tau \mid \theta)\,\nabla_\theta \log P(\tau \mid \theta)\,d\tau \\
&= \mathbb{E}_{\tau \sim \pi_\theta}\!\big[R(\tau)\,\nabla_\theta \log P(\tau \mid \theta)\big]
\end{aligned}
$$

对联合概率取对数，连乘立刻化为三项连加：

$$
\log P(\tau \mid \theta) = \log \rho_0(s_0) + \sum_{t=0}^{T-1} \log \pi_\theta(a_t \mid s_t) + \sum_{t=0}^{T-1} \log P(s_{t+1} \mid s_t, a_t)
$$

对上式逐项求 $\nabla_\theta$ 时，初始分布 $\rho_0(s_0)$ 与不可微物理转移概率 $P(s_{t+1} \mid s_t, a_t)$ 都不显含网络参数 $\theta$，因此**环境转移概率的导数严格归零**：

$$
\begin{aligned}
\nabla_\theta \log P(\tau \mid \theta) &= \underbrace{\nabla_\theta \log \rho_0(s_0)}_{=\,0} + \sum_{t=0}^{T-1} \nabla_\theta \log \pi_\theta(a_t \mid s_t) + \sum_{t=0}^{T-1} \underbrace{\nabla_\theta \log P(s_{t+1} \mid s_t, a_t)}_{=\,0} \\
&= \sum_{t=0}^{T-1} \nabla_\theta \log \pi_\theta(a_t \mid s_t)
\end{aligned}
$$

接下来还有两个降方差的关键化简：

**化简 1｜为什么可以剔除 $t$ 之前的历史奖励（因果律）**：当前动作 $a_t$ 无法改变已经发生的历史奖励 $r_{t'}\;(t' < t)$。给定历史轨迹 $\tau_{0:t}$，历史奖励 $r_{t'}$ 是常量，由全期望公式把对 $a_t$ 的期望提入内层：

$$
\begin{aligned}
\mathbb{E}_{\tau}\!\big[r_{t'}\,\nabla_\theta \log\pi_\theta(a_t \mid s_t)\big] &= \mathbb{E}_{\tau_{0:t}}\!\left[r_{t'}\,\mathbb{E}_{a_t \sim \pi_\theta(\cdot \mid s_t)}\!\big[\nabla_\theta \log\pi_\theta(a_t \mid s_t)\big]\right] \\
&= \mathbb{E}_{\tau_{0:t}}\!\left[r_{t'}\,\nabla_\theta \underbrace{\int \pi_\theta(a_t \mid s_t)\,da_t}_{=\,1}\right] = 0
\end{aligned}
$$

因此只保留从时刻 $t$ 起的未来折扣回报 $G_t$，再对 $(s_t, a_t)$ 取条件期望即可无偏替换为 $Q^\pi(s_t, a_t)$。

**化简 2｜为什么减去基线 $V^\pi(s_t)$ 不会引入偏差**：对任意仅依赖状态的基线函数 $b(s_t)$，同样有：

$$
\begin{aligned}
\mathbb{E}_{a_t \sim \pi_\theta}\!\big[b(s_t)\nabla_\theta \log\pi_\theta(a_t \mid s_t)\big] &= b(s_t)\int \pi_\theta(a \mid s_t)\frac{\nabla_\theta \pi_\theta(a \mid s_t)}{\pi_\theta(a \mid s_t)}\,da \\
&= b(s_t)\nabla_\theta \underbrace{\int \pi_\theta(a \mid s_t)\,da}_{=\,1} = 0
\end{aligned}
$$

取 $b(s_t) = V^\pi(s_t)$，结合上一章的优势定义 $A^\pi = Q^\pi - V^\pi$，最终得到低方差策略梯度标准形：

$$
\boxed{\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}\!\left[\sum_{t=0}^{T-1} \nabla_\theta \log\pi_\theta(a_t \mid s_t)\, A^\pi(s_t, a_t)\right]}
$$

![PPO 策略梯度免物理反传通道](../../assets/figures/ppo_policy_gradient_channel.svg)

如上图所示，这条公式落地到代码里非常清晰：**不可微的物理引擎只负责产出断开梯度的标量优势权重，反向传播全程仅沿 Actor 及其上游未截断的编码器内部流动**，完全绕开了对刚体碰撞求导。

## 3. 单批数据怎么安全复用多轮：概率密度比、Clip 与 KL 监控

第 2 节虽然打通了梯度通道，但马上暴露出新的工程效率瓶颈：**标准策略梯度要求期望严格取在当前最新策略 $a_t \sim \pi_\theta$ 上。** 这意味着每更新一次参数 $\theta$，刚花大价钱在仿真里采回来的整批数据就全部作废（只能用 1 步）。为了把同一批 Rollout 样本复用多个 Epoch 而不把策略训崩，PPO 依次引入了三个环环相扣的机制：概率密度比 $\rho_t(\theta)$、双侧裁剪代理目标、以及 $k_3$ KL 监控。

### 3.1 为了复用旧数据：引入重要性采样与概率密度比

既然缓存里的动作都是旧策略 $\pi_{\mathrm{old}}$ 采出来的，怎么用旧分布样本去无偏估计新策略 $\pi_\theta$ 下的期望？数学上专门解决“用旧分布样本算新分布期望”的工具就是**重要性采样（Importance Sampling）**：

$$
\begin{aligned}
\mathbb{E}_{a_t \sim \pi_\theta}\!\big[f(a_t)\big] &= \int \pi_\theta(a_t \mid u_t)\,f(a_t)\,da_t \\
&= \int \pi_{\mathrm{old}}(a_t \mid u_t)\,\frac{\pi_\theta(a_t \mid u_t)}{\pi_{\mathrm{old}}(a_t \mid u_t)}\,f(a_t)\,da_t \\
&= \mathbb{E}_{a_t \sim \pi_{\mathrm{old}}}\!\big[\rho_t(\theta)\,f(a_t)\big]
\end{aligned}
$$

其中的纠偏权重就是**新旧策略概率密度比 $\rho_t(\theta)$**（12 维连续动作的联合概率直接相除极易数值下溢，工程一律在对数空间作差再取指数）：

$$
\boxed{\rho_t(\theta) = \frac{\pi_\theta(a_t \mid u_t)}{\pi_{\mathrm{old}}(a_t \mid u_t)} = \exp\!\Big(\log\pi_\theta(a_t \mid u_t) - \log\pi_{\mathrm{old}}(a_t \mid u_t)\Big)}
$$

对未裁剪代理目标 $L^{\mathrm{CPI}}(\theta) = \mathbb{E}_{t \sim \pi_{\mathrm{old}}}[\rho_t(\theta)\,\widehat A_t]$ 直接求导：

$$
\nabla_\theta \big(\rho_t(\theta)\,\widehat A_t\big) = \frac{\nabla_\theta \pi_\theta(a_t \mid u_t)}{\pi_{\mathrm{old}}(a_t \mid u_t)}\,\widehat A_t = \rho_t(\theta)\,\nabla_\theta \log\pi_\theta(a_t \mid u_t)\,\widehat A_t
$$

在首个更新步 $\theta = \theta_{\mathrm{old}}$ 时恒有 $\rho_t = 1$，代理目标的一阶梯度严格等于原策略梯度。

![概率密度比几何含义与数值对照](../../assets/figures/ppo_density_ratio_geometry.svg)

!!! warning "高频概念红线：概率密度比不是动作幅度倍率"
    **$\rho_t(\theta) = 1.2$ 仅表示新策略在当前状态下输出同一已采样动作的概率密度提高到原来的 1.2 倍，绝不代表关节目标角或电机力矩放大 20%**；同样，PPO-Clip 封顶的是单步代理收益，而不是直接硬锁网络权重步长。

### 3.2 为了防止多轮复用把策略拉崩：引入 PPO-Clip 双侧裁剪

引入 $\rho_t(\theta)$ 后，如果直接拿未裁剪的 $\rho_t(\theta)\widehat A_t$ 连跑 5 个 Epoch，优化器会把好动作的 $\rho_t$ 持续推高、坏动作的 $\rho_t$ 压向零，导致新策略 $\pi_\theta$ 严重偏离采样时的 $\pi_{\mathrm{old}}$，重要性采样方差迅速发散，单轮内即发生策略崩溃。

早期的 **TRPO（Trust Region Policy Optimization）** 试图通过显式二阶 KL 约束来限制策略漂移：

$$
\begin{aligned}
\max_\theta\ &\mathbb{E}_t[\rho_t(\theta)\widehat A_t] \\
\text{s.t.}\ &\mathbb{E}_t\big[D_{\mathrm{KL}}(\pi_{\mathrm{old}} \Vert \pi_\theta)\big] \le \delta_{\mathrm{KL}}
\end{aligned}
$$

但 TRPO 每步都要算共轭梯度与 Fisher 矩阵逆积，在大规模足式并行训练中计算开销过高。**PPO-Clip 的核心贡献，就是用一阶分段裁剪代理目标替代昂贵的二阶约束**，只需标准 Adam 优化器即可安全复用多轮数据：

$$
\boxed{
L_{\mathrm{actor}}(\theta) = -\mathbb{E}_t\!\left[\min\!\Big(\rho_t(\theta)\,\widehat A_t,\;\; \operatorname{clip}\big(\rho_t(\theta),\, 1-\epsilon,\, 1+\epsilon\big)\widehat A_t\Big)\right]
}
$$

按优势符号将方括号内的单步代理收益 $L_t^{\mathrm{clip}}(\rho_t)$ 拆成两段，其保护逻辑立刻一目了然：

$$
L_t^{\mathrm{clip}}(\rho_t) = \begin{cases}
\min\big(\rho_t,\; 1 + \epsilon\big)\,\widehat A_t, & \widehat A_t > 0 \\
\max\big(\rho_t,\; 1 - \epsilon\big)\,\widehat A_t, & \widehat A_t < 0
\end{cases}
$$

![PPO-Clip 双侧分段代理目标裁剪曲线](../../assets/figures/ppo_clip_surrogate_pos_neg.svg)

以常见阈值 $\epsilon = 0.2$（有效信赖域 $[0.8,\; 1.2]$）为例，对照上图验证其非对称双侧保护：

- **正优势动作（$\widehat A_t = +1.0$）**：鼓励增大 $\rho_t$。在 $\rho_t \in [1.0, 1.2]$ 内代理收益线性上升；一旦超过 $1.2$（例如 $1.6$），裁剪分支锁定在 $1.2$ 形成**零梯度水平封顶平台**，阻止过度迭代；而若因步长偏差意外跌至 $0.6 < 0.8$，未裁剪分支 $0.6$ 更小，仍保留完整正向梯度将其推回 $1.0$。
- **负优势动作（$\widehat A_t = -1.0$）**：鼓励压低 $\rho_t$。跌破 $0.8$ 至 $0.4$ 后进入 $-0.8$ 水平封底平台（梯度归零）；而若反向升至 $1.4$，则因未裁剪项 $-1.4$ 更低而持续受惩罚拉回。

### 3.3 为什么仅有 Clip 还不够：k3 近似 KL、优势归一化与 Value Clip

PPO-Clip 虽然压住了单样本过度乐观的收益，但只靠它仍有三个工程隐患——这也是 `rsl_rl` 与 `cleanrl` 标配三大稳定件的直接原因：

**稳定件 1｜为什么引入 Schulman $k_3$ 近似 KL 估计器与自适应学习率**：Clip 只能把超界样本的梯度置零，却无法在步长过大时自动收紧全局学习率。为此需要在线监控新旧策略的经验 KL 散度；但直接用 $-\log \rho_t$ 估计 KL 时，单样本在 $\rho_t > 1$ 处会算出负值且方差极大。Schulman 提出的 **$k_3$ 估计器**解决了这一缺陷：

$$
\widehat{D}_{\mathrm{KL}}^{(k_3)} = \mathbb{E}_{a_t \sim \pi_{\mathrm{old}}}\!\Big[(\rho_t - 1) - \log\rho_t\Big] \ge 0
$$

其**恒非负性与无偏性两行证明**如下：对任意 $x = \rho_t > 0$，由初等凸不等式 $\log x \le x - 1$（仅在 $x=1$ 取等）可知每个样本均满足 $(\rho_t - 1) - \log\rho_t \ge 0$；同时由概率密度归一化有 $\mathbb{E}_{\pi_{\mathrm{old}}}[\rho_t] = \int \pi_{\mathrm{old}}(a)\frac{\pi_\theta(a)}{\pi_{\mathrm{old}}(a)}\,da = \int \pi_\theta(a)\,da = 1$，故 $\mathbb{E}_{\pi_{\mathrm{old}}}[\rho_t - 1] = 0$，取期望即精确还原真实散度：

$$
\mathbb{E}_{\pi_{\mathrm{old}}}\!\Big[(\rho_t - 1) - \log\rho_t\Big] = 0 + \mathbb{E}_{\pi_{\mathrm{old}}}\!\left[\log\frac{\pi_{\mathrm{old}}(a_t \mid u_t)}{\pi_\theta(a_t \mid u_t)}\right] = D_{\mathrm{KL}}(\pi_{\mathrm{old}} \Vert \pi_\theta)
$$

![Schulman k3 非负近似 KL 估计器与自适应学习率阈值](../../assets/figures/ppo_k3_kl_estimator.svg)

在 `rsl_rl` 中，**当单批 k3 近似 KL 超过目标散度的 2 倍时学习率除以 1.5，低于 0.5 倍则乘以 1.5**（夹紧在 `[1e-5, 1e-2]`），从全局步长层面兜底策略稳定性。

**稳定件 2｜为什么引入 Advantage Normalization（小批优势归一化）**：不同地形课程或不同奖励权重下，优势 $\widehat A_t^{\mathrm{raw}}$ 的数值量级可能相差十倍，导致相同学习率下的有效更新步幅忽大忽小。在每个 Rollout 或 Mini-Batch 内做 $\tilde A_t = (\widehat A_t^{\mathrm{raw}} - \mu_A)/(\sigma_A + 10^{-8})$ 可统一有效步长尺度。

!!! tip "Actor 与 Critic 的优势口径分离"
    送给 Actor 算裁剪目标时使用归一化后的 $\tilde A_t$；而构造 Critic 价值回归目标 $\widehat R_t = \widehat A_t^{\mathrm{raw}} + V_{\mathrm{old}}(x_t)$ 时，**必须严格使用原始未归一化优势 $\widehat A_t^{\mathrm{raw}}$**，否则会直接扭曲价值函数的物理尺度。

**稳定件 3｜为什么引入可选 Value Function Clipping（价值裁剪）**：当某一批轨迹突然出现极端回报波动时，无保护的 MSE 损失可能把 Critic 预测值一步拉偏，进而污染下一轮全部 GAE 估值。价值裁剪对 Critic 更新施加对称保护：

$$
L_V^{\mathrm{clip}} = \frac{1}{2}\mathbb{E}_t\!\left[\max\!\Big((V_\phi - \widehat R_t)^2,\; \big(V_{\mathrm{old}} + \operatorname{clip}(V_\phi - V_{\mathrm{old}}, -\epsilon, \epsilon) - \widehat R_t\big)^2\Big)\right]
$$

## 4. 完整复合目标、熵正则与标准训练步序

现在我们已经有了 Actor 裁剪损失 $L_{\mathrm{actor}}$ 和 Critic 回归损失 $L_V$。但在连续控制里还有一个常见病：**策略在训练早期一旦学会“原地趴着不摔倒”这种平庸安全动作，高斯标准差 $\sigma$ 会迅速坍缩，再也不敢探索迈腿。** 为了延缓过早收敛、维持必要探索宽度，我们在总目标中减去一项**熵正则项 $-c_H \mathcal{H}(\pi_\theta)$**，组装出完整 PPO 复合损失：

$$
L_{\mathrm{RL}} = L_{\mathrm{actor}} + c_V L_V - c_H \mathcal{H}\big(\pi_\theta(\cdot \mid u_t)\big)
$$

![PPO 复合目标计算图与参数梯度归属](../../assets/figures/ppo_actor_critic_update_graph.svg)

| 组成部分 | 引入目的（要干什么） | 主要直接更新模块 |
|---|---|---|
| **$L_{\mathrm{actor}}$** | 在信赖域内提高正优势动作概率、压低负优势动作概率 | Actor 及允许梯度回传的上游可微编码器 |
| **$L_V = \operatorname{MSE}(V_\phi(x_t), \widehat R_t)$** | 逼近未归一化折现回报，保证下一轮 GAE 估值准确 | Critic 网络参数 $\phi$ |
| **$-c_H \mathcal{H}(\pi_\theta)$** | 防止动作分布标准差过早坍缩，保持探索能力 | Actor 标准差参数 $\sigma$ |

### 4.1 连续关节对角高斯策略的闭式公式（对应 PyTorch 实现）

在 $d_a$ 维连续关节控制（四足 $d_a = 12$）中，Actor 输出各维条件独立的对角高斯分布 $\mathcal{N}\big(\mu_\theta(u_t),\; \operatorname{diag}(\sigma_1^2, \ldots, \sigma_{d_a}^2)\big)$。其联合对数概率（对应 `Normal(mean, std).log_prob(a).sum(dim=-1)`）为：

$$
\log\pi_\theta(a_t \mid u_t) = -\frac{1}{2}\sum_{j=1}^{d_a}\left[\frac{\big(a_{t,j} - \mu_{\theta,j}(u_t)\big)^2}{\sigma_j^2} + 2\log\sigma_j + \log(2\pi)\right]
$$

对上式取负期望并利用 $\mathbb{E}[(a_{t,j} - \mu_{\theta,j})^2 / \sigma_j^2] = 1$，直接导出微分熵闭式解（对应 `Normal(mean, std).entropy().sum(dim=-1)`）：

$$
\mathcal{H}\big(\pi_\theta(\cdot \mid u_t)\big) = -\mathbb{E}_{a \sim \pi_\theta}\!\big[\log\pi_\theta(a \mid u_t)\big] = \frac{1}{2}\sum_{j=1}^{d_a}\Big(1 + \log(2\pi\sigma_j^2)\Big)
$$

这条闭式解揭示了一个关键工程性质：**对角高斯微分熵只依赖标准差，与动作均值网络完全无关**。因此 $-c_H \mathcal{H}$ 只会对 $\sigma$ 施加正向推力维持探索宽度，不会扭曲动作均值方向。

### 4.2 单样本全链路数值手算（与第 3 节两张曲线图严格对应）

取单自由度关节动作算例：采样期旧策略 $\mathcal{N}(0,\, 1^2)$，实采动作 $a_t = 0.8$，归一化优势 $\tilde A_t = +1.0$，原始回报目标 $\widehat R_t = 2.0$，超参 $\epsilon = 0.2,\; c_V = 0.5,\; c_H = 0.01,\; \mathrm{desired\_kl} = 0.01$。

**步骤 1｜Rollout 缓存旧对数概率**：代入对角高斯闭式公式得 $\log\pi_{\mathrm{old}}(0.8) = -\frac{1}{2}[0.8^2 + 0 + \log(2\pi)] = -1.2389$。

**步骤 2｜更新步 1（均值移至 $\mu_\theta = 0.275,\; \sigma = 1$，Critic 预测 $V_\phi = 1.6$）**：

$$
\begin{aligned}
\log\pi_\theta(0.8) &= -\frac{1}{2}\big[(0.8 - 0.275)^2 + \log(2\pi)\big] = -1.0568 \\
\rho_t(\theta) &= \exp(-1.0568 + 1.2389) = 1.1998 \approx 1.20 \\
L_{\mathrm{actor}} &= -\min(1.1998 \times 1.0,\; 1.1998 \times 1.0) = -1.1998 \\
L_V &= (1.6 - 2.0)^2 = 0.1600 \\
\mathcal{H} &= \frac{1}{2}\big(1 + \log(2\pi)\big) = 1.4189 \\
L_{\mathrm{RL}} &= -1.1998 + 0.5(0.1600) - 0.01(1.4189) = -1.1340
\end{aligned}
$$

此时单样本近似散度 $\widehat D_{\mathrm{KL}}^{(k_3)} = (1.1998 - 1) - 0.1822 = 0.01765 < 0.02$，学习率维持不变。

**步骤 3｜更新步 2（后续 Epoch 将均值继续推至 $\mu_\theta = 0.50$）**：$\log\pi_\theta(0.8) = -0.9639$，密度比升至 $\rho_t = \exp(0.2750) = 1.3165 > 1.2$，触发 $\min(1.3165,\; 1.2) = 1.2$ 水平封顶（$L_{\mathrm{actor}} = -1.2000$，对 $\theta$ 梯度归零）；同时 $\widehat D_{\mathrm{KL}}^{(k_3)} = 0.04153 > 0.02$，触发 `rsl_rl` 将学习率除以 `1.5`。

### 4.3 一轮完整 PPO 训练步序（Iteration vs Epoch）

1. **并行 Rollout 采样（`no_grad`）**：冻结参数，令 $N_{\mathrm{env}}$ 个环境各推进 $T_{\mathrm{rollout}}$ 步，缓存输入、动作、旧 $\log\pi_{\mathrm{old}}$、旧 $V_{\mathrm{old}}$、奖励 $r_t$ 与复位掩码。
2. **计算 GAE 优势与回报目标**：按上一章边界双开关算原始 $\widehat A_t^{\mathrm{raw}}$ 与 $\widehat R_t = \widehat A_t^{\mathrm{raw}} + V_{\mathrm{old}}$，再仅对送入 Actor 的优势做归一化得到 $\tilde A_t$。
3. **切分 Mini-Batch 并遍历多个 Epoch**：把总样本 $N_{\mathrm{env}} \times T_{\mathrm{rollout}}$ 打乱切块，重复遍历多个 **Epoch**（一次完整采样 + 多轮 Epoch 更新在日志中合称一个 **Iteration**）。
4. **重前向建图与反向更新**：每个 Mini-Batch 必须用最新 $\theta$ 重跑前向算出新分布、$\rho_t$ 与 $V_\phi$，组装 $L_{\mathrm{RL}}$ 后执行 `zero_grad()`、`backward()`、`clip_grad_norm_` 与 `optimizer.step()`。
5. **丢弃旧采样缓存**：本轮 Epoch 结束后彻底清空缓冲（保持 On-policy 性质），换用更新后策略采下一轮数据。

### 4.4 工程调参直觉速查表（`rsl_rl` / `cleanrl`）

| 调整超参 | 常见基准值 | 调大后的训练现象 | 调得过大的典型风险 |
|---|---|---|---|
| **裁剪阈值 $\epsilon$** | `0.2` | 单批允许策略偏移更大、初期提速 | 策略分布震荡崩盘、KL 频繁触发降学习率 |
| **目标散度 `desired_kl`** | `0.01` | 自适应学习率更激进、收敛步幅加大 | 学习率长期顶在上限，步态高频抖动或突然失稳 |
| **熵正则系数 $c_H$** | `0.005–0.01` | 保持动作高斯方差，探索更充分 | 动作噪声长期不收敛，实机站立或行走高频抖腿 |
| **每批轮次 `num_epochs`** | `4–5` | 充分榨干同批并行采样样本的利用率 | 后几个 Epoch 大量样本触发 Clip 零梯度，过拟合当前批 |
| **折扣与平滑 $(\gamma, \lambda)$** | `(0.99, 0.95)` | 更看重长远累计回报，减少短视动作 | 回报方差增大，Critic 拟合变慢且对复位边界更敏感 |

## 易混概念与工程红线

- **概率密度比 $\rho_t(\theta) \neq$ 关节动作幅值倍数**：$\rho_t = 1.2$ 仅表示新策略赋予旧动作 $a_t$ 的概率密度放大到 $1.2$ 倍，与关节角、力矩指令是否放大无关。
- **PPO-Clip $\neq$ 梯度裁剪 / 关节限幅**：PPO-Clip 只对代理目标函数做收益封顶（令超界样本梯度归零），不直接限制单步权重范数增量（那是 `clip_grad_norm_` 的职责），也不对硬件关节角做硬限幅。
- **更新阶段严禁复用采样期旧特征求导**：**采样期在无梯度模式下存的仅是参考基准，每个小批更新必须用最新参数重跑前向建图**，才能算出正确的 $\rho_t(\theta)$ 与可微梯度。
- **优势归一化严禁污染 Critic 目标**：归一化优势 $\tilde A_t$ 只能送给 $L_{\mathrm{actor}}$；Critic 回归目标 $\widehat R_t$ 必须用未归一化原始优势 $\widehat A_t^{\mathrm{raw}} + V_{\mathrm{old}}$ 还原。
- **多 Epoch 复用不等于 Off-policy**：PPO 仅在极短信赖域内对刚刚采回的同批样本做数轮迭代，结束后必须丢弃缓存，不可把几百个 Iteration 前的陈旧轨迹混入训练。

## 本章自测

1. 既然物理碰撞仿真几乎不可微且存在大量刚性台阶与滑动跳变，PPO 究竟依赖哪一条数学通道将运动奖励反馈转化为神经网络权重改动？
2. 若在同一个 Epoch 迭代内，Actor 在某个 Mini-Batch 更新后对某个优质正优势动作的概率密度比已经达到 $\rho_t = 1.6 > 1 + \epsilon = 1.2$，后续紧接着再跑一次同一个 Mini-Batch，这一个样本还会为 Actor 贡献参数梯度吗？
3. 在四足 RL 代码调试中，日志里的 `iteration = 500` 究竟意味着采样了 500 轮还是跑了 500 次网络前向？为什么采样阶段可以缓存旧参数算出的 `old_log_prob`，而更新阶段却绝对不能复用旧网络的输出特征直接求导？

??? info "自测参考解析（点击展开核对）"
    1. 依赖**对数概率梯度（Likelihood Ratio Trick）**。在策略梯度推导中，与策略参数 $\theta$ 无关的不可微物理转移概率导数 $\nabla_\theta \log P(s_{t+1}\mid s_t, a_t)$ 恒为零；环境只输出固化为常数权重的标量优势 $\widehat A_t$，梯度只沿可微神经网络 $\nabla_\theta \log\pi_\theta(a_t\mid u_t)$ 反向传播。
    2. 不会贡献正向提升梯度。因为 $\widehat A_t > 0$ 且 $\rho_t = 1.6 > 1.2$ 时，`min` 选中水平封顶的裁剪分支 $1.2\widehat A_t$，其对 $\theta$ 的偏导数严格为零，从而阻止策略在单批优势样本上过度偏离旧分布。
    3. `iteration = 500` 表示完成了 500 轮“并行环境 Rollout 采样 + 多 Epoch 小批更新”的完整循环（网络前向更新次数远大于 500）。采样阶段只需记录无梯度的参考基准数值 $\log\pi_{\mathrm{old}}$；更新阶段必须用最新参数 $\theta$ 重跑前向以构建当前计算图，这样才能得到关于最新 $\theta$ 的正确 $\rho_t(\theta)$ 和梯度，且旧特征已脱离当前参数值并断开计算图。

## 下一章衔接

到这里，抽象的“状态 $s_t$、动作 $a_t$”已经有了完整的采样与更新引擎。下一章 [足式 RL 接口与 Sim2Real](../3.足式RL系统与奖励工程/足式RL接口与Sim2Real.md) 将把 PPO 落到真实的 12 自由度四足硬件上：打通 $45 \times 10$ 维本体观测与 `50 Hz / 200 Hz` 残差位置 PD 控制链，理清开源训练代码的 8 大模块分责，并划清真机部署时的模块裁剪边界与六大 Sim-to-Real 接口红线。

### 参考资料

- John Schulman et al., *Proximal Policy Optimization Algorithms*, arXiv:1707.06347, 2017
- John Schulman, *Approximating KL Divergence*（$k_3$ 非负无偏 KL 估计器原推导）
- OpenAI Spinning Up, *Proximal Policy Optimization*
