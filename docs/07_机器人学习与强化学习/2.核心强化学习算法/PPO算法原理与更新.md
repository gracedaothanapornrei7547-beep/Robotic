# PPO 算法原理与裁剪更新

!!! abstract "本章定位"
    - **核心问题**：物理碰撞与摩擦切换不可微、GPU 大规模并行采样又昂贵，PPO 如何仅沿策略网络自身的可微路径提取梯度，并在不把策略拉崩的前提下将同一批采样数据安全复用多个 Epoch？
    - **前置依赖**：[MDP、Bellman 方程与 GAE 优势估计](../1.强化学习基础/MDP与Bellman与GAE.md)（直接接收其产出的原始优势 $\widehat A_t^{\mathrm{raw}}$ 与回报目标 $\widehat R_t$）。
    - **下游去向**：[足式 RL 接口、模块分工与 Sim-to-Real 边界](../3.足式RL系统与奖励工程/足式RL接口与Sim2Real.md)。
    - **代码验证**：`code/rl/test_rl_algorithms.py`（`test_ppo_clip_surrogate_and_zero_gradient_plateau`）。

| 符号 | 含义 |
|---|---|
| $u_t$ / $x_t$ | 策略实际允许使用的输入（如观测 $o_t$ 或编码特征）/ Critic 训练期可访问的状态（可含特权真值） |
| $\theta$ / $\phi$ | Actor 策略参数 / Critic 价值网络参数（下标 $\mathrm{old}$ 表示采样时刻冻结参数） |
| $\rho_t(\theta)$ | 新旧策略概率密度比 $\pi_\theta(a_t\mid u_t)/\pi_{\mathrm{old}}(a_t\mid u_t)$ |
| $\widehat A_t^{\mathrm{raw}}$ / $\tilde A_t$ | 未归一化原始 GAE 优势（用于还原 $\widehat R_t$）/ 批次归一化优势（用于 Actor 损失） |

## 1. 架构分工与双闭环隔离

在 12 自由度连续关节控制中，动作空间位于 $\mathbb{R}^{12}$，不可能像离散控制那样枚举动作计算 $\arg\max_a Q(s,a)$。PPO 因此将“决策”与“评价”彻底解耦：

- **Actor** $\pi_\theta(\cdot\mid u_t)$ 直接输出动作分布。连续控制中通常采用对角高斯 $\mathcal{N}\big(\mu_\theta(u_t),\operatorname{diag}(\sigma^2)\big)$：训练期按分布采样探索，部署期通常剥离方差直接输出均值 $\mu_\theta$。
- **$V$-Critic** $V_\phi(x_t)$ 仅在训练期运行，为 GAE 提供自举基线以压低方差；它从不评价单个候选动作，也不直接输出力矩或关节目标，部署时整体剥离。

更重要的是计算图的生命周期隔离。并行仿真一次推进数千个环境几十步，若在采样阶段保留计算图，显存会瞬间溢出；且在后续多个 Mini-Batch 更新中 $\theta$ 不断改变，采样时缓存的旧特征早已脱离当前参数。因此 PPO 严格切分为两条独立闭环（图 1）：左侧无梯度采样固化经验缓存，右侧按最新参数重跑前向构建计算图。

![采样闭环与更新闭环](../../assets/figures/ppo_rollout_update_loops.svg)

*图 1　采样闭环（无梯度采集轨迹事实）与更新闭环（按最新参数重前向求导）的隔离结构：跨轮传递的只有更新后的网络参数，而不是旧计算图或旧特征。*

## 2. 物理环境不可微下的策略梯度定理 {: .derivation-heading }

MuJoCo 与 Isaac Lab 中充斥刚体碰撞、库仑摩擦切换与关节硬限位，$\partial s_{t+1}/\partial\theta$ 根本不存在。PPO 绕开不可微障碍的核心思想是：==不追问“改参数会把下一拍位置推歪几毫米”，而是利用对数导数恒等式，提高高优势已采样动作的出现概率==。

**步骤 1｜对轨迹概率密度求对数梯度**：设轨迹 $\tau=(s_0,a_0,r_0,\ldots,s_T)$，初始分布记为 $d_0(s_0)$（避开与后文密度比 $\rho_t$ 撞记号），联合概率密度为

$$
P(\tau\mid\theta)=d_0(s_0)\prod_{t=0}^{T-1}\pi_\theta(a_t\mid s_t)\,P(s_{t+1}\mid s_t,a_t)
$$

对目标 $J(\theta)=\mathbb{E}_{\tau\sim\pi_\theta}[R(\tau)]=\int R(\tau)P(\tau\mid\theta)\,d\tau$ 求梯度并代入恒等式 $\nabla_\theta P = P\nabla_\theta\log P$：

$$
\begin{aligned}
\nabla_\theta J(\theta)
&=\int R(\tau)\,\nabla_\theta P(\tau\mid\theta)\,d\tau\\
&=\int R(\tau)\,P(\tau\mid\theta)\,\nabla_\theta\log P(\tau\mid\theta)\,d\tau\\
&=\mathbb{E}_{\tau\sim\pi_\theta}\big[R(\tau)\,\nabla_\theta\log P(\tau\mid\theta)\big]
\end{aligned}
$$

将 $\log P(\tau\mid\theta)$ 展开求和后求 $\nabla_\theta$，初始分布与环境转移概率均不显含 $\theta$，两项导数严格归零：

$$
\begin{aligned}
\nabla_\theta\log P(\tau\mid\theta)
&=\underbrace{\nabla_\theta\log d_0(s_0)}_{=0}
+\sum_{t=0}^{T-1}\nabla_\theta\log\pi_\theta(a_t\mid s_t) \\
&\quad +\sum_{t=0}^{T-1}\underbrace{\nabla_\theta\log P(s_{t+1}\mid s_t,a_t)}_{=0}
=\sum_{t=0}^{T-1}\nabla_\theta\log\pi_\theta(a_t\mid s_t)
\end{aligned}
$$

可见环境导数并非“近似为零”，而是参数 $\theta$ 压根不出现在物理转移因子中——环境对梯度的贡献完全通过采样轨迹的分布进入期望。

**步骤 2｜因果律与零偏差基线化简**：一方面，当前动作 $a_t$ 无法改变过去奖励 $r_{t'}$（$t'<t$），且由概率归一化 $\int \pi_\theta(a\mid s_t)\,da=1$ 两边求导立刻得出 $\mathbb{E}_{a_t\sim\pi_\theta}[\nabla_\theta\log\pi_\theta(a_t\mid s_t)]=0$，因此可将整条回报 $R(\tau)$ 截断为未来折扣回报 $G_t$（工程实现通常省略 $\gamma^t$ 折扣加权，按未折扣状态访问分布加权）。另一方面，减去任意仅依赖状态的基线 $b(s_t)$ 不引入任何偏差；取 $b(s_t)=V^\pi(s_t)$ 并代入 $Q^\pi-V^\pi=A^\pi$，得到标准低方差策略梯度：

$$
\nabla_\theta J(\theta)=\mathbb{E}_{\tau\sim\pi_\theta}\left[\sum_{t=0}^{T-1}\nabla_\theta\log\pi_\theta(a_t\mid s_t)\,A^\pi(s_t,a_t)\right] \tag{1}
$$

实操中用上一章算出的 GAE 优势 $\widehat A_t$ 替代 $A^\pi$，并在更新期间视为不求导的常数标量权重（梯度通路见图 2）。

![策略梯度通道](../../assets/figures/ppo_policy_gradient_channel.svg)

*图 2　策略梯度通道：不可微物理仿真只产出固化为常数的优势权重，梯度全部沿策略网络的对数概率反向回传。*

## 3. 单批数据的多轮安全复用：密度比、裁剪与 $k_3$ 监控

式 (1) 严格要求样本由当前策略 $\pi_\theta$ 采集——每做一次梯度更新，刚采回来的整批数据就“过期”了。若每更新一步就重采数千个并行环境，训练吞吐会大打折扣。PPO 通过“密度比纠偏 + 分段裁剪 + 经验 KL 监控”三件套，让同一批 Rollout 安全复用多个 Epoch。

### 3.1 重要性采样与概率密度比

缓存中的动作来自采样时的旧策略 $\pi_{\mathrm{old}}$。利用重要性采样恒等式，可用旧策略分布的样本估计新策略分布下的期望：

$$
\begin{aligned}
\mathbb{E}_{a_t\sim\pi_\theta}\big[f(a_t)\big]
&=\int\pi_{\mathrm{old}}(a_t\mid u_t)\,\frac{\pi_\theta(a_t\mid u_t)}{\pi_{\mathrm{old}}(a_t\mid u_t)}\,f(a_t)\,da_t \\
&=\mathbb{E}_{a_t\sim\pi_{\mathrm{old}}}\big[\rho_t(\theta)f(a_t)\big]
\end{aligned}
$$

工程上在对数空间作差再取指数以防 12 维联合概率密度直接相除下溢：

$$
\begin{aligned}
\rho_t(\theta) &= \frac{\pi_\theta(a_t\mid u_t)}{\pi_{\mathrm{old}}(a_t\mid u_t)} \\
&= \exp\big(\log\pi_\theta(a_t\mid u_t)-\log\pi_{\mathrm{old}}(a_t\mid u_t)\big)
\end{aligned} \tag{2}
$$

首个更新步 $\theta=\theta_{\mathrm{old}}$ 时 $\rho_t\equiv 1$，代理梯度 $\nabla_\theta(\rho_t\widehat A_t)=\rho_t\nabla_\theta\log\pi_\theta\widehat A_t$ 严格还原式 (1)（几何含义见图 3）。需要看清这一近似的边界：==式 (2) 只纠正了动作分布，并未纠正状态访问分布偏移==；因此当新旧策略偏离过远时，重要性采样方差与状态分布近似误差会同时失控。

![密度比几何含义](../../assets/figures/ppo_density_ratio_geometry.svg)

*图 3　密度比几何：在已采样动作 $a_t=0.8$ 处，新策略 $\mathcal{N}(0.275,1)$ 的概率密度 $0.3476$ 除以旧策略 $\mathcal{N}(0,1)$ 的密度 $0.2897$ 得到 $\rho_t=1.20$——它衡量的是同一动作的概率密度放大倍数，而非关节角或力矩放大 20%。*

### 3.2 PPO-Clip 分段裁剪机理

若直接优化未裁剪代理目标 $\rho_t(\theta)\tilde A_t$ 连续跑多个 Epoch，优化器会把正优势动作的 $\rho_t$ 无限推高、把负优势动作压向零，导致策略在单轮更新内坍缩。TRPO 通过二阶共轭梯度求解显式 KL 信赖域约束，大规模并行开销过高；PPO-Clip 则用一阶分段裁剪代替：

$$
\begin{aligned}
L_{\mathrm{actor}}(\theta) = -\mathbb{E}_t\Big[\min\Big(&\rho_t(\theta)\tilde A_t, \\
&\operatorname{clip}\big(\rho_t(\theta),1-\epsilon,1+\epsilon\big)\tilde A_t\Big)\Big]
\end{aligned} \tag{3}
$$

按优势正负拆开单样本代理收益 $L_t^{\mathrm{clip}}(\rho_t)$（注意 $\tilde A_t<0$ 时提出负号使 $\min$ 翻转为 $\max$）：

$$
L_t^{\mathrm{clip}}(\rho_t)=
\begin{cases}
\min\big(\rho_t,\,1+\epsilon\big)\,\tilde A_t, & \tilde A_t>0,\\
\max\big(\rho_t,\,1-\epsilon\big)\,\tilde A_t, & \tilde A_t<0
\end{cases}
$$

![裁剪代理收益曲线](../../assets/figures/ppo_clip_surrogate_pos_neg.svg)

*图 4　$\epsilon=0.2$ 时正优势（左，$\tilde A_t=+1$）与负优势（右，$\tilde A_t=-1$）的裁剪曲线：裁剪只封顶“乐观冒进方向”的梯度，在“悲观纠偏方向”（如正优势却跌到 $\rho_t=0.6$）仍保留完整梯度把策略拉回。*

> **为什么用 $\min$ 而不是直接裁剪 $\rho_t$？** 图 4 揭示了关键：若直接对 $\rho_t$ 裁剪，正优势下 $\rho_t<0.8$ 时梯度也会归零，策略一旦误入低概率区就再也拉不回来；取 $\min$ 保证了“做错方向时随时有梯度纠错，做对方向时走到边界就停步”。

### 3.3 三项工程稳定件：$k_3$ 散度监控、优势归一化与价值裁剪

**1. Schulman $k_3$ 近似 KL 估计与自适应学习率**：Clip 只能把超界样本梯度置零，若整批大量样本同时顶到边界，整体漂移仍可失控。直接用 $-\log\rho_t$ 估计 KL 在 $\rho_t>1$ 时会出现负值且方差大；$k_3$ 估计器构造为：

$$
\widehat D_{\mathrm{KL}}^{(k_3)}=\mathbb{E}_{a_t\sim\pi_{\mathrm{old}}}\big[(\rho_t-1)-\log\rho_t\big] \tag{4}
$$

由 $\log x\le x-1$ 恒成立，每个样本 $(\rho_t-1)-\log\rho_t\ge 0$；又因 $\mathbb{E}_{\pi_{\mathrm{old}}}[\rho_t]=\int \pi_\theta(a)\,da=1$，其期望严格无偏等于 $D_{\mathrm{KL}}(\pi_{\mathrm{old}}\Vert\pi_\theta)$（曲线对比见图 5）。例如 `rsl_rl` 在批平均 $k_3$ 超过目标散度（`desired_kl = 0.01`）的 2 倍时将学习率除以 1.5，低于 0.5 倍时乘以 1.5（夹紧在 $[10^{-5},10^{-2}]$）。

![k3 估计量曲线](../../assets/figures/ppo_k3_kl_estimator.svg)

*图 5　$k_3$ 估计量（绿）恒非负并在 $\rho_t=1$ 处为零，而负对数比（红虚线）在 $\rho_t>1$ 时取负值（如 $\rho_t=1.6$ 时为 $-0.470$）。*

**2. 优势归一化（分离口径）**：对送入 Actor 的优势执行批内归一化 $\tilde A_t=(\widehat A_t^{\mathrm{raw}}-\mu_A)/(\sigma_A+10^{-8})$ 以统一跨地形与跨权重的梯度步幅；构造 Critic 目标 $\widehat R_t=\widehat A_t^{\mathrm{raw}}+V_{\mathrm{old}}(x_t)$ 时严禁使用归一化优势。

**3. 价值裁剪（可选）**：$L_V^{\mathrm{clip}}=\mathbb{E}_t[\max((V_\phi-\widehat R_t)^2,\ (V_{\mathrm{old}}+\operatorname{clip}(V_\phi-V_{\mathrm{old}},-\epsilon_V,\epsilon_V)-\widehat R_t)^2)]$。注意 $\epsilon_V$ 具有价值量纲，不同于无量纲的策略裁剪半径 $\epsilon$；不同代码库对其启用与否各有取舍。

## 4. 完整复合目标、高斯闭式与训练步序

连续控制常见一个退化现象：策略刚学会“原地趴稳不摔”后，标准差 $\sigma$ 迅速坍缩至极小值，丧失探索迈腿的动力。加入熵正则 $-c_H\mathcal{H}(\pi_\theta)$ 维持适度探索，组合得到 PPO 复合损失：

$$
L_{\mathrm{RL}}=L_{\mathrm{actor}}+c_V L_V-c_H\,\mathcal{H}\big(\pi_\theta(\cdot\mid u_t)\big) \tag{5}
$$

其中 $L_V=\mathbb{E}_t[(V_\phi(x_t)-\widehat R_t)^2]$（部分实现带 $1/2$ 系数，等效吸收进 $c_V$），三项损失的梯度归属见图 6：

![复合损失分工](../../assets/figures/ppo_actor_critic_update_graph.svg)

*图 6　复合损失三项的梯度归属（非共享骨干架构）：优势、回报目标与旧对数概率均为无梯度常数，裁剪代理更新策略网络，价值回归更新 Critic，熵项推动标准差 $\sigma$。*

对于 $d_a$ 维条件独立对角高斯动作（四足 $d_a=12$），对数概率与微分熵均具备解析闭式：

$$
\begin{aligned}
\log\pi_\theta(a_t\mid u_t) &= -\frac{1}{2}\sum_{j=1}^{d_a}\bigg[\frac{\big(a_{t,j}-\mu_{\theta,j}(u_t)\big)^2}{\sigma_j^2} \\
&\qquad\qquad\quad +2\log\sigma_j+\log(2\pi)\bigg], \\
\mathcal{H}\big(\pi_\theta(\cdot\mid u_t)\big) &= \frac{1}{2}\sum_{j=1}^{d_a}\big(1+\log(2\pi\sigma_j^2)\big)
\end{aligned} \tag{6}
$$

当 $\sigma$ 为与状态无关的可学习参数向量时，$-c_H\mathcal{H}$ 对 $\sigma_j$ 的偏导为 $-c_H/\sigma_j$，仅施加扩张探索张力而不扭曲均值网络。但要注意两点前提：若 $\sigma$ 由网络随状态输出，熵梯度会回传该网络；若采样后执行动作被频繁硬限幅截断，实际动作分布已非高斯而式 (6) 仍按高斯算，会导致密度比系统性失真。

!!! example "单样本全链路数值手算（对齐图 3–图 5）"
    取单自由度算例：旧策略 $\mathcal{N}(0,1^2)$，实采动作 $a_t=0.8$，归一化优势 $\tilde A_t=+1.0$，回报目标 $\widehat R_t=2.0$，超参 $\epsilon=0.2$、$c_V=0.5$、$c_H=0.01$。

    **步骤 1｜Rollout 缓存旧对数概率**：由式 (6) 得 $\log\pi_{\mathrm{old}}(0.8)=-\tfrac12[0.8^2+\log(2\pi)]=-1.2389$，密度 $e^{-1.2389}=0.2897$（图 3 左点）。

    **步骤 2｜更新步 1（$\mu_\theta=0.275,\ \sigma=1,\ V_\phi=1.6$）**：
    $$
    \begin{aligned}
    \log\pi_\theta(0.8)&=-\tfrac12\big[(0.8-0.275)^2+\log(2\pi)\big]=-1.0568,\\
    \rho_t&=\exp(-1.0568+1.2389)=1.1998\approx 1.20,\\
    L_{\mathrm{actor}}&=-\min(1.1998\times 1.0,\ 1.1998\times 1.0)=-1.1998,\\
    L_V&=(1.6-2.0)^2=0.1600,\\
    \mathcal{H}&=\tfrac12\big(1+\log(2\pi)\big)=1.4189,\\
    L_{\mathrm{RL}}&=-1.1998+0.5\times 0.1600-0.01\times 1.4189=-1.1340
    \end{aligned}
    $$
    交叉校验梯度方向：$\partial L_{\mathrm{actor}}/\partial\mu_\theta=-\rho_t\tilde A_t(a_t-\mu_\theta)/\sigma^2=-1.1998\times 0.525=-0.6299<0$，梯度下降继续把均值推向 $a_t=0.8$。单样本 $k_3=(1.1998-1)-0.1822=0.0177$（图 5 标点；实际监控必须用批平均）。

    **步骤 3｜后续 Epoch 超界进入零梯度平台（$\mu_\theta=0.50$）**：$\log\pi_\theta(0.8)=-0.9639$，$\rho_t=\exp(0.2750)=1.3165>1.2$，触发封顶使 $L_{\mathrm{actor}}=-1.2000$ 且该样本对 $\theta$ 的策略梯度归零；单样本 $k_3$ 升至 $0.0415$。

标准单轮 Iteration 的执行步序如下：
1. **并行 Rollout（`no_grad`）**：冻结参数推进 $N_{\mathrm{env}}$ 个环境 $T_{\mathrm{rollout}}$ 步，缓存输入、动作、$\log\pi_{\mathrm{old}}$、$V_{\mathrm{old}}$、奖励与边界掩码。
2. **GAE 与目标结算**：计算原始优势 $\widehat A_t^{\mathrm{raw}}$ 与 $\widehat R_t=\widehat A_t^{\mathrm{raw}}+V_{\mathrm{old}}$，再对送 Actor 的优势归一化得 $\tilde A_t$。
3. **打乱切块多 Epoch 更新**：将 $N_{\mathrm{env}}\times T_{\mathrm{rollout}}$ 样本切为 Mini-Batch 遍历多个 Epoch；每小批用最新参数重跑前向计算 $\rho_t$ 与 $V_\phi$，组装式 (5) 后 `zero_grad()` $\to$ `backward()` $\to$ 梯度范数裁剪 $\to$ `step()`。
4. **清空旧缓存**：Epoch 结束后立即丢弃本批数据，维持 On-policy 属性。

| 超参 | `rsl_rl` / `cleanrl` 常见基准 | 调大趋势 | 过大风险 |
|---|---|---|---|
| 裁剪阈值 $\epsilon$ | 0.2 | 单批允许更大偏移、前期提速 | 策略震荡、KL 频超限压低学习率 |
| 目标散度 `desired_kl` | 0.01 | 自适应学习率步幅更激进 | 学习率顶格、步态高频抖动 |
| 熵系数 $c_H$ | 0.005–0.01 | 保持探索、避免早熟 | 噪声不收敛、真机抖腿 |
| 复用轮次 `num_epochs` | 4–5 | 提高采样样本利用率 | 后期大量样本进入平台期零梯度、过拟合当前批 |
| $(\gamma,\lambda)$ | (0.99, 0.95) | 兼顾远期回报 | 回报方差增大、Critic 拟合变慢 |

## 5. 假设、失效边界与工程红线

- **支撑覆盖与方差下界**：需保证 $\pi_{\mathrm{old}}>0$，工程上须对 $\sigma$ 设下限，防止极小方差导致密度比爆炸。
- **状态分布偏移**：PPO 仅纠正了动作分布，漂移越大近似越差；Clip 与 $k_3$ 监控负责把漂移锁在近似有效区内。
- **数据新鲜度**：多 Epoch 复用仅针对刚采回的同批样本，混入陈旧 Iteration 轨迹即破坏 On-policy 前提。
- **零梯度平台与假收敛**：当过多样本进入裁剪平台时，策略梯度接近归零，继续增加 Epoch 只剩 Critic 与熵在动，表现为“loss 下降而策略停滞”。
- **概念红线**：$\rho_t=1.2$ 是概率密度比而非动作幅值放大 20%；PPO-Clip $\neq$ 梯度范数裁剪 $\neq$ 关节限幅；严禁复用采样期旧特征直接反传求导。

## 6. 自测题

1. 物理碰撞引擎不可微，PPO 依靠哪条精确数学路径把奖励反馈转化为策略权重更新？
2. 某正优势样本的概率密度比已达 $\rho_t=1.6>1.2$，在同一 Mini-Batch 再更新一步时，该样本还会为 Actor 贡献梯度吗？
3. 训练日志显示 `iteration = 500`，这代表采样了 500 轮还是梯度更新了 500 次？为什么可以缓存 `old_log_prob`，却绝不能复用采样期缓存的特征网络输出求导？
4. 训练中批平均 $k_3$ 持续高于 `2 * desired_kl` 且大量样本触发裁剪，优先排查和调节哪些超参？

??? example "参考解析"
    1. 依靠对数概率梯度通道：环境转移概率不含 $\theta$，其对数导数恒为零；环境仅产出固化为常数的优势权重，梯度严格沿 $\nabla_\theta\log\pi_\theta(a_t\mid u_t)$ 反向传播（式 (1)）。
    2. 不贡献。$\tilde A_t>0$ 且 $\rho_t>1+\epsilon$ 时 $\min$ 选中封顶常分支 $(1+\epsilon)\tilde A_t$，对 $\theta$ 偏导为零；只有当其他样本更新使 $\rho_t$ 回落到 $1.2$ 以下时梯度才会恢复。
    3. 代表完成了 500 轮完整的“Rollout 采样 + 多 Epoch Mini-Batch 更新”，总梯度更新步数远大于 500。`old_log_prob` 是无梯度数值基准；旧特征已脱离当前参数 $\theta$ 的计算图，必须用最新 $\theta$ 重跑前向才能正确计算 $\rho_t(\theta)$ 与梯度（图 1）。
    4. 优先排查学习率上限、$\epsilon$ 与 `num_epochs` 是否让单批步子迈得过大；应先降低学习率或减小 `desired_kl`、`num_epochs`，而不是先改奖励权重（奖励异常通常表现为优势量级失衡而非散度失控）。

## 7. 参考资料

- Schulman, J., et al. *Proximal Policy Optimization Algorithms*, arXiv:1707.06347, 2017.
- Schulman, J. *Approximating KL Divergence*, 2016（$k_1/k_2/k_3$ 估计器推导）.
- Schulman, J., et al. *Trust Region Policy Optimization*, arXiv:1502.05477, 2015.
