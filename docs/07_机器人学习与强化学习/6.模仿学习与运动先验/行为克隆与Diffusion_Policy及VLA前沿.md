# 行为克隆、Diffusion Policy 与 VLA 具身前沿

!!! abstract "本章定位"
    - **核心问题**：当任务从“按指令稳健行走”扩展到长时程桌面操作、灵巧插拔与语义泛化时，为什么纯手工奖励 + RL 会陷入探索死胡同，而朴素行为克隆又会撞向协变量偏移与多峰均值坍缩两堵墙？
    - **方法谱系**：行为克隆（BC）与 DAgger $\to$ 动作分块（ACT）$\to$ 扩散策略（Diffusion Policy）$\to$ 视觉-语言-动作大模型（VLA）与残差 RL 混合闭环。
    - **前置依赖**：[MDP、Bellman 方程与 GAE](../1.强化学习基础/MDP与Bellman与GAE.md)、[PPO 算法原理与更新](../2.核心强化学习算法/PPO算法原理与更新.md)、[AMP 对抗运动先验](AMP对抗运动先验.md)。
    - **代码与配图验证**：`code/rl/test_rl_algorithms.py`（`test_multimodal_mse_averaging_vs_ddpm_denoising_and_act_ensemble`）与 `code/rl/generate_dp_vla_figures.py`。

## 1. 为什么从足式 RL 走向模仿学习与具身基座

在前面几节中，四足机器人在 PPO、特权蒸馏与五层奖励工程的配合下，已经能在未知起伏地形上稳健奔跑。可一旦把机器人放进家庭厨房或装配工位——例如“拉开抽屉、避开水杯、把柔性电源线插进插座”——纯强化学习立刻撞上两堵现实高墙：

1. **稀疏奖励与长时程探索死胡同**：移动控制每 20 ms 就能从速度跟踪与姿态投影拿到密集反馈；而复杂操作任务在完成最后一步插接之前奖励几乎恒为零，随机动作采样上亿步也很难碰巧插进 1 mm 公差的接口。
2. **手工奖励不可写与 Reward Hacking**：人类一眼就能看出“抓稳杯柄、轻放桌面”的合理性，却几乎无法把柔性物体形变、碰撞轻重与审美约束写成无漏洞的标量惩罚。

既然人类遥操作或动捕示范能直接演示出高质量轨迹，最自然的思路就是让策略从专家数据 $\mathcal D = \{(o_t, a_t^*)\}$ 出发直接学习——这就是模仿学习（Imitation Learning）。然而，==把监督学习照搬进闭环控制会连续触发协变量偏移与多峰动作坍缩两类结构性失效==，ACT、Diffusion Policy 与 VLA 的演进正是为了逐一击穿这两个瓶颈。

> **与 AMP 的分水岭**：[AMP 对抗运动先验](AMP对抗运动先验.md)只需无动作标签的状态转移片段 $\big(\Phi(s_t), \Phi(s_{t+1})\big)$ 来提供风格奖励，仍依赖 PPO 在仿真中探索动作；而本节讨论的行为克隆、ACT 与 Diffusion Policy 直接在观测—动作空间拟合示范策略，无需在初始阶段靠 RL 从零试错。

## 2. 行为克隆、协变量偏移与 DAgger 纠偏

### 2.1 行为克隆（BC）为什么在真机上越走越偏

设专家策略为 $\pi^*$，其诱导的 $T$ 步状态访问分布为 $d^{\pi^*}$。行为克隆（Behavior Cloning, BC）将控制问题当作静态监督学习，在专家轨迹数据集上最小化动作预测损失：

$$
\min_\theta\ \mathbb E_{(s, a^*) \sim d^{\pi^*}}\big[\ell(\pi_\theta(s), a^*)\big]
\tag{1}
$$

训练期看似损失很低，一旦放到真实闭环上执行，微小误差便开始雪球式放大。其背后的数学机制是 <span class="ekf-key">协变量偏移（Covariate Shift）</span>：监督学习默认训练集与测试集同分布，但在序列决策里，当前策略 $\pi_\theta$ 自己决定了下一步去向哪个状态，测试分布 $d^{\pi_\theta}$ 会迅速偏离训练分布 $d^{\pi^*}$。

下面推导 Ross 等人（DAgger, AISTATS 2011）的经典误差上界，看清误差是如何从线性恶化为时间步长平方的。设单步模仿犯错概率（或期望 0-1 损失）在专家分布上满足 $\mathbb E_{s\sim d^{\pi^*}}[\mathbb I(\pi_\theta(s)\ne\pi^*(s))]\le \epsilon$，且每步受偏离后的瞬时控制代价至多为 $1$（总回报误差以累计步数代价衡量为 $u_{\max} = 1$）。

**步骤 1｜构建首次偏离的时间分解**：在长为 $T$ 步的轨迹上，如果在前 $t$ 步策略均完美复现了专家动作（即一直停留在 $d^{\pi^*}$ 上），则第 $t+1$ 步首次犯错的概率至多为 $\epsilon$。一旦在第 $t+1$ 步偏离专家轨迹，剩余的 $T - t$ 步全部落入专家从未示教过的状态分布，最坏情形下每一步都只能承担上限代价 $1$，累计贡献至多 $(T-t)$。

**步骤 2｜对所有可能首次犯错的时刻求和**：将 $t = 0, 1, \dots, T-1$ 的最坏累计代价按概率叠加，得到期望累计绩效差距的上界：

$$
\begin{aligned}
J(\pi^*) - J(\pi_{\mathrm{BC}})
&\le \sum_{t=0}^{T-1} \epsilon \,(T - t) \\
&= \epsilon \cdot \frac{T(T+1)}{2} \\
&= \mathcal O(\epsilon T^2)
\end{aligned}
\tag{2}
$$

式 (2) 揭示了朴素 BC 的致命弱点：哪怕单步出错率只有 $\epsilon = 0.01$，在 $50\ \mathrm{Hz}$ 下运行 $T = 100$ 步（仅 $2\ \mathrm{s}$），累计最坏退化量级就已达到 $\epsilon T^2 \sim 100$——机器人早已撞上桌角或走出安全包络。

### 2.2 DAgger：把学生分布拉回监督环内

消除平方放大只有一个途径：不再只站在专家舒适区里打标签，而是让当前学习中的策略 $\pi_i$ **亲自去真机或仿真里跑出自己的状态分布 $d^{\pi_i}$**，再请专家对这些“歪了之后的状态”在线标注纠偏动作 $\pi^*(s)$，聚合进数据集 $\mathcal D \leftarrow \mathcal D \cup \{(s, \pi^*(s))\}$。

此时策略在自己诱导的状态分布上犯错的概率被直接压低到 $\epsilon$，误差不再级联滚雪球，累计退化上界降回线性量级：

$$
J(\pi^*) - J(\pi_{\mathrm{DAgger}}) \le \mathcal O(\epsilon T)
\tag{3}
$$

> **与第 4 节 CTS 的同构关系**：你在 [CTS 并发师生强化学习](../4.历史表征与特权学习/CTS并发师生强化学习.md) 看到的“学生环境亲自采样、同状态向特权教师蒸馏”，本质上正是把昂贵的人类在线标注替换为仿真特权教师，从而以低成本实现式 (3) 的在线纠偏闭环。

然而，在真机桌面操作场景里，人类遥操作员很难实时接管一个正在失控的机械臂重新标注；因此更多时候我们仍只有离线静态示范集，必须从**动作表示与条件生成模型**本身解决误差累积和歧义问题。

## 3. 为什么 MSE 回归在多峰分布下必然坍缩，以及 ACT 动作分块

### 3.1 数学证明：均方误差输出的是条件期望

假设机器人在接近桌面上的一只杯子时，人类示范集中记录了同等数量的两类完美绕行轨迹：一半轨迹向左绕过障碍（记横向动作 $a = -1$），另一半轨迹向右绕过障碍（记横向动作 $a = +1$），正前方 $|a| < 0.35$ 则是杯身碰撞禁区。

如果直接用确定性神经网络 $f_\theta(o)$ 搭配均方误差（MSE）拟合专家数据集 $\mathcal D$，设目标泛函为

$$
\mathcal L_{\mathrm{MSE}}(\theta) = \mathbb E_{o}\Big[\mathbb E_{a\sim p(\cdot\mid o)}\big[\lVert a - f_\theta(o)\rVert_2^2\big]\Big]
$$

在给定观测 $o$ 下对预测向量 $f = f_\theta(o)$ 求梯度并令其为零：

$$
\begin{aligned}
\nabla_f\,\mathbb E_{a\sim p(\cdot\mid o)}\big[(a - f)^{\mathrm T}(a - f)\big]
&= \mathbb E_{a\sim p(\cdot\mid o)}\big[-2(a - f)\big] = 0 \\
&\Longrightarrow \quad f^*(o) = \mathbb E_{a\sim p(\cdot\mid o)}[a]
\end{aligned}
\tag{4}
$$

式 (4) 是一条冷酷的统计定理：==MSE 回归的最优解永远是条件期望==。对于对称双峰分布 $p(a\mid o) = 0.5\,\mathcal N(-1, \sigma^2) + 0.5\,\mathcal N(+1, \sigma^2)$，条件期望给出

$$
f^*(o) = 0.5\times(-1) + 0.5\times(+1) = 0.0
$$

策略学出了一个在训练集中**出现概率几乎为零**的“折中动作”——径直朝杯子正中心撞上去。更糟的是，在低频停顿与非马尔可夫示范（例如人类遥操作时在同一个状态先停顿观察再动作）中，单步拟合还会把“原地不动”的样本平均进移动动作里，导致机器人犹豫卡死。

### 3.2 ACT：动作分块、CVAE 风格解耦与时间集成

为了既消除单步犹豫、又拆分多峰模式，Zhao 等人提出 **ACT（Action Chunking with Transformers, RSS 2023）**，引入两项核心设计：

1. **预测 $k$ 步动作块（Action Chunking）**：策略在时刻 $t$ 一次预测未来连续 $k$ 步动作序列 $A_{t:t+k} = [a_t, a_{t+1}, \dots, a_{t+k-1}]$（典型 $k = 50\sim 100$，约 $1\sim 2\ \mathrm{s}$）。直观物理意义是**把长时程中的有效视野缩减为 $T/k$ 个宏决策步**，协变量偏移的累计上界从 $\mathcal O(\epsilon T^2)$ 显著压缩为 $\mathcal O(\epsilon (T/k)^2)$，同时整块动作天然携带一致的运动节奏，不会因为每步单独预测而卡在停顿态。
2. **CVAE 潜风格变量 $z$ 拆峰**：训练期由一个基于 Transformer 的编码器读取当前关节状态与完整动作块 $A_{t:t+k}$，推断后验风格变量 $z \sim q_\phi(z\mid o_t, A_{t:t+k})$；解码器以 $(o_t, z)$ 为条件重构动作块 $\hat A_{t:t+k}$。当左绕行与右绕行被编码到潜空间不同区域 $z$ 时，给定某一固定 $z$ 后的动作分布变成单峰，L1/MSE 重构不再平均掉合法模态。推理部署时丢弃后验编码器，直接令 $z = 0$（先验均值）。

若直接每隔 $k$ 步才重新推理并硬切换动作块，在块与块的交接处往往会出现高频台阶跳变。ACT 采用 **指数加权时间集成（Temporal Ensembling）**：在每一步 $t$ 都执行推理并将预测块写入缓存，此时共有来自过去 $k$ 个时刻对当前步 $t$ 的候选预测 $\{\hat a_t^{(t-i)}\}_{i=0}^{k-1}$，按衰减系数 $m > 0$ 加权平均输出：

$$
\begin{aligned}
a_t^{\mathrm{exec}} &= \sum_{i=0}^{k-1} w_i\,\hat a_t^{(t-i)}, \\
w_i &= \frac{\exp(-m\,i)}{\sum_{j=0}^{k-1}\exp(-m\,j)}
\end{aligned}
\tag{5}
$$

式 (5) 中 $i=0$ 对应最新观测做出的预测，权重最大（若取 $m$ 较小时则历史预测权重占比更高，平滑更强但对突发扰动反应变慢）。假设各次预测含独立零均值噪声 $\sigma^2$，时间集成后动作方差严格缩小为 $\big(\sum_{i=0}^{k-1}w_i^2\big)\sigma^2$（例如 $k=4, m=0.01$ 时方差系数仅约 $0.25$，与 `test_rl_algorithms.py` 验算一致）。

!!! warning "ACT 的边界：时间集成不可跨多峰滥用"
    如果模型在连续几步的推理中随机切换了绕行方向（第 $t-1$ 步选左绕、第 $t$ 步因噪声改选右绕），式 (5) 的加权平均会再次把相反模态平均到碰撞中区！因此时间集成要求同一轨迹内模态锁定一致，或者配合确定性条件编码。

## 4. Diffusion Policy：用反向去噪表达任意多峰动作分布

ACT 在推理时通常令 $z=0$，面对极度强多峰或高维灵巧操控（例如双手协调翻转柔性物），单一条件均值仍可能不够丰富。**Diffusion Policy（Chi et al., RSS 2023）** 彻底抛弃“网络直接输出动作向量”的回归范式，改为让策略学习**条件动作分布 $p(A_t \mid O_t)$ 的梯度得分场（Score Function）**，通过多步迭代去噪把随机高斯噪声雕琢成合法动作块。

### 4.1 DDPM 前向加噪与反向去噪动力学

记连续预测步长为 $T_p$ 的干净动作块为 $A_t^0 \in \mathbb R^{T_p \times d_a}$。前向扩散过程按预设方差调度 $\{\beta_k\}_{k=1}^K$（令 $\alpha_k = 1 - \beta_k,\ \bar\alpha_k = \prod_{s=1}^k \alpha_s$）逐步向动作块注入高斯噪声。利用独立高斯可加性，任意第 $k$ 步加噪结果可直接由 $A_t^0$ 一步采样得到：

$$
\begin{aligned}
A_t^k &= \sqrt{\bar\alpha_k}\,A_t^0 + \sqrt{1 - \bar\alpha_k}\,\varepsilon, \\
&\quad \varepsilon \sim \mathcal N(0, I)
\end{aligned}
\tag{6}
$$

对式 (6) 两边取无条件方差即可验证方差守恒：当干净动作已归一化到单位方差 $\operatorname{Var}(A_t^0)=1$ 且噪声独立时，$\operatorname{Var}(A_t^k) = \bar\alpha_k \cdot 1 + (1-\bar\alpha_k)\cdot 1 = 1$，当 $k\to K$ 且 $\bar\alpha_K \to 0$ 时，动作块退化为纯标准正态先验 $A_t^K \sim \mathcal N(0, I)$。

训练时不需要模拟整条去噪链，只需随机抽取扩散步 $k \sim \mathcal U\{1,\dots,K\}$ 与噪声 $\varepsilon$，构造加噪动作 $A_t^k$，让噪声预测网络 $\varepsilon_\theta(A_t^k, k, O_t)$ 预测注入的噪声本身：

$$
\begin{aligned}
\mathcal L_{\mathrm{diff}}(\theta) = \mathbb E_{k,\, A_t^0,\, O_t,\, \varepsilon}\Big[\big\lVert \varepsilon - \varepsilon_\theta\big(&\sqrt{\bar\alpha_k}A_t^0 \\
&+ \sqrt{1-\bar\alpha_k}\,\varepsilon,\ k,\ O_t\big)\big\rVert_2^2\Big]
\end{aligned}
\tag{7}
$$

这里必须问一个关键问题：**式 (7) 写的也是 MSE 损失，为什么这次不会像式 (4) 那样把双峰平均成零？**

原因在于预测对象变了：$\varepsilon_\theta$ 预测的不是干净动作 $A_t^0$，而是给定当前含噪点 $A_t^k$ 与观测 $O_t$ 下的条件期望噪声 $\mathbb E[\varepsilon\mid A_t^k, O_t]$。由 Tweedie 恒等式，它严格正比于加噪分布的对数密度梯度（即得分场）：

$$
\begin{aligned}
\nabla_{A_t^k} \log p(A_t^k \mid O_t) &= -\frac{1}{\sqrt{1 - \bar\alpha_k}}\,\mathbb E[\varepsilon \mid A_t^k, O_t] \\
&\approx -\frac{1}{\sqrt{1 - \bar\alpha_k}}\,\varepsilon_\theta(A_t^k, k, O_t)
\end{aligned}
\tag{8}
$$

在反向去噪过程中，DDPM 按 Langevin 动力学形式从 $A_t^K \sim \mathcal N(0, I)$ 出发迭代 $K$ 步：

$$
\begin{aligned}
A_t^{k-1} &= \frac{1}{\sqrt{\alpha_k}}\left(A_t^k - \frac{1 - \alpha_k}{\sqrt{1 - \bar\alpha_k}}\,\varepsilon_\theta(A_t^k, k, O_t)\right) + \sigma_k z, \\
&\quad z \sim \mathcal N(0, I)
\end{aligned}
\tag{9}
$$

其中终步 $k=1\to 0$ 不再加噪声（$z=0$）。虽然整个分布的得分场在两个模态的精确对称中点 $A_t^k=0$ 处为零，但它是一个**不稳定鞍点**：只要初始采样 $A_t^K$ 落在零点左侧或右侧哪怕微小偏移，梯度场就会像分水岭一样把轨迹推向对应的合法模态峰值，绝不会停在障碍禁区。若对推理帧率要求高（如 20–30 Hz），工程上常用 **DDIM（Denoising Diffusion Implicit Models）** 确定性采样把去噪步数从 $K=100$ 压缩至 $10\sim 15$ 步：先由当前 $\varepsilon_\theta$ 估计干净动作 $\hat A_t^0 = (A_t^k - \sqrt{1-\bar\alpha_k}\varepsilon_\theta)/\sqrt{\bar\alpha_k}$，再直接映射回前一噪声等级 $A_t^{k'} = \sqrt{\bar\alpha_{k'}}\hat A_t^0 + \sqrt{1-\bar\alpha_{k'}}\varepsilon_\theta$。

### 4.2 数值算例：双峰分布下 MSE 坍缩 vs 反向去噪分叉

设专家动作分布为对称双峰 $p(a_0\mid o) = 0.5\,\delta(a_0 + 1) + 0.5\,\delta(a_0 - 1)$，障碍禁区为 $[-0.35, 0.35]$。

1. **MSE 基线失败**：由式 (4)，任意确定性 MSE 策略收敛到 $a_{\mathrm{MSE}} = 0.0$，100% 落入 $[-0.35, 0.35]$ 撞障区。
2. **精确后验得分场与去噪轨迹**：在加噪步 $k$ 下，后验均值可解析写成 $\hat a_0(a_k) = \mathbb E[a_0\mid a_k] = \tanh\!\big(a_k \sqrt{\bar\alpha_k}/(1 - \bar\alpha_k)\big)$，代入即可得精确条件噪声 $\varepsilon^*(a_k, k) = (a_k - \sqrt{\bar\alpha_k}\hat a_0)/\sqrt{1 - \bar\alpha_k}$。取线性噪声调度 $K=40$、$\beta_k \in [0.015, 0.16]$，从初始噪声 $a_K \in \{-1.5, -0.7, -0.2, +0.2, +0.7, +1.5\}$ 出发按 DDIM 迭代去噪至洁净端（终步映射至 $\bar\alpha_0=1$），结果依次精确收敛至 $\{-1.0, -1.0, -1.0, +1.0, +1.0, +1.0\}$（对应 `code/rl/test_rl_algorithms.py` 单元测试，误差 $<0.02$）。

图 1 用 Python 数值计算直接绘制了这两组行为对比：左侧密度谷底与碰撞禁区重合，右侧去噪轨迹从正负初值向 $\pm 1$ 干净分叉。

![双峰 MSE 坍缩与 Diffusion 反向去噪对比](../../assets/figures/dp_vla_multimodal_mse_vs_diffusion.svg)

*图 1　双峰专家动作分布下的 MSE 均值坍缩（左）与 Diffusion 反向去噪沿得分场分叉至合法模态（右），由 `generate_dp_vla_figures.py` 数值计算生成。*

观察图 1 右侧可发现，哪怕初值 $a_K = \pm 0.2$ 最初落在中区，一旦步入中后段信噪比上升区（$\bar\alpha_k$ 增大），$\tanh$ 的双曲放大效应会迅速把轨迹推离 $a=0$ 的不稳定鞍点，最终完美避开红色碰撞禁区。

### 4.3 滚动时域控制与网络骨干选型

Diffusion Policy 在推理时同样结合滚动时域控制（Receding Horizon Control）：

- **观测视界 $T_o$**：取最近 $T_o$ 帧图像与本体状态（典型 $T_o=2$），提供速度与瞬时趋势；
- **预测视界 $T_p$**：每次去噪生成未来 $T_p$ 步动作块（典型 $T_p=16$）；
- **执行视界 $T_a$**：只开环执行前 $T_a$ 步（典型 $T_a=8$），到达第 $T_a$ 步后结合最新观测重新规划下一块。$T_a$ 越小对突发碰撞响应越快、计算开销越高；$T_a$ 越大轨迹越平滑但盲走时长变长。

噪声预测网络 $\varepsilon_\theta$ 主要有两种骨干架构，工程取舍如下：

| 骨干架构 | 条件注入方式 | 优势 | 典型适用工况 |
|---|---|---|---|
| **1D-CNN UNet** | 通过 FiLM（Feature-wise Linear Modulation）将时间步 $k$ 与视觉特征调制成仿射缩放/偏置参数 | 局部时序平滑性极佳、超参不敏感、小数据集易收敛 | 推挤、擦拭、平滑抓取与连续移动操作（首选基线） |
| **Time-series Transformer** | 将观测特征与扩散步嵌入作为 Key/Value，通过 Multi-Head Cross-Attention 注入去噪动作 Token | 长程依赖与高频突变动作捕捉更强，适合急停或非周期切换 | 高频速度突变、复杂节拍双臂协作（需更精细调参与正则） |

## 5. VLA 具身大模型与混合 RL-MPC 控制闭环

Diffusion Policy 解决了单任务内的多峰表达，但面对“把桌上未见过的蓝色碗放进左侧洗碗机”这类开放语义与跨物体泛化需求时，仅靠几十条遥操作轨迹学出的视觉编码器立刻失去泛化能力。于是自然引向 **VLA（Vision-Language-Action）** 具身基座模型，以及它与高频底层控制和强化学习的混合架构。

### 5.1 VLA 的两条动作解码路线

VLA 的核心思想是复用在大规模图文语料上预训练好的视觉语言模型（VLM）骨干，将其语义推理与物体识别能力对齐到机器人动作空间。目前主流动作输出头演化出两条路线：

1. **离散动作 Token 路线（如 RT-2、OpenVLA）**：将每个关节或末端自由度动作范围均匀量化为 256 个离散桶，直接当作 VLM 词表里的特殊 Token 自回归输出。优点是完全复用 LLM 训练基础设施；缺点是**量化损失精度且自回归逐维生成延迟高**（通常仅 3–5 Hz），难以胜任高频连续插拔。
2. **连续流匹配 / 扩散动作头路线（如 $\pi_0$、Octo）**：保留 VLM 提取的多模态特征作为条件上下文，后端接一个轻量级的 **Flow Matching（流匹配）或 Diffusion 动作块头**，一次并行输出高频率连续动作块（如 50 Hz 动作序列）。流匹配直接学习从噪声 $A^0 \sim \mathcal N(0,I)$ 到数据 $A^1$ 的线性插值速度场 $v_\theta(A^\tau, \tau, O_t) \approx A^1 - A^0$，推理只需更少的欧拉积分步即可获得高精度平滑动作。

### 5.2 为什么 VLA 仍然需要高频底层控制与残差 RL

即便用上了轻量动作头，VLA 仍存在两个物理层硬限制：**视觉推理延迟与刷新率限制**（通常 10–30 Hz，而接触撞击瞬态需要 200–1000 Hz 反馈），以及**纯模仿学习缺乏接触力与极限恢复经验**（演示集里几乎没有“夹爪打滑后如何加大握力并重对齐”的失败恢复样本）。

因此，工程落地中更具生命力的范式是图 2 所示的分层混合闭环：

![模仿学习与 VLA 滚动时域动作块架构及混合控制接口](../../assets/figures/dp_vla_action_chunk_architecture.svg)

*图 2　Diffusion Policy / VLA 滚动时域动作块与高频底层控制及残差 RL 混合闭环架构。*

图 2 将具身策略与运动控制清晰解耦为三层协同：

1. **语义与轨迹块层（10–30 Hz）**：VLA 或 Diffusion Policy 根据 $T_o$ 帧多模态观测与语言指令生成 $T_p$ 步动作块，经滚动时域截取 $T_a$ 步（或时间集成）输出期望轨迹 $x_{\mathrm{ref}} / q_{\mathrm{des}}$。
2. **残差 RL 微调层（Residual RL / DPPO）**：在接触密集的真机装配或动态行走中，冻结或微调基策略 $\pi_{\mathrm{base}}$，叠加一个受限残差策略输出 $\pi(a\mid s) = \pi_{\mathrm{base}}(s) + \Delta a_{\mathrm{RL}}(s)$（$\|\Delta a_{\mathrm{RL}}\|\le \delta_{\max}$）。基策略把探索限制在合法任务流形附近（彻底绕过稀疏奖励搜索死胡同），PPO/RL 则通过力/触觉反馈学会在线纠偏与接触柔顺。
3. **高频执行与安全护栏层（200–1000 Hz）**：底层的阻抗控制、WBC 全身控制或关节 PD 环接收期望轨迹与残差补偿，在关节限幅与安全控制障碍（CBF）护栏下高速响应真实接触碰撞，避免高延迟上层模型直接输出原始力矩引发振荡。

## 6. 假设边界与跨范式选型对比

将行为克隆、ACT、Diffusion Policy、VLA 与足式 PPO/AMP 放入同一工程选型表，明确各自的信息前提与失效边界：

| 范式 / 算法 | 所需示范监督 | 多峰分布能力 | 在线试错需求 | 核心工程失效边界 |
|---|---|---|---|---|
| **朴素 BC（MSE）** | 状态-动作对 | 差（均值坍缩） | 无 | 协变量偏移 $\mathcal O(\epsilon T^2)$ + 多峰平均撞障 |
| **DAgger / CTS** | 在线专家 / 特权教师 | 取决于学生网络 | 需环境交互 | 真机人类在线纠偏成本高；受限于可观测性 |
| **ACT（CVAE）** | 离线动作块 | 中（依赖潜变量 $z$） | 无 | 推理固定 $z=0$ 仍可能丢失部分随机模态；时间集成忌跨峰混叠 |
| **Diffusion Policy** | 离线动作块 | **极强（得分场分叉）** | 无 | 去噪推理耗时较高（需 DDIM/流匹配加速）；缺力控恢复样本 |
| **VLA + 残差 RL** | 跨任务多模态数据 + 局部奖励 | 强（流匹配/扩散头） | 局部微调 | 大模型端到端延迟、视觉外参漂移、安全限幅护栏不可缺省 |
| **PPO + AMP** | 仅状态转移参考片段 | 取决于策略采样与任务引导 | 高（百万步仿真） | 无物理可行性重定向时判别器卡死或诱发震荡 |

!!! tip "两条核心工程纪律"
    1. **不要在动作空间直接用绝对关节位置做泛化而忽略坐标系对齐**：在视觉操作中优先使用相对于末端或相机系的增量/关键点动作表示，并严格对齐图像时间戳与机器人本体延迟；
    2. **仿真与真机部署频率必须逐层解耦**：用 Diffusion/VLA 跑通 15 Hz 的位置轨迹规划，把接触顺应性与阻尼交给 500 Hz 阻抗/PD 底层环，不要让大模型直接输出高频力矩。

## 7. 自测题

1. 为什么在双峰对称绕行示范中，拟合极佳的 MSE 行为克隆网络反而会径直撞向障碍物中心？改用 L1 损失（MAE）能彻底解决三峰或多维非对称分布的坍缩吗？
2. Diffusion Policy 的训练损失 $\mathcal L_{\mathrm{diff}}$ 同样使用均方误差，为什么它不会把双峰专家动作平均成一个无效中间值？
3. 在 ACT 中，若时间集成（Temporal Ensembling）横跨了一步“决定向左绕”和下一步“突然切换向右绕”的预测，会发生什么后果？
4. 为什么 VLA 模型即便使用了 Flow Matching 连续动作头，在真机接触插拔任务中仍然强烈建议串联高频阻抗/WBC 底层环或残差 RL？

??? example "参考解析"
    1. 由式 (4)，MSE 损失的全局极小值严格等于条件期望 $\mathbb E[a\mid o]$，在 $-1$ 与 $+1$ 等概率双峰下输出 $0.0$，恰好落入碰撞禁区。改为 L1 损失会趋向条件中位数；虽然一维双峰下中位数落在 $[-1,1]$ 任意一点都有相同损失（甚至可能偏移），但在高维连续动作块上仍无法生成真实多峰采样分布。
    2. 因为 $\mathcal L_{\mathrm{diff}}$ 在含噪状态 $A_t^k$ 的条件下预测期望噪声 $\mathbb E[\varepsilon\mid A_t^k, O_t]$，对应的正是条件得分场 $\nabla \log p(A_t^k\mid O_t)$（式 (8)）。中心点 $A_t^k=0$ 只是得分场的不稳定鞍点，只要初值或中途噪声有微小偏离，反向去噪流就会沿分水岭推向对应合法模态。
    3. 按式 (5) 的加权平均会将相反方向的动作块线性叠加，导致实际下发动作再次坍缩回障碍物中心附近或产生剧烈力矩拉扯。时间集成必须在模态一致性成立或确定性编码下使用。
    4. VLA 推理通常在 10–30 Hz 且主要依赖视觉信息，对毫米级刚性碰撞的瞬态力反馈存在明显感知盲区与延迟；高频底层阻抗/PD 环负责在 200–1000 Hz 维持碰撞顺应性与物理阻尼，残差 RL 则在基策略安全流形附近通过真实接触奖励修补力控细节。

## 8. 参考资料

- Ross, S., Gordon, G., & Bagnell, D. *A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning* (DAgger), AISTATS 2011（式 (2)–(3) 协变量偏移上界推导）。
- Zhao, T. Z., Kumar, V., Levine, S., & Finn, C. *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware* (ACT), RSS 2023（Action Chunking、CVAE 与时间集成）。
- Chi, C., et al. *Diffusion Policy: Visuomotor Policy Learning via Action Diffusion*, RSS 2023（DDPM 条件动作去噪、1D-CNN FiLM 与滚动时域控制）。
- Black, K., et al. *$\pi_0$: A Vision-Language-Action Flow Model for General Robot Control*, 2024；Brohan, A., et al. *RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control*, CoRL 2023。
- Ren, A. Z., et al. *Diffusion Policy Policy Optimization* (DPPO), ICLR 2025（扩散基策略的在线强化学习微调）。
