# DreamWaQ：隐式状态估计与 VAE 上下文表征

!!! abstract "本章定位"
    **学这一章到底干什么**：解决盲走足式机器人“只用显式线速度仍分不清复杂接触工况，且不想依赖额外特权教师策略路径”的表征难题。**DreamWaQ** 用变分自编码器风格的 **CENet** 从纯本体历史同时抽出显式线速度 $\hat v_t$ 与隐式动力学上下文 $z_t$，再配 **AdaBoot** 实现训练期真值速度到估计速度的平滑过渡，从而在无外部视觉传感器条件下走稳崎岖地形。
    **全章推进主线**：
    1. **为什么测准线速度还不够，必须补隐式上下文（第 1 节）**：说明同速度下不同接触与地形工况的动力学歧义，并先划清原论文 v2 与社区开源复现的结构边界。
    2. **CENet 如何通过 VAE 重参数化与三项辅助损失学出表征（第 2 节）**：拆解重参数化前向采样、速度估计/观测重建/KL 三项损失、ELBO 推导与防后验坍缩工程手段。
    3. **重参数化梯度怎么反传、不同 `detach()` 写法到底切断了谁（第 3 节）**：固定采样噪声 $\varepsilon$ 完成链式求导与标量手算验算，给出覆盖论文与社区版本的精准梯度可达矩阵。
    4. **特权 Critic 与 AdaBoot 如何协同稳住训练（第 4 节）**：厘清非对称 Critic 的降方差职责，重点纠偏 AdaBoot 概率 $p_{\mathrm{boot}}$ 的切换方向与分母防除零封装。
    5. **单轮时序闭环与真机部署裁剪（第 5 节）**：收束重置配对边界、PPO 重算对数概率的条件绑定与部署导出核查表。
    **前置知识**：[PPO 算法原理与更新](../2.核心强化学习算法/PPO算法原理与更新.md)、[HiMLoco 历史表征与原型学习](../4.历史表征与特权学习/HiMLoco历史表征与原型学习.md)

## 1. 为什么测出速度仍需要隐式上下文与版本边界

上一节的 CTS、HiMLoco 与 MoE-CTS 分别用特权蒸馏、原型对比和多专家门控压缩本体历史；但如果我们不建特权教师分支，也不做原型聚类，而是直接用生成式重建把本体历史里的接触与地形动力学压成连续潜变量，这就是 **DreamWaQ**（I Made Aswin Nahrendra et al., ICRA 2023, arXiv `2301.10602v2`）的路线。

很多人第一次看 DreamWaQ 会问：**既然已经有了显式速度估计器算出 $\hat v_t$，为什么还要多画一个 VAE 分支去学隐式上下文 $z_t$？**

考虑一个非常具体的物理工况：即便估计器极其精准地测出当前前向线速度为 $0.4\ \mathrm{m/s}$，机器人仍可能处于截然不同的动力学状态——一种是在高摩擦平地匀速小跑，另一种是前足顶到隐蔽台阶后正在高力矩蹬爬，第三种是在低摩擦湿滑地面边打滑边前移。仅靠一个三维线速度向量 $\hat v_t \in \mathbb{R}^3$，策略无法区分这些接触与地形阻尼差异，因而必须由隐式上下文潜变量 $z_t \in \mathbb{R}^{d_z}$ 补充编码本体历史 $H_t$ 中的动力学响应特征：

$$
\begin{aligned}
& H_t \longrightarrow (\hat v_t,\; z_t), \\
& a_t \sim \pi_\theta(\cdot \mid o_t,\; \tilde v_t,\; z_t)
\end{aligned}
$$

这里顺手厘清两个高频概念混淆：第一，此处的“Context”指的是**接触与地形动力学语境**，不是自然语言里的对话上下文，各维度也没有预设的人工语义标签；第二，**速度估计精度与速度指令跟踪精度是两回事**——若指令要求 $0.7\ \mathrm{m/s}$、机器人实测只跑出 $0.4\ \mathrm{m/s}$ 而估计器恰好报出 $0.4\ \mathrm{m/s}$，说明 CENet 估计完全准确，未跟上指令的问题应当回到奖励权重、摩擦系数或力矩限幅排查。

![DreamWaQ CENet VAE 重参数化与 AdaBoot 自适应引导架构](../../assets/figures/rl07_dreamwaq_cenet_adaboot.svg)

在展开数学推导之前，必须先明确**原论文 v2 与第三方社区复现代码之间的结构差异**。读代码和看论文如果不先对齐版本，后续对梯度路径的判断很容易产生矛盾：

| 结构对照点 | 原论文 v2（图 2 与正文式 7） | 社区复现 `romankalyna/dreamwaq-isaaclab`（静态核对 `cenet.py`） |
|---|---|---|
| 观测重建目标 | 预测**下一帧**本体观测 $o_{t+1}$ | 重建**当前帧**本体观测 $o_t$ |
| Decoder 输入构造 | 联合输入估计速度与潜变量 `decoder([v_hat, z])` | 单分支输入 `decoder(z)` |
| 重建损失对速度头的直接梯度 | 联合接线且未截断时**存在可达路径** | 独立分叉，`L_rec` **不经过 `vel_head`**，仅经共享编码器 |
| Actor 输入是否执行 `detach()` | 论文正文概括联合训练，未披露全部工程截断细节 | `get_actor_obs()` 明确对 $\hat v_t$ 与 $z_t$ 均执行 `detach()` |

!!! warning "版本核对红线：不要把社区复现习惯等同于原论文唯一规范"
    第三方开源复现只是工程实现样本，不可直接视为作者官方代码。凡是涉及“重建梯度是否回传速度头”或“PPO 策略梯度是否回传 CENet”，必须结合当前仓库实际的 Decoder 接线与 `detach()` 位置核实计算图。

## 2. CENet 变分重参数化与三项辅助监督目标

确定 CENet 需要同时输出 $\hat v_t$ 与 $z_t$ 后，下一个核心问题是：**如果直接用确定性自编码器映射 $H_t \to z_t$，潜空间容易出现不连续空洞，真机传感器稍有噪声就会落到训练从未覆盖的潜空间区域；但如果引入随机分布采样 $z_t \sim q_\psi(z_t \mid H_t)$，采样算子本身不可微，反向传播如何穿过随机节点？**

### 2.1 重参数化技巧与数值防爆保护

CENet 先用共享历史编码主干提取中间特征 $f_t = E_\psi(H_t)$，再分出速度头、均值头与对数方差头 $\ell_t = \log\sigma_t^2$：

$$
\hat v_t = V_\eta(f_t), \qquad \mu_t = M_\mu(f_t), \qquad \ell_t = M_\ell(f_t)
$$

通过**重参数化技巧（Reparameterization Trick）**，把随机性从网络参数中剥离到独立标准正态噪声 $\varepsilon_t \sim \mathcal{N}(0, I)$ 上，使潜变量 $z_t$ 成为关于 $(\mu_t, \sigma_t)$ 的确定性可微函数（其中 $\sigma_t = \exp(\ell_t / 2)$）：

$$
z_t = \mu_t + \sigma_t \odot \varepsilon_t, \qquad \varepsilon_t \sim \mathcal{N}(0, I)
$$

相比直接用对数导数估计 $\nabla_\phi \mathbb{E}_q[L(z)] = \mathbb{E}_q[L(z)\nabla_\phi \log q_\phi(z)]$（仅靠标量损失值做粗粒度乘权、完全丢弃 $\partial L / \partial z$ 的一阶方向指引），路径导数重参数化直接将解码器精确的 Jacobian 传回 $(\mu_t, \sigma_t)$，梯度方差降低数个数量级，单样本蒙特卡洛估计即可稳定收敛。

工程实现中必须注意两处数值边界：第一，**预测标准差 $\sigma_t$ 不等同于经过概率校准的地形风险度量**，不能将某一维 $\sigma_t$ 偏大直接解读为前方有悬崖；第二，极端碰撞瞬态可能让 `logvar` 飙升触发 `exp(logvar / 2)` 上溢，工程上应对 `logvar` 施以安全夹紧（如 $[-10.0, 4.0]$，对应 $\sigma \in [0.0067, 7.39]$）。

### 2.2 三项辅助损失、ELBO 与后验坍缩防护

CENet 的总辅助损失由显式速度回归、观测重建与先验正则三部分组成：

$$
L_{\mathrm{CE}} = L_{\mathrm{est}} + L_{\mathrm{rec}} + \beta L_{\mathrm{KL}}
$$

其中各项定义为：

$$
\begin{aligned}
L_{\mathrm{est}} &= \operatorname{MSE}(\hat v_t,\; v_t), \\
L_{\mathrm{rec}} &= \operatorname{MSE}(\hat o_{t+1},\; o_{t+1})
\end{aligned}
$$

$$
L_{\mathrm{KL}} = D_{\mathrm{KL}}\!\left(q_\psi(z_t \mid H_t)\,\|\,\mathcal{N}(0, I)\right) = \frac{1}{2}\sum_{j=1}^{d_z} \Big(\mu_j^2 + \sigma_j^2 - \log\sigma_j^2 - 1\Big)
$$

```mermaid
flowchart TD
    H["本体观测历史 H_t"] --> ENC["CENet 共享特征主干 f_t"]
    ENC --> V["速度估计头 v_hat"]
    ENC --> DIST["对角高斯参数 mu 与 logvar"]
    DIST --> Z["可微重参数化采样 z_t"]
    V --> DEC["Decoder（按论文图 2 联合接线示意）"]
    Z --> DEC
    DEC --> HAT["预测下一帧观测 o_hat_{t+1}"]
    HAT --> REC["L_rec：观测重建 MSE"]
    NEXT["真实下一帧观测 o_{t+1}"] --> REC
    V --> EST["L_est：速度估计 MSE"]
    GT["仿真真实速度 v_t"] --> EST
    DIST --> KL["L_KL：标准正态先验正则"]
    REC --> TOTAL["CENet 总辅助损失 L_CE"]
    EST --> TOTAL
    KL --> TOTAL
```

从生成模型最大似然出发，引入变分近似后验 $q_\psi(z \mid H)$ 并应用 Jensen 不等式，可导出对数似然的证据下界（ELBO）：

$$
\begin{aligned}
\log p(o \mid H) &= \log \int q_\psi(z \mid H)\frac{p(o \mid z)p(z)}{q_\psi(z \mid H)}\,dz \\
&\ge \mathbb{E}_{q_\psi(z \mid H)}\!\big[\log p(o \mid z)\big] - D_{\mathrm{KL}}\!\big(q_\psi(z \mid H)\,\|\,p(z)\big)
\end{aligned}
$$

当解码似然 $p(o \mid z)$ 取固定方差高斯分布、先验取 $\mathcal{N}(0, I)$ 时，最大化 ELBO 等价于最小化 $\operatorname{MSE}(\hat o, o) + \beta L_{\mathrm{KL}}$（$\beta$-VAE 信息瓶颈形式）。

**为何必须防范后验坍缩（Posterior Collapse）？** 当 $\beta$ 过大或 Decoder 容量过强时，优化器可以直接把 $q_\psi(z \mid H)$ 压向 $\mathcal{N}(0, I)$（即 $\mu \to 0,\; \sigma \to 1$），使 $L_{\mathrm{KL}}$ 瞬间归零，但潜变量携带了**零区分信息**。工程上常用三项防护与监控手段：

**步骤 1（KL 退火（Warm-up Annealing））**：前若干轮将 $\beta$ 从 $0$ 线性升至目标值（常见量级 `1e-3` 至 `1e-2`），先让编码器把动力学信息写入潜空间，再施加平滑约束。

**步骤 2（自由比特下限（Free Bits））**：为每个潜维度设置最小信息配额 $\lambda_{\mathrm{fb}}$，防止单维信息被彻底压零：

$$
L_{\mathrm{KL}}^{\mathrm{fb}} = \sum_{j=1}^{d_z} \max\!\Big(\lambda_{\mathrm{fb}},\; D_{\mathrm{KL}}\big(q(z_j \mid H)\,\|\,\mathcal{N}(0, 1)\big)\Big)
$$

**步骤 3（活跃维度监控（Active Units）与求值口径核对）**：定期统计各维均值的跨样本方差 $\operatorname{Var}_H(\mu_j)$，若绝大多数维度方差低于 $10^{-3}$ 说明已坍缩；同时务必核对源码对 KL 维度采用 `sum` 还是 `mean`——在 $d_z = 16$ 时二者相差 16 倍，直接决定 $\beta$ 的有效尺度。

**CENet 典型网络维度与三项辅助损失对照（教学与社区量级参考）**：

| 模块或损失项 | 典型维度 / 监督标签 | 核心职责与异常告警信号 |
|---|---|---|
| 共享历史 Encoder | $H_t$（如 `5×45 = 225`）→ `[128, 64]`（ELU） | 提取时序本体动力学特征；避免过重 Dropout 破坏时序精度 |
| 速度估计头 & $L_{\mathrm{est}}$ | `64` → `3`，监督标签为仿真真值 $v_t$ | 显式线速度估计；速度 RMSE 长期高于指令量级即告警 |
| 潜分布头 & $L_{\mathrm{KL}}$ | `64` → `16`（$\mu_t$）与 `16`（$\ell_t$），先验 $\mathcal{N}(0, I)$ | 约束潜空间连续平滑；KL 趋零但 $\operatorname{Var}_H(\mu_j) \to 0$ 即后验坍缩 |
| 重建 Decoder & $L_{\mathrm{rec}}$ | `16`（社区）或 `19`（论文）→ `45`，标签 $o_{t+1}$ 或 $o_t$ | 迫使潜变量保留动力学响应线索；部署时整体裁剪 |

## 3. 重参数化反向传播手算与 `detach()` 梯度矩阵

明确三项损失后，代码审计里最容易出错的是**梯度归属**：重参数化采样节点究竟怎么把梯度传给 $(\mu, \sigma, \ell)$？不同实现里的 `detach()` 到底切断了哪条路径、保留了哪条路径？

### 3.1 链式求导与标量数值验算

记下游重建损失传回潜变量样本的梯度为 $g_z = \frac{\partial L_{\mathrm{rec}}}{\partial z}$。**反向传播时必须沿用本次前向抽出的同一组常量噪声 $\varepsilon$**，此时噪声 $\varepsilon$ 仅作为固定缩放系数参与链式求导：

$$
\begin{aligned}
\frac{\partial L_{\mathrm{rec}}}{\partial \mu} &= g_z, \\
\frac{\partial L_{\mathrm{rec}}}{\partial \sigma} &= g_z \odot \varepsilon, \\
\frac{\partial L_{\mathrm{rec}}}{\partial \ell} &= \frac{1}{2}\, g_z \odot \sigma \odot \varepsilon
\end{aligned}
$$

由此可见，优化器学习的不是噪声 $\varepsilon$ 本身，而是**调整分布参数 $(\mu, \sigma)$ 的生成网络权重**。

用一个标量算例逐项核对：设 $\mu = 1.0,\; \sigma = 0.5,\; \varepsilon = 0.2$，线性解码器 $\hat y = w z$（当前权重 $w = 2.0$，观测标签 $y = 3.0$）：

1. **前向计算**：$z = 1.0 + 0.5 \times 0.2 = 1.1$；$\hat y = 2.0 \times 1.1 = 2.2$；损失 $L = (2.2 - 3.0)^2 = \mathbf{0.64}$。
2. **反向导数**：$\frac{\partial L}{\partial \hat y} = 2(2.2 - 3.0) = -1.6$；Decoder 权重梯度 $\frac{\partial L}{\partial w} = (-1.6)\times 1.1 = \mathbf{-1.76}$；潜变量梯度 $g_z = (-1.6)\times 2.0 = \mathbf{-3.2}$。
3. **重参数化反传**：$\frac{\partial L}{\partial \mu} = \mathbf{-3.2}$；$\frac{\partial L}{\partial \sigma} = (-3.2)\times 0.2 = \mathbf{-0.64}$；$\frac{\partial L}{\partial \ell} = \frac{1}{2}(-3.2)(0.5)(0.2) = \mathbf{-0.16}$。
4. **参数更新（学习率 $\eta = 0.01$）**：$w_{\mathrm{new}} = 2.0 - 0.01\times(-1.76) = \mathbf{2.0176}$。求出 $g_z$ 的目的是继续反传更新编码器权重，而不是把样本 $z$ 当成静态参数直接更新。

### 3.2 辅助损失与 `detach()` 精准梯度可达矩阵

```mermaid
flowchart TD
    EST["L_est"] --> V["速度输出头 vel_head"]
    V --> ENC["共享历史编码主干"]
    REC["L_rec"] --> DEC["Decoder 参数"]
    REC --> Z["潜变量分布分支 mu / logvar"]
    Z --> ENC
    REC -.->|"论文 Decoder([v_hat, z]) 版本"| V
    KL["L_KL"] --> Z
    LP["PPO 策略损失"] --> ACT["Actor 网络参数"]
    LP -.->|"社区版本 Actor 输入 detach"| SG["不回传 CENet"]
    VAL["Value Loss"] --> CRI["特权 Critic 网络"]
```

下表合并给出各辅助损失与不同 `detach()` 写法下的**直接可微依赖路径**（“有”表示计算图连通，不代表优化器已执行步进）：

| 损失或 Decoder 截断写法 | 独立速度头 `vel_head` | 潜分布头 `mu / logvar` | 共享 Encoder 主干 | Decoder |
|---|---|---|---|---|
| $L_{\mathrm{est}}$（速度估计） | **有** | 无直接路径 | **有** | 无 |
| $L_{\mathrm{KL}}$（先验正则） | 无直接路径 | **有** | **有** | 无 |
| $L_{\mathrm{rec}}$：社区 `decoder(z)`（无截断） | **无直接路径** | **有** | **有** | **有** |
| $L_{\mathrm{rec}}$：论文 `decoder([v_hat, z])`（无截断） | **有直接路径** | **有** | **有** | **有** |
| $L_{\mathrm{rec}}$：`decoder(z.detach())` | 无 | **被截断** | 无来自 $L_{\mathrm{rec}}$ 梯度 | 仅更新 Decoder |
| $L_{\mathrm{rec}}$：`decoder(cat(v_hat, z.detach()))` | **有** | **被截断** | 仍经 $\hat v$ 更新主干 | **有** |

**关键原则：`detach()` 只切断它所处那一条计算支路，绝不会冻结整个网络。** 例如社区 `dreamwaq_actor_critic.py` 在把 $\hat v_t, z_t$ 送入 Actor 前执行 `detach()`，从而隔离 PPO 策略梯度对 CENet 的干扰，但缓存中未截断的原始张量仍照常供 $L_{\mathrm{est}}, L_{\mathrm{rec}}, L_{\mathrm{KL}}$ 反传更新 CENet。同时注意：即使在 `decoder(z)` 下 $L_{\mathrm{rec}}$ 不直接经过 `vel_head`，它仍会更新共享 Encoder 主干，从而间接影响后续速度预测。

## 4. 非对称特权 Critic 与 AdaBoot 概率方向纠偏

CENet 与 Actor 接通之后，训练初期立刻会遇到一个现实矛盾：**开训前几百轮 CENet 还没收敛，$\hat v_t$ 误差极大，如果一开始就把满是噪声的 $\hat v_t$ 直接喂给 Actor，策略连站立步态都学不出来；反过来，如果全程喂给 Actor 仿真真值速度 $v_t$，真机部署时没有真值通道，策略瞬间就会崩溃。**

DreamWaQ 用两项机制协同化解这一矛盾：训练期用**非对称特权 Critic**压低优势估计方差，同时用 **AdaBoot（Adaptive Bootstrapping）** 在“真值速度引导”和“估计速度实战”之间按训练成熟度自动过渡。

### 4.1 非对称特权 Critic 的职责边界

```mermaid
flowchart TD
    PRIV["训练期特权状态（真速度 / 高程 / 接触）"] --> CRI["非对称 Critic 估值 V(x_t)"]
    CRI --> ADV["TD / GAE 优势估计"]
    REW["环境奖励 r_t"] --> ADV
    ADV --> PPO["PPO 策略损失"]
    PPO --> ACT["Actor 策略更新"]
```

特权 Critic 在训练期读取真速度、地形高程与足端接触力，仅用于降低 GAE 优势估计方差、加快策略收敛；部署上真机时 Critic 整体裁掉，绝不违反 Actor 仅依赖本体观测的部署边界。

### 4.2 AdaBoot 自适应引导与概率方向纠偏

注意概念区分：此处的 Bootstrapping 指**控制期按概率在估计输出 $\hat v_t$ 与仿真真值 $v_t$ 之间切换**，与第 1 节 TD 算法中用下一状态价值自举完全不是一回事。原论文基于并行多环境回合总奖励 $\mathbf{R}$ 的变异系数 $\operatorname{CV}(\mathbf{R}) = \sigma(\mathbf{R}) / \mu(\mathbf{R})$ 定义切换概率：

$$
\begin{aligned}
p_{\mathrm{boot}} &= 1 - \tanh\!\Big(\operatorname{CV}(\mathbf{R})\Big), \\
& b \sim \operatorname{Bernoulli}(p_{\mathrm{boot}}), \\
\tilde v_t &= b\,\hat v_t + (1 - b)\,v_t
\end{aligned}
$$

![DreamWaQ AdaBoot 自适应引导概率曲线与伯努利切换方向](../../assets/figures/rl07_dreamwaq_adaboot_curve.svg)

!!! tip "核心纠偏：p_boot 是使用估计速度 v_hat 的概率"
    - **训练早期（奖励波动大、$\operatorname{CV} = 1.0$）**：$p_{\mathrm{boot}} = 1 - \tanh(1.0) \approx \mathbf{0.238}$，约 $76\%$ 概率使用仿真真值 $v_t$ 帮 Actor 先稳住基础步态，仅约 $24\%$ 概率引入尚不成熟的 $\hat v_t$。
    - **训练稳定期（群体一致性高、$\operatorname{CV} = 0.1$）**：$p_{\mathrm{boot}} = 1 - \tanh(0.1) \approx \mathbf{0.900}$，约 $90\%$ 概率强制喂给 Actor 估计速度 $\hat v_t$，迫使策略适应真实估计误差。
    - **切忌写反方向**：若误把 $p_{\mathrm{boot}}$ 当成使用真值 $v_t$ 的概率，策略越练越依赖真值，上真机必然崩溃。

在工程落地时，若训练初期总奖励均值 $\mu(\mathbf{R}) \le 0$ 或接近零，原始 $\operatorname{CV}$ 公式会出现除零或符号反转（导致 $p_{\mathrm{boot}} > 1$）。工程上应采用分母保护与范围截断封装（非原论文显式符号）：

$$
p_{\mathrm{boot}}^{\mathrm{safe}} = \operatorname{clip}\!\left(1 - \tanh\!\left(\frac{\sigma(\mathbf{R})}{\max(|\mu(\mathbf{R})|,\; \epsilon_R)}\right),\; p_{\min},\; p_{\max}\right)
$$

典型取 $\epsilon_R = 10^{-2}$、$p_{\min} = 0.0,\; p_{\max} = 1.0$。同时必须在日志里联合监控 `adaboot/p_boot` 与 `est/vel_rmse`——如果所有机器人都原地站死不动，回合奖励方差同样极小，会导致 $\operatorname{CV} \to 0$、$p_{\mathrm{boot}}$ 过早飙升至 `0.95` 的假收敛。

## 5. 单轮训练时序闭环与部署裁剪核查

把前向采样、辅助损失、AdaBoot 与 PPO 更新拼成完整闭环后，有三条极易在工程实现中踩坑的时序与部署边界需要逐项核实：

1. **采样与更新的时间因果边界**：采样时记录的后继观测 $o_{t+1}$ 是在执行动作之后由仿真器产生的，更新阶段将其作为 $L_{\mathrm{rec}}$ 标签并不构成“行动前偷看未来”。但发生回合自动重置时，必须核对重建标签取的是**重置前的末帧观测**，绝不能把新回合的初始重置帧误配给旧回合历史。
2. **PPO 重算对数概率的条件一致性**：由于潜变量 $z_t$ 含随机采样噪声 $\varepsilon_t$ 且 $\tilde v_t$ 含伯努利掩码 $b$，PPO 多轮 Mini-batch 更新计算新策略 $\log\pi_\theta(a_t \mid o_t, \tilde v_t, z_t)$ 时，必须精确锁定采样期实际使用的 $b$ 与 $\varepsilon_t$（或缓存条件输入），否则新旧策略概率比 $r_t(\theta)$ 会引入额外采样噪声。
3. **部署裁剪与推理确定性核查**：上真机部署时**彻底裁剪** Decoder、特权 Critic、仿真真值 $v_t$ 通道、AdaBoot 切换逻辑（强制 $b = 1$）与三项辅助损失；**精确保留**观测归一化器、历史环形缓存、CENet 编码主干与 $(\hat v_t, \mu_t)$ 分支、共享 Actor 与底层 PD 接口。尤其要注意：**调用 `model.eval()` 或让 Actor 输出确定动作均值，并不会自动把 VAE 潜变量采样切换为均值 $\mu_t$**，必须在导出脚本中显式检查推理路径究竟取 $z_t = \mu_t$ 还是继续随机采样。

## 易混概念与工程红线

- **速度估计准不等于速度跟踪好**：CENet 负责估准当前真实线速度 $\hat v_t$，跟不上目标指令属于策略控制、奖励或物理限幅问题，不要把两件事混为一谈。
- **`L_KL` 归零不是收敛捷报**：后验坍缩时 $\mu \to 0,\; \sigma \to 1$ 也能拿到零 KL，必须联合监控活跃维度方差 $\operatorname{Var}_H(\mu_j)$ 与重建误差。
- **预测方差 $\sigma_t$ 不是校准地形风险**：不可直接用 $\sigma_t$ 大小作为避障或安全触发阈值。
- **AdaBoot 的 $p_{\mathrm{boot}}$ 与 TD 自举无关，且不可写反方向**：稳定期 $\operatorname{CV}$ 变小，$p_{\mathrm{boot}}$ 逼近 $1$，代表高概率切到可部署的估计速度 $\hat v_t$。
- **核对 KL 维度聚合方式与推理采样开关**：`sum` 与 `mean` 在 $d_z = 16$ 时相差 16 倍；导出真机模型前必须显式核实潜变量是取确定均值 $\mu_t$ 还是随机采样。

## 本章自测

1. 既然机器人在某时刻估计出的线速度 $\hat v_t = 0.4\ \mathrm{m/s}$ 已经完全等于物理真值，为什么仍需要在 CENet 上设计由 VAE 重参数化生成的上下文隐变量 $z_t$？
2. 把社区复现的 `decoder(z)` 与原论文图 2 的 `decoder([v_hat, z])` 放一起对照，为什么前者下重建损失 `L_rec` 无法给独立速度预测头提供直接梯度，而后者可以？仅对送往 Decoder 的 `z` 调用 `z.detach()` 会冻结整个 CENet 共享主干吗？
3. 在训练日志里观察到各并行环境回报一致性显著提升，变异系数 $\operatorname{CV}$ 从 `1.0` 跌落到 `0.1`，此时 AdaBoot 喂给 Actor 的速度输入究竟是“约 $90\%$ 靠仿真真值”还是“约 $90\%$ 靠估计速度 $\hat v_t$”？
4. 若训练日志显示 $L_{\mathrm{KL}}$ 迅速降到接近 `0`，同时各潜变量维度的跨样本方差 $\operatorname{Var}_H(\mu_j) < 10^{-4}$，发生了什么现象？应采取哪些工程防护？

??? info "自测参考解析（点击展开核对）"
    1. 仅靠线速度 $\hat v_t = 0.4\ \mathrm{m/s}$ 无法区分物理接触工况（如高摩擦平地匀速、卡脚顶坡或低摩擦打滑时所需关节力矩与落足策略完全不同）；隐式上下文 $z_t$ 用于浓缩这些速度之外的动力学响应特征。
    2. 在 `decoder(z)` 结构下，`L_rec` 的前向计算图不经过 `vel_head`，因此反向传播不存在直达速度头的梯度路径（仅经共享 Encoder 间接影响）；而联合 `decoder([v_hat, z])` 且未截断时，`L_rec` 可直接穿过速度支路回传。仅对送往 Decoder 的 `z` 执行 `z.detach()` 只切断重建损失经由 `z` 的回传，不会冻结 CENet 共享主干（`L_est`、`L_KL` 等分支仍正常更新）。
    3. 是**约 $90\%$ 靠估计速度 $\hat v_t$**。代入 $p_{\mathrm{boot}} = 1 - \tanh(0.1) \approx 0.900$，而切换式为 $\tilde v_t = b\hat v_t + (1 - b)v_t$，训练趋稳后策略逐步过渡到依赖可部署的估计速度。
    4. 发生了 **VAE 后验坍缩**（编码器忽略历史输入直接输出标准正态先验，潜变量丧失区分度）。应引入 KL 退火（Warm-up）、自由比特下限（Free Bits）或调小 $\beta$，并持续监控活跃维度方差。

## 下一章衔接

DreamWaQ 将纯本体历史表征推到了极高水准，但受信息论物理边界所限，纯本体传感器永远只能“接触碰撞之后被动修正”，无法提前看见前方一米处的深沟与高台阶。下一章 [DreamWaQ++ 多模态感知与融合](DreamWaQ_PP多模态感知与融合.md) 将拆解如何通过 HEM 历史点云对齐、PointNet 置信滤波与时空 Mixer，把前向视觉几何预判与本体动力学反馈融为一体。

### 参考资料

- I Made Aswin Nahrendra et al., *DreamWaQ: Learning Robust Quadrupedal Locomotion With Implicit Terrain Imagination via Deep Reinforcement Learning*, ICRA 2023（arXiv:2301.10602v2）
- 第三方社区复现静态参考：`romankalyna/dreamwaq-isaaclab`（`cenet.py`、`dreamwaq_actor_critic.py`）
