# CTS：并发师生强化学习

!!! abstract "本章定位"
    - **论文基线**：Hongxi Wang et al., *Concurrent Teacher–Student Reinforcement Learning for Legged Locomotion*, arXiv:2405.10830v2（并发师生训练与共享策略头结构）。
    - **核心突破**：用“教师环境组与学生环境组同循环并行采样 + 同状态隐特征蒸馏 + 共享策略头容错”替代易引发协变量偏移的两阶段离线蒸馏，在利用特权信息抬高探索上限的同时使策略天生适应学生噪声分布。
    - **前置依赖**：[PPO 算法原理与更新](../2.核心强化学习算法/PPO算法原理与更新.md)、[HiMLoco 历史表征与原型学习](HiMLoco历史表征与原型学习.md)。
    - **下游去向**：[MoE-CTS 多专家门控表征](MoE_CTS多专家门控表征.md)。

## 1. 信息不对称困境与双路径并发架构

仿真环境能无代价读取机身真线速度、足底真实摩擦与局部高程图等特权状态 $x_t^{\mathrm{priv}}\in\mathbb R^{d_P}$；真机部署时却只剩本体传感器与历史窗口 $H_t\in\mathbb R^{d_H}$。如何把仿真特权信息的红利搬上无特权真机，传统上有两条各有缺陷的老路：
- **纯非对称 Actor–Critic**：仅让 Critic 看特权信息，策略全程只吃本体观测；在复杂地形初期，策略很难凭空从高噪声本体历史里摸索出救车动作。
- **两阶段师生蒸馏**：先训出特权教师策略，再冻结教师离线做行为克隆蒸馏给学生。由于特权教师几乎总是走在安全轨迹上，==学生从未学过“脚底打滑、即将仰翻时如何救车”==，真机微扰一旦偏离安全域便呈平方级雪崩发散。

CTS 的设计切入点极巧：==教师与学生不再是两个独立策略网络，而是共享同一个策略头 $\pi_\theta$ 的两条并发条件路径==。在同一轮 GPU 并行仿真循环中，一部分环境运行特权教师编码器 $E_T$，另一部分环境运行本体历史学生编码器 $E_S$，两者输出同维潜变量后共同接入同一个共享策略头：

$$
\begin{aligned}
z_T &= E_T(x_t^{\mathrm{priv}};\psi_T), \\
z_S &= E_S(H_t;\psi_S), \qquad z_T, z_S \in \mathbb R^D
\end{aligned}
\tag{1}
$$

$$
a_t \sim \pi_\theta(\,\cdot\mid [z, o_t]\,), \qquad z = \begin{cases} z_T, & \text{教师组样本} \\ \operatorname{sg}(z_S), & \text{学生组样本} \end{cases}
\tag{2}
$$

其中 $\operatorname{sg}(\cdot)$ 为停止梯度算子（`detach()`），前向接线如图 1 所示：

![CTS 双路径前向](../../assets/figures/cts_02_dual_path.svg)

*图 1　CTS 双路径前向接线：教师与学生编码器各自产出同维潜变量，与当前观测 $o_t$ 拼接后共同驱动同一共享策略头，各自在仿真中采集真实交互轨迹。*

## 2. 四条梯度路由与同状态配对红线 {: .derivation-heading }

既然教师编码器也没有人工监督标签，它学什么？学生编码器又如何保证不把教师拉偏？答案全在四条精细隔离的梯度路由里：

**1. 教师组 PPO 通道（奖励倒逼表征）**：教师组执行动作拿到奖励与 GAE 优势后，PPO 策略梯度穿过共享策略头直接更新教师编码器参数 $\psi_T$：

$$
\frac{\partial \mathcal{L}_{\mathrm{clip}}^{\mathrm{teacher}}}{\partial \psi_T} = \frac{\partial \mathcal{L}_{\mathrm{clip}}^{\mathrm{teacher}}}{\partial z_T}\,\frac{\partial z_T}{\partial \psi_T}
\tag{3}
$$

教师不需要重构高程图或摩擦系数，只需学出**最有利于当前控制动作的压缩表征**（代价是教师靶心随共享策略头一起动态演化）。

**2. 学生组 PPO 通道（只训策略头容错，不改学生编码器）**：式 (2) 在学生潜变量进入策略头前施以 $\operatorname{sg}(z_S)$，防止高方差强化学习梯度拉扯学生特征对齐；但学生环境的摔倒与救车轨迹仍通过 PPO 更新共享策略头 $\pi_\theta$，==迫使策略头学会在带噪声、略模糊的学生潜变量 $z_S$ 上依然输出稳健动作==。

**3. 同状态配对蒸馏通道（只更新学生编码器）**：在学生环境运行到的每一个真实状态（包括踉跄瞬间），仿真器同步打包该环境同一拍的本体历史 $H_t$ 与特权观测 $x_t^{\mathrm{priv}}$，最小化同状态潜变量均方误差（若代码按维度求和则相差 $D$ 倍尺度）：

$$
L_{\mathrm{latent}} = \mathbb E_{\text{student}}\left[\frac{1}{D}\lVert z_S - \operatorname{sg}(z_T)\rVert_2^2\right]
\tag{4}
$$

对靶心施加 $\operatorname{sg}(z_T)$ 是为了防止师生双双坍缩为零常向量（同状态配对原则见图 2）。**严禁从另一台教师机器人抓取 $z_T$ 配对当前学生样本**——姿态与接触错位会直接喂入虚假标签。

**4. 共享价值网络通道**：训练期 Critic 接入特权状态与截断后的潜变量 $V_\phi(x_t^{\mathrm{priv}}, \operatorname{sg}(z_t))$（如 Go2 MoE-CTS 实现），仅更新 $\phi$ 以压低优势方差，部署时整体裁掉（四条梯度通道总览见图 3）。

![同状态配对蒸馏](../../assets/figures/cts_03_same_state_pairing.svg)

*图 2　同状态配对原则：必须对同一台学生机器人在同一仿真拍采集的 $(H_t, x_t^{\mathrm{priv}})$ 计算对齐损失，且单向更新学生编码器。*

![CTS 梯度路由](../../assets/figures/cts_04_gradient_routing.svg)

*图 3　CTS 四条梯度通道全图：教师编码器听命于 PPO，学生编码器只听命于同状态蒸馏，共享策略头同时接收两组 PPO 梯度锻造鲁棒性。*

## 3. 协变量偏移缩减、`teacher_env_ratio` 真相与蒸馏物理下界

### 3.1 为什么在线纠偏把误差从 $\mathcal O(\epsilon T^2)$ 压至 $\mathcal O(\epsilon T)$

按经典 DAgger 模仿分析，若学生单步犯错概率为 $\epsilon$，两阶段离线克隆一旦在某步偏离教师安全轨迹，余下最多 $T$ 步全部落入未见过分布而付出累计代价，期望差距呈时间平方恶化：

$$
\begin{aligned}
J(\pi_S) - J(\pi_T) &\le \mathcal O(\epsilon T^2) \quad \text{（离线克隆）}, \\
J(\pi_S) - J(\pi_T) &\le \mathcal O(\epsilon T) \quad \text{（在线同状态纠偏）}
\end{aligned}
\tag{5}
$$

例如 $\epsilon=0.01,\ T=100$ 时，$\epsilon T^2 = 100$（量级已接近全程失控上限），而在线纠偏仅为 $\epsilon T = 1$。更重要的是，若共享策略头对潜变量输入具有 Lipschitz 常数 $L_\pi$，则动作偏差满足：

$$
\lVert a_S - a_T\rVert \le L_\pi\,\lVert z_S - z_T\rVert = L_\pi\sqrt{D\,L_{\mathrm{latent}}^{(1)}}
\tag{6}
$$

学生组 PPO 同步更新共享策略头，本质上是在学生分布上直接压低有效敏感度 $L_\pi$（协变量偏移对比见图 4）。

![协变量偏移与在线纠偏](../../assets/figures/cts_05_covariate_shift.svg)

*图 4　分布覆盖对比（示意）：离线蒸馏（左）一旦偏离教师安全带便无标签纠偏；CTS 学生（右）在自身真实分布上获得同状态在线靶心。*

### 3.2 `teacher_env_ratio` 改的是样本数与显存，不是损失权重

以公开 Go2 默认配置 $N_{\mathrm{env}}=16384$、`teacher_env_ratio` $r_T=0.75$ 为例（教师 12288 台、学生 4096 台）。切忌把 $0.75$ 误读为教师策略损失占 $75\%$ 权重——典型源码在师生子集各自求均值后 1:1 相加：

$$
\mathcal L_{\mathrm{policy}} = \frac{1}{|B_T|}\sum_{i\in B_T}\ell_i^{\mathrm{clip}} + \frac{1}{|B_S|}\sum_{j\in B_S}\ell_j^{\mathrm{clip}}
\tag{7}
$$

$r_T$ 真正改变两件事：
1. **梯度估计方差**：$r_T=0.75$ 时师生样本比 $3:1$，学生侧 $1:1$ 等权损失由仅占 $25\%$ 的样本估计，梯度标准差是教师侧的 $\sqrt{3}\approx 1.73$ 倍，配比过高时学生更新噪声明显增大。
**2. 历史张量显存开销**：教师环境无需缓存长历史，只有 $(1-r_T)N_{\mathrm{env}}$ 台学生环境需存 $T=24$ 步、$d_H=450$ 维的 float32 历史张量：

$$
\mathrm{Mem}_{\mathrm{hist}} = 4\cdot (1-r_T) N_{\mathrm{env}}\cdot T\cdot d_H\ \text{bytes}
\tag{8}
$$

$r_T=0.75$ 时仅需 $168.75\ \mathrm{MiB}$，相比纯学生环境（$r_T=0$ 需 $675.00\ \mathrm{MiB}$）省下 $506.25\ \mathrm{MiB}$ 显存（各比例显存对照见图 5）。

![历史缓存显存对比](../../assets/figures/cts_06_history_memory.svg)

*图 5　不同教师环境占比下的学生历史张量显存占用（16384 并行环境、24 步、450 维、FP32）。*

### 3.3 蒸馏损失为什么降不到零：条件方差分解

看到 `L_latent` 停在 $0.05$ 降不下去就盲目加大蒸馏权重，是高频误区。令条件均值 $m(H_t)=\mathbb E[z_T\mid H_t]$，利用塔式期望消去交叉项 $\mathbb E[(z_S-m(H_t))^{\mathrm T}(m(H_t)-z_T)]=0$，式 (4) 严格分解为两项：

$$
L_{\mathrm{latent}} = \frac{1}{D}\mathbb E\lVert z_S - m(H_t)\rVert_2^2 + \frac{1}{D}\mathbb E\,\mathrm{tr}\,\mathrm{Cov}(z_T\mid H_t)
\tag{9}
$$

==第二项完全独立于学生网络==：只要同一段历史可能对应多个不可观测的特权状态（如脚前未踩到的深坑高度），由数据处理不等式 $I(z_S;x_t^{\mathrm{priv}})\le I(H_t;x_t^{\mathrm{priv}})$，条件方差就构成不可逾越的非零物理下界。过度加大权重只会迫使学生死记硬背训练环境的伪相关噪声，反伤真机泛化。

## 4. 两步串行调度、选型对比与部署裁剪

“并发（Concurrent）”指师生同处交互闭环协同演化，但在代码层面（如 `on_policy_runner_cts.py`）每轮 Iteration 仍分**两步串行、两个独立优化器**（图 6）：① 先遍历合并 Rollout 执行多 Epoch PPO 更新（同步更新 $E_T$、$\pi_\theta$ 与 $V_\phi$）；② 再仅取学生子集的同状态配对 $(H_t,x_t^{\mathrm{priv}})$，无梯度计算 $z_T$ 作为靶心，用独立优化器更新 $E_S$。

![训练调度与部署裁剪](../../assets/figures/cts_07_schedule_deploy.svg)

*图 6　CTS 单轮训练的两步串行更新顺序（上）与上真机时唯一保留的无特权推理链（下）。*

| 对比维度 | 纯非对称 AC | 两阶段离线师生 | 并发 CTS |
|---|---|---|---|
| 训练阶段数 | 1 | 2（先教师、再离线蒸馏） | 1（同循环协同） |
| 协变量偏移风险 | 无蒸馏漂移，但缺特权探索引导 | 高（$\mathcal O(\epsilon T^2)$） | **低**（$\mathcal O(\epsilon T)$ + 策略头容错） |
| 最高工程风险 | 探索收敛慢 | 学生未见过失稳状态 | 师生掩码错位或跨机错误配对 |

**部署核验红线**：彻底剔除 $E_T$、特权观测拼装、Critic 与两个优化器；仅保留学生输入归一化、历史环形缓冲、$E_S$ 与 $\pi_\theta$（核对拼接顺序是 $[z_S,o_t]$ 还是 $[o_t,z_S]$），导出的 TorchScript/ONNX 动作误差应控制在 $<10^{-5}$ 量级。

## 5. 自测题

1. 教师编码器没有任何人工标签，它依靠哪条梯度通道学出特权表征？为什么这要求策略头先具备一定能力？
2. 为什么监督学生潜变量的靶心必须同机同拍采集？若误从教师环境池随机抽取 $z_T$ 配对会有什么后果？
3. `teacher_env_ratio = 0.75` 时，教师组策略损失是否占总损失的 $75\%$ 权重？它实际改变了什么？
4. 既然学生编码器在策略头入口被 `detach()` 切断了 PPO 梯度，为什么仍不能去掉学生环境采样、只用纯教师环境训练再离线蒸馏？

??? example "参考解析"
    1. 依靠教师组 PPO 策略损失经共享策略头回传的梯度（式 (3)）。教师表征好坏取决于策略头能否把奖励信号有效反传回来，训练极早期策略头尚弱时教师靶心自身也在移动。
    2. 同状态配对要求本体历史与特权状态描述同一物理时刻的同一机器人（图 2）；跨环境配对导致姿态与接触完全错位，系统性喂入错误监督标签。
    3. 不是。式 (7) 中师生两组策略损失各自求均值后 1:1 相加。`0.75` 改变的是样本数量分布（学生组梯度估计噪声放大 $\sqrt{3}\approx 1.73$ 倍）以及学生历史缓存显存（式 (8)）。
    4. 第一，学生环境亲自跑出的踉跄与恢复轨迹提供了学生分布内的同状态纠偏样本，消除了 $\mathcal O(\epsilon T^2)$ 漂移；第二，学生样本的 PPO 梯度直接更新共享策略头，迫使策略头学会在带误差的 $z_S$ 下稳健控制（式 (6)）。

## 6. 参考资料

- Wang, H., et al. *Concurrent Teacher–Student Reinforcement Learning for Legged Locomotion*, arXiv:2405.10830v2.
- Ross, S., Gordon, G., & Bagnell, D. *A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning* (DAgger), AISTATS 2011.
- Go2 实现对照：`actor_critic_moe_cts.py`、`moe_cts.py`、`on_policy_runner_cts.py`。
