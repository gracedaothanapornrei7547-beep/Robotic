# HiMLoco：历史表征与双向原型学习

!!! abstract "本章定位"
    - **论文基线**：Junfeng Long et al., *Hybrid Internal Model: Learning Agile Legged Locomotion with Simulated Robot Response*, arXiv:2312.11460（官方代码 `InternRobotics/HIMLoco` 核对提交 `ef289acaa62795009363b7b819c9186690630441`）。
    - **核心突破**：不维护特权教师策略，仅靠历史编码器从过去数拍本体观测中同时提取显式线速度 $\hat v$ 与双向原型隐式响应 $z_H$，解决单靠速度无法分辨接触工况的不可辨识困境。
    - **前置依赖**：[PPO 算法原理与更新](../2.核心强化学习算法/PPO算法原理与更新.md)、[足式 RL 接口与 Sim2Real](../3.足式RL系统与奖励工程/足式RL接口与Sim2Real.md)。
    - **代码验证**：`code/rl/test_rl_algorithms.py`（`test_pd_position_torque_and_him_swav_loss`）。

## 1. 物理瓶颈：为什么只估线速度依然“看走眼”

在没有前向相机与特权高程图的盲走四足中，最朴素的表征思路有两条：要么让 Actor 直接吞下数百维本体历史窗口 $H_t$ 靠奖励端到端硬学，要么先训练一个里程计估计机身线速度 $\hat v$ 再喂给 Actor。然而前者在稀疏且延迟的奖励下极难拆解“电机指令 $\to$ 接触响应”的物理因果；后者则立刻撞上 <span class="ekf-key">同速异境不可辨识困境</span>。

设想机器人正以完全相同的 $0.4\ \mathrm{m/s}$ 前向速度行进，但脚下分别处于三种物理状态：高摩擦硬地匀速小跑、泥地脚底持续打滑空转、以及前足顶着隐蔽台阶硬撑蹬爬。三维速度估计 $\hat v$ 把三种状态压成同一个向量 $[0.4, 0, 0]^{\mathrm T}$，Actor 收到相同输入却必须输出截然不同的关节力矩。

HiMLoco（Hybrid Internal Model，混合内部模型）的解法是让历史编码器 $E_{\mathrm{HIM}}$ 并行输出**显式速度**与**隐式动力学响应**两路特征：

$$
\begin{aligned}
(\hat v,\, z_H) &= E_{\mathrm{HIM}}(H_t), \\
a_t &\sim \pi_\theta(\cdot \mid o_t,\, \hat v,\, z_H)
\end{aligned}
\tag{1}
$$

| 输出分量 | 物理角色 | 不可替代性 |
|---|---|---|
| **显式线速度 $\hat v\in\mathbb R^3$** | 具有明确量纲的估计速度（含配置缩放） | 与指令 $(v_x^{\mathrm{cmd}},v_y^{\mathrm{cmd}},\omega_z^{\mathrm{cmd}})$ 比对，判定是否达到目标速率 |
| **隐式响应特征 $z_H\in\mathbb R^{d_z}$** | 历史“动作—响应”残差的抽象编码 | 区分同速度下的打滑摩擦、软地面陷落与外力扰动（无人工逐维语义标签） |

整体架构与物理闭环如图 1 所示：

![HiMLoco 混合内部模型架构与闭环反馈](../../assets/figures/himloco_architecture.svg)

*图 1　HiMLoco 架构与物理闭环：实线为主干部署推理链，红色虚线框内的步后切片、原型矩阵与 Critic 仅在训练期运行；紫色底部回线构成时间闭环。*

## 2. 没有环境标签怎么学 $z_H$：步后速度配对与 SwAV 双向原型 {: .derivation-heading }

$\hat v$ 可以直接拿仿真真值速度监督，但 $z_H$ 没有任何现成标签——仿真器里并不存在一个叫做“综合动力学处境”的真值数组。HIM 巧妙利用物理世界的因果连续性来构造自监督信号。

### 2.1 显式速度监督与“步后配对”源码陷阱

记批次大小为 $B$，速度分支最小化均方误差：

$$
L_{\mathrm{vel}} = \frac{1}{B}\sum_{i=1}^{B}\frac{1}{3}\left\|\hat v_i - v_{\mathrm{label},i}\right\|_2^2
\tag{2}
$$

!!! warning "复现源码必查：标签时刻与速度缩放"
    在官方提交 `ef289ac...` 的 `him_on_policy_runner.py` 中，Runner 先用**动作前历史 $H_t$** 采样动作并推进物理仿真一步，再从**步后特权观测切片**提取缩放后的真实线速度作为 $v_{\mathrm{label}}$——绝对不是用速度指令 $v^{\mathrm{cmd}}$ 当标签！若缩放系数为 `lin_vel_scale = 2.0`，不仅式 (2) 损失相对权重隐性放大 $4$ 倍，送入 Actor 的 $\hat v$ 也处于放大尺度，部署时绝不可擅自除回。

### 2.2 步后物理响应双向原型预测与 Sinkhorn 防塌缩

如果编码器真正读懂了历史 $H_t$ 中正在发生的打滑或阻力，它应当能预测紧接着下一拍身体物理状态属于哪一类动力学模式；反之，看到步后物理响应也应能对应回同一类模式。为此，HIM 引入共享的可学习原型矩阵 $C=[c_1,\dots,c_K]\in\mathbb R^{d\times K}$ 与两条分支：
- **历史侧（Source）**：读取动作前历史 $H_t$，输出潜在向量 $z_s\in\mathbb R^d$；
- **后继侧（Target）**：读取步后物理状态特征切片（官方提交去掉速度指令、保留真线速度，并非原封不动复制下一帧 Actor 观测），输出 $z_n\in\mathbb R^d$。

将 $Z_s, Z_n\in\mathbb R^{d\times B}$ 各列与 $C$ 各列 L2 归一化至单位超球面，内积即余弦相似度，经温度 $\tau_{\mathrm{temp}}>0$ 做 Softmax 得到预测概率（双向机制见图 2）：

$$
\begin{aligned}
S_s &= Z_s^{\mathrm T} C, \\
S_n &= Z_n^{\mathrm T} C, \\
P_{s,ik} &= \frac{\exp(S_{s,ik}/\tau_{\mathrm{temp}})}{\sum_{j=1}^{K}\exp(S_{s,ij}/\tau_{\mathrm{temp}})}, \\
P_{n,ik} &= \frac{\exp(S_{n,ik}/\tau_{\mathrm{temp}})}{\sum_{j=1}^{K}\exp(S_{n,ij}/\tau_{\mathrm{temp}})}
\end{aligned}
\tag{3}
$$

![SwAV 双向原型交叉预测](../../assets/figures/rl07_himloco_swav_sinkhorn.svg)

*图 2　SwAV 双向原型机制：历史侧与步后侧通过共享原型矩阵打分，软目标 $Q_s,Q_n$ 经 Sinkhorn 均衡分配并停梯度锁定，双方交叉猜测对方的软分配。*

若直接对得分矩阵取 `argmax` 生成硬目标，训练初期所有样本会瞬间坍缩进同一个“万能原型”，损失归零但 $z_H$ 彻底退化。SwAV 通过熵正则最优传输约束整个批次内每个原型分得相等的总质量 $\frac{1}{K}$：

$$
\begin{aligned}
\max_{Q\in\mathcal U}\ & \operatorname{Tr}(Q^{\mathrm T} C^{\mathrm T} Z) + \varepsilon_{\mathrm{ot}} H(Q), \\
\mathcal U &= \left\{Q\ge 0 \;\middle|\; Q\mathbf 1_B = \tfrac{1}{K}\mathbf 1_K,\; Q^{\mathrm T}\mathbf 1_K = \tfrac{1}{B}\mathbf 1_B\right\}
\end{aligned}
\tag{4}
$$

对拉格朗日函数求偏导 $\partial \mathcal L / \partial Q_{ki} = (C^{\mathrm T}Z)_{ki} - \varepsilon_{\mathrm{ot}}(\log Q_{ki}+1) - \alpha_k - \beta_i = 0$，即得吉布斯缩放解 $Q^* = \operatorname{Diag}(u)\exp(C^{\mathrm T}Z/\varepsilon_{\mathrm{ot}})\operatorname{Diag}(v)$。工程上用 3 轮 **Sinkhorn–Knopp 交替行列归一化**（先按样本减去行最大值防指数上溢，最后整体乘 $B$ 转置使每样本行和为 1）并在 `no_grad()` 下锁定为监督目标 $Q_s,Q_n$。

!!! example "数值算例｜Sinkhorn 如何救回原型塌缩"
    设 $B=2, K=2, \varepsilon_{\mathrm{ot}}=0.2$，两样本打分均偏向原型 0（样本 0：$[0.90, 0.40]$；样本 1：$[0.75, 0.55]$）。直接 `argmax` 将两者全部分给原型 0（均值 $1.00 / 0.00$，原型 1 彻底闲置）；经过 3 轮 Sinkhorn 交替归一化后：

| 样本 | 原型 0 / 1 打分 | `argmax` 硬分配 | 3 轮 Sinkhorn 软分配 |
|---|---|---|---|
| 样本 0 | 0.90 / 0.40 | [1.0000, 0.0000] | [0.6801, 0.3199] |
| 样本 1 | 0.75 / 0.55 | [1.0000, 0.0000] | [0.3217, 0.6783] |
| 原型平均 | — | 1.0000 / 0.0000 | 0.5009 / 0.4991 |

`argmax` 塌缩与 Sinkhorn 软分配对照如图 3 所示：

![Sinkhorn 算例：argmax 塌缩与软分配](../../assets/figures/himloco_sinkhorn_example.svg)

*图 3　$B=2, K=2, \varepsilon_{\mathrm{ot}}=0.2$ 下 `argmax` 塌缩（左）与 Sinkhorn 批次均衡分配（右）的对照：批次均分并不强制单样本均分。*

### 2.3 双向交换损失与梯度真相

锁定软目标后，历史侧预测 $P_s$ 对齐后继目标 $Q_n$，后继侧预测 $P_n$ 对齐历史目标 $Q_s$：

$$
L_{\mathrm{swap}} = -\frac{1}{2}\operatorname{mean}\big(Q_s\odot\log P_n + Q_n\odot\log P_s\big)
\tag{5}
$$

对打分 $S_s, S_n$ 求偏导并利用行和 $\sum_j Q_{n,ij}=1$，得到简洁残差梯度：

$$
\begin{aligned}
\frac{\partial L_{\mathrm{swap}}}{\partial S_{s,ik}} &= -\frac{1}{2BK\tau_{\mathrm{temp}}}\big(Q_{n,ik}-P_{s,ik}\big), \\
\frac{\partial L_{\mathrm{swap}}}{\partial S_{n,ik}} &= \frac{1}{2BK\tau_{\mathrm{temp}}}\big(P_{n,ik}-Q_{s,ik}\big)
\end{aligned}
\tag{6}
$$

> **核心读码纠偏**：==`detach()` 锁定的仅仅是 Sinkhorn 软目标 $Q_s, Q_n$，绝不是冻结后继侧编码器！== 由式 (6)，只要预测 $P_n\ne Q_s$，梯度就会沿 $S_n=Z_n^{\mathrm T}C$ 照常更新后继侧编码器与原型矩阵 $C$。

## 3. 梯度隔离设计取舍与为什么不用 InfoNCE

### 3.1 Actor 入口 `detach()` 的取舍

HiMLoco 官方基线在 $(\hat v, z_H)$ 进入 Actor 前显式调用 `detach()`，彻底阻断 PPO 策略梯度回传进历史编码器（图 4）。这样做的工程收益是==表征模块专注还原真实物理动力学，不被早期高方差的奖励梯度拉偏==；代价是表征不针对特定任务奖励做微调——如果原型监督遗漏了任务关键线索，Actor 只能靠自身权重消化。

![梯度隔离：三组损失各更新谁](../../assets/figures/himloco_gradient_isolation.svg)

*图 4　HiMLoco 梯度隔离归属：速度与原型损失共同塑造编码器，PPO 策略损失因入口 `detach()` 仅更新 Actor。*

读官方 `him_ppo.py` 源码时须注意两处细节：第一，虽然 Actor 全程不读特权输入，但训练期的 Critic、速度真值 $v_{\mathrm{label}}$ 及步后切片均使用了仿真特权真值，因此 HiMLoco 应准确表述为**部署期无特权**，而非训练期零特权；第二，官方 PPO 优化器参数列表形式上包含挂载在 Actor–Critic 下的 Estimator，它没被 PPO 改写全靠入口 `detach()` 截断与 `zero_grad` 调度配合。

### 3.2 为什么 4096 并行仿真选 SwAV 而不用 InfoNCE

直觉上最常见的对比学习是 InfoNCE（把同一机器人的历史与步后当正对，其他机器人当负样本）。但在 $B=4096$ 并行四足环境中，同一拍可能有超过一半（如 $p=0.5$，即约 $2048$ 台）机器人在平地上以相近速度平稳小跑。InfoNCE 强行把这 $2048$ 个同类正常样本当作负样本往外推，产生灾难性的**假阴性撕裂**；而 SwAV 设定 $K=64 \ll B$ 个原型，允许同类步态聚入同一原型簇内共享表征，同时借 Sinkhorn 防止全部样本挤进单一原型。

| 对比维度 | SwAV 双向原型（HiMLoco） | InfoNCE 对比学习 | BYOL / SimSiam |
|---|---|---|---|
| 防塌缩机制 | Sinkhorn 批次原型均分 | 大批量显式负样本推斥 | 非对称预测头 + 动量编码器 |
| 并行仿真假阴性风险 | **低**（同类步态共享原型） | **极高**（同批平地互推为负样本） | 低 |
| 批次依赖度 | 中（需足够样本覆盖 $K$ 个原型） | 极高（依赖极大负样本队列） | 低 |

## 4. 部署裁剪、超参起点与失效边界

上真机部署时，仅保留图 5 左侧的本体历史缓存、历史编码器（输出 $\hat v, z_H$）与确定性 Actor；步后切片、后继侧编码器、原型矩阵 $C$、Sinkhorn 分配与 Critic 全部裁掉，不存在“部署偷看未来”。同时必须对齐 Reset 历史填充方式与速度缩放系数。

![部署边界：保留与裁剪](../../assets/figures/himloco_deployment_boundary.svg)

*图 5　HiMLoco 训练期全栈（右半训练支路全裁剪）与真机部署推理链（左半）的边界对照。*

| 关键超参 | 工程起始参考 | 过小/过短症状 | 过大/过长症状 |
|---|---|---|---|
| 历史窗口 $H$（50 Hz） | 5–10 步（0.10–0.20 s） | 分不清传感瞬间脉冲与持续打滑 | 维度膨胀、地形切换拖尾滞后 |
| 隐特征维数 $d_z$ | 16–32 维 | 响应信息瓶颈 | Actor 过拟合仿真噪声 |
| 原型数量 $K$ | 16–64（且 $K\ll B$） | 异质工况被迫合并 | 单原型统计稀疏、均分硬凑样本 |
| 温度 $\tau_{\mathrm{temp}}$ | 0.05–0.2 | 预测过尖、梯度放大 $1/\tau$ | 监督信号过平 |
| 熵正则 $\varepsilon_{\mathrm{ot}}$ | 约 0.05（3 轮迭代） | 软目标指数易上溢 | 软分配退化为均匀分布 |

**失效边界**：若批次内工况极度单一（全平地巡航），Sinkhorn 强行均分会把相同平地样本硬拆进多个原型制造虚假区分；若仿真摩擦或电机延迟与真机偏离过大，历史编码器输出的 $z_H$ 会整体漂移至 Actor 未见过区域。

## 5. 自测题

1. 既然已有显式线速度估计 $\hat v$，为什么还必须引入没有明确物理语义的隐式响应向量 $z_H$？
2. 训练期用步后状态切片训练后继侧编码器，为什么部署时不会构成“偷看未来”？
3. 在官方提交 `ef289ac...` 的双向原型损失中，后继侧编码器到底会不会被更新？真正被停止梯度的是什么？
4. 在 4096 并行平地四足训练中，为什么 SwAV 原型分配比 InfoNCE 更适合提取步态表征？

??? example "参考解析"
    1. 三维速度无法消除工况多义性：相同 $0.4\ \mathrm{m/s}$ 速度下，平地轻载、泥地打滑与顶外力蹬爬需要完全不同的关节力矩；$z_H$ 用来编码这些速度之外的接触动力学语境。
    2. 步后切片、后继侧编码器、原型矩阵 $C$ 与 Sinkhorn 迭代均位于训练期自监督分支，部署时彻底剥离；上机后仅运行读动作前历史 $H_t$ 的历史编码器（图 5）。
    3. 会被更新。真正 `detach()` 锁定的是 Sinkhorn 软分配目标 $Q_s, Q_n$；只要预测 $P_n \ne Q_s$，梯度仍沿式 (6) 更新后继侧编码器与原型矩阵 $C$。
    4. 并行仿真中大量机器人同时在相同平地以相近速度行走，InfoNCE 把这些正常同类样本互当负样本推远导致严重假阴性；SwAV 允许同类工况共享原型簇，并通过 Sinkhorn 批次均衡防止全部样本坍缩至单原型。

## 6. 参考资料

- Long, J., et al. *Hybrid Internal Model: Learning Agile Legged Locomotion with Simulated Robot Response*, arXiv:2312.11460（官方仓库 `InternRobotics/HIMLoco` commit `ef289acaa62795009363b7b819c9186690630441`）。
- Caron, M., et al. *Unsupervised Learning of Visual Features by Contrasting Cluster Assignments* (SwAV), NeurIPS 2020.
- Cuturi, M. *Sinkhorn Distances: Lightspeed Computation of Optimal Transport*, NeurIPS 2013.
