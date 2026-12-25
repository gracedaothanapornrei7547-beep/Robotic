# MPC 与 WBC 耦合架构及 OCS2 工程落地

!!! abstract "本章定位"
    - **本课唯一核心重点**：打通“传感器 18D KF 状态估计 $\to$ 高层低频 MPC/NMPC 前瞻规划 $\to$ CMM 全导数数学桥接 $\to$ 中层高频 WBC 动力学反演 $\to$ 底层电机混合执行”的**三层异步多频全闭环工程架构**，并完成第五大章全控制体系的公式链收束。
    - **承上启下**：前面七节分别构建了状态反馈与经典控制、机械臂模型控制、交互力控制、LQR、Convex MPC、NMPC 与 WBC 等核心模块；本章作为第五大章收官之课，重点回答“**这些不同频率、不同模型维度的算法如何严丝合缝地拼接到同一台真实机器人上稳定运行**”，并厘清 `OCS2 + legged_control` 开源架构中的异步延迟补偿、接触防抖与饱和降级红线。
    - **已知输入**：传感器原始观测（IMU、关节编码器、触地状态）、遥控速度指令 $(v_x^{\mathrm{ref}}, v_y^{\mathrm{ref}}, \omega_z^{\mathrm{ref}})$ 与步态周期相位。
    - **求解目标**：厘清跨层已知量/未知量边界与信号维度流，零跳步推导 NMPC 五类参考到 WBC 三大任务的数学转换，并掌握多频异步工程部署与全章独立验收体系。
    - **前置知识**：[Convex MPC](../7.模型预测控制/Convex_MPC.md)、[NMPC 与 SQP](../7.模型预测控制/NMPC与SQP.md)、[全身控制 WBC 与 HQP](全身控制WBC与HQP.md)、[经典卡尔曼滤波 KF](../../04_感知与状态估计/1.滤波式状态估计/经典卡尔曼滤波KF.md)

## 1. 三层分离哲学与跨层架构总览

将复杂足式机器人控制拆分为多层异步架构，并非人为堆砌模块，而是由**物理模型精度与实时算力约束之间的根本矛盾**决定的。整套现代足式控制体系遵循一条高度统一的设计主线：**物理模型层级决定优化变量 $\to$ 优化问题构建决定数学形式 $\to$ 异步多频执行落地电机**。

| 控制层级 | 典型运行频率 | 动力学模型与维度 | 核心优化形式与输出 | 不可替代的物理职责 |
|---|---:|---|---|---|
| **高层前瞻层** | $50\text{–}100\ \mathrm{Hz}$ | 13D SRBD（Convex MPC）或 24D CMM（NMPC） | 凸 QP 或 Multiple Shooting SQP；输出未来轨迹与接触力参考 | 向前预瞻 $0.5\text{–}1.0\ \mathrm{s}$，保障多步不倾倒与步态接触可行 |
| **中层瞬时层** | $500\text{–}1000\ \mathrm{Hz}$ | 36D 全身多刚体动力学（42D WBC 变量） | 单帧 QP / HQP；输出动力学一致前馈力矩 $\tau_{\mathrm{WBC}}$ | 依据最新实测状态与完整关节惯量、力矩硬限幅反演可执行力矩 |
| **底层执行层** | $\ge 1000\ \mathrm{Hz}$ | 12D 独立关节电机驱动环 | 混合关节控制律 $\tau_{\mathrm{cmd}} = \tau_{\mathrm{WBC}} + K_p e_q + K_d e_{\dot q}$ | 抑制高频扰动、通信抖动与末级力矩/功率安全限幅 |

工业与开源界围绕上述三层演化出两条经典组合链路：

- **Convex MPC + WBC**：高层 13D SRBD MPC 仅优化 12 维足端接触力参考，同时由并行的 Raibert 启发式落足点与多项式插值器独立生成摆腿参考；两路参考与最新实测状态汇入中层 WBC 反演关节力矩；
- **NMPC + WBC**：高层 24D 全质心 NMPC 同时优化质心动量、机身位姿、接触力与关节运动轨迹（5 类参考），经 CMM 时间求导与运动学映射转化为 WBC 三大任务，并将期望关节位置/速度同步送入底层混合控制接口。

![NMPC 与 WBC 三层异步多频闭环架构与跨层信号维度流](../../assets/figures/ctrl_mpc_wbc_multirate_arch.svg)

上图**左栏**完整勾勒了“18D KF 状态估计 $\to$ 100 Hz NMPC（24D CMM）$\to$ 500 Hz WBC（36D 刚体/42D 变量）$\to$ $\ge 1\ \mathrm{kHz}$ 底层电机混合环”的跨层信号维度流，**右栏**则对照展示了第 4.1 节针对 6–10 ms 求解延迟的前向状态外推时序。在跨层衔接时，必须严格区分**三套状态维度边界**与**统一符号约定**：

- **18 维 KF 滤波状态** $[p_b;\; v_b;\; p_{f_1};\; p_{f_2};\; p_{f_3};\; p_{f_4}]$：状态估计器内部用于融合 IMU 与足端运动学的线性滤波状态；
- **36 维刚体全身状态** $(q, \dot q)$（各 18 维：6 维浮动基座 + 12 关节）：由估计器与编码器整理输出，**WBC 直接使用这 36 维实测状态**构建约束与任务；
- **24 维全质心状态** $[\hat h_{\mathrm{com}};\; \hat q_b;\; \hat q_j]$：由 36 维刚体状态经 CMM 线性投射 $\hat h_{\mathrm{com}} = A_G(\hat q)\hat{\dot q}/m$ 生成，专供高层 NMPC 作为初始测量 $\hat x_0$。

## 2. 上游闭环基石：18 维 KF 去漂移、参考轨迹与步态摆腿规划

高层 MPC/NMPC 与中层 WBC 之所以能稳定运行，首先依赖上游模块提供**无速度漂移的实测状态**与**物理相容的步态参考**。

### 2.1 18 维卡尔曼滤波与支撑腿运动学去漂移

单靠 IMU 加速度计积分推算机身位置与速度会在数秒内迅速发散。典型开源足式状态估计器（参见 [经典卡尔曼滤波 KF](../../04_感知与状态估计/1.滤波式状态估计/经典卡尔曼滤波KF.md)）以 IMU 世界系加速度 $a_k^W$ 驱动运动学预测，再借助**支撑足无滑动假设**抑制速度漂移：设足端相对机身位置为 $p_f^B$，世界系足端速度为 $v_f^W = v_b^W + R_{WB}(\omega_b^B \times p_f^B + J_{f,j}^B \dot q_j)$。当支撑足稳定着地（$v_f^W \approx 0$）时，即可反解出机身线速度的直接观测量：

$$
v_b^W \approx -R_{WB}\big(\omega_b^B \times p_f^B + J_{f,j}^B \dot q_j\big)
$$

结合足端相对位置观测 $y_{p_i} = p_{f_i} - p_b$ 执行标准 KF 增益更新 $K = P^- H_K^T(H_K P^- H_K^T + R_K)^{-1}$。摆动足不满足静止假设，必须将其对应的过程与观测噪声协方差放大 $100$ 倍以上以隔离污染；需要明确，仅靠 IMU 与本体运动学无法永久消除全局绝对位置与航向漂移，且足端打滑会直接破坏无滑动观测假设。

### 2.2 参考轨迹生成、步态调度与摆腿规划

拿到实测状态后，上游参考管理器将遥控速度命令 $[v_x^{\mathrm{ref}}, v_y^{\mathrm{ref}}, \omega_z^{\mathrm{ref}}]^T$ 旋转至世界系 $v_{\mathrm{ref}}^W = R_{WB} v_{\mathrm{ref}}^B$ 并沿预测时域积分，生成参考位置 $p_{\mathrm{ref}}(t)$ 与参考航向 $\psi_{\mathrm{ref}}(t)$。必须区分三个完全不同的量：**实际初始状态** $\hat x_0$、**期望参考轨迹** $X_{\mathrm{ref}}$（不必严格满足动力学）与 **优化输出轨迹** $X^*$。

步态调度器（Gait Schedule）依据周期 $T$、支撑占空比 $\beta = T_{\mathrm{stance}}/T$ 与各腿相位偏移 $\delta_i$ 计算瞬时相位 $\varphi_i(t) = \operatorname{frac}(t/T + \delta_i)$，判定接触二值序列 $c_i = \mathbb{I}(\varphi_i < \beta)$（例如 Trot 步态 $\delta_{\mathrm{FL}} = \delta_{\mathrm{RR}} = 0,\; \delta_{\mathrm{FR}} = \delta_{\mathrm{RL}} = 0.5$）。在摆腿规划环节，两条链路各有分工：

- **Convex MPC 链路**：因 13D SRBD 不含关节变量，须由并行 **Raibert 启发式落足点规划器** $p_{\mathrm{land}} = p_{\mathrm{nominal}} + \frac{1}{2}T_{\mathrm{stance}} v + k_v(v - v_{\mathrm{ref}})$ 计算落脚点，再用零端点速度三次多项式 $b(s) = 3s^2 - 2s^3$（$s = t/T_{\mathrm{sw}}$）平滑插值生成摆腿轨迹；
- **全质心 NMPC 链路**：24D 状态显式包含 $(q_j, v_j)$，通过正运动学 $p_f = \mathrm{FK}(q_b, q_j)$ 与雅可比 $v_f = J_f(q)\dot q$ 在优化内施加支撑腿零速（$v_{f,\mathrm{st}} = 0$）、摆动腿零力（$F_{\mathrm{sw}} = 0$）与竖直高度追踪 $\dot p_{f,z} = \dot z_{\mathrm{ref}} + k_z(z_{\mathrm{ref}} - p_{f,z})$，从而在满足全局动量平衡的同时间接决定水平落足点。

## 3. 核心数学桥梁：NMPC 五类参考向 WBC 三大任务的转换

这是整套 NMPC + WBC 架构中最容易出现概念断层的核心环节：**高层 NMPC 输出的是 5 类动量与运动学参考 $(h_{\mathrm{com}}^d, q_b^d, q_j^d, F_c^d, v_j^d)$，既不包含关节力矩，也不包含机身或足端加速度**。中层 WBC 如何把这 5 类量严格翻译为自己的三大线性任务？关键在于**求值点分离原则**：所有“期望加速度右端”均在期望构型 $(q^d, \dot q^d)$ 上计算，而 WBC 的动力学硬约束与任务左端矩阵始终在**最新实测状态 $(\hat q, \hat{\dot q})$** 上计算。

### 3.1 任务一：从 CMM 全时间求导反解期望机身加速度

第一步，由动量定义 $m h_{\mathrm{com}}^d = A_b(q^d)\dot q_b^d + A_j(q^d) v_j^d$ 反解全身期望广义速度（$A_b \in \mathbb{R}^{6\times 6}$ 正定可逆）：

$$
\begin{aligned}
\dot q_b^d &= A_b(q^d)^{-1}\big(m h_{\mathrm{com}}^d - A_j(q^d) v_j^d\big), \\
\dot q^d &= \begin{bmatrix} \dot q_b^d \\ v_j^d \end{bmatrix} \in \mathbb{R}^{18}
\end{aligned}
$$

第二步，对质心动量方程 $h_G = A_G(q)\dot q$ 按乘积法则求全时间导数并按机身/关节分块：

$$
\dot h_G = \dot A_G \dot q + A_b \ddot q_b + A_j \ddot q_j
$$

移项左乘 $A_b^{-1}$，即严格导出与全质心动量变化相容的**期望机身加速度**：

$$
\boxed{\ddot q_b^d = A_b(q^d)^{-1}\big(\dot h_G^d - \dot A_G(q^d, \dot q^d)\dot q^d - A_j(q^d)\ddot q_j^d\big)}
$$

其中总动量变化率由期望接触力与重力合成 $\dot h_G^d = [\sum F_i^d + mg;\; \sum r_i^{\mathrm{foot}}(q^d) \times F_i^d]^T$（注意若上游为归一化 $\dot h_{\mathrm{com}}^d$ 须先乘总质量 $m$），期望关节加速度由相邻查询拍差分获得 $\ddot q_j^d \approx (v_{j,k}^d - v_{j,k-1}^d)/\Delta t_{\mathrm{WBC}}$（工程上须加低通或限幅防止步态切换尖峰），$\dot A_G$ 由 Pinocchio `computeCentroidalMapTimeVariation` 给出。一维动量耦合验算（机身 $3\ \mathrm{kg}$、滑块 $1\ \mathrm{kg}$、$P = 4\dot x_b + \dot s$）：若外力 $10\ \mathrm{N}$ 且内部加速 $\ddot s = 2\ \mathrm{m/s^2}$，机身期望加速度为 $(10 - 2)/4 = 2.0\ \mathrm{m/s^2}$，而非忽略内部惯性耦合时的 $2.5\ \mathrm{m/s^2}$。

### 3.2 任务二与任务三：摆动腿加速度追踪与接触力二次协调

- **摆动腿加速度任务**：先在期望构型上算出目标足端位速 $p_f^d = \mathrm{FK}(q^d),\; v_f^d = J_f(q^d)\dot q^d$，再与**最新实测足端位速** $(p_f, v_f)$ 做差构造操作空间 PD 加速度期望 $a_f^d = K_p(p_f^d - p_f) + K_d(v_f^d - v_f)$（可叠加 Swing Planner 前馈加速度），写入 WBC 线性任务 $J_f(\hat q)\ddot q \approx a_f^d - \dot J_f(\hat q, \hat{\dot q})\hat{\dot q}$；
- **接触力追踪任务**：直接构造软任务 $F_c \approx F_c^d$。需要深刻理解**为什么接触力要经过“NMPC + WBC 两次优化”**：NMPC 在 $1.0\ \mathrm{s}$ 长时域内基于质心模型与松弛软约束规划整体受力趋势，而 WBC 在当前瞬时帧面对实测构型、完整关节惯量与电机硬力矩边界重新协调受力，因此最终解出的 $F_{\mathrm{WBC}}^*$ 不必等于 $F_{\mathrm{NMPC}}^*$，但由此导出的 $\tau_{\mathrm{WBC}}$ 才是物理自洽的执行力矩。

## 4. 多频异步工程落地：OCS2 架构、时延补偿与混合执行

将前述数学桥接部署到 `OCS2 + legged_control` 等真实双线程架构中，后台 `SqpMpc` 线程以 $100\ \mathrm{Hz}$ 执行单轮 RTI SQP 并通过双缓冲 `MPC_MRT_Interface` 原子发布策略包 $(t_{\mathrm{seq}}, X^*, U^*, K_{\mathrm{fb}}^*)$；主实时硬件线程 `LeggedHWLoop` 以 $500\ \mathrm{Hz}$ 零阻塞读取传感器、更新 18D KF、在同一连续接触模式区间内线性插值查询当前参考（严禁跨触地跳变边界线性插值）并调用 `WeightedWbc`（`qpOASES`）或 `HierarchicalWbc`（`HoQp`）解算力矩。

### 4.1 三类高频实机退化问题的工程防护

1. **MPC 求解延迟前向状态外推（Latency Compensation）**：如第 1 节架构图右半部分所示，若单次 NMPC 耗时 $\tau_{\mathrm{mpc}} \approx 6\text{–}10\ \mathrm{ms}$，直接以 $t_0$ 状态算出的策略到达执行层时已滞后。工程上须按平均耗时前推初始状态 $p_{\mathrm{ext}} = \hat p_0 + \hat v_0 \tau_{\mathrm{mpc}} + \frac{1}{2}a_0 \tau_{\mathrm{mpc}}^2,\; v_{\mathrm{ext}} = \hat v_0 + a_0 \tau_{\mathrm{mpc}}$，并将生效时间戳设为 $t_0 + \tau_{\mathrm{mpc}}$；同时主循环持续监控 `policyAge = t_now - policyStartTime`，超阈值（如 $> 50\ \mathrm{ms}$）立即切入站立阻尼保护。
2. **接触切换防抖与权重斜坡**：触地弹性冲击易引发足力估计在 $0 \leftrightarrow 1$ 间高频跳变，导致 WBC 约束行数反复增删。须串联三道防护：施密特滞回阈值（触地触发如 $F_z > 25\ \mathrm{N}$ 明显高于离地释放如 $F_z < 10\ \mathrm{N}$）、最小驻留时间（$15\text{–}20\ \mathrm{ms}$）以及触地后 $20\ \mathrm{ms}$ 内的接触权重斜坡过渡。
3. **QP 失败降级与末级力矩-功率联合限幅**：一旦 `qpOASES` 或 `HPIPM` 返回非零错误码，**严禁沿用上一帧陈旧大扭矩**，应立刻切换为低刚度重力补偿 + 高关节阻尼安全态；此外，WBC 硬约束仅保护 $\tau_{\mathrm{WBC}}$，叠加底层 PD 后总力矩与电源母线总功率 $P_{\mathrm{bus}} = \sum_i \max(0, \tau_i \dot q_i + I_i^2 R_i)$ 仍可能超限，必须在驱动下发前执行逐关节速度-力矩包络裁剪与正功等比例缩放。

### 4.2 底层混合控制律与强化学习 PPO 位控的接口同构性

最终下发给电机的混合控制指令统一写为：

$$
\boxed{\tau_{\mathrm{cmd}} = \tau_{\mathrm{WBC}} + K_p(q_j^d - q_j) + K_d(v_j^d - \dot q_j)}
$$

其中 $\tau_{\mathrm{WBC}}$ 来自 WBC 全动力学反演，$(q_j^d, v_j^d)$ 直接取自高层 NMPC（开源 `legged_control` 常见配置取 $K_p = 0,\; K_d = 3\ \mathrm{N\cdot m\cdot s/rad}$）。必须明确：**WBC 每拍均基于最新实测状态 $(\hat q, \hat{\dot q})$ 求解，因此即使令 $K_p = K_d = 0$，系统依然是完整的高频动力学闭环，而非开环**；保留小幅 $K_d$ 主要用于吸收执行器带宽延迟与模型误差。

横向对比当前主流强化学习 **PPO 位控**与 **NMPC + WBC** 可以发现，二者共用完全相同的底层电机混合控制接口，本质区别仅在于三项参考的生成机制：PPO 位控通常由策略网络输出目标关节角 $q_j^d$（设 $v_j^d = 0,\; \tau_{\mathrm{ff}} = 0$），力矩主要靠关节 PD 拉拽位置误差生成；而 NMPC + WBC 由轨迹优化提供 $(q_j^d, v_j^d)$、由全身逆动力学提供物理前馈力矩 $\tau_{\mathrm{WBC}}$。

## 5. 第五大章全控制体系总览与独立推导验收

至此，第五大章从基础非线性误差动力学出发，经由经典 PID、机械臂模型控制、交互力控、连续/离散 LQR、Convex MPC、NMPC/SQP，最终收束于 WBC/HQP 与多频异步架构。下表浓缩了三大现代优化控制器的共用数学骨架：

| 共用数学工具 | Convex MPC（13D SRBD） | NMPC / SQP（24D CMM） | WBC / HQP（42D 全身） |
|---|---|---|---|
| **核心决策变量** | 凝聚足力序列 $U$ | 联合节点轨线 $z = [X; U]$ | 瞬时联合量 $\xi = [\ddot q; F_c; \tau]$ |
| **动力学处理** | 线性凝聚 $X = M_p x_0 + C_p U$ | 相邻缺陷等式 $F(x_k, u_k) - x_{k+1} = 0$ | 单帧全动力学等式 $M\ddot q + h = S_a^T\tau + J_{\mathrm{contact}}^T F_c$ |
| **Hessian 来源** | $C_p^T \bar Q C_p + \bar R + D_\Delta^T \bar S D_\Delta$ | 拉氏曲率 $H_{\mathcal{L}}$ 或正定 $H_{\mathrm{GN}} = J_r^T W J_r$ | 多任务最小二乘 $H = L^T L$ |
| **典型求解器** | OSQP（ADMM）/ qpOASES | HPIPM（$O(N)$ Riccati）+ RTI | qpOASES（主动集）/ HoQp（分层） |

## 6. 易混概念与工程红线总查

| 易混点 / 红线 | 常见错误理解 | 严格结论与工程处理 |
|---|---|---|
| 18D / 36D / 24D 状态 | 把状态估计、WBC 与 NMPC 的状态混为一谈 | 18D 为 KF 内部滤波状态，36D 为 WBC 实测刚体状态 $(q, \dot q)$，24D 为 CMM 投射质心状态 |
| WBC 反馈闭环属性 | 以为关掉底层关节 PD 整个系统就变开环 | WBC 每拍均用最新实测 $(\hat q, \hat{\dot q})$ 构造任务与动力学约束，本身即高频闭环 |
| 跨步态边界插值 | 在 2 ms 节拍内对跨触地时刻的两个策略节点做线性插值 | 严禁跨越离散接触模式跳变边界插值，否则支撑/摆动约束混叠引发力矩尖峰 |
| 末级安全限幅 | 以为 WBC 设了 $|\tau| \le \tau_{\max}$ 就绝对不会超限 | 叠加底层 PD 阻尼后总指令 $\tau_{\mathrm{cmd}}$ 仍可能超限，驱动下发前必须二次限幅 |

## 7. 独立闭卷推导验收题

1. 从牛顿-欧拉单刚体方程出发，完整推导四足 Convex MPC 转为标准凸 QP 的全链路（含 13 维重力增广、凝聚阵 $M_p, C_p$、差分平滑与摩擦棱锥约束）。
2. 从 24 维全质心 NMPC 输出的五类参考 $(h_{\mathrm{com}}^d, q_b^d, q_j^d, F_c^d, v_j^d)$ 出发，零跳步推导如何利用 CMM 全时间求导与运动学构造 WBC 的三大任务，并说明各矩阵分别在“期望构型”还是“实测状态”上求值。
3. 为什么在 NMPC + WBC 耦合架构中，接触力需要在高层 NMPC 与中层 WBC 中经历“两次优化”？
4. 若 NMPC 线程平均求解耗时为 $8\ \mathrm{ms}$，直接将 $t_0$ 时刻状态传入求解器并在 $t_0 + 8\ \mathrm{ms}$ 下发首步控制量会产生什么问题？工程上如何做前向延迟补偿？

??? info "自测参考解析（点击展开核对）"
    1. 将 $g_z$ 增广为第 13 维状态（$\dot g_z = 0$）并引入小滚转/俯仰与低角速度近似得到齐次 $\dot x = A_c x + B_c u$；经 ZOH 离散化为 $(A_d, B_d)$ 后沿 $N$ 步递推凝聚得 $X = M_p x_0 + C_p U$；代入跟踪、幅值与一阶差分平滑代价展开得 $H = C_p^T \bar Q C_p + \bar R + D_\Delta^T \bar S D_\Delta$ 与 $g = C_p^T \bar Q(M_p x_0 - X_{\mathrm{ref}}) - D_\Delta^T \bar S d$；最后叠加坡面旋转后的摩擦棱锥与步态开关 $0 \le F_{i,z} \le c_{i,k} F_{\max}$ 构成标准凸 QP。
    2. 先在期望构型 $q^d$ 上用 $\dot q_b^d = A_b^{-1}(m h_{\mathrm{com}}^d - A_j v_j^d)$ 反解期望广义速度 $\dot q^d$，再对 $h_G = A_G(q)\dot q$ 求全导数解出期望机身加速度 $\ddot q_b^d = A_b^{-1}(\dot h_G^d - \dot A_G \dot q^d - A_j \ddot q_j^d)$；摆腿任务在期望构型算 $(p_f^d, v_f^d)$，与实测位速做 PD 得 $a_f^d$；接触力任务为 $F_c \approx F_c^d$。所有参考右端在期望构型 $(q^d, \dot q^d)$ 求值，而 WBC 动力学等式、接触零加速度与摆腿雅可比左端矩阵必须在最新实测 $(\hat q, \hat{\dot q})$ 上求值。
    3. NMPC 面向 $1\ \mathrm{s}$ 长时域，基于质心模型与松弛软约束规划防倾倒的接触力趋势；WBC 面向当前瞬时帧，计入完整连杆惯量、最新实测位姿、严格摩擦锥与电机峰值力矩硬界，对接触力与加速度进行二次物理自洽协调，从而输出安全可执行的关节力矩 $\tau_{\mathrm{WBC}}$。
    4. 忽略 $8\ \mathrm{ms}$ 计算延迟会导致下发的策略滞后于真实机身运动，在高速奔跑或刚性触地时诱发明显相位滞后与姿态振荡。工程上按平均求解耗时 $\tau_{\mathrm{mpc}}$ 利用当前状态与加速度做短时前向积分外推初态 $x_{\mathrm{init}}(t_0 + \tau_{\mathrm{mpc}})$，并将策略生效起点对齐至 $t_0 + \tau_{\mathrm{mpc}}$，同时监控 `policyAge` 防止策略过期。
