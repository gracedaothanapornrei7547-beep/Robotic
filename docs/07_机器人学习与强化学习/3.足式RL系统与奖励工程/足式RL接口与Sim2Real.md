# 足式 RL 接口、模块分工与 Sim-to-Real 边界

!!! abstract "本章定位"
    - **核心问题**：如何把抽象的神经网络输出安全、低延迟地接入 12 自由度真实四足电机，并在上真机前把训练期冗余脚手架裁干净、把所有结构错配逐项排查？
    - **前置依赖**：[PPO 算法原理与裁剪更新](../2.核心强化学习算法/PPO算法原理与更新.md)（采样闭环与策略更新）。
    - **下游去向**：[五层奖励设计与 Reward Hacking 防护](五层奖励设计与Hacking防护.md)、[Pinocchio 与 MuJoCo 与 IsaacLab 跨引擎对齐](../../08_机器人工程与系统实现/4.仿真平台与跨引擎验证/Pinocchio与MuJoCo与IsaacLab跨引擎对齐.md)。
    - **代码验证**：`code/rl/test_rl_algorithms.py`（`test_pd_position_torque_and_him_swav_loss`）。

## 1. 两个尺度鸿沟与物理执行接口

PPO 的数学抽象只写到“Actor 输出动作 $a_t$，环境返回下一观测 $o_{t+1}$”。把这套抽象搬上真实四足机器人时，立刻撞上两个物理尺度鸿沟：
1. **维度鸿沟**：遥控器只下发 3 维速度指令 $(v_x^{\mathrm{cmd}},v_y^{\mathrm{cmd}},\omega_z^{\mathrm{cmd}})$，策略必须将其解算为 12 个关节的协调动作。
2. **频率鸿沟**：高层步态决策在 50 Hz（20 ms 一拍）下已足够从容，但足端触地碰撞与关节阻尼必须在 200 Hz（5 ms 一拍）甚至更高频率下刷新——在 2 Hz 步态频率下，20 ms 纯滞后造成的相位延迟为 $360^\circ\times 2\times 0.02=14.4^\circ$，而 5 ms 仅滞后 $3.6^\circ$；若把阻尼延迟留给 50 Hz 网络硬扛，足端触地瞬间极易诱发高频弹跳。

### 1.1 单帧本体观测与 10 步历史窗口

以 `go2_rl_robotlab` 核对版本为例（具体维度与窗长是仓库配置实例，非所有四足 RL 的通用硬标准），单帧观测 $o_t\in\mathbb R^{45}$ 由 6 组信号按严格顺序拼接：

$$
\begin{aligned}
o_t = \big[\,&\omega_t\;(3),\ g_t\;(3),\ v_t^{\mathrm{cmd}}\;(3), \\
& q_t-q_{\mathrm{default}}\;(12),\ \dot q_t\;(12),\ a_{t-1}\;(12)\,\big]\in\mathbb R^{45}
\end{aligned} \tag{1}
$$

其中 $\omega_t$ 为机身三轴角速度（$\mathrm{rad/s}$），$g_t$ 为重力方向在机身系的单位投影，$q_t-q_{\mathrm{default}}$ 为相对名义站姿的关节角偏差（$\mathrm{rad}$），$\dot q_t$ 为关节角速度（$\mathrm{rad/s}$），$a_{t-1}$ 为上一控制周期动作（帮助隐式估计系统延迟）。喂入网络前每组均乘各自缩放系数（如角速度常乘 $0.05$ 压到 $\mathcal O(1)$ 量级）。

单帧观测看不到地面摩擦与机身线速度（POMDP），因此将最近 $K=10$ 帧排成历史窗口：

$$
\begin{aligned}
H_t &= \big[o_{t-K+1},\dots,o_{t-1},o_t\big]\in\mathbb R^{K\times 45}, \\
&\quad 10\times 45 = 450\ \text{维}
\end{aligned}
\tag{2}
$$

50 Hz 下首末帧覆盖 $(10-1)\times 20 = 180\ \mathrm{ms}$ 的“指令—响应”因果窗（图 1）。

![观测历史](../../assets/figures/sim2real_obs_history.svg)

*图 1　单帧 45 维的六组构成（上，宽度正比于维度）与 10 步历史排布（下，旧 $\to$ 新）。部署端的拼接顺序、历史方向与 Reset 填充方式必须与训练端逐项一致。*

### 1.2 残差位置目标与双频 PD 执行链

若让随机初始化的策略直接输出 12 维电机力矩，机器人在最初几拍就会瘫软或剧烈甩腿，根本攒不出有效行走轨迹。位置控制型足式 RL 普遍让策略输出相对名义站姿 $q_{\mathrm{default}}\in\mathbb R^{12}$（$\mathrm{rad}$）的残差偏移 $a_t\in\mathbb R^{12}$，经缩放 $\alpha$（本例 $0.25$）化为目标角，再由高频底层 PD 环转为力矩：

$$
q_{\mathrm{des}}=q_{\mathrm{default}}+\alpha\odot a_t \tag{3}
$$

$$
\tau=\mathrm{clip}\Big(K_p\odot(q_{\mathrm{des}}-q)-K_d\odot\dot q,\ -\tau_{\max},\ \tau_{\max}\Big) \tag{4}
$$

其中 $K_p$ 单位 $\mathrm{N\cdot m/rad}$、$K_d$ 单位 $\mathrm{N\cdot m\cdot s/rad}$。==零动作 $a_t=0$ 对应回到标定站姿 $q_{\mathrm{default}}$，而非编码器零位，也绝不等于零力矩==——真实站立承重需要静态重力矩 $\tau_g$，由式 (4) 在 $\dot q=0$ 时反解可知关节必须自然下垂一段静差：

$$
K_p\odot(q_{\mathrm{des}}-q)=\tau_g\ \Longrightarrow\ q_{\mathrm{des}}-q=\tau_g/K_p \tag{5}
$$

例如重力等效力矩 $\tau_g=2\ \mathrm{N\cdot m}$、$K_p=20\ \mathrm{N\cdot m/rad}$ 时会静态下垂 $0.10\ \mathrm{rad}$。策略训练学到的正是包含这一刚度下垂在内的闭环动力学（接线见图 2）。

![残差 PD](../../assets/figures/sim2real_residual_pd.svg)

*图 2　残差位置目标 + 底层高频 PD 执行链（紫色回线为实测 $(q,\dot q)$ 反馈）。*

双频步长核算：物理与 PD 步长 $\Delta t_{\mathrm{phys}}=0.005\ \mathrm{s}$（$200\ \mathrm{Hz}$），策略每 $d=4$ 个物理步推理一次（`decimation = 4`）：

$$
\begin{aligned}
\Delta t_{\mathrm{policy}} &= d\,\Delta t_{\mathrm{phys}} = 4\times 0.005 = 0.02\ \mathrm{s}, \\
f_{\mathrm{policy}} &= \frac{1}{0.02} = 50\ \mathrm{Hz}
\end{aligned}
\tag{6}
$$

在一个 $20\ \mathrm{ms}$ 策略周期内，$q_{\mathrm{des}}$ 保持阶梯锁存，但力矩 $\tau$ 每 $5\ \mathrm{ms}$ 随最新实测 $(q,\dot q)$ 刷新一次，如图 3 所示。

![双频时序](../../assets/figures/sim2real_decimation_timing.svg)

*图 3　双频时序：策略输出的目标角在 $20\ \mathrm{ms}$ 周期内锁存（上），底层 PD 力矩每 $5\ \mathrm{ms}$ 依据传感器反馈实时刷新（下，示意形状）。*

!!! example "数值算例｜12-DOF 残差 PD 验算"
    取每条腿名义站姿 $[0.0,\ 0.8,\ -1.5]\ \mathrm{rad}$，$\alpha=0.25$，$K_p=20.0$，$K_d=0.5$：
    - 无重力理想零误差瞬态：$a_t=0,\ q=q_{\mathrm{default}},\ \dot q=0 \implies q_{\mathrm{des}}=q_{\mathrm{default}},\ \tau=0\ \mathrm{N\cdot m}$；承重后需按式 (5) 产生下垂静差。
    - 非零动作加阻尼：取 $q=q_{\mathrm{default}}$、$a_t=0.4$、$\dot q=2.0\ \mathrm{rad/s}$，则 $\Delta q = 0.25\times 0.4 = 0.10\ \mathrm{rad}$，$\tau = 20.0\times 0.10 - 0.5\times 2.0 = 2.0 - 1.0 = 1.0\ \mathrm{N\cdot m}$（与图 2 红框吻合）。当 $\dot q$ 升至 $4.0\ \mathrm{rad/s}$ 时 $\tau=0$，这正是 $K_d$ 吸收触地冲击、抑制弹跳的阻尼机制。

> **假设边界**：式 (3)–(4) 默认无期望速度与前馈力矩、且力矩限幅对称；若引入前馈项，训练与部署必须同式同步。真机电机还受高速区反电动势造成的力矩—转速外特性包络约束。

## 2. 训练代码架构的八大模块拆解

面对 `rsl_rl` 或 Isaac Lab 数千行仓库代码，接口约定往往分散在环境配置与导出脚本两端。按数据流拆清八大模块分工（图 4），读码时对每个模块逐一核对“输入从哪来、输出去哪里、Loss 对谁算、梯度谁接收、部署留什么”即可迅速定位一切接口隐患。

![代码模块](../../assets/figures/sim2real_code_modules.svg)

*图 4　足式 RL 仓库八大模块的数据流与交付边界。*

| 软件模块 | 核心职责 | 读码必查关键项 |
|---|---|---|
| Environment | 算观测、解析动作映射、推进物理、算奖励、处理 Reset | `step()` 拼接顺序与缩放、`time_outs` 与真终止分离 |
| Encoder / Estimator | 从历史或特权提取隐特征（HIM/MoE/CENet/HEM） | 输入维度、多头拆分、是否接收梯度 |
| Actor–Critic | 组装策略分布 $\pi_\theta$ 与价值预测 $V_\phi$ | 各自接收字段、`detach()` 拦截位置 |
| Rollout Storage | 经验缓存、逆序结算 GAE、切分 Mini-Batch | 时序对齐（动作前 $H_t$ 与步后标签）、边界掩码 |
| AMP Discriminator（选配） | 计算参考与策略状态转移风格分 | 特征坐标系、独立回放池 |
| Algorithm（PPO / CTS） | 构造复合损失，维护一个或多个优化器 | 优化器管辖参数组、`zero_grad/backward/step` 时序 |
| Runner | 统筹采样、评估切换、日志与 Checkpoint | PPO 与辅助学习调用顺序、课程调度回调 |
| Exporter / Deploy | 导出纯推理图，接入真机驱动与安全护栏 | 确定性均值 $\mu_\theta$ 切换、硬件限幅保护 |

## 3. 训练全栈与真机部署裁剪边界

训练期引入特权教师、重建解码器、判别器与 Critic，目的是用廉价仿真信号拉高探索上限；部署上真机时只遵循两条极简判据（图 5）：**真机读不到的剥离，推理用不上的剥离**。

![训练部署裁剪](../../assets/figures/sim2real_train_deploy_pruning.svg)

*图 5　训练全栈与真机推理链的裁剪分界：左下角的确定性均值转换、PD 限幅与安全保护属于部署端新增护栏。*

| 核心组件 | HiMLoco | MoE-CTS | DreamWaQ | DreamWaQ++ | AMP（叠加） |
|---|---|---|---|---|---|
| 本体观测与历史缓存 | 保留 | 保留 | 保留 | 保留（含 HEM 外感知） | 随基架构保留 |
| 可部署表征分支 | HIM Source：保留 | StudentMoE：保留 | CENet 推理头：保留 | 本体/外感知 + Mixer：保留 | 随基架构决定 |
| Actor 决策策略 | 保留 | 保留 | 保留 | 保留 | 保留 |
| 训练辅助与特权分支 | Target/原型/Sinkhorn：剥离 | Teacher + 特权输入：剥离 | Decoder 与速度真值：剥离 | 高度 Decoder/锚点/MI：剥离 | 判别器与参考库：剥离 |
| Critic / GAE / 优化器 | 剥离 | 剥离 | 剥离 | 剥离 | 剥离 |

## 4. 为什么域随机化救不了结构错配：Sim-to-Real 六大红线

“仿真训得稳如泰山，真机一上电就炸腿”往往被归咎于域随机化（Domain Randomization）范围不够大。从优化目标看，域随机化是将单点物理参数替换为期望分布 $p(\xi)$（质量、摩擦、通信延迟等）：

$$
\max_\theta\ \mathbb E_{\xi\sim p(\xi)}\big[J(\theta;\xi)\big] \tag{7}
$$

==式 (7) 生效的前提是观测与动作的拓扑语义不变==。一旦发生结构性约定错配，真机样本根本不在 $p(\xi)$ 的支撑集内：例如关节角速度在训练时乘了 $0.05$ 缩放系数、部署端却漏乘，同一物理角速度喂入网络的数值直接放大 $1/0.05 = 20$ 倍，对策略而言这绝不是“关节转得稍快”，而是彻头彻尾的乱码（见图 6）。

![随机化与错配](../../assets/figures/sim2real_dr_vs_mismatch.svg)

*图 6　域随机化可覆盖的连续物理扰动（左）与无法弥补的结构性约定错配（右）。*

真机排查顺序因此必须固定：==先逐条签核以下六大接口红线，确认零错配后再谈域随机化幅度与 PPO 超参==：

| 核对维度 | 错配时的典型真机后果 |
|---|---|
| 1. 关节索引顺序与正负符号 | FL/FR/RL/RR 与 Hip/Thigh/Calf 映射错位（如 BFS vs DFS）或正方向反号，上电瞬间暴力扭腿 |
| 2. 观测字段顺序与缩放系数 | 陀螺仪、重力投影、关节速度单位或缩放漏乘，输入落入训练分布之外 |
| 3. 默认站姿 $q_{\mathrm{default}}$ 与缩放 $\alpha$ | 零动作对应完全不同的静站构型或行程包络 |
| 4. 历史缓冲时间方向与 Reset 初始化 | 历史窗倒序或开机脏数据导致首拍输出剧烈跳变 |
| 5. 控制周期、PD 参数与电机外特性 | 通信抖动、电压跌落降扭矩或刚度失配破坏闭环相位裕度 |
| 6. URDF 质量惯量与传感器外参 | 连杆惯量或 IMU 安装旋转矩阵偏离真实样机 |

> **跨构型迁移提醒**：将开源 Go2 配置迁移到自研并联腿或新型构型四足时，必须同步重对齐五杆等效机构映射（见 [整机架构与系统总览](../../09_个人项目集合/2.十二自由度并联腿四足/整机架构与系统总览.md)）、URDF 惯量与电机峰值包络，才能将测试异常归因于策略本身。

## 5. 自测题

1. 为什么位置控制框架下 $a_t=0$ 对应名义站姿 $q_{\mathrm{default}}$ 而非编码器零位？此时电机力矩是否为零？
2. 物理步 200 Hz、策略 50 Hz（`decimation = 4`）时，一个 20 ms 窗口内 $q_{\mathrm{des}}$ 与 $\tau$ 是否都保持不变？为什么？
3. 导出 DreamWaQ 或 AMP 策略部署时，哪些模块可以彻底剥离？真机一落地剧烈抖动首先应查什么？
4. 若关节角速度在训练时缩放系数为 $0.05$、部署端漏乘，特征输入数值放大多少倍？增大域随机化范围能解决吗？

??? example "参考解析"
    1. 由式 (3)，$a_t=0$ 给出 $q_{\mathrm{des}}=q_{\mathrm{default}}$。静态承重时力矩不为零：为抵消重力矩 $\tau_g$，关节按式 (5) 保持下垂静差 $q_{\mathrm{des}}-q=\tau_g/K_p$，仅在无重力且恰处站姿时 $\tau=0$。
    2. $q_{\mathrm{des}}$ 在 20 ms 内阶梯锁存，但 $\tau$ 每 5 ms 随最新实测 $(q,\dot q)$ 按式 (4) 实时刷新，从而保证足端触地瞬态的高频阻尼响应（图 3）。
    3. Critic、GAE、Decoder、TeacherEncoder 及 AMP 判别器全部剥离，仅留观测预处理、可部署编码器与确定性 Actor。上机抖动首先逐项核签“Sim-to-Real 六大接口红线”（关节序、符号、缩放、站姿、控制周期），而不是盲调奖励或 PPO。
    4. 数值放大 $1/0.05=20$ 倍。域随机化无法解决：这是确定性的结构契约错配，完全不在式 (7) 的物理参数分布支撑集内，必须对齐部署缩放系数。

## 6. 参考资料

- Rudin, N., et al. *Learning to Walk in Minutes Using Massively Parallel Deep Reinforcement Learning*, CoRL 2021.
- Lee, J., et al. *Learning Quadrupedal Locomotion over Challenging Terrain*, Science Robotics, 2020.
- Tobin, J., et al. *Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World*, IROS 2017.
- Tan, J., et al. *Sim-to-Real: Learning Agile Locomotion For Quadruped Robots*, RSS 2018.
