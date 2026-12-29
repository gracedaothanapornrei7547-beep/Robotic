# MPC 与 WBC 耦合架构及 OCS2 工程落地

!!! abstract "本章定位"
    - **核心问题**：如何将运行在不同周期、不同模型维度上的三大环节——`18D KF 状态估计`、`50–100 Hz MPC/NMPC` 与 `500–1000 Hz WBC`——通过严格的**跨层数学桥接、异步求解延迟外推、触地防抖斜坡与末级力矩—功率限幅**耦合进同一台真实机器人，并收束第五大章全控制体系。
    - **前置基础**：[凸模型预测控制 Convex MPC](../7.模型预测控制/Convex_MPC.md)、[非线性模型预测控制 NMPC 与 SQP](../7.模型预测控制/NMPC与SQP.md)、[全身控制 WBC 与 HQP](全身控制WBC与HQP.md)、[经典卡尔曼滤波 KF](../../04_感知与状态估计/1.滤波式状态估计/经典卡尔曼滤波KF.md)。
    - **下游去向**：[十二自由度并联腿四足：闭链动力学与 MPC+WBC 核心算法](../../09_个人项目集合/2.十二自由度并联腿四足/闭链动力学与MPC_WBC核心算法.md)、[多频率控制环与异步实时架构](../../08_机器人工程与系统实现/2.嵌入式与实时系统/多频率控制环与异步实时架构.md)。
    - **数值验证**：`code/control/test_control_algorithms.py`（`test_mpc_wbc_bridge_and_relaxed_barrier`）。

把前面每一章单独调通——卡尔曼滤波能稳住姿态，NMPC 能在离线仿真跑出优雅的步态，WBC 单帧也能瞬间解出合理力矩——并不意味着把它们拼到同一台真实机器人上就能迈出第一步。真实部署中最常遇到的惨痛翻车现场是：明明单模块全绿，一联调机器人就开始原地高频抖脚、腾空触地瞬间炸力矩、或者奔跑几步后机身出现不可解释的相位晃动。

根本原因在于跨层接口上的四处隐形断裂：NMPC 耗时 `8 ms` 吐出来的策略其实已经是 `8 ms` 前的旧闻；NMPC 给出的动量与关节速度参考里根本没有告诉 WBC 机身加速度该是多少；足底力刚碰到地面弹了一下引发接触状态跳变，WBC 约束矩阵当场增删行数导致力矩阶跃；即便 WBC 把前馈力矩死死锁在了极限之内，底层关节 PD 叠加阻尼后依然会把总指令推穿硬件天花板。本章作为第五大章收官之篇，完整打通这套现代足式机器人的神经—小脑—脊髓多频异步耦合架构。

## 1. 三层分离哲学与三套状态维度边界

现代足式控制之所以拆分为三个异步层级（图 1），完全由“物理模型保真度”与“实时算力预算”的矛盾逼出来的：

| 控制层级 | 运行频率 | 物理模型与维度 | 核心优化形式与输出 | 不可替代的职责 |
|---|---:|---|---|---|
| **高层前瞻层** | $50\text{–}100\ \mathrm{Hz}$ | 13D SRBD（Convex MPC）或 24D CMM（NMPC） | 凸 QP 或 Multiple Shooting RTI；输出未来轨迹与足力参考 | 前瞻 $0.5\text{–}1.0\ \mathrm{s}$，保障多步防倾倒与步态相位可行 |
| **中层瞬时层** | $500\text{–}1000\ \mathrm{Hz}$ | 36D 全身多刚体（42D WBC 变量） | 单帧 QP / HQP；输出全身动力学一致前馈力矩 $\tau_{\mathrm{WBC}}$ | 用最新实测构型、完整腿部惯量与硬界二次协调输出自洽力矩 |
| **底层执行层** | $\ge 1000\ \mathrm{Hz}$ | 12D 独立电机驱动环 | 混合律 $\tau_{\mathrm{cmd}} = \tau_{\mathrm{WBC}} + K_p e_q + K_d e_{\dot q}$ | 抑制高频通信抖动，执行末级包络与母线功率保护 |

![NMPC 与 WBC 三层异步多频闭环架构与跨层信号维度流](../../assets/figures/ctrl_mpc_wbc_multirate_arch.svg)

*图 1　三层异步多频耦合闭环架构（左）与求解延迟前向状态外推时序（右）*

工程代码里最容易写乱的是三套维度截然不同的状态向量，接口边界必须铁板钉钉：
- **18D KF 滤波状态** $[p_b;\; v_b;\; p_{f_1};\; p_{f_2};\; p_{f_3};\; p_{f_4}]$：状态估计器内部用于融合 IMU 与腿部运动学的线性估计向量；
- **36D 刚体全身状态** $(q, \dot q)$（各 18 维 = 6 浮动基座 + 12 关节）：由估计器与编码器整理输出，WBC 直接拿这 36 维实测状态装动力学等式；
- **24D 全质心状态** $[\hat h_{\mathrm{com}};\; \hat q_b;\; \hat q_j]$：由 36D 状态经 CMM 线性投射 $\hat h_{\mathrm{com}} = A_G(\hat q)\hat{\dot q}/m$ 得出，专供高层 NMPC 作初始状态 $\hat x_0$。

## 2. 上游闭环基石：18D KF 去漂移与双链路摆腿

在进入高层前瞻前，上游必须提供不漂移的速度估计与物理相容的步态调度（图 2）。

![上游闭环基石：18 维 KF 支撑足去漂移与 Trot 步态摆腿双链路](../../assets/figures/ctrl_mpc_wbc_upstream_kf_gait.svg)

*图 2　18 维卡尔曼滤波支撑腿去漂移（左）与 13D/24D 双链路摆腿规划（右）*

单靠 IMU 加速度积分推算速度数秒内就会飘飞。18D 线性 KF 用 IMU 世界系加速度驱动预测，同时利用支撑足无滑移假设（$v_f^W = v_b^W + R_{WB}(\omega_b^B \times p_f^B + J_{f,j}^B \dot q_j) \approx 0$）反解出机身线速度的直接观测：

$$
v_b^W \approx -R_{WB}\big(\omega_b^B \times p_f^B + J_{f,j}^B \dot q_j\big)
$$

一旦某腿切入摆动相，立刻将其对应观测与过程噪声协方差放大 $100$ 倍以上彻底隔离污染（注意本体 KF 仍无法永久消除全局位置与航向漂移，足底打滑亦会污染观测）。

步态调度器按相位 $\varphi_i(t) = \operatorname{frac}(t/T + \delta_i)$ 与占空比 $\beta$ 产出接触掩码 $c_i = \mathbb{I}(\varphi_i < \beta)$。在摆腿生成上，两条路线各司其职：13D Convex MPC 不含关节变量，由并行 Raibert 启发式落足点 $p_{\mathrm{land}} = p_{\mathrm{nom}} + \frac{1}{2}T_{\mathrm{stance}}v + k_v(v - v_{\mathrm{ref}})$ 与三次多项式插值独立摆腿；而 24D NMPC 直接在优化变量里自带 $(q_j, v_j)$，通过足端速度约束与高度跟踪在满足全局动量守恒的同时统一规划落足位置。

## 3. 核心数学桥梁：NMPC 五类参考向 WBC 三大任务的转换 {: .derivation-heading }

高层 NMPC 吐出五类参考量 $(h_{\mathrm{com}}^d,\; q_b^d,\; q_j^d,\; F_c^d,\; v_j^d)$，既无机身加速度也没给关节力矩。中层 WBC 翻译这五类参考时遵循一条铁律——==**求值点分离原则**：所有期望参考右端在“期望构型 $(q^d, \dot q^d)$”上求值，而 WBC 动力学硬约束与雅可比左端必须在“最新实测状态 $(\hat q, \hat{\dot q})$”上求值==。

### 3.1 从 CMM 全导数反解期望机身加速度（任务一）

先在期望构型下由质心动量定义反解全身广义期望速度：

$$
\begin{aligned}
\dot q_b^d &= A_b(q^d)^{-1}\big(m h_{\mathrm{com}}^d - A_j(q^d) v_j^d\big), \\
\dot q^d &= \begin{bmatrix} \dot q_b^d \\ v_j^d \end{bmatrix} \in \mathbb{R}^{18}
\end{aligned}
$$

再对 $h_G = A_G(q)\dot q$ 求全时间导数 $\dot h_G = \dot A_G \dot q + A_b \ddot q_b + A_j \ddot q_j$ 并左乘 $A_b^{-1}$，严格导出与全质心动量变化相容的期望机身加速度：

$$
\boxed{\ddot q_b^d = A_b(q^d)^{-1}\big(\dot h_G^d - \dot A_G(q^d, \dot q^d)\dot q^d - A_j(q^d)\ddot q_j^d\big)} \tag{1}
$$

其中 $\dot h_G^d = [\sum F_i^d + mg;\; \sum r_i^{\mathrm{foot}}(q^d)\times F_i^d]^T$，$\ddot q_j^d \approx (v_{j,k}^d - v_{j,k-1}^d)/\Delta t_{\mathrm{WBC}}$（加限幅/低通防跳变尖峰），$\dot A_G$ 由 Pinocchio `computeCentroidalMapTimeVariation` 提供。

### 3.2 摆动腿追踪与接触力二次协调（任务二、三）

摆动腿先在期望构型算目标位速 $p_f^d = \mathrm{FK}(q^d),\; v_f^d = J_f(q^d)\dot q^d$，再与实测足端状态 $(p_f, v_f)$ 做操作空间 PD 构成期望加速度 $a_f^d = K_p(p_f^d - p_f) + K_d(v_f^d - v_f)$；接触力则直接写入软任务 $F_c \approx F_c^d$。之所以接触力要经过“NMPC + WBC 两次优化”，正是因为 NMPC 站在长时域简化质心视角定大方向，WBC 则站在当前帧面对真实腿部惯量与电机扭矩硬极限做二次物理自洽协调——**因此最终执行的 $F_{\mathrm{WBC}}^*$ 不必等于 $F_{\mathrm{NMPC}}^d$**！

### 3.3 一维垂直伸缩腿贯穿算例：从 CMM 桥接、WBC 重分配到延迟外推

沿用[WBC 与 HQP](全身控制WBC与HQP.md) 的一维垂直伸缩腿模型（$m_b=3,\; m_l=1,\; m=4\ \mathrm{kg},\; g=10\ \mathrm{m/s^2},\; A_b=4,\; A_j=-1,\; \dot A_G=0$，推力硬上限 $t_{\max} = 36.0\ \mathrm{N}$），一步不跳贯通全链路（图 3，由 `test_mpc_wbc_bridge_and_relaxed_barrier` 验证）：

**步骤 1｜期望构型上 CMM 反解**：NMPC 给出 $h_{\mathrm{com}}^d = 0.30\ \mathrm{m/s},\; v_j^d = 0.40\ \mathrm{m/s}$（上一拍 $v_{j,k-1}^d = 0.394\ \mathrm{m/s},\; \Delta t_{\mathrm{WBC}} = 2\ \mathrm{ms}$）与 $F_c^d = 49.0\ \mathrm{N}$。算得 $\ddot l^d = (0.40 - 0.394)/0.002 = 3.00\ \mathrm{m/s^2}$、$\dot h_G^d = 49.0 - 40.0 = 9.0\ \mathrm{N}$；代入式 (1) 得：

$$
\begin{aligned}
\dot z^d &= \frac{1.20 - (-1)\times 0.40}{4} = 0.40\ \mathrm{m/s}, \\
\ddot z^d &= \frac{9.0 - (-1)\times 3.00}{4} = 3.00\ \mathrm{m/s^2}
\end{aligned}
$$

（若漏掉关节耦合项 $-A_j \ddot l^d$ 会错算成 $2.25\ \mathrm{m/s^2}$，相对误差高达 $-25\%$！）

**步骤 2｜实测状态上 WBC 触界重分配**：在刚性支撑可行线 $a_l = a_z = a,\; F = 40 + 3a,\; t = 30 + 3a$ 上，追踪 $3.00\ \mathrm{m/s^2}$ 需要 $t = 39.0\ \mathrm{N} > 36.0\ \mathrm{N}$。计入硬上限后 WBC 将加速压回可行边界 $a_{\mathrm{WBC}}^* = 2.00\ \mathrm{m/s^2}$，二次协调出 **$F_{\mathrm{WBC}}^* = 46.0\ \mathrm{N} \neq F_{\mathrm{NMPC}}^d = 49.0\ \mathrm{N}$** 与 $t_{\mathrm{WBC}} = 36.0\ \mathrm{N}$。

**步骤 3｜底层混合阻尼叠加与末级限幅**：取实测速度 $\hat{\dot z} = 0.35\ \mathrm{m/s},\; K_p=0,\; K_d=3.0$，底层加上阻尼后算得 $t_{\mathrm{raw}} = 36.0 + 3.0(0.40 - 0.35) = 36.15\ \mathrm{N}$，再次突破 $36.0\ \mathrm{N}$ 上限，末级安全保护将其裁回 $t_{\mathrm{cmd}} = 36.0\ \mathrm{N}$。

**步骤 4｜8 ms 求解延迟前向外推**：按 $a_0 = 2.00\ \mathrm{m/s^2},\; \hat z = 0.295,\; \tau_{\mathrm{mpc}} = 0.008\ \mathrm{s}$ 前推 NMPC 初态，得到 $z_{\mathrm{ext}} = 0.297864\ \mathrm{m},\; v_{\mathrm{ext}} = 0.366\ \mathrm{m/s}$。

![一维垂直伸缩腿算例：从 NMPC 五类参考到 WBC 重分配与末级限幅](../../assets/figures/ctrl_mpc_wbc_bridge_example.svg)

*图 3　贯穿算例跨层信号链：蓝色模块在期望构型求值，紫色模块在最新实测状态求值*

## 4. `OCS2 + legged_control` 异步工程防护与混合执行

在典型双线程结构中，后台 `SqpMpc` 线程以 `100 Hz` 跑单轮 RTI SQP 并通过双缓冲 `MPC_MRT_Interface` 无锁发布策略包 $(t_{\mathrm{seq}}, X^*, U^*, K_{\mathrm{fb}}^*)$；主硬件线程 `LeggedHWLoop` 以 `500 Hz` 读传感器、跑 KF、**仅在同一连续接触模式区间内线性插值查询参考**（严禁跨越触地跳变时刻插值，否则支撑约束与摆腿参考混叠引发剧烈力矩尖峰！）并求解 WBC。

针对实机最凶险的三类退化故障，工程上必须串联三道确定性防线（图 4）：
1. **求解延迟前向状态外推**：按平均耗时 $\tau_{\mathrm{mpc}} \approx 6\text{–}10\ \mathrm{ms}$ 前推初态并将策略生效起点设为 $t_0 + \tau_{\mathrm{mpc}}$；同时实时监控 `policyAge = t_now - policyStartTime`，一旦超时（如 $> 50\ \mathrm{ms}$）立刻切入站立阻尼保护；
2. **触地防抖滞回与权重斜坡**：将触地触发阈值设得显著高于离地释放阈值（如 $F_z > 25\ \mathrm{N}$ 触地、$F_z < 10\ \mathrm{N}$ 离地），配合 `15–20 ms` 最小驻留时间与触地后 `20 ms` 的权重斜坡 $\alpha(t)$ 平滑切入；
3. **末级力矩–功率联合限幅**：WBC 硬界仅保 $\tau_{\mathrm{WBC}}$，叠加底层 PD 后总指令与母线正功 $P_{\mathrm{bus}} = \sum_i \max(0, \tau_i\dot q_i + I_i^2 R_i)$ 仍可能击穿电池或驱动保护，驱动下发前须做速度–力矩外包络裁剪与正功等比缩放。

![触地防抖滞回与权重斜坡、超时降级与母线功率联合限幅](../../assets/figures/ctrl_mpc_wbc_safety_guards.svg)

*图 4　实机三道安全护栏：左为触地滞回防抖与权重斜坡，右为策略超时安全降级与母线功率联合裁剪*

最终送到电机的混合指令统一写为：

$$
\boxed{\tau_{\mathrm{cmd}} = \tau_{\mathrm{WBC}} + K_p(q_j^d - q_j) + K_d(v_j^d - \dot q_j)} \tag{2}
$$

开源 `legged_control` 常见配置甚至取 $K_p = 0,\; K_d = 3\ \mathrm{N\cdot m\cdot s/rad}$——切记 WBC 本身每拍都以最新实测 $(\hat q, \hat{\dot q})$ 求解，即使令 $K_p = K_d = 0$，整套系统依然是严格的高频动力学闭环而非开环，保留微弱 $K_d$ 仅用于吸收执行器底层延迟。有趣的是，当下主流的**强化学习 PPO 位控**同样接入这套底层混合公式，只不过策略网络仅输出位置设定点 $q_j^d$（令 $v_j^d = 0,\; \tau_{\mathrm{ff}} = 0$），力矩靠高刚度 PD 拉拽生成；而 NMPC + WBC 则把动量前瞻与全身物理前馈完全计算在 $\tau_{\mathrm{WBC}}$ 里。

## 5. 第五大章全体系数学骨架收束

回顾整个第五大章，我们从一般非线性系统的“前馈 + 反馈”分离出发，穿过经典数字 PID、机械臂 PD+G/CTC/OSC 解耦与柔顺交互控制，经由 VMC 与最优控制 LQR / iLQR，最终站上了现代预测与全身优化的三座高峰。下表浓缩了三大现代优化控制器的共用数学骨架：

| 共用骨架要素 | Convex MPC（13D SRBD） | NMPC / SQP（24D CMM） | WBC / HQP（42D 全身） |
|---|---|---|---|
| **核心决策变量** | 凝聚足力序列 $U$ | 联合节点轨线 $z = [X; U]$ | 瞬时联合量 $\xi = [\ddot q; F_c; \tau]$ |
| **动力学建模方式** | 齐次线性凝聚 $X = M_p x_0 + C_p U$ | 相邻节点缺陷 $F(x_k, u_k) - x_{k+1} = 0$ | 单帧全动力学等式 $M\ddot q + h = S_a^T\tau + J_c^T F_c$ |
| **Hessian 矩阵来源** | $C_p^T \bar Q C_p + \bar R + D_\Delta^T \bar S D_\Delta$ | 拉氏曲率 $H_{\mathcal{L}}$ 或 $H_{\mathrm{GN}} = J_r^T W J_r$ | 多任务加权最小二乘 $H = L^T L$ |
| **典型实时求解器** | OSQP（ADMM）/ qpOASES | HPIPM（$O(N)$ Riccati）+ RTI | qpOASES（主动集）/ `HoQp`（分层） |

## 6. 易混概念与工程红线

| 易混点 / 红线 | 常见错误理解 | 严格结论与工程处理 |
|---|---|---|
| 18D / 36D / 24D 状态 | 把 KF 状态、WBC 状态与 NMPC 状态混为一谈 | 18D 是 KF 内部滤波状态，36D 是 WBC 实测刚体状态，24D 是 CMM 投影质心状态 |
| WBC 闭环属性 | 以为把底层关节 $K_p, K_d$ 设为零就变开环前馈 | WBC 每拍均读入实测 $(\hat q, \hat{\dot q})$ 更新约束与任务，自身就是高频闭环 |
| 跨接触跳变插值 | 在 2 ms 节拍内跨越触地/离地瞬间做线性插值 | 严禁跨离散接触边界插值，须在同一支撑模式区间内查询策略包 |
| 末级安全二次限幅 | 认为 WBC 里加了 $\lvert\tau\rvert \le \tau_{\max}$ 就不会过流超功率 | 叠加底层 PD 阻尼后总指令 $\tau_{\mathrm{cmd}}$ 仍可超限，必须设末级包络与母线功率裁切 |

## 7. 全章闭卷综合验收题

1. 从牛顿—欧拉单刚体方程出发，简述四足 Convex MPC 转化为标准凸 QP 的完整步骤（涵盖第 13 维重力增广、凝聚阵 $M_p, C_p$、差分平滑与摩擦棱锥）。
2. 从 24D 全质心 NMPC 输出的五类参考 $(h_{\mathrm{com}}^d, q_b^d, q_j^d, F_c^d, v_j^d)$ 出发，推导 WBC 三大任务右端向量的构建过程，并指明哪些项必须在期望构型求值、哪些矩阵必须在最新实测状态求值。
3. 在 NMPC + WBC 耦合架构中，为什么接触力需要在高层与中层经历“两次优化”，且最终执行的 $F_{\mathrm{WBC}}^*$ 不必等于 $F_{\mathrm{NMPC}}^d$？
4. 若某机器人的 NMPC 求解平均耗时为 $8\ \mathrm{ms}$，忽略它会产生什么失稳征兆？工程上如何通过延迟前向状态外推与策略超时保护化解？

??? example "参考解析"
    1. 将常值重力 $g_z$ 增广为第 13 维状态（$\dot g_z=0$）并引入小俯仰/滚转与低角速度近似得到纯齐次 $\dot x = A_c x + B_c u$；经 ZOH 离散化后沿 $N$ 步递推消去状态得 $X = M_p x_0 + C_p U$；代入跟踪、幅值与差分平滑代价得出严格正定 Hessian $H = C_p^T\bar Q C_p + \bar R + D_\Delta^T \bar S D_\Delta$；最后叠加斜坡局部坐标旋转后的摩擦棱锥与步态掩码 $0 \le F_{i,z} \le c_{i,k}F_{\max}$ 构成凸 QP。
    2. 在期望构型 $q^d$ 上先反解 $\dot q_b^d = A_b^{-1}(m h_{\mathrm{com}}^d - A_j v_j^d)$，再对 $h_G = A_G\dot q$ 求全导数解出 $\ddot q_b^d = A_b^{-1}(\dot h_G^d - \dot A_G \dot q^d - A_j \ddot q_j^d)$；摆腿在期望构型算 $(p_f^d, v_f^d)$ 并与实测状态做 PD 合成 $a_f^d$；接触力任务直接追踪 $F_c^d$。所有参考右端在期望构型求值，WBC 的全身动力学等式 $(M, h, J_c)$ 与任务左端矩阵在最新实测 $(\hat q, \hat{\dot q})$ 上求值。
    3. NMPC 面向长时域，利用质心模型与松弛约束规划防倾倒的全局受力和动量趋势；WBC 面向当前瞬时帧，计入真实腿部质量耦合、实时姿态偏差与电机硬限幅，对接触力与加速度做二次物理自洽协调，输出安全可执行的力矩。
    4. 忽略 `8 ms` 耗时等于一直在执行过时的策略，高速奔跑和刚性触地时会出现明显的相位滞后与机身晃动甚至倾倒。工程上须以平均求解耗时 $\tau_{\mathrm{mpc}}$ 向前外推初态 $p_{\mathrm{ext}}, v_{\mathrm{ext}}$ 并把策略生效时间戳对齐到 $t_0 + \tau_{\mathrm{mpc}}$，同时持续检查 `policyAge` 超时切入阻尼安全态。

## 8. 参考资料

- Rubén Grandia et al., "Feedback MPC for Torque-Controlled Legged Robots", *IEEE/RSJ IROS*, 2019（OCS2 与 `legged_control` 架构）
- Jared Di Carlo et al., "Dynamic Locomotion in the MIT Cheetah 3 Through Convex Model-Predictive Control", *IEEE/RSJ IROS*, 2018
- Marc Raibert, *Legged Robots That Balance*, MIT Press, 1986
