# 非线性模型预测控制 NMPC 与 SQP

!!! abstract "本篇定位"
    - **核心问题**：当大姿态跃跳、快速摆腿动量耦合击穿 13 维线性 SRBD 假设时，如何用**24 维全质心非线性模型（CMM）+ Multiple Shooting 稀疏缺陷约束 + 实时迭代 SQP（RTI）** 在 10 ms 周期内在线追踪非线性最优轨迹。
    - **前置基础**：[凸模型预测控制 Convex MPC](Convex_MPC.md)、[迭代 LQR 与微分动态规划 iLQR / DDP](../6.最优控制理论/迭代LQR与微分动态规划iLQR.md)、[质心动力学与 CMM](../../02_运动学与动力学/5.浮动基座与接触动力学/质心动力学与CMM.md)、[NLP 与 SQP 序列二次规划](../../03_数值优化与求解器/3.非线性规划与轨迹优化/NLP与SQP序列二次规划.md)。
    - **下游去向**：[全身控制 WBC 与 HQP](../8.全身控制WBC/全身控制WBC与HQP.md)、[MPC 与 WBC 耦合架构及 OCS2](../8.全身控制WBC/MPC与WBC耦合架构及OCS2.md)。
    - **数值验证**：`code/control/test_control_algorithms.py`（`test_nmpc_cmm_two_round_sqp` 与 `test_mpc_wbc_bridge_and_relaxed_barrier`）。

13 维 Convex MPC 在平地小跑和常规斜坡上表现得几乎无可挑剔，可一旦把四足或人形机器人推进高难度极限动作——大跨度飞跃、高坡度大俯仰角攀爬、或者以极高频率甩动带有沉重小腿的末端——它的两根假设支柱瞬间同时折断：欧拉角大角度旋转让 $T(\Theta) \approx R_z^T(\psi)$ 彻底失效，而忽略腿部质量更让机身在空中失去对内部角动量重分配的感知。

如果接着上一篇[iLQR / DDP](../6.最优控制理论/迭代LQR与微分动态规划iLQR.md) 直接套用单重打靶（Single Shooting）来做非线性预测控制，很快又会遇到另一道障碍：面对开环不稳定的倒立摆/四足系统，前向积分的敏感度呈长连乘积爆炸，且硬不等式约束很难直接嵌入纯 Riccati 反向回溯。破局之道在于沿着两条正交轴升级：在物理模型上升级为 **24 维全质心非线性模型（CMM）**，在优化算法上转向 **Multiple Shooting 稀疏 SQP 与实时迭代（RTI）**。

| 核心对比维度 | Convex MPC（凝聚 QP） | iLQR / SLQ | NMPC（Multiple Shooting + SQP） |
|---|---|---|---|
| **离散动力学** | $x_{k+1} = A x_k + B u_k$ | $x_{k+1} = F(x_k, u_k)$（前向单重积分） | $x_{k+1} = F(x_k, u_k)$（相邻缺陷铆合） |
| **决策变量** | 仅输入序列 $U$ | 仅输入序列 $U$ | 联合节点轨线 $z = [X^T, U^T]^T$ |
| **局部迭代输出** | 完整最优足力序列 $U^*$ | 前馈修正 $k_k$ + 反馈增益 $K_k$ | 轨迹修正步长 $\Delta z$ + 乘子（HPIPM 同附 $K_k$） |
| **硬不等式支持** | 原生支持线形硬边界 | 需依赖松弛障碍 / AL-iLQR 外环 | 原生支持摩擦锥与线性边界 + 松弛障碍 |

## 1. 24 维全质心非线性建模与 RK2 精确灵敏度 {: .derivation-heading }

### 1.1 24 维全质心状态方程

依据[质心动力学与 CMM](../../02_运动学与动力学/5.浮动基座与接触动力学/质心动力学与CMM.md)，对 12 自由度四足机器人定义 24 维状态与 24 维输入：

$$
\begin{aligned}
x &= \begin{bmatrix} h_{\mathrm{com}, 6} \\ q_{b, 6} \\ q_{j, 12} \end{bmatrix} \in \mathbb{R}^{24}, \\
u &= \begin{bmatrix} F_{c, 12} \\ v_{j, 12} \end{bmatrix} \in \mathbb{R}^{24}
\end{aligned}
$$

注意 $h_{\mathrm{com}} = h_G/m$ 的前 3 维是总质心平动速度，后 3 维是整机绕总质心的角动量除以总质量 $m$，**绝不能直接等同于机身瞬时角速度 $\omega_b$**！必须通过质心动量矩阵分块 $m h_{\mathrm{com}} = A_b(q)\dot q_b + A_j(q) v_j$ 反解机身广义速度 $\dot q_b = A_b(q)^{-1}(m h_{\mathrm{com}} - A_j(q)v_j)$，联立动量守恒率（$r_i^{\mathrm{foot}}(q) = p_{f_i}(q) - p_G(q)$）得到完整非线性状态方程：

$$
\boxed{
\dot x = f(x, u) =
\begin{bmatrix}
\frac{1}{m}\sum_i F_i + g \\
\frac{1}{m}\sum_i [r_i^{\mathrm{foot}}(q)]_\times F_i \\
A_b(q)^{-1}\big(m h_{\mathrm{com}} - A_j(q) v_j\big) \\
v_j
\end{bmatrix}
} \tag{1}
$$

这里 $q_b$ 的 6 维取位置加姿态的局部坐标（如欧拉角），$\dot q_b$ 与质心动量矩阵 $A_b$ 所用的机身广义速度须是同一套定义：若 $A_b$ 按机身扭转（线速度加角速度）装配，姿态部分还要经欧拉角速率变换阵换算，不能把角速度直接当欧拉角导数。$g$ 为世界系重力加速度向量，符号随 $z$ 轴约定。其中核心非线性源自构型依赖矩阵 $A_b(q)^{-1}, A_j(q)$ 与足端力臂，工程上普遍借 CppAD + Pinocchio 自动微分预编译为免堆分配动态库。注意该模型虽已捕获腿部摆动动量耦合，但仍停留在动量与运动学速度输入 $v_j$ 层，尚未包含电机关节力矩——这正是后续需要下接 WBC 反演力矩的根本原因。

### 1.2 中点 RK2 离散化与链式求导红线

记单步非线性离散映射 $x_{k+1} = F(x_k, u_k)$。在 `15 ms` 步长下，OCS2 等框架广泛采用兼具二阶精度与低算力的显式中点法（RK2）：

$$
\begin{aligned}
k_1 &= f(x, u), \\
x_m &= x + \frac{\Delta t}{2} k_1, \\
F(x, u) &= x + \Delta t\, f(x_m, u)
\end{aligned}
$$

工程实现有一条不可触碰的红线：==使用 RK2 积分时，绝不可偷懒套用前向欧拉的一阶敏感度 $A_k = I + \Delta t f_x$==，而必须对两级中点算子严格应用链式求导，保留嵌套在中点 $x_m$ 处的二阶偏导项：

$$
\boxed{
\begin{aligned}
A_k &= I + \Delta t\, f_x(x_m, u)\left(I + \frac{\Delta t}{2} f_x(x, u)\right) \\
B_k &= \Delta t\left[f_x(x_m, u)\frac{\Delta t}{2} f_u(x, u) + f_u(x_m, u)\right]
\end{aligned}
} \tag{2}
$$

用标量模型 $\dot x = x + u$（$x=1, u=1, \Delta t=0.1$，真解 $2e^{0.1}-1 \approx 1.21034$）检验：欧拉仅得 $1.20$；RK2 得 $1.21$ 且链式求导精确算出 $A_k = 1.105,\; B_k = 0.105$，保证 SQP 搜索方向与离散数值流形严丝合缝。

## 2. Multiple Shooting 与块三对角稀疏结构

为什么非线性预测控制要抛弃看似“变量少一半”的凝聚消元（Single Shooting），转而拥抱把状态 $X$ 与输入 $U$ 联合作为决策变量的多重打靶（Multiple Shooting）？

因为 Single Shooting 中末端状态对首步输入的梯度是一长串雅可比连乘积 $A_{N-1}\cdots A_1 B_0$：面对开环不稳定平衡系统，特征值连乘会在长时域下指数放大引发梯度爆炸与 Hessian 病态，微小的初始猜测偏差就会让前向积分在几步内发散飞出界。

<span class="ekf-key">Multiple Shooting</span>把所有时间节点的状态 $X$ 与输入 $U$ 联合提升为变量 $z = [X^T, U^T]^T$，并在相邻时间段之间显式插入仅耦合两步的动力学缺陷（Defect）等式约束：

$$
c_0(z) = x_0 - \hat x_0 = 0, \qquad c_k(z) = F(x_k, u_k) - x_{k+1} = 0
$$

沿当前候选轨线 $(\bar X, \bar U)$ 定义单步缺陷残差 $d_k = F(\bar x_k, \bar u_k) - \bar x_{k+1}$，一阶线性化只牵涉相邻两拍：

$$
\boxed{A_k \Delta x_k + B_k \Delta u_k - \Delta x_{k+1} = -d_k} \tag{3}
$$

如图 1 所示：在单步不稳定倍率 $1.6$ 下，单重打靶 3 步就把微扰放大到 $1.6^3 \approx 4.10$ 倍；而多重打靶将敏感度死死截断在单个 $\Delta t$ 内，允许用尚存缺陷的粗略猜测轨线平稳热启动。尽管变量翻倍，但只要把变量按时间交错重排为 $[\Delta x_0, \Delta u_0, \lambda_0, \Delta x_1, \dots]$，子问题的 KKT 矩阵便呈现工整的**带状块三对角稀疏结构**——调用 HPIPM 内部基于 BLASFEO 的 Riccati 递归消元，计算复杂度从稠密求逆的 $O(N^3(n_x+n_u)^3)$ 骤降至线性 **$O(N(n_x+n_u)^3)$**，这正是 $N=66$（$1.0\ \mathrm{s}$ 时域）全质心 NMPC 得以跑进 `100 Hz` 的数学根基。

![单重打靶发散对比多重打靶缺陷铆合与块三对角稀疏 KKT 结构](../../assets/figures/ctrl_nmpc_single_vs_multiple_shooting.svg)

*图 1　单重打靶指数发散 vs 多重打靶单步缺陷截断（左）与交错重排后的块三对角稀疏 KKT 结构（右）*

## 3. GN-SQP、松弛障碍约束与实时迭代 RTI {: .derivation-heading }

具备了稀疏局部 QP 结构后，让 NMPC 稳跑进 `10 ms` 硬实时周期还依赖三项核心机制：

**核心机制 1｜Gauss–Newton + LM 正定化**：略去昂贵且可能不定的动力学二阶张量，采用半正定 Gauss–Newton 近似叠加 LM 阻尼 $H_{\mathrm{LM}} = J_r^T W J_r + \mu_{\mathrm{LM}} I$，保证每个局部 QP 严格凸。

**核心机制 2｜Relaxed Barrier 松弛障碍软约束**：面对摩擦锥、离地高度与自碰撞等非线性不等式 $h(x,u) \ge 0$，若全部塞进硬不等式极易触发主动集颤振或报错不可行。OCS2 采用二次延拓对数障碍 `RelaxedBarrierPenalty`：

$$
B_{\mu, \delta}(h) = \begin{cases}
-\mu \ln(h), & h > \delta \\
\frac{\mu}{2}\left[\left(\frac{h - 2\delta}{\delta}\right)^2 - 1\right] - \mu \ln(\delta), & h \le \delta
\end{cases}
$$

如图 2 所示（$\mu=1.0,\; \delta=0.25$），在阈值 $h = \delta = 0.25$ 处左右函数值（$1.3863$）、一阶导（$-4.0$）与二阶导（$+16.0$）严格 $C^2$ 连续；哪怕迭代短暂越界（$h \le 0$），函数依然保持有限正曲率把状态平滑拽回安全区（由 `test_mpc_wbc_bridge_and_relaxed_barrier` 校验）。

![纯对数障碍与 RelaxedBarrierPenalty 二次延拓对比](../../assets/figures/ctrl_nmpc_relaxed_barrier.svg)

*图 2　纯对数障碍（越界发散）与二次延拓 `RelaxedBarrierPenalty` 曲线及衔接点 $C^2$ 连续性验证（$\mu=1.0,\; \delta=0.25$）*

**核心机制 3｜三层独立计数器与实时迭代（RTI）双阶段流水线**：部署时务必分清外层控制周期 $k$、中层 SQP 线性化轮次 $j$ 与内层 HPIPM 求解步数 $i$。<span class="ekf-key">实时迭代（Real-Time Iteration, RTI）</span>不再傻等单拍内迭代到缺陷完全归零，而是借移位热启动每拍仅做 1 轮 SQP，并拆成两段执行：在最新测量到来前的**准备阶段**完成耗时的 RK2、CppAD 雅可比与矩阵装配（`3–5 ms`）；状态估计 $\hat x_0$ 到达瞬间进入**反馈阶段**，仅刷新初值项求解单个稀疏 QP，在 `1–3 ms` 内吐出新策略；同时利用 HPIPM 免费产出的时变反馈阵执行帧间闭环修正 $u_{\mathrm{cmd}}(t) = u^*(t) + K_{\mathrm{fb}}(t)(x_{\mathrm{meas}}(t) - x^*(t))$。

## 4. 两质量 CMM 算例：两轮 GN-SQP 缺陷平方收敛

用一个可全程手算的两质量滑块模型检验“CMM 内部动量耦合 $\to$ Multiple Shooting 缺陷 $\to$ SQP 平方收敛”：机身质量 $3\ \mathrm{kg}$、滑块质量 $1\ \mathrm{kg}$，滑块沿水平协调位移 $s$ 滑动时导轨迫使其竖直相对位移 $z_{\mathrm{rel}} = s^2/2$，整机总动量 $P_z = 4 v_b + s\dot s$。设垂直外力平衡重力（$P_z \equiv 0$），初态静止在零点，步长 $\Delta t=1\ \mathrm{s}$ 内给定常值滑速 $\dot s \equiv u$，积分得 $z_1 = -u^2/8$。定义缩放状态 $x_1 = -8 z_1$，即得非线性缺陷约束 $c(x_1, u) = u^2 - x_1 = 0$。优化目标 $\min \frac{1}{2}(x_1 - 2)^2 + \frac{1}{2}u^2$（$0 \le u \le 1.3$），从 $[x_1^{(0)}, u^{(0)}, \lambda^{(0)}] = [1, 1, 0]$ 出发，令 $H_{\mathrm{GN}} = I_2$、缺陷雅可比 $J_c = [-1,\; 2u]$ 求解局部 KKT：

| SQP 轮次 | $(x_1, u)$ | 乘子 $\lambda$ | 真实缺陷 $c = u^2 - x_1$ | 物理演化解读 |
|---:|---|---:|---:|---|
| 0 | $(1.0000,\; 1.0000)$ | $0.0000$ | $0.00000$ | 初始可行猜测（未到最优目标） |
| 1 | $(1.4000,\; 1.2000)$ | $-0.6000$ | $0.04000$ | 沿切线大步推进，舍弃二阶误差 $(\Delta u)^2 = 0.04$ |
| 2 | $(1.4911,\; 1.2213)$ | $-0.5089$ | $0.00045$ | 缺陷按平方级暴降两个数量级 |
| 收敛点 | $(1.5000,\; 1.2247)$ | $-0.5000$ | $0.00000$ | 还原物理：$z_1 = -0.1875\ \mathrm{m},\; a_b = -0.375\ \mathrm{m/s^2}$ |

如图 3 所示，即使整机外力净合为零，内部滑块运动通过 $\dot A_G \dot q$ 曲率项依然激发了 $-0.375\ \mathrm{m/s^2}$ 的机身加速度；同时该算例也再次点明：NMPC 输出的仍是质心动量与运动学速度参考，必须送入下一章[全身控制 WBC 与 HQP](../8.全身控制WBC/全身控制WBC与HQP.md) 反演为驱动电机的物理自洽力矩。

![Multiple Shooting 两质量 CMM 缺陷收敛与 RTI 双阶段流水线](../../assets/figures/ctrl_nmpc_multiple_shooting_rti.svg)

*图 3　两质量 CMM 算例缺陷平方级收敛（左）与 RTI 准备/反馈双阶段流水线时序（右）*

## 5. 稳定性与可行性边界：非凸、松弛与单轮 RTI 各让出什么

与 Convex MPC 相比，NMPC 的保证还要再降一格，因为它同时放弃了三样东西：问题凸性、约束的硬度与每拍求解的完整性。逐项说清放弃了什么，才知道还能宣称什么。

- **非凸只给局部最优**：24 维 CMM 动力学与接触约束使问题非凸，SQP 在正则性条件（如 LICQ）与收敛前提下至多收敛到依赖热启动初值的 KKT 点（局部最优的必要条件），不保证全局最优；换一条移位猜测轨线，解可能跳到另一个局部极小，表现为步态或落足策略的突然切换。
- **松弛障碍不保证硬约束满足**：第 3 节的 `RelaxedBarrierPenalty` 把摩擦锥、离地高度等不等式改成有限罚函数，迭代与最优解都允许短暂越界（$h \le 0$ 时罚函数仍有限）；它换来的是不报错、梯度连续，付出的是「约束必然满足」这一宣称。真正不可越界的安全约束须另设硬约束或事后校验与降级。
- **单轮 RTI 不保证当拍最优与缺陷归零**：RTI 每拍只做一轮 SQP，靠高频滚动把缺陷逐步压小；任一单拍的策略都是次优的，缺陷残差 $d_k$ 一般非零。次优性有界且随滚动衰减时可讨论实际稳定性（误差收敛到有界邻域），但不能套用精确求解的名义渐近稳定结论。

名义稳定性与递归可行的成立条件与线性情形同构，只是全部变成局部的：需要终端代价 $V_f$、终端集 $\mathcal{X}_f$ 与终端律 $\kappa_f$（常用参考轨迹邻域的 LQR 律）满足不变性与 $V_f$ 下降抵偿阶段代价，需要模型精确、无扰动、每拍求得可行解且初态位于可行域内。此时左移上拍轨线并补终端律给出本拍可行候选，值函数下降给出局部渐近稳定——吸引域只是终端集能反向覆盖的邻域，不是全局。移动参考与周期步态下，终端成分还须随参考或步态相位移动，固定终端集的论证不能直接照搬。

实机部署中上述前提通常只部分成立：接触时序由步态调度外生给定、状态估计有误差、WBC 执行的力矩与 NMPC 参考不一致、求解有硬截止时间。因此工程上应把 NMPC 的宣称限定为「在模型与时限内给出局部最优的前瞻参考」，闭环稳定性与持续可行性列为待实测项。验收判据可取：缺陷范数 $\|d_k\|$ 与约束安全裕度 $\min_k h(x_k, u_k)$ 的分布（按第 3 节 $h \ge 0$ 为可行约定，裕度为负即违反，违反量为其绝对值）、反馈阶段耗时的最坏值（而非平均值）、不可行或超时触发降级的次数，以及扰动注入后误差是否回到有界邻域。

## 6. 易混概念与工程红线

| 易混点 / 红线 | 常见错误理解 | 严格结论与工程处理 |
|---|---|---|
| 归一化动量 $h_{\mathrm{com}}$ | 把 $h_{\mathrm{com}}$ 后 3 维当成机身角速度 $\omega_b$ | $h_{\mathrm{com}} = h_G/m$ 含全机腿部动量耦合，机身速度必经 $A_b^{-1}(m h_{\mathrm{com}} - A_j v_j)$ 反解 |
| RK2 敏感度矩阵 | 用 RK2 积分却偷懒套用欧拉敏感度 $I + \Delta t f_x$ | 积分器与雅可比不一致扭曲 SQP 方向，须对中点 $x_m$ 严格链式求导 |
| Multiple Shooting 可行性 | 担心中间迭代缺陷非零会违背物理规律 | 收敛极限满足 $c_k = 0$；迭代中允许非零缺陷以换取稳健热启动与 $O(N)$ 稀疏求解 |
| RTI 单轮 SQP 含义 | 以为 RTI 每拍 1 轮 SQP 等价于内层 QP 只走 1 步 | 外层 SQP 线性化次数与内层 HPIPM 迭代步完全独立，RTI 靠高频移位热启动边走边消缺陷 |

## 7. 参考资料

- Moritz Diehl, Hans Georg Bock, Johannes P. Schlöder, "A Real-Time Iteration Scheme for Nonlinear Optimization in Optimal Feedback Control", *SIAM J. Control Optim.*, 2005
- Rubén Grandia et al., "Feedback MPC for Torque-Controlled Legged Robots", *IEEE/RSJ IROS*, 2019（OCS2 全质心 NMPC）
- James B. Rawlings, David Q. Mayne, Moritz Diehl, *Model Predictive Control: Theory, Computation, and Design*
