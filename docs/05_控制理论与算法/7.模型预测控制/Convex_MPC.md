# 凸模型预测控制 Convex MPC

!!! abstract "本篇定位"
    - **核心问题**：如何把带**单边地面支撑（$F_z \ge 0$）、库仑摩擦锥与执行器硬边界**的多步足式前瞻规划问题，通过 13 维重力增广线性化与多步凝聚消元，严密装配为毫秒级可解、全局唯一的**严格凸二次规划（QP）**。
    - **前置基础**：[单刚体动力学 SRBD](../../02_运动学与动力学/5.浮动基座与接触动力学/单刚体动力学SRBD.md)、[虚拟模型控制 VMC 与足力分配](../5.足式虚拟模型与足力分配/虚拟模型控制VMC与足力分配.md)、[离散 LQR 与 DARE](../6.最优控制理论/离散LQR与DARE.md)、[标准 QP 与 KKT 条件](../../03_数值优化与求解器/2.凸优化与二次规划/标准QP与KKT条件.md)、[ADMM 与 OSQP 原理](../../03_数值优化与求解器/4.数值求解器原理与选型/ADMM与OSQP原理.md)。
    - **下游去向**：[非线性模型预测控制 NMPC 与 SQP](NMPC与SQP.md)、[全身控制 WBC 与 HQP](../8.全身控制WBC/全身控制WBC与HQP.md)。
    - **数值验证**：`code/control/test_control_algorithms.py`（`test_convex_mpc_3step_and_unconstrained_lqr`）。

站在足式控制的前两块基石上，我们已经看清了各自的天花板：离散 LQR 虽然能优雅解决强耦合欠驱动平衡，但二次权阵 $R_d$ 只是“软惩罚”，既挡不住支撑脚算出拉扯地面的负法向力，也防止不了急加速时突破静摩擦锥打滑；而单帧 VMC 与 Grasp QP 虽然把 $F_z \ge 0$ 和摩擦锥写进了硬约束，却只顾得上眼前这一瞬间——只要机器人进入跳跃起飞前兆或单腿支撑的腾空过渡相，单帧优化根本不知道“必须在离地前的支撑相提前蓄积角动量”。

<span class="ekf-key">凸模型预测控制（Convex MPC）</span>把两者最强大的优势融为一体：在每一拍拿到最新状态 $\hat x_0$ 后，显式向前预测未来 $N$ 步的单刚体动力学与步态接触开关序列，在严格物理硬约束下在线求解全局最优足力序列 $U^* = [u_0^*, \dots, u_{N-1}^*]^T$，却**只截取第一步 $u_0^*$ 下发执行**；下一拍传感器一刷新，整个优化窗口立刻前移重算（图 1）。（注：预测总时长 $T_h = N\Delta t$ 是前瞻视野，不等于控制循环周期；在四足 Convex MPC 中，输入 $u_k$ 优化的是 12 维足端地面反力参考，而非直接求 12 个电机角度。）

![滚动执行：优化未来多步，只执行第一步](../../assets/figures/ctrl_convex_mpc_rolling_loop.svg)

*图 1　滚动时域闭环：每拍沿未来 $N$ 步求解足力序列并仅下发首步参考，下一拍收到新测量后重算*

## 1. 13 维重力增广与齐次线性 SRBD 建模

为了让未来 $N$ 步优化在车载处理器上以 $50\text{–}100\ \mathrm{Hz}$ 稳定求得唯一解，必须把非线性单刚体动力学（SRBD）整理成不含独立常值偏移向量的**纯齐次线性方程** $\dot x = A_c x + B_c u$。从 [单刚体动力学 SRBD](../../02_运动学与动力学/5.浮动基座与接触动力学/单刚体动力学SRBD.md) 出发，若把重力加速度 $g_z = -9.81\ \mathrm{m/s^2}$ 直接留在外力项里，连续方程就是仿射形式 $\dot x = A x + B u + b$，多步递推会产生额外的累加偏置向量。MIT Cheetah 3 采取的经典技巧是将 $g_z$ 增广为第 13 个常值状态（满足 $\dot g_z = 0$）：

$$
\begin{aligned}
x &= \begin{bmatrix} \Theta_3 \\ p_3 \\ \omega_3 \\ v_3 \\ g_z \end{bmatrix} \in \mathbb{R}^{13}, \\
u &= \begin{bmatrix} F_{\mathrm{FL}} \\ F_{\mathrm{FR}} \\ F_{\mathrm{RL}} \\ F_{\mathrm{RR}} \end{bmatrix} \in \mathbb{R}^{12}
\end{aligned}
$$

原始非线性 SRBD 方程为（$e_z = [0, 0, 1]^T$，足端相对质心力臂 $r_i = p_{f_i} - p_{\mathrm{com}}$）：

$$
\begin{aligned}
\dot\Theta &= T(\Theta)\,\omega, \qquad \dot p = v \\
I_W \dot\omega + \omega \times (I_W \omega) &= \sum_{i=1}^{4} r_i \times F_i \\
m \dot v &= \sum_{i=1}^{4} F_i + m e_z g_z, \qquad \dot g_z = 0
\end{aligned}
$$

引入两条核心线性化假设：**（1）小滚转/小俯仰假设**（$|\phi|, |\theta| \ll 1$），使 ZYX 欧拉角速率转换阵退化为仅依赖偏航角 $\psi$ 的 $R_z^T(\psi)$，世界系惯量张量近似为 $I_W \approx R_z(\psi) I_B R_z^T(\psi)$；**（2）低角速度近似**，忽略二阶陀螺力矩 $\omega \times (I_W\omega) \approx 0$ 并记叉乘阵 $K_i = I_W^{-1}[r_i]_\times$、质量块 $D = I_3/m$。由此装配出纯齐次连续状态矩阵：

$$
\begin{aligned}
A_c &= \begin{bmatrix}
0 & 0 & R_z^T & 0 & 0 \\
0 & 0 & 0 & I_3 & 0 \\
0 & 0 & 0 & 0 & 0 \\
0 & 0 & 0 & 0 & e_z \\
0 & 0 & 0 & 0 & 0
\end{bmatrix} \in \mathbb{R}^{13\times 13}, \\
B_c &= \begin{bmatrix}
0 & 0 & 0 & 0 \\
0 & 0 & 0 & 0 \\
K_1 & K_2 & K_3 & K_4 \\
D & D & D & D \\
0 & 0 & 0 & 0
\end{bmatrix} \in \mathbb{R}^{13\times 12}
\end{aligned}
$$

常值重力被工整地折叠进了 $A_c$ 右上角第 10–12 行第 13 列（$e_z$），整个模型不再残留独立偏移项。

## 2. 离散化与多步凝聚预测矩阵 {: .derivation-heading }

### 2.1 精确 ZOH 积分因子 vs 前向欧拉

在单预测步长 $[0, \Delta t)$ 内保持足端反力常值 $u_k$，对线性常微分方程精确积分得到零阶保持（ZOH）离散方程 $x_{k+1} = A_d x_k + B_d u_k$：

$$
\boxed{A_d = e^{A_c \Delta t}, \qquad B_d = \left(\int_0^{\Delta t} e^{A_c s'}\,ds'\right) B_c}
$$

若仅做一阶前向欧拉近似 $A_d \approx I + \Delta t A_c,\; B_d \approx \Delta t B_c$，对于双积分平动会丢失 $\frac{1}{2}u\Delta t^2$ 的二阶位移项。当预测步长达到 $\Delta t \ge 25\text{–}30\ \mathrm{ms}$ 时，精确 ZOH 显著减小位置与姿态预测漂移。下文简记离散转移阵为 $(A, B)$。

### 2.2 因果块下三角凝聚预测方程

从实测初始状态 $x_0$ 出发沿预测时域递推 $x_k = A^k x_0 + \sum_{i=0}^{k-1} A^{k-1-i} B u_i$，将未来状态轨迹堆叠为 $X = [x_0^T, \dots, x_N^T]^T \in \mathbb{R}^{(N+1)n}$，输入序列堆叠为 $U = [u_0^T, \dots, u_{N-1}^T]^T \in \mathbb{R}^{N m_u}$，即把中间状态彻底消元为：

$$
\boxed{X = M_p x_0 + C_p U} \tag{1}
$$

以 $N = 3$ 展开可见其清晰的物理结构：

$$
\begin{aligned}
M_p &= \begin{bmatrix} I \\ A \\ A^2 \\ A^3 \end{bmatrix}, \\
C_p &= \begin{bmatrix}
0 & 0 & 0 \\
B & 0 & 0 \\
AB & B & 0 \\
A^2 B & AB & B
\end{bmatrix}
\end{aligned}
$$

$M_p x_0$ 代表“未来一脚不蹬地时的自由抛体演化”，$C_p U$ 代表“各步足底推力叠加出的强迫修正”。==$C_p$ 呈严格的块下三角结构，正是物理因果律的代数投影==：第 $i$ 步的足力只能影响后续时刻状态，绝无法改变过去。若沿参考轨迹逐节点刷新线性化阵 $\{A_k, B_k\}$（LTV-MPC），只需把 $A^k$ 换作连乘积 $A_{k-1}\cdots A_0$ 即可。

## 3. 代价展开、一阶差分平滑与摩擦棱锥装配 {: .derivation-heading }

### 3.1 跟踪代价、输入差分平滑与严格凸性

定义含终端惩罚的二次代价（$\bar Q = \operatorname{diag}(Q,\dots,Q, Q_f) \succeq 0,\; \bar R = \operatorname{diag}(R,\dots,R) \succ 0$）：

$$
J = (X - X_{\mathrm{ref}})^T \bar Q (X - X_{\mathrm{ref}}) + U^T \bar R U
$$

记自由演化误差 $e = M_p x_0 - X_{\mathrm{ref}}$，代入 $X - X_{\mathrm{ref}} = e + C_p U$ 展开并丢弃常数项 $e^T \bar Q e$、除以 $2$，直接化成标准凸 QP 目标 $\frac{1}{2}U^T H U + g^T U$：

$$
\boxed{
\begin{aligned}
H &= C_p^T \bar Q C_p + \bar R, \\
g &= C_p^T \bar Q (M_p x_0 - X_{\mathrm{ref}})
\end{aligned}
} \tag{2}
$$

由 $\bar Q \succeq 0,\; \bar R \succ 0$ 保证对任意 $d \ne 0$ 均有 $d^T H d > 0$，即 ==Hessian 矩阵 $H$ 无条件严格对称正定，只要硬约束可行域非空就必定存在唯一全局最优解==。

工程上只惩罚力幅值 $U^T \bar R U$ 仍允许相邻两拍之间足力瞬间跳变冲击齿轮。引入上一拍已执行的足力 $u_{-1}$ 与差分矩阵 $D_\Delta$（如 $N=3$ 时 $D_\Delta U - d = [u_0 - u_{-1};\; u_1 - u_0;\; u_2 - u_1]$），叠加时间平滑项 $(D_\Delta U - d)^T \bar S (D_\Delta U - d)$ 后，更新 Hessian 与梯度：

$$
H \leftarrow H + D_\Delta^T \bar S D_\Delta, \qquad g \leftarrow g - D_\Delta^T \bar S d
$$

这一项会在 $H$ 的次对角线注入负耦合块（如标量 $N=2,\; \bar S = I_2$ 时为 $\begin{psmallmatrix} 2 & -1 \\ -1 & 1 \end{psmallmatrix}$），专门抑制相邻控制拍的力跳变而不拉低稳态承重输出。

### 3.2 步态接触开关、摩擦棱锥与斜坡旋转

由上游步态调度器提供第 $i$ 条腿在第 $k$ 步的接触掩码 $c_{i,k} \in \{0, 1\}$（支撑为 1，摆动为 0）。真实库仑静摩擦圆锥 $\sqrt{F_x^2 + F_y^2} \le \mu_f F_z,\; F_z \ge 0$ 属于非线性二阶锥；为适配毫秒级线性不等式 QP 求解器，常近似为四面金字塔棱锥 $0 \le F_{i,z} \le c_{i,k} F_{\max},\; |F_{i,x}| \le \mu_f F_{i,z},\; |F_{i,y}| \le \mu_f F_{i,z}$，写成矩阵不等式 $l_i^{\mathrm{fr}} \le A_i^{\mathrm{fr}} F_i \le r_i^{\mathrm{fr}}$：

$$
\begin{aligned}
A_i^{\mathrm{fr}} &= \begin{bmatrix}
1 & 0 & -\mu_f \\
-1 & 0 & -\mu_f \\
0 & 1 & -\mu_f \\
0 & -1 & -\mu_f \\
0 & 0 & 1
\end{bmatrix}, \\
l_i^{\mathrm{fr}} &= \begin{bmatrix} -\infty \\ -\infty \\ -\infty \\ -\infty \\ 0 \end{bmatrix}, \\
r_i^{\mathrm{fr}} &= \begin{bmatrix} 0 \\ 0 \\ 0 \\ 0 \\ c_{i,k} F_{\max} \end{bmatrix}
\end{aligned}
$$

摆动相 $c_{i,k} = 0$ 直接锁死 $F_{i,z} = 0$ 并连带把 $(F_{i,x}, F_{i,y})$ 一起钳零。面对斜坡或台阶地形，只需将足力投影至接触面正交局部系 $R_{\mathrm{surf}} = [t_1, t_2, n] \in SO(3)$，使约束变为 $l_i^{\mathrm{fr}} \le (A_i^{\mathrm{fr}} R_{\mathrm{surf}}^T) F_i \le r_i^{\mathrm{fr}}$。

!!! warning "外近似棱锥在光滑地面急转弯时的 41.4% 超限打滑风险"
    分量盒 $|F_x|, |F_y| \le \mu_f F_z$ 是真实圆锥的**外近似**：当 $F_z = 100\ \mathrm{N},\; \mu_f = 0.5$ 时，正方形角点允许 $F_x = F_y = 50\ \mathrm{N}$，水平合力高达 $70.71\ \mathrm{N} = \sqrt{2}\mu_f F_z$（超限 $41.4\%$）。若地面偏滑，必须改用严格保守的内切正方形（前 4 行系数收紧为 $-\mu_f/\sqrt{2}$）或菱形内近似 $|F_x| + |F_y| \le \mu_f F_z$。

将未来状态盒界 $l_x - M_p x_0 \le C_p U \le r_x - M_p x_0$ 一并堆叠，最终装配成完整标准凸 QP：

$$
\boxed{
\begin{aligned}
\min_U &\quad \tfrac{1}{2} U^T H U + g^T U \\
\text{s.t.} &\quad l \le A_s U \le r
\end{aligned}
} \tag{3}
$$

## 4. 三步硬界算例、ADMM 求解与 LQR 等价性证明

用一个无需计算机即可手算的三步一维算例（$x_{k+1} = x_k + u_k,\; x_0 = 0,\; N=3,\; X_{\mathrm{ref}} = [0,1,2,3]^T,\; \bar Q = I_4,\; \bar R = I_3$）检验 MPC 如何“跨时间步补偿欠冲”：

$$
\begin{aligned}
C_p &= \begin{bmatrix} 0 & 0 & 0 \\ 1 & 0 & 0 \\ 1 & 1 & 0 \\ 1 & 1 & 1 \end{bmatrix}, \\
H &= \begin{bmatrix} 4 & 2 & 1 \\ 2 & 3 & 1 \\ 1 & 1 & 2 \end{bmatrix}, \\
g &= \begin{bmatrix} -6 \\ -5 \\ -3 \end{bmatrix}
\end{aligned}
$$

- **无约束最优解**：直接解 $H U = -g$ 得 $U_{\mathrm{unc}}^* = \frac{1}{13}[12, 11, 8]^T \approx [0.9231,\; 0.8462,\; 0.6154]^T$。
- **施加硬界 $|u_k| \le 0.8$**：前两步均超限。激活上界 $u_0 = u_1 = 0.8$ 代入第 3 行梯度方程 $0.8 + 0.8 + 2 u_2 - 3 = 0$，唯一解出 $u_2 = 0.7000$，且前两行梯度为 $H U^* + g = [-0.5, -0.3, 0]^T$（对应非负对偶乘子 $\eta = [0.5, 0.3, 0]^T \ge 0$），全部 KKT 条件精确成立：

$$
\boxed{U^* = [0.8,\; 0.8,\; 0.7]^T, \qquad X^* = [0,\; 0.8,\; 1.6,\; 2.3]^T} \tag{4}
$$

如图 2 左栏所示，如果用 LQR 算出无约束解再做简单后置裁剪，得到 $[0.8, 0.8, 0.6154]^T$；而凸 QP 通过 $H$ 的非对角跨步耦合项，自动感知到前两步被限幅造成的位移欠缺，主动把第 3 步控制量从 $0.6154$ 抬升至 $0.7000$ 予以补偿。右栏则直观对比了第 3.2 节摩擦圆锥的外近似超界与内近似保守域。

![Convex MPC 三步硬界跨步重分配与摩擦锥水平截面近似](../../assets/figures/ctrl_convex_mpc_receding_horizon.svg)

*图 2　Convex MPC 跨步重分配机制（左）与水平截面库仑摩擦锥内外近似对比（右，$F_z=100\ \mathrm{N},\; \mu_f=0.5$）*

利用 OSQP 内核 ADMM 算法（$\rho = 1,\; z_a \in [-0.8, 0.8]^3$）交替执行 $(H + \rho I)U^{k+1} = -g + \rho(z_a^k - y^k)$、盒投影与对偶更新，$(H + \rho I)$ 只需单次 Cholesky 分解即可复用，第 1 轮得 $[0.8140, 0.7209, 0.4884]^T$，迭代在容差内收敛至 $[0.8, 0.8, 0.7]^T$ 及乘子 $[0.5, 0.3, 0]^T$（ADMM 是渐近收敛，实际以原始/对偶残差容差停机，见 `test_convex_mpc_3step_and_unconstrained_lqr`）。

此外，当摘掉全部不等式硬约束与差分平滑项、在偏差坐标（零参考）下取与 Riccati 递推相同的阶段权重 $(Q, R)$ 与终端权重 $Q_f$ 时，有限时域凝聚 QP 解 $U^* = -H^{-1}g$ 与[离散 LQR 与 DARE](../6.最优控制理论/离散LQR与DARE.md) 中的有限时域反向 Riccati 递推首步控制量 $u_0^*$ 严格相等；当终端权重 $Q_f$ 再取稳态 DARE 解 $P_d$（且可稳定化/可检测条件成立）时，无约束滚动 MPC 还原无限时域离散 LQR。带差分平滑或参考非零时，等价关系要先把状态增广或平移到偏差坐标，不能直接套。

## 5. 实机部署四道工程防护

1. **偏航角 `unwrap` 与 LTV 时变更新**：偏航角跨过 $\pm\pi$ 会制造 $2\pi$ 虚假误差跳变，装配梯度 $g$ 前必须执行角度解卷绕；快速原地急转时，必须沿参考轨迹逐节点更新 $(A_k(\psi_{\mathrm{ref},k}), B_k(r_{i,k}))$ 构成 LTV-MPC，而不可冻结初始偏航角。
2. **Hessian 条件数归一化**：混杂米、弧度、牛顿量纲若不经 Bryson 归一化与 OSQP Ruiz 均衡，条件数 $\kappa(H)$ 极易冲到 $10^8$ 量级，使迭代收敛变慢、解对扰动敏感，表现为机身震颤；且须保留微正则 $R \succeq 10^{-6} I$。
3. **移位热启动与失败安全降级**：将上拍最优解左移一拍热启动可把迭代数压低 $3\text{–}5$ 倍（经验量级，本篇无同机基准，实际倍数随接触切换频率、时域与容差变化，须以目标硬件迭代数与最坏耗时实测为准）；一旦求解超时或返回不可行，**严禁沿用上一拍大推力动态足力**，必须立刻回退至竖直重力静力均分（$F_{i,z} = mg/n_{\mathrm{st}}, F_{i,x}=F_{i,y}=0$）并报警降级。注意均分只保证垂向合力等于重力，不保证合力矩平衡、也不保证单腿力矩不超限，它只是避免陈旧大推力的临时降级，不是平衡保证。
4. **凝聚 vs 稀疏 QP 与预测时长下界**：$N \le 15$ 适合凝聚 QP（$O(N^3 m_u^3)$，配 OSQP / qpOASES）；更长时域（如 $N > 15$）应保留中间状态使用 HPIPM 块三对角稀疏求解（$O(N(n+m_u)^3)$）。物理总前瞻时长 $T_h = N\Delta t$ 至少须覆盖 $1\text{–}1.5$ 个步态周期（Trot 典型 $0.4\text{–}0.6\ \mathrm{s}$）。

当机器人面临大姿态跃跳或重腿高速摆动击穿小角度 SRBD 假设时，就必须升级到[迭代 LQR / DDP](../6.最优控制理论/迭代LQR与微分动态规划iLQR.md) 与下一章[非线性模型预测控制 NMPC 与 SQP](NMPC与SQP.md)；而输出出来的首步接触力参考，也需交由[全身控制 WBC 与 HQP](../8.全身控制WBC/全身控制WBC与HQP.md) 反演为完整的多刚体关节力矩。

## 6. 稳定性与可行性边界：终端成分缺席时不保证什么

第 3 节的终端惩罚 $Q_f$ 只是一个代价权重，它本身既不构成稳定性证明，也不保证下一拍还有解。$H \succ 0$ 保证的仅是「可行域非空时最优解唯一」；可行域是否非空、滚动执行后是否始终非空、闭环误差是否收敛，是另外三个问题。

经典名义 MPC 的保证来自三件套终端成分，缺一不可：终端代价 $V_f(x)$、终端集 $\mathcal{X}_f$ 与终端控制律 $\kappa_f(x)$，并要求对一切 $x \in \mathcal{X}_f$，终端律满足输入与状态约束、使后继状态仍留在 $\mathcal{X}_f$ 内（不变性），且 $V_f$ 的下降量至少抵偿一拍阶段代价 $\ell(x, \kappa_f(x))$。在此之上再加名义模型精确、无扰动、每拍精确求解与初态可行四项前提，才能用「上拍最优序列左移一拍、末尾补终端律」构造本拍可行候选，得到递归可行性，并把最优值函数当作 Lyapunov 函数得到闭环渐近稳定。

本篇的足式实现通常不具备这套完整前提，须逐项降格理解：

- **只有 $Q_f$、没有终端集与终端律时**：时域足够长、或无约束时取 $Q_f = P_d$（第 4 节的 LQR 等价）往往带来良好的实际表现，但带摩擦锥、单边支撑与步态接触开关 $c_{i,k}$ 的约束问题没有由此自动获得递归可行或渐近稳定保证；接触序列随时间切换时，左移候选还须与新一拍的接触掩码相容，周期步态需用周期终端条件或相位对齐的终端成分另行论证。
- **模型与执行偏差下**：小角度 SRBD 线性化、足端打滑、状态估计误差与 WBC 对足力参考的二次协调（实际足力不必等于 $u_0^*$）都会使真实后继状态偏离预测，名义递归可行随即失效；要保留保证须引入鲁棒或 tube 式约束收紧、软约束松弛与可行性恢复策略，代价是保守性或约束满足程度的让步。
- **求解层面**：ADMM 早停、超时与第 5 节的重力均分兜底都是工程降级手段，不属于稳定性结论；兜底足力只避免沿用陈旧大推力，不保证机身不倾倒。

因此本篇结论的准确表述是：Convex MPC 在每拍可行域非空且 QP 求解到容差内时，给出该线性化模型下的全局最优足力序列（凸性保证；ADMM 早停时只是近似最优），但闭环稳定性与持续可行性只在上述终端成分与名义前提齐备时成立，实机上属于待实测验证项。验收判据可取：名义仿真中左移候选的可行率、QP 不可行与兜底触发次数、终端状态落入预设终端集的比例，以及扰动注入下机身姿态与速度误差是否回到有界邻域；未测之前不宣称闭环稳定。

## 7. 易混概念与工程红线

| 易混点 / 红线 | 常见错误理解 | 严格结论与工程处理 |
|---|---|---|
| 重力增广 $g_z$ 的角色 | 误以为第 13 维 $g_z$ 是待估计未知扰动 | $\dot g_z=0$ 仅用于将仿射重力偏置折叠进 $A_c$，保证预测阵齐次 |
| 硬约束 vs 后置截断 | 先算无约束 LQR 再把超限力矩截断 | 后置截断破坏跨步互补与平衡，必须在硬可行域内直接解 QP |
| 摩擦棱锥外近似 | 认为 $\lvert F_x\rvert, \lvert F_y\rvert \le \mu_f F_z$ 在任何地面都安全 | 角点合力超额 $\sqrt{2}$ 倍（+41.4%），滑地须用内切 $\mu_f/\sqrt{2}$ |
| 求解超时兜底策略 | QP 超时后直接沿用上一拍输出足力 | 陈旧大足力会加速姿态倾覆，须立刻切回重力均分或阻尼安全态 |

## 8. 参考资料

- Jared Di Carlo et al., "Dynamic Locomotion in the MIT Cheetah 3 Through Convex Model-Predictive Control", *IEEE/RSJ IROS*, 2018
- James B. Rawlings, David Q. Mayne, Moritz Diehl, *Model Predictive Control: Theory, Computation, and Design*
- Stephen Boyd, Lieven Vandenberghe, *Convex Optimization*（凸二次规划与 KKT 条件）
