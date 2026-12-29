# 离散 LQR 与离散 Riccati 方程 DARE

!!! abstract "本章定位"
    - **核心问题**：将连续 LQR 严谨迁移到固定周期 $T_s$ 零阶保持（ZOH）数字控制器上，用 Bellman 动态规划导出**离散代数 Riccati 方程（DARE）与增益 $K_d$**，以 $z$ 平面单位圆谱半径判据与 6 状态轮腿 1 ms 算例完成在线闭环验收。
    - **前置基础**：[连续 LQR 与代数 Riccati 方程 CARE](连续LQR与CARE.md)、[状态空间与 ZOH 离散化](../../01_数学基础/4.微分方程与动态系统/状态空间与ZOH离散化.md)。
    - **下游去向**：[迭代 LQR 与微分动态规划 iLQR / DDP](迭代LQR与微分动态规划iLQR.md)、[凸模型预测控制 Convex MPC](../7.模型预测控制/Convex_MPC.md)。
    - **数值验证**：`code/control/test_control_algorithms.py`（`test_continuous_care_and_discrete_dare`）。

在连续域里刚刚算出的 CARE 增益 $K_c$，带有令人羡慕的 $60^\circ$ 相位裕度与无穷大向上增益裕度。可不少工程师把 $K_c$ 直接抄进周期 $T_s = 100\ \mathrm{ms}$ 的倒立摆数字控制循环里一跑，系统不仅没稳住，反而一拍向左狂甩、下一拍向右猛撞，几个周期内直接原地炸机！

根源在于：**嵌入式芯片不是连续积分器，它是以零阶保持（ZOH）按拍吐出常值指令的采样系统**。连续设计时假设力矩能毫秒无延迟连续变化；而数字芯片在一整个采样周期内死死冻住上一拍的力矩，过高的连续增益 $K_c$ 在这一整拍里持续把系统推过头，直接把闭环极点甩出 $z$ 平面单位圆。如图 1 所示，离散 LQR 绝不是给连续增益随便加个采样器，而必须依序重做“精确 ZOH 离散化 $\to$ 离散二次代价 $\to$ DARE 求解 $\to$ 单位圆谱半径验收”。

![离散 LQR 设计链：从连续模型到在线控制律](../../assets/figures/ctrl_lqr_zoh_dare_flow.svg)

*图 1　离散 LQR 工程设计全流程：连续模型 $\to$ 精确 ZOH $\to$ DARE 求解 $\to$ 单位圆验收与在线闭环*

## 1. 精确 ZOH 离散化 vs 前向欧拉近似

在零阶保持下，第 $k$ 个周期 $t \in [k T_s, (k+1)T_s)$ 内输入增量保持常值 $\Delta u(t) \equiv \Delta u_k$。对连续系统 $\dot e = A e + B\Delta u$ 在单周期内精确解析积分，得到离散状态转移方程（增广矩阵指数工程算子详见[状态空间与 ZOH 离散化](../../01_数学基础/4.微分方程与动态系统/状态空间与ZOH离散化.md)）：

$$
\boxed{
\begin{aligned}
e_{k+1} &= A_d e_k + B_d \Delta u_k, \\
A_d &= e^{A T_s}, \\
B_d &= \left(\int_0^{T_s} e^{A \tau}\,d\tau\right) B
\end{aligned}
} \tag{1}
$$

对比一阶截断的前向欧拉近似 $A_d \approx I + A T_s,\; B_d \approx B T_s$，以双积分运动学 $[s, v]^T$（$\dot s = v,\; \dot v = a$）为例即可看清结构差异：

- **精确 ZOH**：$A_d = \begin{bsmallmatrix} 1 & T_s \\ 0 & 1 \end{bsmallmatrix}$，$B_d = \begin{bsmallmatrix} \frac{1}{2}T_s^2 \\ T_s \end{bsmallmatrix}$，精准还原常加速度周期内的位移更新 $s_{k+1} = s_k + v_k T_s + \frac{1}{2}a_k T_s^2$；
- **前向欧拉**：$B_d = [0,\; T_s]^T$，完全丢失了 $\frac{1}{2}a_k T_s^2$ 的二阶积分项。

当控制周期偏长（如 `20–50 ms` 外环）或系统快模态显著时，这种 $O(T_s^2)$ 误差在闭环中直接表现为相位滞后与模型失配。

??? derivation "完整推导：精确 ZOH 增广矩阵指数积分与二阶滞后分析"
    **步骤 1｜变分常数积分导出式 (1)**：

    在 $t \in [k T_s, (k+1)T_s)$ 内保持 $\Delta u(t) \equiv \Delta u_k$，对线性时不变系统 $\dot e(t) = A e(t) + B \Delta u_k$ 两边左乘积分因子 $e^{-At}$ 并从 $kT_s$ 积分至 $(k+1)T_s$：

    $$
    e_{k+1} = e^{A T_s} e_k + \left(\int_{k T_s}^{(k+1)T_s} e^{A((k+1)T_s - t)}\,dt\right) B \Delta u_k
    $$

    作变量代换 $\tau = (k+1)T_s - t \in [0, T_s]$，立得式 (1) 中的精确转移阵 $A_d = e^{A T_s}$ 与 $B_d = \big(\int_0^{T_s} e^{A\tau}\,d\tau\big) B$。

    **步骤 2｜Van Loan 增广分块矩阵指数等价证明**：

    构造 $(n+m)\times(n+m)$ 上三角分块阵并求其矩阵幂次（注意块乘下左下与右下恒零）：

    $$
    \begin{aligned}
    M &= \begin{bmatrix} A & B \\ 0 & 0 \end{bmatrix}, \\
    M^k &= \begin{bmatrix} A^k & A^{k-1} B \\ 0 & 0 \end{bmatrix} \qquad (k \ge 1)
    \end{aligned}
    $$

    代入矩阵指数幂级数定义 $\exp(M T_s) = \sum_{k=0}^\infty \frac{T_s^k}{k!} M^k$：

    $$
    \begin{aligned}
    \exp(M T_s)
    &= \begin{bmatrix}
    \sum_{k=0}^\infty \frac{(A T_s)^k}{k!} & \Big(\sum_{k=1}^\infty \frac{A^{k-1} T_s^k}{k!}\Big) B \\
    0 & I_m
    \end{bmatrix} \\
    &= \begin{bmatrix}
    e^{A T_s} & \big(\int_0^{T_s} e^{A\tau}\,d\tau\big) B \\
    0 & I_m
    \end{bmatrix}
    = \begin{bmatrix} A_d & B_d \\ 0 & I_m \end{bmatrix}
    \end{aligned}
    $$

    因此即使 $A$ 奇异（如含积分器链），一次增广矩阵指数即可同时精确算得 $(A_d, B_d)$，完全避开 $A^{-1}$ 奇异问题。

    **步骤 3｜双积分器幂零截断与二阶滞后**：

    对双积分器 $A = \begin{bsmallmatrix} 0 & 1 \\ 0 & 0 \end{bsmallmatrix}$ 与 $B = \begin{bsmallmatrix} 0 \\ 1 \end{bsmallmatrix}$，有 $A^2 = 0$，级数精确截断为两项：

    $$
    \begin{aligned}
    A_d &= I + A T_s = \begin{bmatrix} 1 & T_s \\ 0 & 1 \end{bmatrix}, \\
    B_d &= \Big(I T_s + \frac{1}{2} A T_s^2\Big) B = \begin{bmatrix} \frac{1}{2} T_s^2 \\ T_s \end{bmatrix}
    \end{aligned}
    $$

    前向欧拉截去 $\frac{1}{2} A T_s^2 B$ 导致位置通道失去半拍二阶位移预测，在频率 $\omega$ 处引入相当于 $\approx T_s/2$ 延迟的额外相位滞后，累积误差为 $O(T_s^2)$。

## 2. 离散二次代价与 Bellman 最优性导出 DARE {: .derivation-heading }

针对离散误差系统 (1)，定义离散无限时域二次代价（小步长下常取尺度匹配 $Q_d \approx Q_c T_s,\; R_d \approx R_c T_s$）：

$$
\boxed{
\begin{aligned}
J_d &= \sum_{k=0}^\infty \big(e_k^T Q_d e_k + \Delta u_k^T R_d \Delta u_k\big), \\
Q_d &= Q_d^T \succeq 0, \quad R_d = R_d^T \succ 0
\end{aligned}
} \tag{2}
$$

设无限时域最优剩余代价为对称半正定二次型 $V^*(e_k) = e_k^T P_d e_k$。依据 <span class="ekf-key">Bellman 最优性原理</span>，第 $k$ 拍总代价极小化等价于：

$$
V^*(e_k) = \min_{\Delta u_k} \Big(e_k^T Q_d e_k + \Delta u_k^T R_d \Delta u_k + e_{k+1}^T P_d e_{k+1}\Big)
$$

将 $e_{k+1} = A_d e_k + B_d \Delta u_k$ 代入并利用 $P_d^T = P_d$ 合并交叉项：

$$
\begin{aligned}
J_k(\Delta u_k) &= e_k^T \big(Q_d + A_d^T P_d A_d\big) e_k + 2 \Delta u_k^T B_d^T P_d A_d e_k \\
&\quad + \Delta u_k^T \big(R_d + B_d^T P_d B_d\big) \Delta u_k
\end{aligned}
$$

由于 $R_d \succ 0$ 且 $P_d \succeq 0$，二次项系数矩阵 $(R_d + B_d^T P_d B_d)$ 严格对称正定且无条件可逆。对 $\Delta u_k$ 求导置零，直接解出离散最优反馈增益：

$$
\boxed{
\begin{aligned}
\Delta u_k^* &= -K_d e_k, \\
K_d &= \big(R_d + B_d^T P_d B_d\big)^{-1} B_d^T P_d A_d
\end{aligned}
} \tag{3}
$$

将 $\Delta u_k^* = -K_d e_k$ 回代展开式并利用 $(R_d + B_d^T P_d B_d)K_d = B_d^T P_d A_d$ 消去一、二次项的一半交叉抵消，要求等式对任意 $e_k \in \mathbb{R}^n$ 恒成立，即得<span class="ekf-key">离散代数 Riccati 方程（DARE）</span>：

$$
\boxed{
\begin{aligned}
P_d &= A_d^T P_d A_d + Q_d \\
&\quad - A_d^T P_d B_d \big(R_d + B_d^T P_d B_d\big)^{-1} B_d^T P_d A_d
\end{aligned}
} \tag{4}
$$

对比上一章 CARE 可见离散增益的精妙之处：$K_d$ 中多出的分母矩阵 $B_d^T P_d B_d$ 与右乘矩阵 $A_d$，恰恰把“当前输入经过一整拍 ZOH 保持对下一拍未来状态造成的代价增长”算了进去——因此==DARE 增益天生地比连续增益更收敛克制，绝不是 $K_c$ 的简单采样==。

??? derivation "完整推导：Bellman 二次配方法与 Δuk* = -Kd ek 回代导出 DARE"
    **步骤 1｜Bellman 单步二次展开与 Hessian 正定性证明**：

    将 $e_{k+1} = A_d e_k + B_d \Delta u_k$ 代入 Bellman 方程右端并用 $P_d^T = P_d$ 合并交叉项：

    $$
    \begin{aligned}
    J_k(\Delta u_k) &= e_k^T(Q_d + A_d^T P_d A_d)e_k + 2\Delta u_k^T B_d^T P_d A_d e_k \\
    &\quad + \Delta u_k^T(R_d + B_d^T P_d B_d)\Delta u_k
    \end{aligned}
    $$

    记二次项矩阵 $H_u = R_d + B_d^T P_d B_d$。对任意非零向量 $v \in \mathbb{R}^m \setminus \{0\}$，因 $R_d \succ 0$ 且 $P_d \succeq 0$，有：

    $$
    v^T H_u v = v^T R_d v + (B_d v)^T P_d (B_d v) > 0
    $$

    因此 $H_u$ 严格对称正定且无条件可逆。令梯度 $\nabla_{\Delta u_k} J_k = 0$，即得：

    $$
    2 B_d^T P_d A_d e_k + 2 H_u \Delta u_k = 0 \implies \Delta u_k^* = -K_d e_k
    $$

    **步骤 2｜三项展开回代消元导出 DARE（式 (4)）**：

    将 $\Delta u_k^* = -K_d e_k$ 代回 $J_k(\Delta u_k^*)$，并利用式 (3) 等价关系 $(R_d + B_d^T P_d B_d) K_d = B_d^T P_d A_d$：

    $$
    \begin{aligned}
    V^*(e_k)
    &= e_k^T(Q_d + A_d^T P_d A_d)e_k - 2 e_k^T K_d^T(B_d^T P_d A_d)e_k \\
    &\quad + e_k^T K_d^T(R_d + B_d^T P_d B_d) K_d e_k \\
    &= e_k^T(Q_d + A_d^T P_d A_d)e_k - e_k^T K_d^T(B_d^T P_d A_d)e_k \\
    &= e_k^T\Big[Q_d + A_d^T P_d A_d - A_d^T P_d B_d H_u^{-1} B_d^T P_d A_d\Big]e_k
    \end{aligned}
    $$

    由于 $V^*(e_k) = e_k^T P_d e_k$ 对任意 $e_k \in \mathbb{R}^n$ 恒成立且两端方阵均对称，故矩阵本身逐项相等，即得 DARE 式 (4)。

## 3. 有限时域反向递推与单位圆稳定判据

将总优化时域缩短为有限步数 $N$（终端惩罚 $P_N = Q_f$），按时间逆序 $k = N-1 \to 0$ 逐拍应用上述配方法：

$$
\begin{aligned}
K_k &= \big(R_d + B_d^T P_{k+1} B_d\big)^{-1} B_d^T P_{k+1} A_d, \\
P_k &= Q_d + A_d^T P_{k+1} A_d - A_d^T P_{k+1} B_d K_k
\end{aligned}
$$

在满足 $(A_d, B_d)$ 可稳定化与 $(A_d, C_q)$ 可检测的条件下，当 $N \to \infty$ 时 $P_k$ 单调收敛到 DARE 的唯一稳态解 $P_d$。这一有限时域反向递推结构直接打通了两座下游桥梁：在非线性轨迹上沿名义轨线局部二阶展开并反向传播，就是下一篇的[iLQR / DDP](迭代LQR与微分动态规划iLQR.md)；而在无约束线性有限时域下，它与后文的[Convex MPC](../7.模型预测控制/Convex_MPC.md) 数学上严格等价。

至于闭环稳定性验收，离散闭环系统 $e_{k+1} = (A_d - B_d K_d)e_k$ 渐近稳定的充要条件不再是实部为负，而是闭环转移矩阵全部特征值严格落在复 $z$ 平面**单位圆内部**（谱半径 $\rho < 1$）：

$$
\boxed{|\lambda_i(A_d - B_d K_d)| < 1, \qquad \forall i = 1, \dots, n} \tag{5}
$$

图 2 用倒立摆模型 $\ddot\theta = 20\theta + u$（$Q_c = \operatorname{diag}(400, 1),\; R_c = 0.01,\; T_s = 0.10\ \mathrm{s}$）直观解答了开篇“照搬 $K_c$ 为何原地炸机”的疑问：开环极点 $z=1.564$ 在圆外自然倾倒；直接套用连续增益 $K_c = [221.00,\; 23.28]$ 因无视 ZOH 延迟把极点猛踢到负实轴圆外 **$z = -1.514$**（$|z| > 1$），导致逐拍反向剧烈振荡发散；而 DARE 算出的精确增益 $K_d = [86.24,\; 12.87]$ 将一对共轭极点稳稳拉回单位圆内 **$z = 0.2175 \pm 0.2475j$**（$|z| = 0.3296 < 1$）。右图同时印证了反向 Riccati 递推在相同等效物理预测时长（约 $0.7\ \mathrm{s}$）下平稳收敛到稳态 $P_d$（$100\ \mathrm{ms}$ 需约 7 步，$20\ \mathrm{ms}$ 需约 35 步）。

![离散 LQR 倒立摆 z 平面单位圆稳定判据与 Riccati 反向递推收敛](../../assets/figures/ctrl_lqr_dare_unit_circle.svg)

*图 2　倒立摆 $z$ 平面极点对照（左：套用连续增益越过 $-1$ 出圆 vs DARE 收回圆内）与 Riccati 反向递推收敛曲线（右）*

## 4. 六状态轮腿 1 ms 实算例与在线控制闭环

将这套设计链投入工程真身——平面直立六状态轮腿机器人：状态 $x = [\theta,\; \dot\theta,\; s,\; \dot s,\; \phi,\; \dot\phi]^T$ 依次囊括摆杆倾角及角速度（不稳定倒立摆模态）、车轮位移及速度（双积分平动模态）、机体俯仰角及角速度；二维输入 $u = [\tau_w,\; \tau_{\mathrm{hip}}]^T$ 为轮毂与髋关节力矩，工作点 $x_d = 0,\; u_d = 0$。

取 $T_s = 0.001\ \mathrm{s}$（$1\ \mathrm{kHz}$）构建 $8 \times 8$ 增广矩阵指数得精确 $(A_d, B_d)$，可见 $B_d$ 的角度行比角速度行小约三个数量级（正对应 $\frac{1}{2}T_s$ 的二阶积分比例）：

$$
\begin{aligned}
A_d(1,1) &\approx 1.00011310, \\
A_d(1,2) &\approx 0.001000038, \\
A_d(2,1) &\approx 0.22620705
\end{aligned}
$$

$$
\boxed{
B_d \approx
\begin{bmatrix}
-0.000009860 & 0.000003560 \\
-0.019719700 & 0.007120742 \\
0.000001453 & -0.000000381 \\
0.002906177 & -0.000761586 \\
0.000000047 & -0.000001188 \\
0.000094142 & -0.002375507
\end{bmatrix}
}
$$

取权阵 $Q_c = \operatorname{diag}(300, 20, 80, 10, 400, 20),\; R_c = \operatorname{diag}(0.5, 0.5)$ 及 $Q_d = T_s Q_c,\; R_d = T_s R_c$，求解 DARE（Schur 法与反向递推约 15000 步偏差 $< 10^{-6}$）得增益矩阵（下式按转置 $K_d^T \in \mathbb{R}^{6\times 2}$ 排版，两列分别对应轮毂与髋关节力矩通道）：

$$
\boxed{
K_d^T \approx
\begin{bmatrix}
-50.325723 & 13.813084 \\
-8.142296 & 1.906854 \\
-11.780815 & 1.073186 \\
-14.059375 & 0.741066 \\
-18.242661 & -35.942516 \\
-4.649377 & -8.089034
\end{bmatrix}
}
$$

当某控制拍测得偏差 $e_k = [0.01,\; 0.10,\; 0.02,\; 0.03,\; -0.01,\; -0.04]^T$，在线控制只需一次仅耗时微秒级的 $2 \times 6$ 矩阵乘向量（图 3），立即输出双电机力矩 $u_k = u_d - K_d e_k \approx [1.606483,\; -1.055498]^T\ \mathrm{N\cdot m}$。检验闭环矩阵 $(A_d - B_d K_d)$ 的六个特征值（$0.873792,\; 0.985517,\; 0.998752 \pm 0.001049i,\; 0.995829,\; 0.995539$），全部模长严格小于 $1$。需要注意最慢模态极点模达 $0.9988$（对应连续时间常数 $\tau \approx -T_s / \ln(0.9988) \approx 0.83\ \mathrm{s}$），这正是 $1\ \mathrm{ms}$ 采样下反向 Riccati 递推需要上万步才完全收敛的根本原因。

![在线控制闭环：离线算增益，在线只做一次乘法](../../assets/figures/ctrl_lqr_online_loop.svg)

*图 3　离散 LQR 离线求解与在线微秒级闭环执行框架*

在离散 LQR 的基础之上，衍生出三条直接通向现代机器人控制的进阶路线：追踪时变参考轨迹的 **LQT（线性二次跟踪器）**、串联卡尔曼滤波器实现输出反馈的 **LQG**、以及针对强非线性动力学沿轨线迭代更新时变前馈与局部反馈的 **[iLQR / DDP](迭代LQR与微分动态规划iLQR.md)**——进而直通显式处理硬不等式约束的 **[Convex MPC](../7.模型预测控制/Convex_MPC.md)** 与 **[NMPC / SQP](../7.模型预测控制/NMPC与SQP.md)**。

## 5. 易混概念与工程红线

| 易混点 / 红线 | 常见错误做法 | 严格结论与工程处理 |
|---|---|---|
| 非零平衡点公式 | 不管工作点都直接下发 $u_k = -K_d x_k$ | 仅 $x_d=0, u_d=0$ 时才退化为 $-K_d x_k$；偏心或斜坡平衡须写 $u_k = u_d - K_d(x_k - x_d)$ |
| 连续增益代跑离散 | 在 `20–50 Hz` 离散环中直接使用 CARE 增益 $K_c$ | ZOH 保持滞后易把闭环极点踢出单位圆，必须按当前 $T_s$ 重新求解 DARE |
| 腿长剧变用固定 $K_d$ | 轮腿伸缩幅度很大却共用一套静态增益 | 腿长改变质心高度与转动惯量阵，须做 **增益调度（Gain Scheduling）** 或升级在线 MPC |
| 谱半径 $<1$ 与真机安全 | 看到 $\lvert\lambda_i\rvert<1$ 就敢撤掉保护直接上电 | 编码器极性接反、打滑、通信抖动与力矩饱和均不在理想线性模型内，外围必须加硬保护 |

## 6. 自测题

1. 在双积分器离散化中，为什么精确 ZOH 给出 $B_d = [\frac{1}{2}T_s^2,\; T_s]^T$ 而前向欧拉只有 $[0,\; T_s]^T$？随着周期 $T_s$ 变大，前向欧拉会引入什么后果？
2. 为什么在 $T_s = 0.10\ \mathrm{s}$ 的倒立摆算例中，连续增益 $K_c$ 直接运行会把闭环极点踢到 $z = -1.514$ 引发交错发散？
3. 在离散增益公式 $K_d = (R_d + B_d^T P_d B_d)^{-1} B_d^T P_d A_d$ 中，当 $R_d \succ 0$ 且 $P_d \succeq 0$ 时，为什么求逆括号里的矩阵绝对不可奇异？
4. 在六状态轮腿 `1 ms` 算例中，最慢模态极点模长达 $0.998752$（时间常数约 $0.83\ \mathrm{s}$），这解释了什么数值现象？

??? example "参考解析"
    1. 精确 ZOH 假设加速度在 $[k T_s, (k+1)T_s)$ 内保持常值并积分两次，因此位置增量必然包含 $\frac{1}{2}a_k T_s^2$；前向欧拉丢弃了这半拍二阶位移项。$T_s$ 增大时，该 $O(T_s^2)$ 截断误差在闭环中表现为明显的相位滞后与模型预测失配。
    2. $K_c$ 是按“零延迟瞬时响应”算出的高增益；在 `0.1 s` 零阶保持下，过高的力矩在一整拍内不断推动摆杆越过平衡位置，使闭环极点穿越 $-1$ 边界进入单位圆外左侧，引发正负交替发散。
    3. 对任意非零向量 $v$，$v^T(R_d + B_d^T P_d B_d)v = v^T R_d v + (B_d v)^T P_d (B_d v)$。因 $R_d \succ 0$ 保证第一项严格为正且 $P_d \succeq 0$ 保证第二项非负，和恒大于零，故该矩阵严格正定可逆。
    4. 因为最慢模态的衰减时间常数高达约 $0.83\ \mathrm{s}$，在 $T_s = 1\ \mathrm{ms}$ 下对应的单拍衰减因子接近 $1$，导致有限时域反向 Riccati 递推需要覆盖数倍时间常数（上万步）才能让边界值衰减殆尽、收敛到稳态 DARE 解 $P_d$。

## 7. 参考资料

- Brian D. O. Anderson, John B. Moore, *Optimal Control: Linear Quadratic Methods*（离散 LQR 与 DARE）
- Karl J. Åström, Björn Wittenmark, *Computer-Controlled Systems*（ZOH 离散化与采样控制）
- Gene F. Franklin, J. David Powell, Michael Workman, *Digital Control of Dynamic Systems*（$z$ 平面单位圆稳定性）
