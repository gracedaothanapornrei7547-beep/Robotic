# 连续 LQR 与代数 Riccati 方程 CARE

!!! abstract "本章定位"
    - **核心问题**：面对欠驱动、强耦合的多变量系统，如何跳过逐通道手工试凑极点，通过二次型代价 $(Q_c, R_c)$ 与 HJB 最优性条件一次求得兼顾稳态能耗与全局稳定的耦合状态反馈增益 $K_c = R_c^{-1}B^T P_c$。
    - **前置基础**：[一般非线性系统与误差动力学](../1.控制理论基础/一般非线性系统与误差动力学.md)、[状态空间与 ZOH 离散化](../../01_数学基础/4.微分方程与动态系统/状态空间与ZOH离散化.md)。
    - **下游去向**：[离散 LQR 与离散 Riccati 方程 DARE](离散LQR与DARE.md)、[迭代 LQR 与微分动态规划 iLQR](迭代LQR与微分动态规划iLQR.md)。
    - **数值验证**：`code/control/test_control_algorithms.py`（`test_continuous_care_and_discrete_dare`）。

前几节的机械臂控制之所以能把各关节拆开配置阻尼与带宽，全靠一个奢侈的前提——全驱动（输入个数等于自由度数，质量阵 $M(q)$ 可逆）。可一旦转向轮腿平衡机器人（6 维状态、仅 2 个电机输入）或倒立摆，状态之间刚性耦合且不存在逆动力学解；手工极点配置在多输入下又存在无穷多组特征向量分配，既说不清哪个通道不超限，一不小心还会凑出把电机打爆的高增益。

<span class="ekf-key">线性二次调节器（Linear Quadratic Regulator, LQR）</span>换了一种完全不同的视角：工程师不再直接硬性指定闭环极点，而是用权重矩阵声明“状态偏差有多贵、电机出力有多贵”，让最优控制理论自动算出一组既全局稳定、又在无穷多可行反馈阵里能量最优的耦合增益矩阵 $K_c$。

## 1. 二次型代价函数与 Bryson 尺度归一化

围绕满足静态平衡方程的工作点 $(x_d, u_d)$ 线性化，全篇严格沿用状态空间偏差符号约定（与经典跟踪误差 $e_{\mathrm{track}} = x_d - x$ 差一个负号）：

| 物理量 | 定义与符号 | 维度 |
|---|---|---|
| 状态偏差 | $e = x - x_d$（实际减目标） | $e \in \mathbb{R}^n$ |
| 控制增量 | $\Delta u = u - u_d$ | $\Delta u \in \mathbb{R}^m$ |
| 最优控制律 | $\Delta u = -K_c e \implies u = u_d - K_c(x - x_d)$ | $K_c \in \mathbb{R}^{m \times n}$ |

!!! note "与经典跟踪误差的符号衔接"
    [一般非线性系统与误差动力学](../1.控制理论基础/一般非线性系统与误差动力学.md) 第 1–4 节采用“目标减实际”的跟踪误差 $e_{\mathrm{track}} = x_d - x$（对应正反馈号 $u_{\mathrm{fb}} = +K_p e_{\mathrm{track}}$）；本节与后续最优控制/MPC 章节统一切换为状态空间偏差 $e_{\mathrm{LQR}} = x - x_d = -e_{\mathrm{track}}$。两者代回反馈律有 $\Delta u = -K_c(x - x_d) = +K_c(x_d - x)$，==物理恢复力方向完全一致，仅误差参考方向取反==，写代码时切勿混用两套符号。

针对线性误差动力学 $\dot e = A e + B \Delta u$（$A \in \mathbb{R}^{n\times n},\; B \in \mathbb{R}^{n\times m}$），定义无限时域二次型性能指标：

$$
\boxed{J_c = \int_0^\infty \big(e^T Q_c e + \Delta u^T R_c \Delta u\big)\,dt} \tag{1}
$$

其中状态权阵 $Q_c = Q_c^T \succeq 0$ 惩罚误差能量，输入权阵 $R_c = R_c^T \succ 0$ 惩罚控制增量能量（严格正定保证优化对 $\Delta u$ 严格凸且唯一可解）。注意 $(Q_c, R_c)$ 同乘任意正常数 $\alpha > 0$ 只放大总代价标量、丝毫不改变最优增益 $K_c$——==决定闭环响应快慢的永远是 $Q_c$ 与 $R_c$ 的相对比值，而非绝对数值==。

### 1.1 混合量纲下的 Bryson 初始化准则

机器人的状态向量常把角度（$\mathrm{rad}$）、位移（$\mathrm{m}$）、角速度与线速度塞在一起，量级动辄相差一两个数量级，直接肉眼比较 $Q_c$ 对角元毫无物理意义。工程起步调参普遍采用 **Bryson 准则**作无量纲归一化：为每个状态偏差设定最大可容许工作尺度 $s_i$，为每个输入通道设定最大可容许修正尺度 $t_j$，令：

$$
Q_{c,ii} = \frac{1}{s_i^2}, \qquad R_{c,jj} = \frac{1}{t_j^2}
$$

例如倾角容许尺度 $s_\theta = 0.12\ \mathrm{rad}$ 对应 $Q_{\theta\theta} = 1/0.12^2 \approx 69.44$，力矩尺度 $t_\tau = 8\ \mathrm{N\cdot m}$ 对应 $R_{\tau\tau} = 1/64 = 0.015625$。当各项偏差恰好达到容许尺度时，它们对瞬时代价的贡献均为 $1$，从而把混杂物理量纲拉到同一把尺子上。

!!! warning "软代价惩罚绝不等于硬物理限幅"
    Bryson 中的 $R_{jj} = 1/t_j^2$ 仅仅是二次型软惩罚。在剧烈冲击或大初始偏差下，$\Delta u = -K_c e$ 照样会突破 $t_j$ 并打满力矩。必须严格守住执行器边界、摩擦锥或关节限位时，应当转向[Convex MPC](../7.模型预测控制/Convex_MPC.md)。

## 2. 从 HJB 最优性方程导出 CARE {: .derivation-heading }

为什么无限时域二次型最优控制律的解恰好是线性的定常状态反馈 $\Delta u^* = -K_c e$？答案藏在连续时间动态规划的 <span class="ekf-key">Hamilton–Jacobi–Bellman（HJB）方程</span>里。如图 1 所示，CARE 的求解完全离线进行，在线运行阶段只需读取全状态做一次矩阵乘法。

![CARE 解矩阵如何变成闭环反馈增益](../../assets/figures/ctrl_lqr_care_hjb_feedback.svg)

*图 1　连续 LQR 离线求解与在线全状态反馈闭环结构*

### 2.1 值函数拟设与 HJB 展开

定义从当前误差 $e$ 出发能达到的最小剩余代价为最优值函数：

$$
V^*(e) = \min_{\Delta u(\cdot)} \int_0^\infty \big(e^T Q_c e + \Delta u^T R_c \Delta u\big)\,dt
$$

在时不变线性系统与无限时域下，$V^*$ 不显含时间且保持二次型结构。拟设对称半正定二次型：

$$
V^*(e) = e^T P_c e, \qquad P_c = P_c^T \succeq 0
$$

稳态 HJB 方程要求：任一瞬间选出的最优控制，其瞬时代价率加上值函数沿闭环轨线的时间导数之和的最小值为零：

$$
0 = \min_{\Delta u} \Big\{ e^T Q_c e + \Delta u^T R_c \Delta u + \big(\nabla_e V^*(e)\big)^T (A e + B \Delta u) \Big\}
$$

由 $P_c$ 对称得 $\nabla_e(e^T P_c e) = 2 P_c e$，又因标量等于自身转置故 $2 e^T P_c A e = e^T(P_c A + A^T P_c)e$，代入展开为：

$$
0 = \min_{\Delta u} \Big\{ e^T \big(Q_c + A^T P_c + P_c A\big) e + 2 \Delta u^T B^T P_c e + \Delta u^T R_c \Delta u \Big\}
$$

### 2.2 驻点求解与连续代数 Riccati 方程（CARE）

花括号内是关于 $\Delta u$ 的严格凸二次函数（Hessian $2 R_c \succ 0$），梯度置零得唯一全局极小点：

$$
2 R_c \Delta u + 2 B^T P_c e = 0 \implies \Delta u^* = -R_c^{-1} B^T P_c e
$$

定义最优状态反馈增益并叠加平衡点前馈：

$$
\boxed{K_c = R_c^{-1} B^T P_c, \qquad u(t) = u_d - K_c\big(x(t) - x_d\big)} \tag{2}
$$

将 $\Delta u^* = -R_c^{-1} B^T P_c e$ 回代 HJB 方程，合并含 $\Delta u^*$ 的两项得 $-e^T P_c B R_c^{-1} B^T P_c e$，由此要求对一切 $e \in \mathbb{R}^n$ 恒成立：

$$
e^T \Big( A^T P_c + P_c A - P_c B R_c^{-1} B^T P_c + Q_c \Big) e = 0
$$

由于括号内为对称矩阵，其二次型恒为零等价于矩阵本身为零，即导出<span class="ekf-key">连续代数 Riccati 方程（CARE）</span>：

$$
\boxed{A^T P_c + P_c A - P_c B R_c^{-1} B^T P_c + Q_c = 0} \tag{3}
$$

### 2.3 值函数本身即闭环 Lyapunov 证书

CARE 还免费附带了闭环稳定性证明。记闭环矩阵 $A_{\mathrm{cl}} = A - B K_c$，利用式 (2) 中 $B^T P_c = R_c K_c$ 与式 (3) 替换 $A^T P_c + P_c A$：

$$
\begin{aligned}
A_{\mathrm{cl}}^T P_c + P_c A_{\mathrm{cl}} &= \big(K_c^T R_c K_c - Q_c\big) - 2 K_c^T R_c K_c \\
&= -\big(Q_c + K_c^T R_c K_c\big)
\end{aligned}
$$

从而最优值函数沿闭环轨线的时间导数为：

$$
\boxed{\dot V^*(e) = -\big(e^T Q_c e + (\Delta u^*)^T R_c \Delta u^*\big) \le 0} \tag{4}
$$

最优剩余代价严格沿闭环单调消耗，衰减速率恰好等于当前瞬时代价。

??? derivation "完整推导：HJB 二次值函数配方法导出 CARE 与闭环 Lyapunov 证书"
    **步骤 1｜二次值函数梯度与 HJB 展开**：

    由对称矩阵二次型求导法则与标量转置不变性，$V^*(e) = e^T P_c e$（$P_c = P_c^T \succeq 0$）满足 $\nabla_e V^*(e) = 2P_c e$ 且 $2 e^T P_c A e = e^T (A^T P_c + P_c A) e$。将其代入稳态 HJB 方程的线性系统分支：

    $$
    \begin{aligned}
    0 &= \min_{\Delta u}\Big\{e^T Q_c e + \Delta u^T R_c \Delta u + 2 e^T P_c(Ae + B\Delta u)\Big\} \\
    &= \min_{\Delta u}\Big\{e^T(Q_c + A^T P_c + P_c A)e + 2\Delta u^T B^T P_c e + \Delta u^T R_c \Delta u\Big\}
    \end{aligned}
    $$

    **步骤 2｜极值配方法消元导出 CARE（式 (3)）**：

    由于 $R_c \succ 0$，被积函数关于 $\Delta u$ 严格凸，一阶梯度置零得 $2 R_c \Delta u + 2 B^T P_c e = 0$，唯一全局极小解为 $\Delta u^* = -R_c^{-1} B^T P_c e = -K_c e$。回代含 $\Delta u^*$ 的两项，其交叉项与二次项恰好呈 $-2$ 比 $+1$ 抵消：

    $$
    \begin{aligned}
    &2(\Delta u^*)^T B^T P_c e + (\Delta u^*)^T R_c \Delta u^* \\
    &\quad= -2 e^T P_c B R_c^{-1} B^T P_c e \\
    &\qquad + e^T P_c B R_c^{-1} R_c R_c^{-1} B^T P_c e \\
    &\quad= -e^T P_c B R_c^{-1} B^T P_c e
    \end{aligned}
    $$

    回代后要求对称矩阵 $M_{\mathrm{CARE}}$ 对应的二次型 $e^T M_{\mathrm{CARE}} e = 0$ 对任意 $e \in \mathbb{R}^n$ 恒成立，由此得矩阵本身为零，即式 (3)。

    **步骤 3｜闭环 Lyapunov 方程与单调衰减证书（式 (4)）**：

    记 $A_{\mathrm{cl}} = A - B K_c$，并注意由式 (2) 有 $B^T P_c = R_c K_c$ 与 $P_c B = K_c^T R_c$，故 $P_c B R_c^{-1} B^T P_c = K_c^T R_c K_c$。结合 CARE 式 (3) 将 $A^T P_c + P_c A$ 替换为 $K_c^T R_c K_c - Q_c$：

    $$
    \begin{aligned}
    A_{\mathrm{cl}}^T P_c + P_c A_{\mathrm{cl}}
    &= (A - B K_c)^T P_c + P_c(A - B K_c) \\
    &= A^T P_c + P_c A - K_c^T B^T P_c - P_c B K_c \\
    &= (K_c^T R_c K_c - Q_c) - 2 K_c^T R_c K_c \\
    &= -(Q_c + K_c^T R_c K_c)
    \end{aligned}
    $$

    沿闭环轨线 $\dot e = A_{\mathrm{cl}} e$ 对 $V^*(e)$ 求导即得式 (4)：

    $$
    \dot V^*(e) = e^T(A_{\mathrm{cl}}^T P_c + P_c A_{\mathrm{cl}})e = -e^T(Q_c + K_c^T R_c K_c)e
    $$

## 3. 存在唯一解条件与 60° 相位裕度的失效边界

并非随便写一组 $(A, B, Q_c, R_c)$ 就能让 CARE 解出镇定控制器，必须同时满足两条结构条件：
1. **$(A, B)$ 可稳定化（Stabilizable）**：所有不稳定模态（$\operatorname{Re}(\lambda) \ge 0$）必须完全能控，否则没有任何增益能把发散极点拉回来；
2. **$(A, C_q)$ 可检测（Detectable）**（分解 $Q_c = C_q^T C_q$）：所有不稳定模态必须能被代价值 $C_q e$ 观测到，从而由 LaSalle 原理排除不稳定模态躲在 $Q_c$ 零空间里偷偷发散的可能。

两条件成立时，CARE 拥有唯一半正定镇定解 $P_c$（若 $Q_c \succ 0$ 则 $P_c \succ 0$）。

此外，连续全状态反馈 LQR 在频域中满足 Kalman 返回差不等式。记回路传函矩阵 $L(s) = K_c(sI - A)^{-1}B$，由 CARE 代数整理可得对一切频率 $\omega$ 恒成立：

$$
\begin{aligned}
\big[I + L(-j\omega)\big]^T R_c \big[I + L(j\omega)\big] &= R_c + B^T(-j\omega I - A)^{-T} \\
&\quad \cdot Q_c (j\omega I - A)^{-1} B \succeq R_c
\end{aligned}
$$

在单输入退化情形下化为：

$$
\boxed{\big|1 + L(j\omega)\big| \ge 1, \qquad \forall \omega \in \mathbb{R}} \tag{5}
$$

??? derivation "完整推导：CARE 加减 ±jωPc 配方导出 Kalman 返回差不等式"
    **步骤 1｜在 CARE 中加减 $\pm j\omega P_c$ 构造频域预解因子**：

    利用复虚轴偏移恒等式：

    $$
    \begin{aligned}
    &(-j\omega I - A)^T P_c + P_c(j\omega I - A) \\
    &\quad= -j\omega P_c - A^T P_c + j\omega P_c - P_c A \\
    &\quad= -(A^T P_c + P_c A)
    \end{aligned}
    $$

    将 CARE 式 (3) 中的 $A^T P_c + P_c A$ 替换并移项整理：

    $$
    (-j\omega I - A)^T P_c + P_c(j\omega I - A) + P_c B R_c^{-1} B^T P_c = Q_c
    $$

    **步骤 2｜左右夹乘输入预解矩阵**：

    假设 $j\omega$ 不是开环矩阵 $A$ 的特征值（或按频域极限延拓），将上式左乘 $B^T(-j\omega I - A)^{-T}$、右乘 $(j\omega I - A)^{-1} B$。前两项各消去一个预解因子：

    $$
    \begin{aligned}
    \text{左项}_{1+2} &= B^T P_c (j\omega I - A)^{-1} B + B^T(-j\omega I - A)^{-T} P_c B \\
    &= R_c K_c (j\omega I - A)^{-1} B + B^T(-j\omega I - A)^{-T} K_c^T R_c \\
    &= R_c L(j\omega) + L(-j\omega)^T R_c
    \end{aligned}
    $$

    其中最后一步利用了式 (2) 的 $B^T P_c = R_c K_c$ 与回路传函定义 $L(s) = K_c(sI - A)^{-1}B$；同理第三项化为 $L(-j\omega)^T R_c L(j\omega)$。

    **步骤 3｜两侧同加 $R_c$ 配方成返回差矩阵**：

    将三项合并并在等式两边同时加上 $R_c$：

    $$
    \begin{aligned}
    &\big[I + L(-j\omega)\big]^T R_c \big[I + L(j\omega)\big] \\
    &\quad= R_c + L(-j\omega)^T R_c + R_c L(j\omega) + L(-j\omega)^T R_c L(j\omega) \\
    &\quad= R_c + B^T(-j\omega I - A)^{-T} Q_c (j\omega I - A)^{-1} B
    \end{aligned}
    $$

    因 $Q_c \succeq 0$ 且对实矩阵有 $(-j\omega I - A)^{-T} = [(j\omega I - A)^{-1}]^H$，右端第二项为 Hermitian 半正定矩阵，故对一切 $\omega \in \mathbb{R}$ 满足多变量返回差不等式 $\succeq R_c$；单输入下同除 $R_c > 0$ 且 $|1 + L(-j\omega)| = |1 + L(j\omega)|$，即得式 (5)。

如图 2 所示，开环频率曲线 $L(j\omega)$ 永远不会闯入以临界点 $(-1, 0)$ 为圆心、半径 $1$ 的红色禁区圆内部，直接保证单输入连续 LQR 具备：向上无穷大增益裕度、向下至少 $1/2$（$-6\ \mathrm{dB}$）增益裕度，以及至少 **$60^\circ$ 的相位裕度**（单位圆与禁区圆交角为 $\pm 120^\circ$）。

![返回差不等式：开环曲线避开禁区圆](../../assets/figures/ctrl_lqr_care_return_difference.svg)

*图 2　单输入连续 LQR 的 Nyquist 返回差几何保证：曲线恒位于以 $(-1,0)$ 为圆心的单位禁区圆外*

!!! important "频域裕度保证的两大现实失效边界"
    1. **多输入不能逐通道照搬**：多输入下矩阵版不等式依然成立，但“逐回路 $60^\circ$ 裕度”不再无条件适用，断开位置与多通道同时摄动都会改写裕度边界；
    2. **串入状态观测器（LQG）或数字采样（ZOH）后裕度丧失**：Doyle 的著名反例证明 LQG 串接卡尔曼滤波后不再保证任意稳定裕度；同样，固定周期采样 $T_s$ 的零阶保持会吃掉大量相位裕度甚至击穿闭环，必须切换到下一章的[离散 LQR 与 DARE](离散LQR与DARE.md)。

## 4. 解析手算例：双积分器权重比与 LQI 消静差

考虑可完全解析手算的 2 状态双积分器（$e = [p - p_d,\; \dot p - \dot p_d]^T$）：

$$
\begin{aligned}
A &= \begin{bmatrix} 0 & 1 \\ 0 & 0 \end{bmatrix}, \\
B &= \begin{bmatrix} 0 \\ 1 \end{bmatrix}, \\
Q_c &= \begin{bmatrix} q & 0 \\ 0 & 0 \end{bmatrix}, \\
R_c &= r \quad (q, r > 0)
\end{aligned}
$$

验证 $(A, B)$ 能控且 $C_q = [\sqrt{q}, 0]$ 满秩可观。设 $P_c = \begin{bsmallmatrix} p_{11} & p_{12} \\ p_{12} & p_{22} \end{bsmallmatrix}$ 代入 CARE (3) 展开矩阵乘积：

$$
\begin{aligned}
A^T P_c + P_c A &= \begin{bmatrix} 0 & p_{11} \\ p_{11} & 2 p_{12} \end{bmatrix}, \\
\frac{1}{r} P_c B B^T P_c &= \frac{1}{r}\begin{bmatrix} p_{12}^2 & p_{12} p_{22} \\ p_{12} p_{22} & p_{22}^2 \end{bmatrix}
\end{aligned}
$$

逐元素相等得到三个代数方程：

$$
\begin{aligned}
-\frac{p_{12}^2}{r} + q &= 0, \\
p_{11} - \frac{p_{12} p_{22}}{r} &= 0, \\
2 p_{12} - \frac{p_{22}^2}{r} &= 0
\end{aligned}
$$

取正定镇定分支解得 $p_{12} = \sqrt{qr},\; p_{22} = \sqrt{2}(qr^3)^{1/4},\; p_{11} = p_{12}p_{22}/r$（例如 $q=r=1$ 时 $P_c = \begin{bsmallmatrix} \sqrt{2} & 1 \\ 1 & \sqrt{2} \end{bsmallmatrix}$ 严格正定）。最优增益为：

$$
\boxed{K_c = \frac{1}{r} B^T P_c = \left[\sqrt{\frac{q}{r}},\; \sqrt{2\sqrt{\frac{q}{r}}}\right]} \tag{6}
$$

闭环特征式为 $s^2 + \sqrt{2}(q/r)^{1/4} s + \sqrt{q/r} = 0$，与标准二阶型对照立刻揭示深刻规律：

$$
\omega_n = \left(\frac{q}{r}\right)^{1/4}, \qquad \zeta = \frac{\sqrt{2}}{2} \approx 0.7071
$$

从图 3 的三组权重比仿真（$e(0) = [1, 0]^T$）可以清晰看到：无论把 $q/r$ 调成 $100$、$1$ 还是 $0.04$，阻尼比恒定锁在 $0.7071$（极点沿 $45^\circ$ 射线移动，曲线几何形状完全相似）；改变权重比 $q/r$ 换来的只是时间尺度上的带宽 $\omega_n = (q/r)^{1/4}$，而付出的代价是初始控制力矩按平方根 $|\Delta u(0)| = \sqrt{q/r}$ 急剧攀升——==带宽每翻一倍，需要付出 4 倍峰值力矩（16 倍 $q/r$ 权重比）==，这就是工程上调参“越调越吃力矩”的数学本质。

![连续 LQR 双积分器权重比 q/r 瞬态响应与 s 平面极点迁移](../../assets/figures/ctrl_lqr_care_qr_tradeoff.svg)

*图 3　双积分器权重比 $q/r$ 对瞬态响应速率与 $s$ 平面闭环极点迁移的影响（阻尼比恒为 $0.707$）*

| 权重比 $q/r$ | 最优增益 $K_c$ | 闭环极点 | 固有频率 $\omega_n$ | 初始力矩 $\lvert\Delta u(0)\rvert$ |
|---|---|---|---|---|
| $100$ | $[10.000,\; 4.472]$ | $-2.236 \pm 2.236j$ | $3.162\ \mathrm{rad/s}$ | $10.0$ |
| $1$ | $[1.000,\; 1.414]$ | $-0.707 \pm 0.707j$ | $1.000\ \mathrm{rad/s}$ | $1.0$ |
| $0.04$ | $[0.200,\; 0.632]$ | $-0.316 \pm 0.316j$ | $0.447\ \mathrm{rad/s}$ | $0.2$ |

此外，纯状态反馈 LQR 面对重心偏置或斜坡阻力等常值扰动时同样会残留静差；若需零静差，可引入输出积分状态 $\dot z = C_y e$，构成 **LQI** 增广状态 $\tilde e = [e^T, z^T]^T$ 与增广系统：

$$
\begin{aligned}
\tilde A &= \begin{bmatrix} A & 0 \\ C_y & 0 \end{bmatrix}, \\
\tilde B &= \begin{bmatrix} B \\ 0 \end{bmatrix}
\end{aligned}
$$

对 $(\tilde A, \tilde B)$ 求解 CARE 即可同时获得状态反馈增益 $K_e$ 与积分增益 $K_i$，输出 $u = u_d - K_e e - K_i z$（增广后必须重查能稳/能检条件，并在实机配合抗积分饱和）。而要把连续设计的增益真正装进固定周期微控制器而不因采样滞后出界，则必须进入下一章[离散 LQR 与 DARE](离散LQR与DARE.md)。

## 5. 易混概念与工程红线

| 易混点 / 红线 | 常见错误做法 | 严格结论与工程处理 |
|---|---|---|
| 误差符号方向 | 混用 $e = x - x_d$ 与 $e_p = x_d - x$ | 本篇 $\Delta u = -K_c e = +K_c e_p$，落代码前务必核对正负号 |
| 权重裸数比较 | 见 $Q_{\theta\theta}=100 > Q_{ss}=10$ 就以为倾角惩罚更重 | 量纲不同，须按 Bryson 准则 $Q_{ii}=1/s_i^2$ 归一化后再比相对比重 |
| 同倍缩放 $(Q_c, R_c)$ | 把 $(Q_c, R_c)$ 同时乘 $100$ 想让系统变硬 | 仅把 $P_c$ 放大 100 倍，反馈增益 $K_c$ 一点不变 |
| 连续增益上低频单片机 | 把 CARE 算出的 $K_c$ 直接放进 `20–50 Hz` 循环 | ZOH 保持滞后会把极点推出稳定区，必须按采样周期重新求解 DARE |

## 6. 自测题

1. 如果给轮腿倾角设 $Q_{\theta\theta}=100$、给水平位移设 $Q_{ss}=10$，为什么不能说控制器对倾角的惩罚比位移重要 10 倍？
2. 当 $(Q_c, R_c)$ 同时乘以 $100$ 倍时，CARE 的解 $P_c$ 和反馈矩阵 $K_c$ 会怎样变化？
3. 在双积分器算例中，若把状态权阵设成 $Q_c = 0$，或者系统中存在一个不可控的不稳定极点，CARE 还能求出唯一镇定解吗？各自违反了哪条结构条件？
4. 为什么单输入连续全状态 LQR 天然享有至少 $60^\circ$ 相位裕度，一旦串接卡尔曼滤波构成 LQG 后这个保证就不复存在了？

??? example "参考解析"
    1. 因为角度（$\mathrm{rad}$）与位移（$\mathrm{m}$）量纲和典型变化幅值不同：典型倾角偏移 $0.05\ \mathrm{rad}$ 的代价贡献为 $100\times 0.05^2 = 0.25$，而典型位移偏差 $0.5\ \mathrm{m}$ 的代价贡献高达 $10\times 0.5^2 = 2.5$（大 10 倍）。必须基于各自工作尺度做无量纲贡献比较。
    2. $P_c' = 100 P_c$ 满足放大后的 CARE，但 $K_c' = (100 R_c)^{-1}B^T(100 P_c) = K_c$ 严格保持不变。
    3. 都不能。$Q_c = 0$ 破坏可检测性，导致 $P_c = 0,\; K_c = 0$ 无法镇定双积分器零极点；不可控不稳定极点破坏可稳定化性，代价函数必然发散，无解。
    4. $60^\circ$ 相位裕度来自无延迟、无误差的全状态直接反馈与返回差恒等式 (5)；LQG 引入状态估计器动态后改写了开环回路结构，返回差不等式不再成立，相位裕度可能跌至任意小，必须对含观测器的完整闭环单独校验频域裕度。

## 7. 参考资料

- Rudolf E. Kalman, "Contributions to the Theory of Optimal Control", *Boletín de la Sociedad Matemática Mexicana*, 1960
- Brian D. O. Anderson, John B. Moore, *Optimal Control: Linear Quadratic Methods*（CARE、能稳能检与频域裕度）
- Karl J. Åström, Richard M. Murray, *Feedback Systems*（返回差不等式）
