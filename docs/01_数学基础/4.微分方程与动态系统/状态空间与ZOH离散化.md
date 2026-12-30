# 状态空间模型与零阶保持离散化 ZOH

!!! abstract "本篇定位"
    - **核心问题**：物理世界按连续微分方程演化，而数字控制器只能按固定周期 $T_s$ 输出分段常值指令；如何精确导出免求逆的 ZOH 离散化 $(A_d, B_d)$，避免前向欧拉导致的虚假发散，并用 Lyapunov / Schur 稳定性判据完成交付前体检？
    - **前置与下游**：前置是 [矩阵求导、链式法则与泰勒展开](../2.微积分与矩阵求导/矩阵求导与泰勒展开.md) 的工作点线性化与 [分块矩阵、伪逆与零空间投影](../1.线性代数与矩阵计算/分块矩阵伪逆与零空间投影.md) 的分块代数，本篇不依赖李群——仅当状态本身在流形上时，才需先借 [SO(3)、SE(3) 与李代数局部扰动](../3.空间数学与李群李代数/SO3与SE3李代数扰动.md) 把误差写进切空间再套用本篇；直接支撑 [单刚体动力学 SRBD](../../02_运动学与动力学/5.浮动基座与接触动力学/单刚体动力学SRBD.md)、[经典卡尔曼滤波（KF）](../../04_感知与状态估计/1.滤波式状态估计/经典卡尔曼滤波KF.md)、[连续 LQR 与 CARE](../../05_控制理论与算法/6.最优控制理论/连续LQR与CARE.md)、[离散 LQR 与 DARE](../../05_控制理论与算法/6.最优控制理论/离散LQR与DARE.md) 与 [Convex MPC](../../05_控制理论与算法/7.模型预测控制/Convex_MPC.md)。
    - **代码验证**：`code/math_foundations/test_math_foundations.py`（`test_zoh_vs_euler_discretization`）。

## 1. 为什么稳定物理系统在粗步长欧拉离散下会发散

设想我们正在为一个固有频率 $\omega_n = 10\,\mathrm{rad/s}$ 的柔性结构或足式质心预测器编写离散模型，物理系统本身自带正阻尼、完全渐近稳定。如果图省事在 $T_s = 0.25\,\mathrm{s}$ 的粗步长上采用前向欧拉离散 $x_{k+1} = (I + A_c T_s)x_k + (B_c T_s)u_k$，仿真刚跑几步，误差就会按离散极点模长约 $2.6$ 的倍率逐拍放大（§4.2 算例：欧拉极点模长 $2.598$）。更隐蔽的错误发生在双积分器动力学中：由于每个控制周期 $T_s$ 内电机力矩保持常值（Zero-Order Hold, ZOH），加速度不仅改变速度，还会在同一周期内把速度变化继续积分成 $\frac{1}{2}a T_s^2$ 的位移，而前向欧拉恰恰漏掉了这一耦合项。

物理定律给出连续时间的瞬时导数 $\dot x(t) = f(x(t), u(t))$，但嵌入式控制器每周期仅刷新一次输出：轮腿平衡 LQR 的 $1000\,\mathrm{Hz}$ 对应 $T_s = 0.001\,\mathrm{s}$，四足 Convex MPC 的 $40\text{--}50\,\mathrm{Hz}$ 对应 $T_s = 0.02\text{--}0.025\,\mathrm{s}$。在区间 $[kT_s, (k+1)T_s)$ 内输入被保持为零阶多项式（即常数 $u_k$）。下游控制器真正需要的是一拍精确递推 $x_{k+1} = A_d x_k + B_d u_k$，并且交付前必须确认它满足能控、能观与能量衰减的结构条件。

> 本章离散化结论建立在四项基本假设之上：(1) 控制周期内输入严格保持常值（PWM 纹波或斜坡插值显著时需一阶保持或细步长积分）；(2) 周期内 $(A_c, B_c)$ 冻结不变（沿高速非线性轨迹需逐拍重线性化）；(3) 采样与执行严格同步（存在一拍计算延迟时须增广延迟状态，否则高估相位裕度）；(4) 偏差在工作点切线邻域内足够小。

## 2. 符号与维度约定

| 符号 | 维度 | 物理意义 | 单位 |
|---|---|---|---|
| $x(t),\; x_k = x(kT_s)$ | $n\times 1$ | 连续状态与第 $k$ 拍采样状态 | 混合 |
| $u(t),\; u_k$ | $m\times 1$ | 控制输入与周期内常值指令 | 混合 |
| $y,\; y_k$ | $p\times 1$ | 观测输出 | 混合 |
| $T_s$ | 标量 | 数字控制采样周期 | $\mathrm{s}$ |
| $A_c,\; B_c$ | $n\times n,\; n\times m$ | 连续状态矩阵与输入矩阵 | $\mathrm{s}^{-1}$ / 混合 |
| $C,\; D$ | $p\times n,\; p\times m$ | 输出矩阵与直通矩阵 | 混合 |
| $A_d,\; B_d$ | $n\times n,\; n\times m$ | 离散转移矩阵与输入矩阵 | 无量纲 / 混合 |
| $\delta x = x - x^*,\; \delta u = u - u^*$ | $n\times 1,\; m\times 1$ | 相对工作点的偏差（实际减目标） | 混合 |

注意到 $A_c$ 的时间量纲为 $\mathrm{s}^{-1}$，而 $A_d$ 无量纲——离散化本质上是把“每秒的变化率”沿采样周期 $T_s$ 积分为“一拍的状态增量”。

## 3. 线性化、精确 ZOH 离散化与稳定性体检 {: .derivation-heading }

### 3.1 工作点一阶线性化与仿射残差项

真实机器人动力学 $\dot x = f(x, u)$ 包含三角函数与构型依赖惯量。在工作点 $(x^*, u^*)$ 附近定义偏差 $\delta x = x - x^*$、$\delta u = u - u^*$ 并作一阶泰勒展开（因 $x^*$ 为常向量，$\delta\dot x = \dot x$），记雅可比 $A_c = \left.\frac{\partial f}{\partial x}\right|_{(x^*, u^*)}$、$B_c = \left.\frac{\partial f}{\partial u}\right|_{(x^*, u^*)}$：

$$
\boxed{
\begin{aligned}
\delta\dot x &\approx f(x^*, u^*) + A_c\,\delta x + B_c\,\delta u \\
\delta y &\approx C\,\delta x + D\,\delta u
\end{aligned}
}
\tag{1}
$$

式 (1) 第二行里 $C, D$ 是输出方程 $y = g(x, u)$ 在工作点的雅可比，$\delta y = y - g(x^*, u^*)$。第一行中常数残差 $f(x^*, u^*)$ 的去留直接决定模型能否准确跟踪参考轨迹（图 1）：

- **平衡点线性化（$f(x^*, u^*) = 0$）**：如轮腿静止直立点 $\theta^* = 0$，常数项自动消失，化为纯齐次偏差模型 $\delta\dot x = A_c\delta x + B_c\delta u$，直接送入 LQR。
- **动态轨迹线性化（$f(x^*, u^*) \neq 0$）**：如机械臂高速摆动或足式跃起，若改写回原坐标 $\dot x \approx A_c x + B_c u + c$，代入 $x = x^* + \delta x$ 得仿射偏移项 $c = f(x^*, u^*) - A_c x^* - B_c u^*$。NMPC / SQP-MPC 必须保留该常数项，否则等价于错误假设参考轨迹本身满足无偏线性化动力学。

![工作点线性化：用切线代替曲线](../../assets/figures/zoh_linearization.svg)

*图 1　工作点 $\theta^*=0.3$ 处的切线斜率给出雅可比 $A_c$，非平衡点线性化必须保留常数残差 $f(x^*,u^*)$。*

### 3.2 矩阵指数与齐次自由演化

先考察无输入齐次方程 $\dot x = A_c x$。由方阵 $M \in \mathbb{R}^{n\times n}$ 的绝对收敛幂级数定义矩阵指数 $e^M = \sum_{k=0}^\infty \frac{M^k}{k!}$，代入 $M = A_c t$ 逐项求导：

$$
\frac{d}{dt}e^{A_c t} = A_c + A_c^2 t + \frac{A_c^3 t^2}{2!} + \cdots = A_c e^{A_c t} = e^{A_c t} A_c
$$

由线性 ODE 解的唯一性，$x(t) = e^{A_c t} x(0)$。取 $t = T_s$ 即得离散状态转移矩阵：

$$
\boxed{A_d = e^{A_c T_s} = I_n + A_c T_s + \frac{(A_c T_s)^2}{2!} + \frac{(A_c T_s)^3}{3!} + \cdots}
\tag{2}
$$

式 (2) 清晰暴露了前向欧拉的本质（图 2）：它仅保留级数的前两项 $I_n + A_c T_s$，截断了所有二阶及更高次耦合项（如速度变化在一拍内积分成位移的 $\frac{1}{2}A_c^2 T_s^2$）。代码实现中必须使用矩阵指数 `scipy.linalg.expm(Ac * Ts)`，切忌误用逐元素标量指数 `np.exp(Ac * Ts)`——那会把稀疏零块全部填成 $1$，彻底破坏物理耦合结构。

![矩阵指数级数与前向欧拉截断](../../assets/figures/zoh_matrix_exp_series.svg)

*图 2　前向欧拉仅截取矩阵指数幂级数的前两项，精确 ZOH 保留全部高阶耦合级数。*

### 3.3 积分因子法与 Van Loan 增广矩阵一次求解

引入周期内常值输入 $u_k$ 后，教材常见的封闭式 $B_d = A_c^{-1}(A_d - I_n)B_c$ 在机器人上往往直接失效——只要状态同时包含位置与速度（$\dot p = v$），$A_c$ 就必然存在零特征值而奇异不可逆。

为了避开对 $A_c$ 求逆，定义局部时间 $\tau = t - kT_s \in [0, T_s]$，方程为 $\dot x(\tau) = A_c x(\tau) + B_c u_k$。两边左乘积分因子 $e^{-A_c\tau}$ 并应用乘积求导法则：

$$
\frac{d}{d\tau}\left(e^{-A_c\tau}x(\tau)\right) = -e^{-A_c\tau}A_c x(\tau) + e^{-A_c\tau}(A_c x(\tau) + B_c u_k) = e^{-A_c\tau}B_c u_k
$$

在 $[0, T_s]$ 上积分并凭借 ZOH 假设将常向量 $u_k$ 提出积分号，再左乘 $e^{A_c T_s}$ 并令 $s = T_s - \tau$ 翻转积分方向，即得免求逆的精确 ZOH 离散公式（图 3）：

$$
\boxed{
\begin{aligned}
x_{k+1} &= A_d x_k + B_d u_k \\
A_d &= e^{A_c T_s}, \qquad B_d = \int_0^{T_s} e^{A_c s} B_c\,ds
\end{aligned}
}
\tag{3}
$$

将 $e^{A_c s}$ 展开再逐项积分，立得 $B_d = \left(T_s I_n + \frac{T_s^2}{2}A_c + \frac{T_s^3}{6}A_c^2 + \cdots\right)B_c = B_c T_s + \frac{T_s^2}{2}A_c B_c + \cdots$：当 $A_c$ 可逆时式 (3) 自动退化为 $A_c^{-1}(A_d - I_n)B_c$；即使 $A_c$ 奇异，积分式 (3) 依然完全精确。

![零阶保持阶跃输入与积分累积](../../assets/figures/zoh_staircase_and_integral.svg)

*图 3　零阶保持在每个周期内锁定常值输入 $u_k$，使输入影响按剩余时间指数传播并积分累积为 $B_d$。*

工程上求积分式 (3) 最优雅的算法是 <span class="ekf-key">Van Loan 增广矩阵指数</span>（图 4）。因 ZOH 期间 $\dot u = 0$，把常值输入 $u$ 并入状态构造 $(n+m)$ 维纯齐次系统：

$$
\frac{d}{dt}\begin{bmatrix}x \\ u\end{bmatrix} = \underbrace{\begin{bmatrix}A_c & B_c \\ 0_{m\times n} & 0_{m\times m}\end{bmatrix}}_{M}\begin{bmatrix}x \\ u\end{bmatrix}
$$

由分块乘法归纳可得对一切 $k \ge 1$ 均有 $M^k = \begin{bmatrix}A_c^k & A_c^{k-1}B_c \\ 0 & 0\end{bmatrix}$（约定 $A_c^0 = I_n$）。代入矩阵指数幂级数，利用 $\frac{T_s^k}{k!} = \int_0^{T_s} \frac{s^{k-1}}{(k-1)!}\,ds$ 将右上块级数在积分号内重新收拢为 $e^{A_c s}$：

$$
\begin{aligned}
\exp(M T_s)
&= \begin{bmatrix}
I_n + \sum_{k=1}^\infty \frac{A_c^k T_s^k}{k!} & \left(\int_0^{T_s} \sum_{k=1}^\infty \frac{A_c^{k-1} s^{k-1}}{(k-1)!}\,ds\right)B_c \\[6pt]
0_{m\times n} & I_m
\end{bmatrix} \\
&= \boxed{\begin{bmatrix}A_d & B_d \\ 0_{m\times n} & I_m\end{bmatrix}}
\end{aligned}
\tag{4}
$$

式 (4) 全程不涉及 $A_c^{-1}$，只需调用一次 `expm(M * Ts)` 即可同步读出精确的 $A_d$ 与 $B_d$（若存在仿射常数项 $c$，把常数 $1$ 也增广进状态：对 $(n+m+1)$ 维矩阵 $\begin{bmatrix}A_c & B_c & c \\ 0 & 0 & 0 \\ 0 & 0 & 0\end{bmatrix}$ 做一次指数，右上块依次读出 $B_d$ 与离散仿射项 $c_d = \int_0^{T_s} e^{A_c s}c\,ds$，重力与偏置项随之同步精确离散）。

![Van Loan 增广矩阵指数一次性求解](../../assets/figures/van_loan_augmented_expm.svg)

*图 4　Van Loan 增广矩阵通过单次矩阵指数运算同步输出无奇异限制的 $(A_d, B_d)$。*

### 3.4 稳定域映射：保稳等价但非双射，为什么前向欧拉会破坏稳定性

设 $A_c$ 拥有特征值 $\lambda_c \in \mathbb{C}$。连续系统渐近稳定的条件是极点位于开左半平面 $\operatorname{Re}(\lambda_c) < 0$；离散系统渐近稳定的条件（即<span class="ekf-key">离散 Schur 稳定性</span>）则是极点严格位于单位圆内 $|\lambda_d| < 1$。两种离散格式对复平面极点的映射截然不同（图 5）：

- **精确 ZOH 保稳映射**：由式 (2) 可知 $A_d$ 的特征值为 $\lambda_d = e^{\lambda_c T_s}$，模长满足 $|\lambda_d| = e^{\operatorname{Re}(\lambda_c) T_s}$。对任意采样周期 $T_s > 0$，==$\operatorname{Re}(\lambda_c) < 0 \iff |\lambda_d| < 1$ 严格等价==，ZOH 离散化自身绝不会将稳定开环极点推入不稳定区。但该映射不是双射：虚部相差 $2\pi/T_s$ 整数倍的连续极点映到同一离散极点（多对一，即采样混叠），且左半开平面的像为去心单位圆盘 $0 < |\lambda_d| < 1$，原点永不达到。保稳等价只保证逐极点的稳定性判定不变，不保证极点可由离散值唯一反演、也不保证能控性不丢失（见图 5 下注）。
- **前向欧拉有限稳定圆盘**：$A_d^{\mathrm{eul}} = I_n + A_c T_s$ 的特征值为 $\lambda_d^{\mathrm{eul}} = 1 + \lambda_c T_s$，满足 Schur 稳定 $|\lambda_d^{\mathrm{eul}}| < 1$ 要求：

$$
\begin{aligned}
|1 + \lambda_c T_s|^2
&= 1 + 2\operatorname{Re}(\lambda_c)T_s + |\lambda_c|^2 T_s^2 < 1 \\
&\iff T_s < \frac{-2\operatorname{Re}(\lambda_c)}{|\lambda_c|^2}
\end{aligned}
\tag{5}
$$

式 (5) 在复平面上只是一个以 $(-1/T_s, 0)$ 为圆心、半径 $1/T_s$ 的有限圆盘。对于高频弱阻尼模态（虚部 $|\operatorname{Im}(\lambda_c)|$ 大而实部 $|\operatorname{Re}(\lambda_c)|$ 小），式 (5) 给出的步长上界极其苛刻，步长稍大极点便跌出单位圆导致数值发散；若系统含无阻尼振荡（$\operatorname{Re}(\lambda_c) = 0$、$\operatorname{Im}(\lambda_c) \neq 0$），前向欧拉对任意 $T_s > 0$ 都有 $|1 + \lambda_c T_s| > 1$、额外注入能量；零极点（$\lambda_c = 0$，如双积分器的位置模态）则映到 $1$，不放大也不衰减，误差靠 $B_d$ 的截断项累积（§4.1）。

![连续与离散稳定域映射对比](../../assets/figures/zoh_vs_euler_stability_map.svg)

*图 5　精确 ZOH 将连续左半开平面映入去心单位圆盘且逐极点保稳，但虚部相差 $2\pi/T_s$ 的极点混叠为同一点、并非双射；前向欧拉仅覆盖有限稳定圆盘，粗步长下弱阻尼极点会落到圆外（模长 $2.60 > 1$）。*

> 精确 ZOH 的“保稳”有两层边界：第一，它仅刻画采样时刻的开环极点，无法捕捉采样周期内部的纹波峰值（拍内峰值要另用连续模型或细步长积分核对）；第二，当两个不同连续极点满足 $\lambda_i - \lambda_j = 2\pi j k / T_s$（$k$ 为非零整数）时会出现采样混叠，原本能控的连续系统离散化后可能丧失能控性——选 $T_s$ 时避开这个条件，和保稳同样重要。

### 3.5 结构体检：能控、能观与 Lyapunov 能量（LQR 的基石）

拿到精确、保稳的 $(A_d, B_d, C)$ 后，交付给下游估计器或最优控制器之前必须经过三道结构检验（图 6）：

![交付前结构体检三道关卡](../../assets/figures/zoh_structure_check.svg)

*图 6　能控（可镇定）、能观（可检测）与 Lyapunov 能量方程分别构成下游最优控制与滤波的前提条件。*

**能控性与可镇定**：构造 Kalman 能控矩阵 $\mathcal{C} = [B_d,\; A_d B_d,\; \dots,\; A_d^{n-1}B_d] \in \mathbb{R}^{n\times nm}$，满秩（$\operatorname{rank}(\mathcal{C}) = n$）则系统完全能控。工程交付要求较弱的<span class="ekf-key">可镇定性（Stabilizability）</span>：所有不稳定模态（$|\lambda_d| \ge 1$）必须能控。用 PBH 判据说就是：对一切满足 $|\lambda| \ge 1$ 的 $\lambda \in \mathbb{C}$ 都有 $\operatorname{rank}[\lambda I - A_d\ \ B_d] = n$（量词不能省，只查某一个 $\lambda$ 不构成判据）。

**能观性与可检测**：对偶构造能观矩阵 $\mathcal{O} = [C^T,\; (CA_d)^T,\; \dots,\; (CA_d^{n-1})^T]^T \in \mathbb{R}^{np\times n}$，满秩则完全能观；仅不稳定模态能观称为<span class="ekf-key">可检测性（Detectability）</span>。例如无全局位置/偏航观测量测的里程计中，这些全局状态不可检测：只要过程噪声持续注入该方向，其滤波协方差就无上界地增长，调 $Q/R$ 只能改增长速度、改不了无界这个结构事实。

**Lyapunov 方程与离散 Schur 稳定性的能量本质**：从能量角度看，取二次型广义能量 $V(x) = x^T P x$（$P = P^T \succ 0$）。沿连续闭环或无输入轨迹求导得 $\dot V(x) = \dot x^T P x + x^T P \dot x = x^T(A_c^T P + P A_c)x$；沿离散轨迹作一拍差分得 $V(x_{k+1}) - V(x_k) = x_k^T(A_d^T P A_d - P)x_k$。由此得到不依赖求解特征值的充要稳定性定理：

$$
\boxed{
\begin{aligned}
&A_c \text{ 渐近稳定（Hurwitz）} \\
&\quad \iff \forall Q \succ 0,\; \exists!\, P \succ 0:\ A_c^T P + P A_c = -Q \\
&A_d \text{ Schur 稳定（}|\lambda_d|<1\text{）} \\
&\quad \iff \forall Q \succ 0,\; \exists!\, P \succ 0:\ A_d^T P A_d - P = -Q
\end{aligned}
}
\tag{6}
$$

式 (6) 中的<span class="ekf-key">连续与离散 Lyapunov 方程</span>正是第 5 章最优控制的直接代数底座：在被动系统里，$V(x) = x^T P x$ 度量初始能量耗散至零的累计代价 $\int_0^\infty x^T Q x\,dt = x_0^T P x_0$（或离散级数 $\sum_{k=0}^\infty x_k^T Q x_k = x_0^T P x_0$）；而在引入反馈控制 $u = -Kx$ 后，把闭环 $A_c - B_c K$ 代回 Lyapunov 方程、再对 $K$ 取极小（等价地在方程里加入输入代价 $u^T R u$ 并对 $u$ 逐点极小），连续 Lyapunov 方程立即演进为 [连续 LQR 与 CARE](../../05_控制理论与算法/6.最优控制理论/连续LQR与CARE.md) 中的代数 Riccati 方程 $A_c^T P + P A_c - P B_c R^{-1} B_c^T P + Q = 0$，离散 Lyapunov 方程则演进为 [离散 LQR 与 DARE](../../05_控制理论与算法/6.最优控制理论/离散LQR与DARE.md) 中的 DARE！同时，$V(x) = x^T P x$ 构成了最经典的控制 Lyapunov 函数（CLF）。条件别说过头：$(A_d, B_d)$ 可镇定与 $(A_d, Q^{1/2})$ 可检测保证 DARE 存在唯一的半正定镇定解（闭环 Schur 稳定）；要进一步断言 $P \succ 0$，还需要更强的可观性一类条件。把「半正定」写成「正定」，下游拿 $P$ 当协方差或度量用时就会在零特征值方向上翻车。

## 4. 数值手算与脚本核验

以下两组算例与 `code/math_foundations/test_math_foundations.py` 中的 `test_zoh_vs_euler_discretization` 双精度同步。

### 4.1 算例 A：双积分器 ZOH 与前向欧拉 3 步递推

考虑一维质点双积分器 $x = [p, v]^T$、加速度输入 $u$ 及位置观测 $y = p$，其连续矩阵为 $A_c = \begin{bmatrix}0 & 1 \\ 0 & 0\end{bmatrix}$、$B_c = \begin{bmatrix}0 \\ 1\end{bmatrix}$、$C = \begin{bmatrix}1 & 0\end{bmatrix}$。结构体检：$\mathcal{C} = [B_c,\; A_c B_c] = \begin{bmatrix}0 & 1 \\ 1 & 0\end{bmatrix}$、$\mathcal{O} = [C^T,\; (CA_c)^T]^T = I_2$ 均满秩，系统完全能控且完全能观。

尽管 $A_c$ 奇异不可逆，因 $A_c^2 = 0$（幂零阵），式 (2)–(3) 级数精确截断：

$$
\begin{aligned}
A_d &= I_2 + A_c T_s = \begin{bmatrix}1 & T_s \\ 0 & 1\end{bmatrix}, \\
B_d &= \int_0^{T_s} \begin{bmatrix}s \\ 1\end{bmatrix} ds = \begin{bmatrix}\frac{1}{2}T_s^2 \\ T_s\end{bmatrix}
\end{aligned}
$$

对初态 $x_0 = [0, 1]^T$、常值输入 $u_k = 2.0\,\mathrm{m/s^2}$ 与步长 $T_s = 0.1\,\mathrm{s}$，Van Loan 增广 `expm` 算得 $B_d = [0.005, 0.1]^T$。前向欧拉取 $B_d^{\mathrm{eul}} = [0, 0.1]^T$，每步漏掉 $\frac{1}{2}u_k T_s^2 = 0.01\,\mathrm{m}$，3 步递推积累误差见下表与图 7：

| 步数 $k$ | 时刻 $t$ ($\mathrm{s}$) | 精确 ZOH $[p_k, v_k]$ | 前向欧拉 $[p_k^{\mathrm{eul}}, v_k^{\mathrm{eul}}]$ | 累计位移误差 ($\mathrm{m}$) |
|---|---|---|---|---|
| 0 | 0.0 | $[0.00,\; 1.0]$ | $[0.00,\; 1.0]$ | 0.00 |
| 1 | 0.1 | $[0.11,\; 1.2]$ | $[0.10,\; 1.2]$ | 0.01 |
| 2 | 0.2 | $[0.24,\; 1.4]$ | $[0.22,\; 1.4]$ | 0.02 |
| 3 | 0.3 | $[0.39,\; 1.6]$ | $[0.36,\; 1.6]$ | 0.03 |

![双积分器 3 步递推位移对比](../../assets/figures/double_integrator_zoh_vs_euler.svg)

*图 7　双积分器前向欧拉每拍漏掉 $\frac{1}{2}u_k T_s^2 = 0.01\,\mathrm{m}$ 的二阶加速位移，导致位移误差线性累积。*

### 4.2 算例 B：阻尼振子大步长稳定性与 Lyapunov 方程手算

考察固有频率 $\omega_n = 10\,\mathrm{rad/s}$ 的阻尼二阶振子 $A_c = \begin{bmatrix}0 & 1 \\ -100 & -2\end{bmatrix}$、$B_c = [0, 1]^T$、$C = [1, 0]$，连续极点为 $\lambda_c = -1 \pm j\sqrt{99} \approx -1 \pm j9.95$（$|\lambda_c|^2 = 100$）。

**步骤 1｜稳定域对比**：按式 (5)，前向欧拉稳定上界仅为 $T_s < 2/100 = 0.02\,\mathrm{s}$。取 $T_s = 0.25\,\mathrm{s}$ 时，精确 ZOH 特征值模长 $e^{-0.25} \approx 0.7788 < 1$（保持 Schur 稳定）；而前向欧拉特征值 $1 + \lambda_c T_s \approx 0.75 \pm j2.487$，模长高达 $2.598 > 1$（发散，见图 5）。用 Van Loan 增广 `expm` 算得 $B_d \approx [0.01570, 0.04763]^T$，与高精度数值积分一致至 $10^{-8}$。

**步骤 2｜Lyapunov 方程手算**：取 $Q = I_2$，设对称矩阵 $P = \begin{bmatrix}a & b \\ b & c\end{bmatrix}$ 代入 $A_c^T P + P A_c = -I_2$，展开三个独立分量方程：

$$
\begin{aligned}
(1,1):&\ -200b = -1 &&\implies b = 0.005 \\
(2,2):&\ 2b - 4c = -1 &&\implies c = \frac{1 + 2b}{4} = 0.2525 \\
(1,2):&\ a - 2b - 100c = 0 &&\implies a = 2b + 100c = 25.26
\end{aligned}
$$

解得 $P = \begin{bmatrix}25.26 & 0.005 \\ 0.005 & 0.2525\end{bmatrix}$，其特征值 $0.2525$ 与 $25.2600$ 均严格大于零（$P \succ 0$），按式 (6) 无需计算特征值即证实系统渐近稳定；代回残差 $\|A_c^T P + P A_c + I_2\|$ 处于 $10^{-15}$ 机器精度量级。

## 5. 工程选型与高频失效模式

| 离散方法 | 适用场景 | 稳定性与精度特征 |
|---|---|---|
| 精确 ZOH（Van Loan `expm`） | LTI / 冻结线性化模型（LQR、Convex MPC、KF） | 逐极点严格保稳（多对一混叠、非双射）、支持奇异 $A_c$、常值输入下零截断误差 |
| 前向欧拉 $I_n + A_c T_s$ | 极小步长（$T_s \ll \frac{-2\operatorname{Re}\lambda}{\lvert\lambda\rvert^2}$）或结构示意 | 一阶精度，漏掉 $\frac{1}{2}A_c B_c T_s^2$，弱阻尼粗步长易发散 |
| 四阶龙格–库塔（RK4） | 非线性动力学前向积分（NMPC、仿真器） | 单步局部误差 $O(T_s^5)$、全局误差 $O(T_s^4)$，无需线性化；但显式法对强刚性系统仍受步长约束，且它积分的是连续输入假设，与 ZOH 常值输入不是一回事 |
| 双线性变换（Tustin） | 数字滤波器与连续 PID 控制器离散化 | 左半开平面映入单位圆盘、虚轴映到单位圆（$-1$ 点除外），保稳但频率轴被非线性压缩，高频段须做频率预畸变修正 |

!!! warning "离散化三大高频工程陷阱"
    1. **逐元素调用标量指数**：将 $e^{A_c T_s}$ 误写为 `np.exp(Ac * Ts)` 会把零元素全部变成 $1$，彻底摧毁状态耦合；同理不可对奇异 $A_c$ 套用 $A_c^{-1}(A_d - I_n)B_c$，统一采用 Van Loan 式 (4)。
    2. **忽略连续代价离散化交叉项**：把连续代价 $\frac{1}{2}\int_0^{T_s}(x^TQ_cx + u^TR_cu)\,dt$ 在一拍内精确积分，得到的是 $\frac{1}{2}\left(x_k^TQ_dx_k + 2x_k^TN_du_k + u_k^TR_du_k\right)$，其中 $N_d = \int_0^{T_s} e^{A_c^T\tau}Q_c\left(\int_0^{\tau}e^{A_cs}B_c\,ds\right)d\tau$。直接用 $Q_d = Q_cT_s$、$R_d = R_cT_s$ 会把交叉项 $N_d$ 整个丢掉，步长越大离散 LQR 增益偏离连续最优越多；要精确就用增广矩阵指数一次算齐 $(Q_d, N_d, R_d)$。
    3. **把不可观模态当成噪声调参问题**：将缺乏绝对观测的全局位置/偏航放进滤波状态却期望通过调大 $Q$ 或 $R$ 抑制协方差膨胀是徒劳的——不可检测属于结构缺陷，必须补充观测源或消除冗余自由度。

## 6. 总结

本篇打通了从连续物理系统到数字可交付模型的完整链路：在工作点线性化得到含仿射偏移项的连续模型（式 (1)），通过矩阵指数与积分因子导出免求逆精确 ZOH（式 (2)–(3)），以 Van Loan 增广矩阵实现一次 `expm` 求解（式 (4)），证明了 ZOH 对左半开平面的逐极点保稳等价（多对一混叠、非双射）及前向欧拉的有限圆盘边界（式 (5)），最后以能控/能观性与连续/离散 Lyapunov 方程（式 (6)）完成向 LQR（CARE/DARE）与滤波器的交付体检。

## 7. 参考资料

- Golub, G. H., Van Loan, C. F. *Matrix Computations*, Johns Hopkins University Press.（矩阵指数与 Van Loan 增广算法）
- Åström, K. J., Wittenmark, B. *Computer-Controlled Systems*, Prentice Hall.（ZOH 采样离散化与稳定域）
- Khalil, H. K. *Nonlinear Systems*, Prentice Hall.（线性化与 Lyapunov 稳定性理论）
- Anderson, B. D. O., Moore, J. B. *Optimal Control: Linear Quadratic Methods*, Prentice Hall.（可镇定/可检测与 Riccati 方程基础）
