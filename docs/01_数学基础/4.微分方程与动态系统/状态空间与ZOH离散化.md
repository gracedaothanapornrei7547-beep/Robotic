# 状态空间模型与零阶保持离散化 ZOH

!!! abstract "本章定位"
    - **解决什么问题**：解决“物理规律是连续微分方程、数字控制器只能按固定周期 $T_s$ 输出常值指令”之间的断层——沿着“**工作点一阶线性化 → 矩阵指数齐次解 → 积分因子免求逆 ZOH 与 Van Loan 增广 `expm` → ZOH vs 前向欧拉稳定域对比 → 能控/能观与 Lyapunov 控制器前置体检**”五道关卡，打通连续建模到离散控制/滤波的精确转换。
    - **阅读脉络**：上一篇 [SO(3)、SE(3) 与李代数局部扰动](../3.空间数学与李群李代数/SO3与SE3李代数扰动.md) → 本篇 → 下一篇 [高斯协方差传播与卡方检验分布](../5.概率统计与随机过程/协方差传播与卡方分布.md)；文中算例均与 `code/math_foundations/test_math_foundations.py` 双精度对齐。
    - **下游衔接**：直接服务 [单刚体动力学 SRBD](../../02_运动学与动力学/5.浮动基座与接触动力学/单刚体动力学SRBD.md)、[经典卡尔曼滤波（KF）](../../04_感知与状态估计/1.滤波式状态估计/经典卡尔曼滤波KF.md)、[离散 LQR 与 DARE](../../05_控制理论与算法/6.最优控制理论/离散LQR与DARE.md) 与 [Convex MPC](../../05_控制理论与算法/7.模型预测控制/Convex_MPC.md)。

## 1. 全章主线：为什么数字控制器不能直接套用连续微分方程

前三篇让我们会解某一瞬间的矩阵方程、会求导、会算三维姿态；但机器人是**随时间连续演化**的物理系统，牛顿–欧拉方程给出的是瞬时导数 $\dot x(t) = f(x(t), u(t))$。而微控制器或工控机只能按固定周期 $T_s$（例如轮腿平衡 LQR 的 $1000\,\mathrm{Hz}$ 对应 $T_s = 0.001\,\mathrm{s}$，四足 Convex MPC 的 $50\,\mathrm{Hz}$ 对应 $T_s = 0.02\,\mathrm{s}$）刷新一次指令，在周期 $[kT_s, (k+1)T_s)$ 内通过**零阶保持（Zero-Order Hold, ZOH）**将电机力矩维持为常值 $u_k$。

LQR、MPC 和卡尔曼滤波器真正要问的是：**“给一个周期的常值输入 $u_k$，下一拍状态 $x_{k+1}$ 精确等于多少？这套模型能否被镇定、内部状态能否被观测重构？”** 沿着这条工程流水线，本篇拆解为五道紧密衔接的关卡：

```mermaid
flowchart TD
    S0["工程起点: 物理规律是连续非线性 ODE x_dot = f(x, u), 控制器是离散周期 T_s"] --> S1["关卡 1 (§3.1): 非线性方程无法直接进 LQR / Convex MPC<br/>→ 调用第 2 篇一阶展开, 在工作点线性化得 (A_c, B_c, C)"]
    S1 --> S2["关卡 2 (§3.2): 无输入时, 经过 T_s 秒状态如何精确演化?<br/>→ 引入 矩阵指数 A_d = exp(A_c T_s) (绝非逐元素 exp)"]
    S2 --> S3["关卡 3 (§3.3): 加上周期常值输入 u_k, 且 A_c 常因含积分项而奇异不可逆<br/>→ 积分因子法推导免求逆 B_d → Van Loan 增广阵一次 expm 联合求解"]
    S3 --> S4["关卡 4 (§3.4): 为何不能随意改用前向欧拉 I + A_c T_s?<br/>→ 复平面稳定域对比: ZOH 严格保稳 vs 欧拉有限圆盘发散"]
    S4 --> S5["关卡 5 (§3.5): 送进 LQR / KF 之前, 怎么确认求解器不会无解或协方差爆炸?<br/>→ 引入 能控(可镇定) / 能观(可检测) / Lyapunov 能量体检"]
```

## 2. 状态空间符号约定

先区分连续时间微分方程与离散时间递推方程的矩阵量纲：

| 符号 | 维度 | 物理意义 | 单位 |
|---|---|---|---|
| $x_k = x(k T_s)$ | $n\times 1$ | 第 $k$ 个控制周期起始时刻的系统状态 | 混合 |
| $u_k$ | $m\times 1$ | 周期 $[kT_s, (k+1)T_s)$ 内保持常值的控制输入 | 混合 |
| $y_k$ | $p\times 1$ | 传感器观测输出 $y_k = C x_k$ | 混合 |
| $T_s$ 或 $\Delta t$ | 标量 | 控制器离散采样周期 | $\mathrm{s}$ |
| $A_c, B_c$ | $n\times n,\;n\times m$ | 连续时间状态矩阵与控制输入矩阵 | $\mathrm{s}^{-1}$ / 混合 |
| $A_d, B_d$ | $n\times n,\;n\times m$ | 离散时间状态转移矩阵与输入矩阵 | 无量纲 / 混合 |

## 3. 核心推导：线性化、精确 ZOH 离散化与结构体检

### 3.1 非线性系统在工作点的一阶线性化

**为什么会走到这里**：真实的倒立摆、轮腿或四足动力学方程 $\dot x = f(x, u)$ 含有三角函数（如 $\sin\theta$）和惯量耦合，不能直接套用线性状态空间公式。调用第 2 篇的一阶 Taylor 展开，我们先在平衡点或参考轨迹点 $(x^*, u^*)$ 附近把它局部压平为连续线性模型 $(A_c, B_c, C, D)$。

定义偏差变量 $\delta x = x - x^*$、$\delta u = u - u^*$，展开得：

$$
\begin{aligned}
\delta \dot x &\approx \underbrace{\left.\frac{\partial f}{\partial x}\right|_{(x^*, u^*)}}_{A_c} \delta x
+ \underbrace{\left.\frac{\partial f}{\partial u}\right|_{(x^*, u^*)}}_{B_c} \delta u \\[6pt]
\delta y &\approx \underbrace{\left.\frac{\partial h}{\partial x}\right|_{(x^*, u^*)}}_{C} \delta x
+ \underbrace{\left.\frac{\partial h}{\partial u}\right|_{(x^*, u^*)}}_{D} \delta u
\end{aligned}
$$

当参考点满足平衡条件 $f(x^*, u^*) = 0$（如轮腿机器人直立静止于 $\theta^* = 0$，此时 $\sin\theta \approx \theta$）时，零阶常数项严格消失，直接得到标准线性时不变（LTI）偏差状态空间方程；若参考点不在平衡点（如跟踪动态轨迹），则需保留常数残差项 $d_k = f(x^*, u^*) - A_c x^* - B_c u^*$ 得到仿射线性化模型（NMPC / SQP-MPC 的标准形式）。

!!! tip "本节重点：平衡点线性化与动态轨迹线性化的区别"
    在平衡点 $f(x^*, u^*) = 0$ 展开直接得到无常数项的 LTI 模型（用于轮腿 LQR）；沿动态参考轨迹展开则必须保留常数残差 $d_k$，形成仿射模型（用于 SQP-MPC）。

### 3.2 矩阵指数求导与无输入齐次解

**为什么会走到这里**：拿到了连续模型 $\dot x = A_c x + B_c u$ 后，先看最简单的无输入情形 $\dot x = A_c x$。标量微分方程 $\dot x = ax$ 的解是 $e^{at} x(0)$，推广到高维耦合矩阵，就需要定义**矩阵指数 $e^{A_c t}$**，它把连续时间演化直接映射为离散状态转移矩阵 $A_d$。

方阵 $M \in \mathbb{R}^{n\times n}$ 的矩阵指数由全局绝对收敛的幂级数定义：

$$
e^M = \sum_{k=0}^\infty \frac{M^k}{k!} = I_n + M + \frac{M^2}{2!} + \frac{M^3}{3!} + \cdots
$$

代入 $M = A_c t$ 并对标量时间 $t$ 逐项求导（一致收敛级数允许逐项微分）：

$$
\begin{aligned}
\frac{d}{dt}\left(e^{A_c t}\right)
&= A_c + A_c^2 t + \frac{A_c^3 t^2}{2!} + \cdots && \text{（一致收敛级数逐项求导）} \\
&= A_c \left(I_n + A_c t + \frac{A_c^2 t^2}{2!} + \cdots\right) = A_c e^{A_c t} = e^{A_c t} A_c && \text{（左/右提 } A_c \text{ 均可）}
\end{aligned}
$$

由于 $A_c$ 与自身任意次幂都可交换，$A_c$ 与 $e^{A_c t}$ 永远可交换，且满足 $e^{A_c t} e^{-A_c t} = I_n$。对无输入齐次系统 $\dot x(t) = A_c x(t)$，直接代入验证可知 $x(t) = e^{A_c t} x(0)$ 唯一满足微分方程与初值条件；取一个周期端点 $t = T_s$ 即得离散状态转移矩阵：

$$
\boxed{A_d = e^{A_c T_s}}
$$

切记 ==矩阵指数 $e^{A_c T_s}$ 是矩阵幂级数，绝不能对每个元素单独取标量指数 `np.exp(Ac * Ts)`==。

!!! tip "本节重点：矩阵指数是无输入离散演化的精确算子"
    连续齐次系统 $\dot x = A_c x$ 经一个采样周期 $T_s$ 后的精确转移矩阵为 $A_d = e^{A_c T_s} = \sum_{k=0}^\infty \frac{(A_c T_s)^k}{k!}$，代码中必须调用 `scipy.linalg.expm`（而非逐元素 `np.exp`）。

### 3.3 积分因子 ZOH 与 Van Loan 增广矩阵一次求解

**为什么会走到这里**：现在将周期内常值控制输入 $u_k$ 加入方程（$\dot x = A_c x + B_c u_k$）。教材中常见的封闭公式 $B_d = A_c^{-1}(A_d - I_n)B_c$ 在机器人模型上往往直接失效——只要状态包含“位置对速度积分 $\dot p = v$”，$A_c$ 就必然存在零特征值而**奇异不可逆**。因此我们先用**积分因子法**导出免求逆的原始积分式，再借助 **Van Loan 增广矩阵定理**将其转化为单次 `expm` 运算。

#### 积分因子法推导免求逆输入矩阵

类比标量一阶 ODE $\dot x - ax = bu$ 两边同乘积分因子 $e^{-at}$，在局部相对时间 $\tau = t - kT_s \in [0, T_s)$ 内，将 $\dot x(\tau) - A_c x(\tau) = B_c u_k$ 两边同时左乘 $e^{-A_c \tau}$，利用 $\frac{d}{d\tau}(e^{-A_c \tau}) = -e^{-A_c \tau} A_c$ 将左侧收拢为单个乘积导数：

$$
\frac{d}{d\tau}\left(e^{-A_c \tau} x(\tau)\right) = e^{-A_c \tau} B_c u_k
$$

在 $\tau \in [0, T_s]$ 上定积分并提出常向量 $u_k$：

$$
e^{-A_c T_s} x(T_s) - I_n x(0) = \left(\int_0^{T_s} e^{-A_c \tau} B_c \, d\tau\right) u_k
$$

两边左乘 $e^{A_c T_s}$，代入 $x(0) = x_k,\; x(T_s) = x_{k+1}$，并作变量代换 $s = T_s - \tau$ 将积分限翻正为 $0 \to T_s$，即得精确 ZOH 离散化公式：

$$
\boxed{
\begin{aligned}
x_{k+1} &= A_d x_k + B_d u_k, \\
A_d &= e^{A_c T_s}, \\
B_d &= \int_0^{T_s} e^{A_c s} B_c \, ds
\end{aligned}
}
$$

下图展示了零阶保持在采样周期 $[kT_s, (k+1)T_s)$ 内维持常值输入 $u_k$ 的阶跃波形，以及积分因子法累积状态响应的几何含义：

![零阶保持阶跃输入与积分因子法推导示意](../../assets/figures/zoh_staircase_and_integral.svg)

原始积分式 $\int_0^{T_s} e^{A_c s} B_c\,ds$ 完全不依赖 $A_c^{-1}$，对包含纯积分模态的奇异系统同样严格成立。

#### Van Loan 增广矩阵指数定理

**工程妙招**：零阶保持期间控制输入 $u_k$ 保持常值，等价于满足一条最简单的微分方程 $\dot u = 0$。只要把常值输入 $u$ 也并入状态向量，原本带外部输入的受迫系统 $\dot x = A_c x + B_c u$ 立刻化为一个纯齐次系统 $\frac{d}{dt}\begin{bmatrix}x \\ u\end{bmatrix} = M\begin{bmatrix}x \\ u\end{bmatrix}$，其中分块增广矩阵为：

$$
M = \begin{bmatrix} A_c & B_c \\ 0_{m\times n} & 0_{m\times m} \end{bmatrix}
$$

由于下半块全零，数学归纳法直接给出任意正整数次幂 $M^k = \begin{bmatrix} A_c^k & A_c^{k-1} B_c \\ 0 & 0 \end{bmatrix}$（约定 $A_c^0 = I_n$）。代入矩阵指数定义并利用 $\frac{T_s^k}{k!} = \int_0^{T_s} \frac{s^{k-1}}{(k-1)!}\,ds$：

$$
\begin{aligned}
\exp\!\left(\begin{bmatrix} A_c & B_c \\ 0 & 0 \end{bmatrix} T_s\right)
&= \begin{bmatrix}
I_n + \sum_{k=1}^\infty \dfrac{A_c^k T_s^k}{k!} & \sum_{k=1}^\infty \dfrac{A_c^{k-1} T_s^k}{k!} B_c \\[8pt]
0 & I_m
\end{bmatrix} && \text{（代入 } M^k \text{ 通项）} \\
&= \begin{bmatrix}
e^{A_c T_s} & \left(\int_0^{T_s} \sum_{k=1}^\infty \dfrac{A_c^{k-1} s^{k-1}}{(k-1)!}\,ds\right) B_c \\[8pt]
0 & I_m
\end{bmatrix} && \text{（改写为定积分）} \\
&= \boxed{\begin{bmatrix} A_d & B_d \\ 0_{m\times n} & I_m \end{bmatrix}}
\end{aligned}
$$

下图呈现了将常值输入并入增广矩阵 $M$ 后，一次矩阵指数运算直接输出分块 $(A_d, B_d)$ 的矩阵结构：

![Van Loan 增广矩阵指数一次性求解 Ad 与 Bd](../../assets/figures/van_loan_augmented_expm.svg)

==只需调用一次 `scipy.linalg.expm(M * Ts)`，截取前 $n$ 行的左右两块即可同时读出精确的 $(A_d, B_d)$，全程免求逆、免数值积分==。

!!! tip "本节重点：奇异系统精确离散化的唯一工程通解"
    只要状态包含“位置对速度积分”，连续状态阵 $A_c$ 就必然奇异不可逆，教科书公式 $B_d = A_c^{-1}(A_d - I)B_c$ 直接失效。工程上统一构造 Van Loan 增广矩阵 $M = \begin{bmatrix}A_c & B_c \\ 0 & 0\end{bmatrix}$ 做一次矩阵指数 `expm(M * Ts)`，即可无条件读出精确 $(A_d, B_d)$。

### 3.4 为什么不能随便用前向欧拉——复平面稳定域对比

**为什么会走到这里**：工程实现中若为图简化直接采用一阶前向欧拉 $A_d^{\mathrm{eul}} = I_n + A_c T_s,\; B_d^{\mathrm{eul}} = B_c T_s$，除了丢失 $O(T_s^2)$ 位移积分精度外，更严重的风险在于**它会将原本稳定的物理系统离散成数值发散**。将连续 $s$ 平面特征值映射到离散 $z$ 平面，二者差异一目了然。

设连续矩阵 $A_c$ 的特征值为 $\lambda_c \in \mathbb{C}$：连续系统渐近稳定的充要条件是极点全在左半开平面 $\operatorname{Re}(\lambda_c) < 0$；离散系统渐近稳定的充要条件是极点全在单位圆内部 $|\lambda_d| < 1$。

- **精确 ZOH 映射**：$A_d = e^{A_c T_s}$ 的特征值为 $\lambda_d = e^{\lambda_c T_s}$，模长严格等于 $|\lambda_d| = e^{\operatorname{Re}(\lambda_c) T_s}$。只要 $T_s > 0$，就有 $\operatorname{Re}(\lambda_c) < 0 \iff |\lambda_d| < 1$。==左半开平面严格双射到单位圆内部，ZOH 离散本身绝不破坏开环稳定性==。
- **前向欧拉映射**：$A_d^{\mathrm{eul}} = I_n + A_c T_s$ 的特征值为 $\lambda_d^{\mathrm{eul}} = 1 + \lambda_c T_s$。展开稳定条件 $|1 + \lambda_c T_s|^2 < 1$ 得：

$$
1 + 2\operatorname{Re}(\lambda_c) T_s + |\lambda_c|^2 T_s^2 < 1 \iff T_s < \frac{-2\operatorname{Re}(\lambda_c)}{|\lambda_c|^2}
$$

这对应 $s$ 平面内以 $(-1/T_s, 0)$ 为圆心、半径 $1/T_s$ 的有限圆盘。面对高频刚性或弱阻尼模态（虚部很大、实部很小），只要 $T_s$ 略微超出该上界，原本稳定的连续极点就会被前向欧拉映射至单位圆外，引发虚假数值发散。下图直观对比了两种映射在复平面上的稳定边界：

![连续 s 平面与离散 z 平面稳定域映射对比](../../assets/figures/zoh_vs_euler_stability_map.svg)

!!! tip "本节重点：保稳边界决定离散化选型"
    精确 ZOH 将整个左半开平面严格映射进单位圆内，对任意步长 $T_s > 0$ 保稳；前向欧拉仅在 $T_s < \frac{-2\operatorname{Re}(\lambda_c)}{|\lambda_c|^2}$ 内稳定，中低频 MPC（$20\text{--}25\,\mathrm{ms}$）或弱阻尼系统严禁使用前向欧拉。

### 3.5 送进 LQR / KF 前的结构体检——能控性、能观性与 Lyapunov 判据

**为什么会走到这里**：获得精确、保稳的离散模型 $(A_d, B_d, C)$ 后，接下来便要交付下游的离散 LQR 计算反馈增益 $K$，或交付卡尔曼滤波器（KF）估计状态。但如果系统存在“控制输入无法驱动的不稳定方向”或“传感器无法观测的漂移方向”，求解器要么无解报错，要么协方差持续膨胀。在接入控制器和滤波器前，必须用以下三条结构判据完成前置核验：

- **能控性与可镇定（LQR / MPC 前提）**：回答“能不能靠控制输入 $u$ 把系统推到任意目标状态”。构造 Kalman 能控矩阵 $\mathcal{C} = \begin{bmatrix} B & AB & A^2 B & \cdots & A^{n-1}B \end{bmatrix} \in \mathbb{R}^{n\times nm}$，完全能控的充要条件是 $\operatorname{rank}(\mathcal{C}) = n$。若仅要求所有**不稳定模态**（$\operatorname{Re}(\lambda_c) \ge 0$ 或 $|\lambda_d| \ge 1$）能控，则称为**可镇定（Stabilizable）**——这是离散黎卡提方程（DARE）存在唯一稳定解的必要条件。
- **能观性与可检测（KF / EKF 前提）**：回答“能不能仅凭传感器输出序列 $y$ 反推出全部内部状态 $x$”。对偶构造能观矩阵 $\mathcal{O} = \begin{bmatrix} C^T & (CA)^T & \cdots & (CA^{n-1})^T \end{bmatrix}^T \in \mathbb{R}^{np\times n}$，完全能观的充要条件是 $\operatorname{rank}(\mathcal{O}) = n$。若所有不稳定模态均能观，则称为**可检测（Detectable）**——这是卡尔曼滤波稳态协方差有界收敛的前提（如 SLAM 无外部位置观测时，全局位置与偏航角不可观，协方差必然单调漂移）。
- **Lyapunov 稳定性判据（能量视角的稳定证明）**：除求特征值外，寻找对称正定“广义能量函数” $V(x) = x^T P x$（$P = P^T \succ 0$）满足沿轨迹严格衰减，给出与极点位置等价的充要条件：

$$
\begin{aligned}
\text{连续渐近稳定} &\iff \forall Q \succ 0,\ \exists!\, P \succ 0: \\
&\quad A_c^T P + P A_c = -Q \\[6pt]
\text{离散渐近稳定} &\iff \forall Q \succ 0,\ \exists!\, P \succ 0: \\
&\quad A_d^T P A_d - P = -Q
\end{aligned}
$$

将连续方程左侧代入 $\dot V(x) = \dot x^T P x + x^T P \dot x = x^T(A_c^T P + PA_c)x = -x^T Q x < 0$ 即可一眼看清其物理本质。在 [离散 LQR 与 DARE](../../05_控制理论与算法/6.最优控制理论/离散LQR与DARE.md) 中，最优值函数矩阵 $P$ 正是这一思想在受控系统上的直接推广。

!!! tip "本节重点：送入控制器与滤波器前的三道结构底线"
    离散化后的模型 $(A_d, B_d, C)$ 在接入下游求解器前，必须确认三条底线：**可镇定**（所有不稳定模态均能控，保证 DARE 有解）、**可检测**（所有不稳定模态均能观，保证 KF 协方差不发散）、以及 **Lyapunov 正定解存在**（能量单调衰减等价于闭环渐近稳定）。

## 4. 手算验证算例

以下两组算例与 `code/math_foundations/test_math_foundations.py`（`test_zoh_vs_euler_discretization`）完全同步。

### 4.1 算例 A：双积分器 ZOH、能控能观性与前向欧拉 3 步递推

考虑一维质点平动双积分器，$x = [p, v]^T$，输入为加速度 $u$，仅观测位置 $y = p$：

$$
\begin{aligned}
A_c &= \begin{bmatrix} 0 & 1 \\ 0 & 0 \end{bmatrix}, \\
B_c &= \begin{bmatrix} 0 \\ 1 \end{bmatrix}, \\
C &= \begin{bmatrix} 1 & 0 \end{bmatrix}
\end{aligned}
$$

**步骤 1（能控能观体检）**：$\mathcal{C} = [B_c, A_c B_c] = \begin{bmatrix} 0 & 1 \\ 1 & 0 \end{bmatrix}$（满秩 $2$，完全能控）；$\mathcal{O} = \begin{bmatrix} C \\ C A_c \end{bmatrix} = \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix}$（满秩 $2$，仅测位置即可推算速度，完全能观）。

**步骤 2（精确 ZOH 离散化）**：$A_c$ 奇异不可逆，但因 $A_c^2 = 0$（幂零），幂级数与积分精确截断为两项：

$$
\begin{aligned}
A_d &= I_2 + A_c T_s = \begin{bmatrix} 1 & T_s \\ 0 & 1 \end{bmatrix}, \\
B_d &= \int_0^{T_s} \begin{bmatrix} s \\ 1 \end{bmatrix} ds = \begin{bmatrix} \frac{1}{2} T_s^2 \\ T_s \end{bmatrix}
\end{aligned}
$$

正好还原匀加速精确公式 $p_{k+1} = p_k + v_k T_s + \frac{1}{2}u_k T_s^2$ 与 $v_{k+1} = v_k + u_k T_s$。

**步骤 3（3 步递推对比）**：取 $x_0 = [0, 1]^T$、$u_k = 2.0\,\mathrm{m/s^2}$、$T_s = 0.1\,\mathrm{s}$，前向欧拉 $B_d^{\mathrm{eul}} = [0, 0.1]^T$ 每步漏掉 $\frac{1}{2}(2.0)(0.1)^2 = 0.01\,\mathrm{m}$：

| 步数 $k$ | 时刻 $t$ ($\mathrm{s}$) | 精确 ZOH $[p_k, v_k]$ | 前向欧拉 $[p_k^{\mathrm{eul}}, v_k^{\mathrm{eul}}]$ | 累计位移误差 $\Delta p_k$ ($\mathrm{m}$) |
|---|---|---|---|---|
| $0$ | $0.0$ | $[0.00,\; 1.0]$ | $[0.00,\; 1.0]$ | $0.00$ |
| $1$ | $0.1$ | $[0.11,\; 1.2]$ | $[0.10,\; 1.2]$ | $0.01$ |
| $2$ | $0.2$ | $[0.24,\; 1.4]$ | $[0.22,\; 1.4]$ | $0.02$ |
| $3$ | $0.3$ | $[0.39,\; 1.6]$ | $[0.36,\; 1.6]$ | $0.03$ |

下图绘制了上表 3 步递推的位移轨迹对比，可见前向欧拉每步固定缺失 $\frac{1}{2}u_k T_s^2 = 0.01\,\mathrm{m}$，导致位移误差随步数线性累积：

![双积分器 3 步递推位移对比（ZOH vs 前向欧拉）](../../assets/figures/double_integrator_zoh_vs_euler.svg)

### 4.2 算例 B：阻尼振子大步长离散稳定性与 Lyapunov 能量阵验证

取弱阻尼二阶振子（固有频率 $\omega_n = 10\,\mathrm{rad/s}$），$A_c = \begin{bmatrix} 0 & 1 \\ -100 & -2 \end{bmatrix}$：

**步骤 1（离散稳定域对比）**：连续极点为 $\lambda_c = -1 \pm j\sqrt{99} \approx -1 \pm j\,9.95$（$\operatorname{Re}(\lambda_c)=-1 < 0$，渐近稳定，$|\lambda_c|^2 = 100$）。前向欧拉稳定上界为 $T_s < \frac{-2(-1)}{100} = 0.02\,\mathrm{s}$。取粗步长 $\Delta t = 0.25\,\mathrm{s}$ 时，精确 ZOH 模长 $|\lambda_d| = e^{-0.25} \approx 0.7788 < 1$（保持渐近稳定），而前向欧拉 $\lambda_d^{\mathrm{eul}} \approx 0.75 \pm j\,2.4875$（模长 $2.5981 > 1$），离散预测剧烈发散。

**步骤 2（连续 Lyapunov 方程核验）**：取 $Q = I_2$，解 $A_c^T P + P A_c = -I_2$ 得：

$$
P = \begin{bmatrix} 25.26 & 0.005 \\ 0.005 & 0.2525 \end{bmatrix}
$$

特征值为 $0.2525 > 0$ 与 $25.2600 > 0$（严格正定 $P \succ 0$），逐元素代入严格满足 $A_c^T P + PA_c = -I_2$。

## 5. 工程落地：场景映射与离散方法选型

- **高频轮腿平衡 LQR（$1000\,\mathrm{Hz}$）**：通过 Van Loan 增广矩阵指数一次性从 6 维连续线性化方程生成精确 $(A_d, B_d)$，再送入 DARE 求解稳态反馈增益 $K_d$。
- **中低频四足 Convex MPC（$30\text{--}50\,\mathrm{Hz}$）**：在 $20\text{--}25\,\mathrm{ms}$ 预测步长下将重力增广进 13 维状态后做 ZOH `expm`，可彻底消除前向欧拉带来的多步位置与俯仰角滞后。

| 离散化方法 | 适用系统与典型场景 | 稳定性与精度特征 |
|---|---|---|
| 精确 ZOH（Van Loan `expm`） | 线性时不变或局部线性化模型（轮腿 LQR、四足 Convex MPC） | 严格保稳、支持奇异 $A_c$，常值输入下零截断误差 |
| 前向欧拉（$I + A_c T_s$） | 稀疏结构示意或 $T_s \ll \frac{-2\operatorname{Re}(\lambda_c)}{|\lambda_c|^2}$ 的极小步长场景 | 仅一阶精度，缺失 $\frac{1}{2}A_c B_c T_s^2$；弱阻尼大步长易虚假发散 |
| 四阶龙格–库塔（RK4） | 非线性动力学前向积分（NMPC、刚体仿真器） | 局部误差 $O(T_s^5)$，无需线性化，但显式法对强刚性系统仍受步长约束 |
| 双线性变换（Tustin / 梯形法） | 数字滤波器与连续 PID 控制器离散化 | 同样将左半平面双射至单位圆内，高频段存在频率畸变需预畸变修正 |
| 采样周期 $T_s$ 工程经验 | 闭环控制频率 $f_s = 1/T_s$ | 通常满足 $f_s \ge 10 f_{\mathrm{bw}}$（闭环带宽 10 倍以上），平衡相位裕度与算力 |

## 6. 易混概念与工程红线

!!! warning "离散化与系统分析三大常见失效模式"
    1. **严禁逐元素取标量指数**：$e^{A_c T_s}$ 是矩阵幂级数，绝不可写成 `np.exp(Ac * Ts)`。零元素的标量指数 `exp(0) = 1` 会把稀疏零块全部填成 $1$，彻底破坏动力学结构。
    2. **连续代价函数离散化的交叉项边界**：直接近似 $Q_d = Q_c T_s,\; R_d = R_c T_s$ 仅在极小步长（如 $1\,\mathrm{ms}$）下足够准确；在较大 $T_s$ 下对连续二次代价积分严格离散化会产生状态–输入交叉项 $2 x_k^T N_d u_k$。
    3. **非齐次常值重力项的增广处理与不可观模态发散**：四足 Convex MPC 的 13 维增广状态将重力加速度 $g$ 吸收进状态末维（满足 $\dot g = 0$），做 ZOH `expm` 时自动精确积分出 $\frac{1}{2}g\Delta t^2$；但在滤波端若把全局位置/偏航角放进状态却缺乏绝对观测（不可观），其协方差会持续膨胀。

## 7. 自测题

1. 请利用积分因子 $e^{-A_c \tau}$ 与变量代换 $s = T_s - \tau$ 独立重推 $B_d = \int_0^{T_s} e^{A_c s} B_c\,ds$。
2. 当 $A_c$ 含零特征值（不可逆）时，为什么 $B_d = A_c^{-1}(A_d - I)B_c$ 失效，而 Van Loan 增广矩阵公式依然成立？
3. 对双积分器，为什么前向欧拉相比精确 ZOH 每步恰好少掉一个 $\frac{1}{2}u_k T_s^2$ 位移项？
4. 给定连续极点 $\lambda_c = -1 \pm j\sqrt{99}$，如何快速口算前向欧拉的稳定采样步长上界？
5. 为什么离散 LQR 的 DARE 求解只要求系统“可镇定”而非严格“完全能控”？
6. 对连续系统 $\dot x = A_c x$，如何用 Lyapunov 矩阵方程 $A_c^T P + PA_c = -Q$ 解释能量衰减？

??? info "自测参考解析（点击展开核对）"
    - **第 1 题**：在局部时间 $\tau \in [0, T_s]$ 内，将 $\dot x = A_c x + B_c u_k$ 两边左乘 $e^{-A_c \tau}$ 合并为 $\frac{d}{d\tau}(e^{-A_c\tau}x(\tau)) = e^{-A_c\tau}B_c u_k$；在 $[0, T_s]$ 积分后左乘 $e^{A_c T_s}$ 得 $B_d = \int_0^{T_s} e^{A_c(T_s-\tau)}B_c\,d\tau$；再作代换 $s = T_s - \tau$ 即得 $B_d = \int_0^{T_s} e^{A_c s} B_c\,ds$。
    - **第 2 题**：$A_c$ 奇异时 $A_c^{-1}$ 不存在，封闭公式无法计算；Van Loan 增广阵利用下半零块结构使 $M^k = \begin{bmatrix} A_c^k & A_c^{k-1}B_c \\ 0 & 0 \end{bmatrix}$，展开矩阵指数后逐项积分 $\int_0^{T_s} \frac{s^{k-1}}{(k-1)!}ds = \frac{T_s^k}{k!}$ 全程不需要对 $A_c$ 求逆。
    - **第 3 题**：周期内常值加速度 $u_k$ 持续改变速度 $v(\tau) = v_k + u_k\tau$，新增速度在同周期内积分为额外位移 $\int_0^{T_s} u_k\tau\,d\tau = \frac{1}{2}u_k T_s^2$；前向欧拉只保留 $B_c T_s$ 一阶项，相当于假设速度在周期末才跳变，因而丢失该二次项。
    - **第 4 题**：代入 $|1 + \lambda_c T_s|^2 < 1 \iff T_s < \frac{-2\operatorname{Re}(\lambda_c)}{|\lambda_c|^2}$；此处 $\operatorname{Re}(\lambda_c) = -1$、$|\lambda_c|^2 = (-1)^2 + (\sqrt{99})^2 = 100$，立得 $T_s < \frac{2}{100} = 0.02\,\mathrm{s}$。
    - **第 5 题**：不可控模态只要本身渐近稳定（$|\lambda_d| < 1$），无需施加控制也会自然衰减至零；只有不稳定模态必须受控才能保证闭环稳定与无限时域二次代价有限。
    - **第 6 题**：取正定能量函数 $V(x) = x^T P x$（$P \succ 0$），沿轨迹求导得 $\dot V(x) = \dot x^T P x + x^T P \dot x = x^T(A_c^T P + PA_c)x = -x^T Q x$。因 $Q \succ 0$，对所有非零状态均有 $\dot V(x) < 0$，能量严格单调下降至零点。
