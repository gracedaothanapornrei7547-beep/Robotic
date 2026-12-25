# 非线性规划与 SQP 序列二次规划

!!! abstract "本章定位"
    - **本课唯一核心主旨**：围绕**“如何将含强非线性动力学约束的连续轨迹优化问题，离散化为有限维 NLP，并通过序列二次规划（SQP）逐轮转化为恒凸、可全局收敛的局部 QP 子问题”**展开，全篇所有小节均服务于这一条工程求解主线。
    - **知识递进链路**：连续轨迹三大离散化范式与配点等式（§1）→ 拉格朗日海森曲率项（§2.1）→ Newton-KKT 线性化等价转局部 QP（§2.2）→ GN-SQP 与 Damped BFGS 保凸近似（§2.3）→ L1 精确价值函数全局线搜索（§2.4）→ 两轮手算验证与 RTI 实时选型（§3–§5）。
    - **范围、前置与验算**：聚焦有限维 NLP 与 SQP 的核心数学机理及轨迹离散化结构（底层内层 QP 求解器见第 4 节 OSQP / HPIPM 专题）；前置 [高斯–牛顿与 LM 方法](../1.无约束优化与非线性最小二乘/高斯牛顿与LM方法.md) 与 [标准 QP 与 KKT 条件](../2.凸优化与二次规划/标准QP与KKT条件.md)；下游支撑 [NMPC 与 SQP](../../05_控制理论与算法/7.模型预测控制/NMPC与SQP.md)；双精度验算脚本 `code/optimization/test_optimization_solvers.py`（`test_two_round_gn_sqp`）。

## 1. 连续轨迹优化向有限维 NLP 的离散化

前一篇的标准凸 QP 依赖线性定常动力学 $x_{k+1} = Ax_k + Bu_k$，单次求解即可得到全局最优控制序列；但一进入四足大角度跳跃、高速敏捷步态或机械臂避障，刚体大角度旋转与耦合惯性使动力学成为强非线性微分方程 $\dot x = f(x, u)$。OCS2、acados 等非线性模型预测控制（NMPC）框架之所以能在毫秒内求解非线性轨迹，靠的正是四级串联架构：**轨迹离散化（§1）→ Newton-KKT 等价转局部 QP（§2.1–2.2）→ 近似海森保凸（§2.3）→ L1 精确价值函数线搜索（§2.4）**。本节先解决第一级问题：把连续时间最优控制压缩为有限维非线性规划（NLP）。

### 1.1 三类轨迹离散化范式对比

原始最优控制搜寻的是连续时间控制函数 $u(t)$（无穷维函数空间），计算机与数值求解器无法直接处理，必须先通过**轨迹离散化（Transcription）**在时间网格 $t_0 < t_1 < \dots < t_N$ 上将其转化为有限维向量 $z \in \mathbb{R}^n$ 上的非线性规划（NLP）：

$$
\min_{z \in \mathbb{R}^n} \; J(z) \quad \text{s.t.} \quad c(z) = 0, \quad a(z) \le 0
$$

工程上主流的三种离散化范式看似形态各异，==本质分歧只有一条：中间时刻的状态 $x_k$ 是通过前向数值积分隐式消去，还是作为独立决策变量保留给优化器同步调整==。这一选择直接决定了雅可比矩阵的稀疏结构与非线性收敛稳定性：

| 离散化范式 | 决策变量 $z$ | 动力学约束形式 | 雅可比稀疏性 | 核心优缺点 |
|---|---|---|---|---|
| **Single Shooting（单次射击）** | 仅控制序列 $[u_0,\dots,u_{N-1}]$ | 无显式缺陷（前向积分消去 $x_k$） | 稠密 | 变量最少，但长时域链式敏感度指数放大、强非线性极难收敛 |
| **Multiple Shooting（多重射击）** | 状态与控制 $[x_0,u_0,\dots,x_N]$ | 相邻段射击缺陷 $x_{k+1} - F_k(x_k, u_k) = 0$ | 块带状稀疏 | 打断长程敏感度、支持状态热启动，HPIPM 可 $O(N)$ Riccati 求解 |
| **Direct Collocation（直接配点）** | 状态、控制（及节点导数） | 节点处多项式插值配点等式 | 极度稀疏 | 无需反复数值积分；梯形/Hermite-Simpson 适合离线全身复杂约束规划 |

下图直观对比了三种范式在时间轴上的变量切分方式：Single Shooting 牵一发而动全身，Multiple Shooting 用分段射击缺陷切断长程敏感度，Direct Collocation 则直接在配点处施加多项式约束：

![连续轨迹优化的三大离散化范式结构对比](../../assets/figures/traj_opt_discretization.svg)

在线 NMPC 通常首选 Multiple Shooting；而在离线全身复杂规划中，为了省去每轮数值积分开销并获取最高稀疏度，则进一步采用 Direct Collocation——下一小节给出两种最常用的直接配点等式。

### 1.2 常用直接配点等式：梯形与 Hermite-Simpson

在离线全身轨迹规划（如复杂越障、后空翻）中，为避免每轮迭代反复调用 RK4 积分器并进一步提高矩阵稀疏度，工程上常直接写出相邻节点间的**多项式配点等式**（记时间步长 $h = t_{k+1} - t_k$，节点动力学导数 $f_k = f(x_k, u_k)$）：

- **梯形配点（Trapezoidal Collocation）**：假设区间内动力学导数线性变化，要求两端斜率平均值等于状态差分，$x_{k+1} - x_k = \frac{h}{2}(f_k + f_{k+1})$，具备局部二阶精度。
- **Hermite-Simpson 配点**：以三次多项式拟合区间状态轨迹，先构造中点状态 $x_c = \frac{1}{2}(x_k+x_{k+1}) + \frac{h}{8}(f_k - f_{k+1})$（中点控制 $u_c$ 取线性插值 $\frac{1}{2}(u_k+u_{k+1})$ 或作为独立变量），再施加辛普森缺陷等式 $x_{k+1} - x_k = \frac{h}{6}(f_k + 4f(x_c, u_c) + f_{k+1})$，具备局部四阶精度。

离散化将连续最优控制转化为有限维 NLP，但此时约束流形 $c(z)=0$ 是弯曲的——只做一次线性化算出的 QP 步长代回真实动力学后仍会留下明显缺陷。要沿弯曲流形精确收敛，必须对非线性 KKT 系统反复迭代修正，第 2 节据此展开**序列二次规划（SQP）**的核心推导。

## 2. SQP 序列二次规划核心推导

本节围绕“如何把非线性 KKT 求根等价转化为恒凸、可全局收敛的序列 QP”展开，严格按因果链拆为四步：先确定正确的二阶曲率矩阵 $H_{\mathcal{L}}$（2.1），再证明 Newton-KKT 等价于局部 QP（2.2），接着解决精确海森昂贵且易非正定的工程瓶颈（2.3），最后建立兼顾目标与约束的 L1 价值函数线搜索准则（2.4）。

| 符号 | 维度 | 物理意义 | 说明 |
|---|---|---|---|
| $z \in \mathbb{R}^n$ | $n\times 1$ | 离散化轨迹决策向量 | 如 Multiple Shooting 堆叠的 $[x_0,u_0,\dots,x_N]^T$ |
| $c(z),\; a(z)$ | $m_e\times 1,\; m_i\times 1$ | 非线性等式与不等式约束 | 分别为动力学射击缺陷 $c(z)=0$ 与限幅/避障 $a(z)\le 0$ |
| $J_c,\; J_a$ | $m_e\times n,\; m_i\times n$ | 约束一阶雅可比矩阵 | 局部线性化构造内层 QP 的约束阵 |
| $H_{\mathcal{L}}$ | $n\times n$ | 精确拉格朗日海森矩阵 | 包含目标二阶导与约束曲率项 $\sum_i \lambda_i\nabla^2 c_i$ |
| $\lambda_{\mathrm{QP}}$ | $m_e\times 1$ | 局部 QP 等式乘子 | 等于 $\lambda + \Delta\lambda$，直接作为下轮乘子估计 |
| $B_k$ | $n\times n$ | Damped BFGS 海森近似 | 通过 Powell 阻尼强制维持对称正定 |
| $\phi_\nu(z),\; \nu$ | 标量 | L1 精确价值函数与罚权重 | 需满足 $\nu > \|\lambda_{\mathrm{QP}}\|_\infty$ 以保证下降性 |

### 2.1 精确拉格朗日 Hessian 与约束曲率项

在弯曲可行流形 $c(z)=0$ 上迭代时，约束曲面自身的弯曲会改变沿流形观察到的目标二阶曲率；==若只取原目标海森 $\nabla_z^2 J(z)$ 而忽略约束曲率，牛顿法将丧失局部二次收敛==。因此必须对包含约束项的拉格朗日函数求二阶导，引出**精确拉格朗日海森 $H_{\mathcal{L}}$**。

聚焦等式约束 NLP：$\min_z J(z)\text{ s.t. } c(z)=0$，构造拉格朗日函数 $\mathcal{L}(z,\lambda) = J(z) + \lambda^T c(z)$。对 $z$ 求一阶梯度得 $\nabla_z \mathcal{L} = \nabla_z J(z) + J_c(z)^T\lambda$；固定乘子 $\lambda$ 再对 $z$ 求二阶偏导即得：

$$
H_{\mathcal{L}}(z, \lambda) = \nabla_z^2 J(z) + \sum_{i=1}^{m_e} \lambda_i \nabla_z^2 c_i(z)
$$

只要约束 $c(z)$ 非线性（$\nabla^2 c_i \neq 0$），拉格朗日乘子 $\lambda_i$ 与约束二阶导数张量就会共同改变曲率结构。例如取 $J = z_1^2 + z_2^2$、$c = z_1^2 + z_2 - 1 = 0$，计算得：

$$
H_{\mathcal{L}} = \begin{bmatrix} 2 & 0 \\ 0 & 2 \end{bmatrix} + \lambda \begin{bmatrix} 2 & 0 \\ 0 & 0 \end{bmatrix} = \begin{bmatrix} 2 + 2\lambda & 0 \\ 0 & 2 \end{bmatrix}
$$

==当乘子 $\lambda < -1$ 时，$H_{\mathcal{L}}$ 出现负特征值并直接失去正定性==；若原问题还包含非线性不等式项 $\eta^T a(z)$，精确海森中还须叠加 $\sum_j \eta_j \nabla_z^2 a_j(z)$。明确了包含约束曲率的正确二阶导 $H_{\mathcal{L}}$ 后，2.2 节对非线性 KKT 方程组执行牛顿求根，并证明它与局部 QP 子问题的严格代数等价性。

### 2.2 Newton-KKT 线性化向局部 QP 子问题的等价转化

非线性规划的 KKT 条件是一组耦合非线性方程组，无法像线性 QP 那样一次线性求解得到精确解。最直接的数值方法是将其视为多元方程求根问题并施加牛顿法；本小节的代数改写证明：==每轮 Newton-KKT 线性化求根都严格等价于求解一个标准局部 QP 子问题==，从而可以直接复用第 2 篇的成熟凸 QP 求解架构，并无缝推广至非线性不等式约束。

将驻点平衡与等式可行条件堆叠为联合变量 $w = [z^T, \lambda^T]^T$ 的非线性求根方程 $G(w) = 0$：

$$
G(z, \lambda) = \begin{bmatrix} \nabla_z J(z) + J_c(z)^T \lambda \\ c(z) \end{bmatrix} = 0
$$

对 $G(w)$ 作一阶泰勒展开 $G(w + \Delta w) \approx G(w) + J_G(w)\Delta w = 0$，即得四块 **Newton-KKT 线性系统**：

$$
\begin{bmatrix}
H_{\mathcal{L}} & J_c^T \\
J_c & 0
\end{bmatrix}
\begin{bmatrix}
\Delta z \\
\Delta \lambda
\end{bmatrix}
=
-
\begin{bmatrix}
\nabla_z \mathcal{L}(z, \lambda) \\
c(z)
\end{bmatrix}
$$

拆开上下两行并将右端 $-J_c^T\lambda$ 移至左侧，引入==局部 QP 子问题的新乘子 $\lambda_{\mathrm{QP}} = \lambda + \Delta\lambda$==：

$$
\begin{aligned}
H_{\mathcal{L}}\Delta z + J_c^T \Delta\lambda &= -\nabla_z J - J_c^T\lambda \\
\implies H_{\mathcal{L}}\Delta z + \nabla_z J + J_c^T(\lambda + \Delta\lambda) &= 0 \\
J_c\Delta z + c(z) &= 0
\end{aligned}
$$

对照前一篇等式 QP 的分块 KKT 方程，令 $U = \Delta z,\; H = H_{\mathcal{L}},\; g = \nabla_z J(z),\; A_e = J_c(z),\; b = -c(z)$，可见该线性系统正是标准等式 QP 的一阶 KKT 条件。当原问题还包含非线性不等式约束 $a(z) \le 0$ 时，对其作一阶线性化 $a(z) + J_a(z)\Delta z \le 0$ 并保留对偶非负与互补松弛，即得一般 SQP 的局部 QP 子问题：

$$
\begin{aligned}
\min_{\Delta z}\; & \frac{1}{2} \Delta z^T H \Delta z + \nabla_z J(z)^T \Delta z \\
\text{s.t.}\; & J_c(z) \Delta z = -c(z), \quad J_a(z) \Delta z \le -a(z)
\end{aligned}
$$

!!! derivation "核心推导结论 1 · Newton-KKT 与 SQP 的严格等价性"
    1. **新乘子吸收旧梯度项**：定义 $\lambda_{\mathrm{QP}} = \lambda + \Delta\lambda$ 后，局部 QP 线性项仅剩目标梯度 $\nabla_z J(z)$，内层求解器返回的乘子直接即为下一轮的新乘子估计。
    2. **不等式推广无障碍**：将线性化不等式 $J_a(z)\Delta z \le -a(z)$ 纳入局部 QP，即可由内层 QP 求解器自动处理非线性不等式的激活集切换。

下图梳理了四块 Newton-KKT 方程如何通过合并新乘子 $\lambda_{\mathrm{QP}}$ 一步变身为标准局部 QP 接口，直接对接第 4 节的工业求解器：

![四块 Newton-KKT 方程经新乘子合并等价转化为局部 QP 子问题的过程示意图](../../assets/figures/sqp_newton_kkt_to_qp.svg)

每轮 SQP 至此转化为标准 QP 子问题，但 2.1 节已经揭示了精确海森 $H_{\mathcal{L}}$ 的两大工程障碍：计算多刚体动力学二阶张量 $\nabla^2 c_i$ 开销极大，且负乘子可能使 $H_{\mathcal{L}}$ 非正定导致内层凸 QP 无界发散。2.3 节给出两类工业级保凸海森近似方案。

### 2.3 海森近似与保凸策略：GN-SQP 与 Damped BFGS

为了在毫秒级控制周期内既省去高昂的约束二阶导数计算、又严格保证每轮局部 QP 凸性，主流轨迹优化框架普遍采用以下两类海森近似替代精确 $H_{\mathcal{L}}$：

**方案一：GN-SQP（高斯–牛顿海森近似）**

针对机器人控制中最常见的加权最小二乘追踪目标 $J(z) = \frac{1}{2} r(z)^T W r(z)$，直接舍去残差与约束的二阶曲率项，以第 1 篇推导的恒半正定矩阵 $H_{\mathrm{GN}} = J_r^T W J_r \succeq 0$ 替代 $H_{\mathcal{L}}$。必须严格区分：==GN 仅替代目标海森阵 $H$，线性化动力学等式 $J_c\Delta z = -c$ 与不等式 $J_a\Delta z \le -a$ 必须原样保留==。

**方案二：Damped BFGS（Powell 阻尼拟牛顿）**

面向一般非最小二乘目标时，利用相邻迭代步差 $s_k = z_{k+1} - z_k$ 与拉格朗日梯度差 $y_k = \nabla_z\mathcal{L}(z_{k+1},\lambda_{k+1}) - \nabla_z\mathcal{L}(z_k,\lambda_{k+1})$ 递推维护对称正定矩阵 $B_k$。在非凸约束导致标准曲率条件 $s_k^T y_k > 0$ 受损（$s_k^T y_k < 0.2\,s_k^T B_k s_k$）时，引入阻尼修正向量 $r_k = \theta_k y_k + (1-\theta_k)B_k s_k$：

$$
\begin{aligned}
\theta_k &= \frac{0.8\,s_k^T B_k s_k}{s_k^T B_k s_k - s_k^T y_k}, \\
B_{k+1} &= B_k - \frac{B_k s_k s_k^T B_k}{s_k^T B_k s_k} + \frac{r_k r_k^T}{s_k^T r_k}
\end{aligned}
$$

该修正==强制维持 $s_k^T r_k = 0.2\,s_k^T B_k s_k > 0$，确保更新后的海森近似 $B_{k+1}$ 始终严格正定==（$0.2$ 与 $0.8 = 1 - 0.2$ 为 Powell 经验阻尼系数；例如当 $s^T B s = 0.2,\; s^T y = -0.14$ 时，$\theta = 0.16 / 0.34 \approx 0.4706$，修正后 $s^T r = 0.04 > 0$）。

海森保凸后，每轮内层 QP 都能稳定输出搜索步长 $\Delta z$。但当非线性程度较强或初值较远时，直接执行满步长 $z + \Delta z$ 仍可能引发发散——2.4 节解决“有约束条件下如何衡量试探步长好坏”的全局化线搜索难题。

### 2.4 全局收敛保障：L1 精确价值函数与线搜索

在无约束优化中，线搜索只需检查目标函数 $J(z+\alpha\Delta z)$ 是否下降；但在非线性约束优化中，单一目标下降判据失效——步长可能降低了代价 $J$ 却显著放大动力学缺陷 $\|c(z)\|$，反之拉回可行流形时 $J$ 又可能暂时升高。为此，需构造一个同步衡量“目标降低”与“约束违背减小”的统一标量评价指标——**L1 精确价值函数（Exact Merit Function）**：

$$
\phi_\nu(z) = J(z) + \nu\|c(z)\|_1
$$

沿 SQP 步长 $\Delta z$ 计算其方向导数（利用线性化约束 $J_c\Delta z = -c$ 可得 $\|c + \alpha J_c\Delta z\|_1 = (1-\alpha)\|c\|_1$）：

$$
D(\phi_\nu; \Delta z) = \nabla J^T \Delta z - \nu\|c\|_1
$$

代入局部 QP 驻点方程 $\nabla J^T\Delta z = -\Delta z^T H \Delta z - \lambda_{\mathrm{QP}}^T J_c\Delta z = -\Delta z^T H\Delta z + \lambda_{\mathrm{QP}}^T c$，再利用 Hölder 对偶范数不等式 $\lambda_{\mathrm{QP}}^T c \le \|\lambda_{\mathrm{QP}}\|_\infty \|c\|_1$，即得方向导数上界：

$$
D(\phi_\nu; \Delta z) \le -\Delta z^T H \Delta z - \bigl(\nu - \|\lambda_{\mathrm{QP}}\|_\infty\bigr)\|c\|_1 < 0
$$

只要罚权重满足 ==$\nu > \|\lambda_{\mathrm{QP}}\|_\infty$== 且 $H \succ 0$，SQP 搜索方向必为 L1 价值函数的严格下降方向，线搜索必然存在可接受步长 $\alpha \in (0, 1]$。但在强弯曲约束流形上，单纯依赖 L1 价值函数可能触发 ==Maratos 效应（接近最优解时误拒本可二次收敛的满步长 $\alpha = 1$）==，工业求解器通常借助二阶可行性修正（SOC）或 Filter 过滤法予以消除。

!!! derivation "核心推导结论 2 · 约束线搜索的罚系数下界"
    1. **精确罚函数优势**：不同于需要令罚参数趋于无穷的二次外罚函数，L1 价值函数在有限阈值 $\nu > \|\lambda_{\mathrm{QP}}\|_\infty$ 下即可保证与原约束问题共享局部极小点。
    2. **工程动态更新**：每轮解出新乘子 $\lambda_{\mathrm{QP}}$ 后，若当前 $\nu$ 不足则上调至 $\max(\nu,\; \|\lambda_{\mathrm{QP}}\|_\infty + \delta_\nu)$，以保证线搜索始终具备下降性。

对照下图可以看到，一旦罚权重 $\nu$ 越过临界阈值 $\|\lambda_{\mathrm{QP}}\|_\infty$，L1 价值函数沿 SQP 步长的初始斜率严格转负，线搜索随即拥有可靠的接受区间：

![L1 精确价值函数方向导数与罚系数阈值线搜索示意图](../../assets/figures/sqp_l1_merit_descent.svg)

至此，SQP 的四级核心机制（轨迹离散化 → Newton-KKT 转局部 QP → 海森保凸近似 → L1 价值函数线搜索）全部闭环。下面通过一道两变量抛物线动力学算例完整手算两轮 GN-SQP，定量验证切线跨步与缺陷修复过程。

## 3. 数值手算验证：抛物线流形两轮 GN-SQP

考察一步最优控制算例，目标为 $J(x_1, u) = \frac{1}{2}(x_1 - 2)^2 + \frac{1}{2}u^2$：

- **线性基线对照**：若动力学为线性约束 $x_1 = u$，代入目标得 $J(u) = u^2 - 2u + 2$，单次 QP 即得唯一精确解 $u^* = 1,\; x_1^* = 1$。
- **非线性实验组**：将约束改为抛物线流形 $c(z) = u^2 - x_1 = 0$，变量 $z = [x_1, u]^T$，雅可比 $J_c = [-1, 2u]$，梯度 $\nabla J = [x_1 - 2, u]^T$。采用 GN-SQP（$H_{\mathrm{GN}} = I_2$），从 $(x_1^{(0)}, u^{(0)}, \lambda^{(0)}) = (1, 1, 0)$ 出发，固定满步长 $\alpha = 1$。

!!! example "手算步骤：第一轮 GN-SQP（从 (1, 1, 0) 出发）"
    - 计算残差与雅可比：$G^{(0)} = [-1,\; 1,\; 0]^T$，$J_c^{(0)} = [-1,\; 2]$。
    - 代入 2.2 节 Newton-KKT 系统（以 $H_{\mathrm{GN}}=I_2$ 替代 $H_{\mathcal{L}}$）列方程组：$\Delta x_1 - \Delta\lambda = 1$，$\Delta u + 2\Delta\lambda = -1$，$-\Delta x_1 + 2\Delta u = 0$。
    - 消元求解：$\Delta x_1 = 2\Delta u$，代入第一式得 $\Delta\lambda = 2\Delta u - 1$，代入第二式得 $5\Delta u = 1$，故 $\Delta u = 0.2,\; \Delta x_1 = 0.4,\; \Delta\lambda = -0.6$。
    - 更新至 $(x_1^{(1)}, u^{(1)}, \lambda^{(1)}) = (1.4,\; 1.2,\; -0.6)$，回代真实残差得 $G^{(1)} = [0,\; -0.24,\; 0.04]^T$。

!!! example "手算步骤：第二轮 GN-SQP（在 (1.4, 1.2, -0.6) 重线性化）"
    - 更新雅可比 $J_c^{(1)} = [-1,\; 2.4]$，仍取保凸近似 $H_{\mathrm{GN}} = I_2$。
    - 列方程组：$\Delta x_1 - \Delta\lambda = 0$，$\Delta u + 2.4\Delta\lambda = 0.24$，$-\Delta x_1 + 2.4\Delta u = -0.04$。
    - 消元求解：$\Delta x_1 = \Delta\lambda = 0.04 + 2.4\Delta u$，代入第二式得 $6.76\Delta u = 0.144 \implies \Delta u \approx 0.021302$，$\Delta x_1 = \Delta\lambda \approx 0.091124$。
    - 更新至 $(1.491124,\; 1.221302,\; -0.508876)$，残差降至 $G^{(2)} \approx [0,\; -0.021680,\; 0.000454]^T$。

值得留意的是，第 2 轮处的精确拉格朗日海森 $H_{\mathcal{L}} = \nabla^2 J + \lambda^{(1)}\nabla^2 c = \operatorname{diag}(1,\; -0.2)$ 在全空间已经出现负特征值（仅在约束切空间 $d = [2.4, 1]^T$ 上约化海森 $d^T H_{\mathcal{L}} d = 5.56 > 0$ 保持凸性）；GN-SQP 用 $H_{\mathrm{GN}} = I_2$ 直接避开了全空间非正定风险。下图将这两轮迭代画在抛物线流形 $x_1 = u^2$ 上：第 1 轮沿切线跨步暂时偏离曲线 $0.04$，第 2 轮重线性化立刻把缺陷压缩两个数量级至 $0.00045$ 并紧贴真值：

![两轮 GN-SQP 在弯曲约束流形 x1 = u^2 上的切线跨步与缺陷修复](../../assets/figures/gn_sqp_manifold_repair.svg)

| 迭代轮次 | $x_1$ | $u$ | $\lambda$ | 非线性缺陷 $u^2 - x_1$ |
|---:|---:|---:|---:|---:|
| 0（初值） | $1.000000$ | $1.000000$ | $0.000000$ | $0.000000$ |
| 1 | $1.400000$ | $1.200000$ | $-0.600000$ | $0.040000$ |
| 2 | $1.491124$ | $1.221302$ | $-0.508876$ | $0.000454$ |
| 收敛正分支 | $1.500000$ | $\sqrt{1.5}\approx 1.224745$ | $-0.500000$ | $0.000000$ |

同步核验 2.4 节的 L1 精确价值函数：第 1 轮乘子 $|\lambda_{\mathrm{QP}}| = 0.6$，取罚系数 $\nu = 1.0 > 0.6$，计算 $\phi_1(z) = J(z) + |u^2 - x_1|$ 得 ==$1.0000 \to 0.9400 \to 0.8757 \to 0.8750$ 严格单调下降==——尽管第 1 轮切线跨步短暂引入了 $0.04$ 的流形缺陷，综合价值函数依然严格下降，确认满步长 $\alpha = 1$ 可安全接受。

## 4. 算法流程与三类轨迹优化路线选型

将前述机制整合为完整迭代闭环，并按离线规划与高频在线 NMPC 的实时性需求进行路线选型（可运行验算脚本见 `code/optimization/test_optimization_solvers.py`）：

```mermaid
flowchart TD
    A["初始轨迹 z^(0) 与乘子 lambda^(0)"] --> B["计算 J, g, 约束 c/a 与雅可比 Jc/Ja"]
    B --> C["构造海森阵 H (精确 H_L / H_GN / Damped BFGS)"]
    C --> D{"KKT 残差与可行违背小于阈值?"}
    D -- "是" --> E["输出收敛轨迹 z*"]
    D -- "否" --> F["调用内层 QP 求解器 (HPIPM/OSQP) 求 dz"]
    F --> G["L1 Merit Function 线搜索或 Filter"]
    G --> H["更新 z <- z + alpha*dz, lambda <- lambda_QP"]
    H --> B
```

| 算法路线 | 海森近似方式 | 动力学可行性 | 硬不等式支持 | 典型机器人框架 |
|---|---|---|---|---|
| 精确海森 SQP | 精确 $H_{\mathcal{L}}$ + 正定修正 | Multiple Shooting 线性化 | 原生强 | 离线轨迹规划 |
| GN-SQP + RTI | 恒半正定 $H_{\mathrm{GN}}$ | 每拍单轮重线性化 + 热启动 | 原生强（HPIPM/OSQP） | OCS2 / acados 在线 NMPC |
| iLQR / SLQ | GN + Riccati 反向传播 | 前向 Rollout 强制可行 | 较弱（需增广拉格朗日） | 软约束高速全身轨迹追踪 |

## 5. 易混概念与工程红线

将 SQP 部署到高频 NMPC 时，最易引发超时或数值发散的四条工程红线如下：

!!! warning "SQP 实时部署四项工程红线"
    - **实时迭代 RTI 每拍只执行 1 轮 SQP**：在 $100\text{--}500\,\mathrm{Hz}$ NMPC 中，==每拍仅运行 1 轮 SQP 即下发首拍控制量 $u_0^*$==，依托上一拍轨迹热启动在时间轴上滚动收敛，切勿在实时回调内死等全收敛。
    - **勿因首轮 $\lambda^{(0)} = 0$ 误判 GN 等同于精确牛顿**：第 3 节算例首轮因初值 $\lambda=0$ 使 $H_{\mathcal{L}} = I_2$，但自第 2 轮（$\lambda=-0.6$）起约束曲率项生效，二者海森立即分道扬镳。
    - **精确 Hessian 必须经过正定化校验**：当乘子导致 $H_{\mathcal{L}}$ 出现负特征值时，直接送入凸 QP 求解器将触发无界发散或数值报错，必须施加特征值截断或对角阻尼修正。
    - **严格区分 $\Delta t$、$\Delta z$ 与 $\alpha$**：物理离散步长、局部 QP 优化增量与线搜索缩放系数分属不同层级，编码与调参时不可混用。

无论是第 2 篇的线性 Convex MPC / WBC，还是本篇每轮 SQP 拆分出的局部子问题，最终全部汇流到同一个核心计算单元——**高速凸 QP 求解器**。接下来两篇（[ADMM 与 OSQP 原理](../4.数值求解器原理与选型/ADMM与OSQP原理.md) 与 [内点法 IPM 与主动集法对比](../4.数值求解器原理与选型/内点法IPM与主动集法对比.md)）将深入剖析三大工业求解器如何在毫秒内求解这些凸 QP。

## 6. 自测题

1. 对比 Single Shooting、Multiple Shooting 与 Direct Collocation 在长时域非线性轨迹优化中的变量规模、稀疏性与收敛稳定性。
2. 从四块 Newton-KKT 方程出发，通过定义 $\lambda_{\mathrm{QP}} = \lambda + \Delta\lambda$ 推导出标准等式 QP 子问题。
3. 为什么在高频 NMPC 中常用 GN-SQP 或 Damped BFGS 替代精确拉格朗日海森 $H_{\mathcal{L}}$？在 GN-SQP 中约束线性化能否省略？
4. 为什么 L1 Merit Function $\phi_\nu(z) = J(z) + \nu\|c(z)\|_1$ 要求罚系数 $\nu > \|\lambda_{\mathrm{QP}}\|_\infty$？

??? info "自测参考解析（点击展开核对）"
    - **第 1 题**：Single Shooting 变量最少但雅可比稠密、链式敏感度随步数指数放大；Multiple Shooting 将节点状态引入决策变量，打断长程敏感度并产生块带状稀疏结构，支持热启动与 $O(N)$ Riccati 求解；Direct Collocation 用多项式配点等式彻底替代数值积分，矩阵最稀疏，适合离线全身复杂约束规划。
    - **第 2 题**：将 Newton-KKT 方程拆成 $H_{\mathcal{L}}\Delta z + J_c^T\Delta\lambda = -\nabla J - J_c^T\lambda$ 与 $J_c\Delta z = -c$；将 $-J_c^T\lambda$ 移到左侧合并为 $J_c^T\lambda_{\mathrm{QP}}$，所得两式正好是 $\min_{\Delta z}\frac{1}{2}\Delta z^T H_{\mathcal{L}}\Delta z + \nabla J^T\Delta z\text{ s.t. } J_c\Delta z = -c$ 的标准 KKT 条件。
    - **第 3 题**：精确 $H_{\mathcal{L}}$ 需要计算昂贵的约束二阶导数张量 $\nabla^2 c_i$，且在负乘子下可能出现负特征值导致内层 QP 非凸无界；$H_{\mathrm{GN}} = J_r^T W J_r$ 与 Powell 阻尼 BFGS 均免二阶导且严格保凸。GN 仅替代目标海森阵，线性化动力学等式 $J_c\Delta z = -c$ 与不等式 $J_a\Delta z \le -a$ 必须原样保留。
    - **第 4 题**：沿 SQP 步长的方向导数满足 $D(\phi_\nu;\Delta z) \le -\Delta z^T H\Delta z - (\nu - \|\lambda_{\mathrm{QP}}\|_\infty)\|c\|_1$；只有 $\nu > \|\lambda_{\mathrm{QP}}\|_\infty$ 才能保证违背项系数严格为负，使线搜索总能找到同时兼顾目标下降与可行性改善的步长。
