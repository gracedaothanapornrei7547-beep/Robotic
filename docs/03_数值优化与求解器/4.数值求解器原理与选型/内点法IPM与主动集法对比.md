# 内点法 IPM、主动集法与求解器选型对比

!!! abstract "本章定位"
    - **本课唯一核心主旨**：围绕**“对比两类二阶高精度凸 QP 求解路线——从可行域内部逼近边界的内点法（IPM / HPIPM）与沿边界工作集行走的主动集法（Active Set / qpOASES）的数学机理与加速结构，并完成第三章三大工业求解器的统一选型收束”**展开。
    - **知识递进链路**：一阶 ADMM 的两类瓶颈与二阶求解器分工（§1）→ 原始–对偶内点法、对称约化与 $O(N)$ Riccati、Mehrotra 预测–校正（§2）→ 主动集工作集增删与 qpOASES 参数同伦热启动（§3）→ 同算例定量对比与全章求解器选型矩阵（§4–§6）。
    - **范围、前置与验算**：聚焦二阶内点法与参数化主动集法的迭代机理、热启动特性与全章横向选型（一阶算子分裂法 ADMM / OSQP 见前序专题）；前置 [标准 QP 与 KKT 条件](../2.凸优化与二次规划/标准QP与KKT条件.md) 与 [ADMM 与 OSQP 原理](ADMM与OSQP原理.md)；下游支撑 [NMPC 与 SQP](../../05_控制理论与算法/7.模型预测控制/NMPC与SQP.md) 与 [全身控制 WBC 与 HQP](../../05_控制理论与算法/8.全身控制WBC/全身控制WBC与HQP.md)；双精度验算脚本 `code/optimization/test_optimization_solvers.py`（`test_ipm_central_path_and_newton`、`test_active_set_kkt`）。

## 1. 求解器分工：为什么 OSQP 之外还需要 IPM 与主动集法

前一篇的一阶 ADMM（OSQP）在定常 Convex MPC 中表现极为出色，但在两类高频运控场景中存在固有局限：**其一是长时域、强耦合且条件数病态的 NMPC / SQP 内层子问题**，一阶法在收尾阶段迭代步数急剧上升，需要二阶**内点法（IPM / HPIPM）**在 $5\text{--}15$ 步内高精度收敛；**其二是中小规模 $1\,\mathrm{kHz}$ 全身控制 WBC**，相邻控制周期内激活的接触约束集合几乎不变，需要**主动集法（Active Set / qpOASES）**依托参数同伦在 $0\text{--}3$ 步内输出机器精度解。

本篇将这两条几何路径完全相反的二阶求解路线拆解清楚：第 2 节剖析从可行域内部沿中心路径逼近边界的 **IPM / HPIPM**，第 3 节剖析直接沿多面体边界行走的 **Active Set / qpOASES**，第 4–5 节将三大求解器放在同一算例下定量对比，并收束为第三章的统一选型矩阵。为与 HPIPM 文献保持一致，全文考察标准凸 QP：$\min_x \frac{1}{2}x^T H x + g^T x\text{ s.t. } Ax = b,\; Cx \le d$（$H \succeq 0$）。

| 符号 | 维度 | 物理意义 | 说明 |
|---|---|---|---|
| $x \in \mathbb{R}^n$ | $n\times 1$ | 原始决策变量 | 如接触力或轨迹修正量 $\Delta z$ |
| $s \in \mathbb{R}^{m_i}$ | $m_i\times 1$ | 不等式松弛变量 | 满足 $Cx + s = d$，强制 $s > 0$ |
| $\lambda, \eta$ | $m_e\times 1,\; m_i\times 1$ | 等式与不等式乘子 | 内点法同步强制 $\eta > 0$ |
| $\mu_{\mathrm{IPM}} > 0$ | 标量 | 中心路径障碍参数 | 衡量平均对偶间隙 $s^T\eta / m_i$（下文不致混淆时简记为 $\mu$） |
| $S, \Lambda$ | $m_i\times m_i$ | 松弛与乘子对角阵 | $S = \operatorname{diag}(s),\; \Lambda = \operatorname{diag}(\eta)$ |
| $\sigma \in [0, 1]$ | 标量 | Mehrotra 中心化参数 | 控制靠拢中心与压低 $\mu$（区别于 OSQP 正则项 $\sigma$） |
| $\mathcal{W}$ | 索引集合 | 主动集候选工作集 | 暂当作等式 $C_{\mathcal{W}}x = d_{\mathcal{W}}$ 求解 |

## 2. 原始–对偶内点法（IPM）与 HPIPM 结构化加速

要像牛顿法一样在 $5\text{--}15$ 步内实现高精度二阶收敛，内点法必须依次解决三个核心问题：**首先用对数障碍函数平滑化互补松弛的非光滑拐点（2.1）；其次把四块非对称牛顿系统精确消元为对称约化系统并解锁 HPIPM 的 $O(N)$ Riccati 递归（2.2）；最后用 Mehrotra 预测–校正策略自适应压低障碍参数并回填二阶交叉项（2.3）**。

### 2.1 对数障碍函数与中心路径

不等式 KKT 条件中的互补松弛 $s_i \eta_i = 0$（$s_i \ge 0,\; \eta_i \ge 0$）在坐标轴原点处存在尖锐的 $90^\circ$ 非光滑折角，无法直接对其施加二阶牛顿法。内点法通过两步完成光滑化重构：

1. 引入**非负松弛变量** $s = d - Cx \ge 0$，将一般线性不等式统一改写为等式 $Cx + s = d$ 与简单非负限制 $s_i \ge 0$。
2. 在目标函数中叠加**对数障碍项** $-\mu_{\mathrm{IPM}}\sum_{i=1}^{m_i}\ln(s_i)$（障碍参数 $\mu_{\mathrm{IPM}} > 0$）。当任意分量 $s_i \to 0^+$ 逼近边界时，障碍项平滑趋于 $+\infty$，迫使迭代点始终留在严格可行内部 $s_i > 0$：

$$
\mathcal{L}_\mu(x, s, \lambda, \eta) = \frac{1}{2}x^T H x + g^T x - \mu_{\mathrm{IPM}}\sum_{i=1}^{m_i}\ln(s_i) + \lambda^T(Ax - b) + \eta^T(Cx + s - d)
$$

对 $s_i$ 求偏导并置零：

$$
\frac{\partial \mathcal{L}_\mu}{\partial s_i} = -\frac{\mu_{\mathrm{IPM}}}{s_i} + \eta_i = 0 \implies s_i \eta_i = \mu_{\mathrm{IPM}}
$$

上述驻点条件严格导出光滑双曲线形式的==中心路径（Central Path）方程 $s \odot \eta = \mu_{\mathrm{IPM}}\mathbf{1}$==，并在 $s_i > 0,\; \mu_{\mathrm{IPM}} > 0$ 时自动维持 $\eta_i = \mu_{\mathrm{IPM}}/s_i > 0$。将其与原始可行及梯度平衡合并，即得处处光滑可微的**扰动 KKT 系统**：

$$
\begin{cases}
Hx + g + A^T\lambda + C^T\eta = 0 \\
Ax - b = 0 \\
Cx + s - d = 0 \\
s \odot \eta - \mu_{\mathrm{IPM}}\mathbf{1} = 0
\end{cases}
$$

随着外层逐步压小障碍参数 $\mu_{\mathrm{IPM}} \to 0^+$，双曲线不断贴近坐标轴，中心路径上的解 $(x(\mu), \lambda(\mu), \eta(\mu), s(\mu))$ 沿严格可行域内部光滑收束至原 QP 的精确 KKT 解。对照下图可以直观看到：原本在原点处尖锐折断的互补松弛直角，被一族平滑双曲线层层圆滑，让牛顿法得以顺畅滑向边界：

![对数障碍函数平滑化互补松弛折角与中心路径逼近示意图](../../assets/figures/ipm_log_barrier_smoothing.svg)

对数障碍使扰动 KKT 系统处处可微，得以施加牛顿法求根；但直接求解 $(x, \lambda, \eta, s)$ 四组变量的联合线性系统维度庞大且非对称。2.2 节通过两步精确块消元将其压缩为对称约化系统，并揭示 HPIPM 实现 $O(N)$ 线性复杂度的代数根源。

### 2.2 从四块 Newton-KKT 到 O(N) 对称约化系统

对联合变量 $w = [x^T, \lambda^T, \eta^T, s^T]^T$ 的扰动 KKT 残差 $G_\mu(w) = 0$ 作一阶线性化。记四块残差分别为 $r_d = Hx + g + A^T\lambda + C^T\eta$、$r_e = Ax - b$、$r_i = Cx + s - d$、$r_c = s \odot \eta - \mu_{\mathrm{IPM}}\mathbf{1}$。对双线性项 $s_i\eta_i$ 取全微分得 $\eta_i\,\Delta s_i + s_i\,\Delta \eta_i$，组成四块非对称牛顿线性系统（其中 $S = \operatorname{diag}(s),\; \Lambda = \operatorname{diag}(\eta)$）：

$$
\begin{bmatrix}
H & A^T & C^T & 0 \\
A & 0 & 0 & 0 \\
C & 0 & 0 & I \\
0 & 0 & S & \Lambda
\end{bmatrix}
\begin{bmatrix}
\Delta x \\
\Delta \lambda \\
\Delta \eta \\
\Delta s
\end{bmatrix}
=
-
\begin{bmatrix}
r_d \\
r_e \\
r_i \\
r_c
\end{bmatrix}
$$

工业求解器不会直接分解该 $n + m_e + 2m_i$ 维非对称矩阵，而是先后由第 3 行解出 $\Delta s$、代入第 4 行解出 $\Delta \eta$，完成两步精确块消元：

$$
\begin{aligned}
\Delta s &= -r_i - C\Delta x \\
\Delta \eta &= S^{-1}\left(-r_c - \Lambda\Delta s\right) = -S^{-1}r_c + S^{-1}\Lambda\left(r_i + C\Delta x\right)
\end{aligned}
$$

将 $\Delta \eta$ 代回第 1 行 $H\Delta x + A^T\Delta\lambda + C^T\Delta\eta = -r_d$，彻底消去全部不等式变量，得到仅含 $(\Delta x, \Delta\lambda)$ 的**对称约化 KKT 系统（Augmented System）**：

$$
\begin{bmatrix}
H + C^T S^{-1}\Lambda C & A^T \\
A & 0
\end{bmatrix}
\begin{bmatrix}
\Delta x \\
\Delta \lambda
\end{bmatrix}
=
-
\begin{bmatrix}
r_d - C^T S^{-1}r_c + C^T S^{-1}\Lambda r_i \\
r_e
\end{bmatrix}
$$

上述对称约化系统直接揭示了内点法与 HPIPM 的两项关键代数特征：

- **每步必须重新分解**：左上角等价海森块 $H_{\mathrm{eff}} = H + C^T S^{-1}\Lambda C$ 中的对角权阵 $S^{-1}\Lambda = \operatorname{diag}(\eta_i / s_i)$ 随当前迭代点 $(s, \eta)$ 剧烈变化（激活处趋于 $+\infty$，未激活处趋于 $0$），==因此 IPM 无法像 ADMM 那样复用一次矩阵分解==。
- **HPIPM 的 $O(N)$ Riccati 加速**：在多阶段最优控制（OCP-QP）中，若每个时间步的箱式或锥约束仅作用于当前拍 $(x_k, u_k)$，则 $C^T S^{-1}\Lambda C$ 严格保持**时间块对角结构**，而等式约束 $A$ 仅为马尔可夫动力学链 $x_{k+1} = A_k x_k + B_k u_k + c_k$。因此，==HPIPM 可在该对称约化系统上直接执行反向/前向 Riccati 递推，将单步消元复杂度由稠密分解的 $O(N^3(n_x+n_u)^3)$ 降至线性复杂度 $O(N(n_x+n_u)^3)$==（内点法负责生成约化方程，Riccati 负责结构化高速消元）。下图完整呈现了四块非对称系统如何经两次消元压缩为时间块对角约化阵，从而打开 Riccati 线性复杂度的通道：

![四块非对称 Newton-KKT 系统消元压缩为时间块对角对称约化系统示意图](../../assets/figures/ipm_block_elimination_riccati.svg)

至此，每轮内点牛顿步已能以 $O(N)$ 复杂度高效求得。实际迭代还剩最后一道瓶颈：每步究竟应把障碍参数 $\mu$ 压低多少，以及如何补回线性化时舍弃的二阶交叉项 $\Delta s \odot \Delta\eta$？2.3 节给出工业求解器标配的 Mehrotra 预测–校正算法。

### 2.3 Mehrotra 预测–校正法（一分解两回代）

朴素路径跟踪法存在两项缺陷：一是难以手工设定每步 $\mu$ 的衰减倍率（衰减过快易触碰正象限边界导致步长锁死，衰减过慢则浪费迭代）；二是 2.2 节对 $s \odot \eta$ 做一阶线性化时丢弃了二阶交叉项 $\Delta s \odot \Delta \eta$，导致搜索方向偏离弯曲的中心路径。现代工业内点法（HPIPM、IPOPT、Clarabel）普遍采用 **Mehrotra 预测–校正策略**同步解决这两项问题，且通过复用同一份矩阵分解做两次回代，以极小额外开销将总迭代步数减半：

**第 1 步：预测步（Affine-Scaling Step）**

激进地令目标 $\mu_{\mathrm{target}} = 0$（即 $r_c^{\mathrm{aff}} = s \odot \eta$），求解一次约化线性系统得到纯仿射方向 $(\Delta x_{\mathrm{aff}}, \Delta \lambda_{\mathrm{aff}}, \Delta \eta_{\mathrm{aff}}, \Delta s_{\mathrm{aff}})$，并计算保持非负的最大步长：

$$
\alpha_{\mathrm{aff}} = \min\!\left(1,\; \min_{\Delta s_{\mathrm{aff},i} < 0}\frac{-s_i}{\Delta s_{\mathrm{aff},i}},\; \min_{\Delta \eta_{\mathrm{aff},i} < 0}\frac{-\eta_i}{\Delta \eta_{\mathrm{aff},i}}\right)
$$

**第 2 步：自适应中心化参数 $\sigma$**

计算沿仿射步推进后的剩余对偶间隙 $\mu_{\mathrm{aff}} = \frac{1}{m_i}(s + \alpha_{\mathrm{aff}}\Delta s_{\mathrm{aff}})^T(\eta + \alpha_{\mathrm{aff}}\Delta \eta_{\mathrm{aff}})$，对照当前平均对偶间隙 $\mu = s^T\eta / m_i$，按经验立方律确定中心化权重：

$$
\sigma = \left(\frac{\mu_{\mathrm{aff}}}{\mu}\right)^3
$$

==当纯仿射步大幅压低对偶间隙（$\mu_{\mathrm{aff}} \ll \mu$）时，$\sigma \approx 0$ 优先推进收敛；若很快受边界阻挡（$\mu_{\mathrm{aff}} \approx \mu$），则 $\sigma \approx 1$ 优先将迭代点拉回中心路径==。

**第 3 步：校正步（Centering + Second-Order Corrector）**

完整展开 $(s + \Delta s)\odot(\eta + \Delta \eta) = \sigma\mu\mathbf{1}$ 时，一阶线性化遗漏了二阶交叉项 $\Delta s \odot \Delta \eta$。Mehrotra 利用预测步结果 $\Delta s_{\mathrm{aff}} \odot \Delta \eta_{\mathrm{aff}}$ 近似该二阶项并回填至右端：

$$
r_c^{\mathrm{pc}} = s \odot \eta + \Delta s_{\mathrm{aff}} \odot \Delta \eta_{\mathrm{aff}} - \sigma\mu\mathbf{1}
$$

==直接复用第 1 步已完成的矩阵分解再执行一次低成本回代==，即得最终搜索方向 $(\Delta x, \Delta \lambda, \Delta \eta, \Delta s)$，最后按分数缩步准则（Fraction-to-the-Boundary，常用 $\tau \in [0.99, 0.995]$）严格维持正性：

$$
\alpha_{\max} = \min\!\left(1,\; \tau \min_{\Delta s_i < 0}\frac{-s_i}{\Delta s_i},\; \tau \min_{\Delta \eta_i < 0}\frac{-\eta_i}{\Delta \eta_i}\right)
$$

!!! derivation "核心推导结论 1 · Mehrotra-HPIPM 的双层加速结构"
    1. **代数层（Mehrotra）**：一次分解、两次回代，同步完成自适应压低 $\mu$ 与二阶交叉项修正，使总迭代步数稳定在 $5\text{--}15$ 步。
    2. **结构层（Riccati）**：针对时间链式 OCP-QP，利用对称约化阵的时间块对角结构将每步消元降至 $O(N)$。

内点法凭借二阶收敛与 $O(N)$ Riccati 成为长时域 NMPC-SQP 的绝对主力；但在中小规模（$<200$ 约束）$1\,\mathrm{kHz}$ WBC 场景中，IPM 每步重分解且只能渐近贴边，难以充分利用“相邻两拍激活约束集合几乎不变”的强先验。第 3 节转向几何思路完全相反的第二条二阶路线——**主动集法（Active Set）与 qpOASES**。

## 3. 主动集法（Active Set）与 qpOASES 同伦热启动

本节先讲清主动集法如何通过维护候选工作集将不等式 QP 退化为等式 KKT 求解（3.1），再剖析 qpOASES 如何用参数化同伦追踪跳过传统 Phase-I，在高频 WBC 中实现近乎零切换的热启动（3.2）。

### 3.1 工作集机制与约束增删法则

**主动集法（Active Set Method）**基于 KKT 互补松弛的离散组合结构：在最优解处，每条不等式要么激活（等价于等式），要么未激活（等价于不存在）。算法维护当前猜测激活的不等式索引集合——**工作集（Working Set）** $\mathcal{W}$，将其暂视作等式 $C_{\mathcal{W}}x = d_{\mathcal{W}}$ 沿多面体边界棱边迭代，并求解第 2 篇的标准等式 KKT 系统：

$$
\begin{bmatrix} H & A^T & C_{\mathcal{W}}^T \\ A & 0 & 0 \\ C_{\mathcal{W}} & 0 & 0 \end{bmatrix}
\begin{bmatrix} x_{\mathrm{cand}} \\ \lambda \\ \eta_{\mathcal{W}} \end{bmatrix}
=
\begin{bmatrix} -g \\ b \\ d_{\mathcal{W}} \end{bmatrix}
$$

迭代围绕==“越界即加入（Add）、负乘子即移出（Drop）、全部 $\eta_{\mathcal{W}} \ge 0$ 且无越界即得机器精度全局最优解”==的核心法则展开：

- **加入约束（Add / Blocking Constraint）**：记移动方向 $p = x_{\mathrm{cand}} - x^k$。若 $x_{\mathrm{cand}}$ 越过某些未激活约束 $j \notin \mathcal{W}$（$c_j^T x_{\mathrm{cand}} > d_j$），计算最大可行步长 $\alpha = \min_{j \notin \mathcal{W},\; c_j^T p > 0} \frac{d_j - c_j^T x^k}{c_j^T p}$，推进至 $x^{k+1} = x^k + \alpha p$ 并将最先触碰的阻挡约束 $j^*$ **加入** $\mathcal{W}$。
- **移出约束（Drop）**：若满步到达当前子空间最优点（所有 $j \notin \mathcal{W}$ 均可行），检查全部工作集乘子 $\eta_{\mathcal{W}}$。若存在 $\eta_k < 0$（释放该约束可进一步降低目标值），将负值最显著的 $k^*$ **移出** $\mathcal{W}$ 并重算；若全部 $\eta_{\mathcal{W}} \ge 0$，全部 KKT 条件精确满足，算法终止。

当多条约束在同一点退化重合时，朴素增删可能诱发反复进出的死循环（Cycling）；工业实现通过 **Bland 最小索引法则**或词典序微小扰动（Lexicographic Perturbation）严格避免循环。

### 3.2 qpOASES 参数化同伦热启动（Online Active Set）

在 $1\,\mathrm{kHz}$ WBC 或高频 MPC 中，相邻控制周期内物理状态连续演进，QP 的线性项与约束边界仅发生小幅漂移（$(g_0, b_0, d_0) \to (g_1, b_1, d_1)$）。若直接把上一拍最优解 $x_0^*$ 送入传统主动集法，一旦新边界略微收紧，$x_0^*$ 便不再原始可行，算法被迫重启耗时的 Phase-I 搜索可行起点，大幅削弱热启动收益。

为彻底跳过 Phase-I 并将上一拍最优解平滑过渡至本拍，**qpOASES** 提出了**参数化有效集同伦法（Parametric Active Set / Homotopy）**：在已知上一拍最优解与工作集 $\mathcal{W}_0$ 的基础上，引入标量参数 $\tau \in [0, 1]$ 构造从旧问题连续变形至新问题的线性同伦路径：

$$
\begin{aligned}
g(\tau) &= g_0 + \tau(g_1 - g_0), \\
b(\tau) &= b_0 + \tau(b_1 - b_0), \\
d(\tau) &= d_0 + \tau(d_1 - d_0)
\end{aligned}
$$

在工作集 $\mathcal{W}$ 保持不变的区间内，由等式 KKT 线性方程可知，最优解 $x^*(\tau)$ 与乘子 $\eta^*(\tau)$ 均是关于 $\tau$ 的**精确线性函数**。算法沿 $\tau: 0 \to 1$ 连续推进，解析算出下一条未激活约束被触碰或下一条激活乘子归零的精确临界点 $\tau_{\mathrm{crit}}$，在该点对工作集执行一次增删（配合低秩 Cholesky / TQ 矩阵更新）后继续向 $\tau = 1$ 滑动。==当相邻两拍接触状态不变（$\mathcal{W}_1 = \mathcal{W}_0$）时，$\tau$ 一步直达 $1$，0 次工作集切换即可输出机器精度解==。下图直观展示了最优解沿同伦参数 $\tau$ 分段线性推进、仅在临界折点处切换工作集的追踪路径：

![qpOASES 参数化同伦热启动沿 tau 分段线性追踪示意图](../../assets/figures/active_set_homotopy.svg)

至此，内点法（从内部光滑逼近）与主动集法（沿边界精确切换）的完整原理均已厘清。第 4 节将它们放在与前篇 ADMM 完全相同的标量 QP 上展开定量手算对比，把几何路径与收敛速度差异落到精确小数位上。

## 4. 数值手算对比：同一标量 QP 上的 IPM、Mehrotra 与 Active Set

沿用前序标量问题 $\min_x \frac{1}{2}(x-3)^2\text{ s.t. } x \le 2$（真值 $x^* = 2,\; s^* = 0,\; \eta^* = 1$），依次对比普通牛顿路径跟踪、Mehrotra 预测–校正与主动集判号三种计算行为。

### 4.1 算例 A：IPM 解析中心路径与两轮分数牛顿步

由 $s = 2 - x$ 与 $\eta = 3 - x$ 代入 $s\eta = \mu_{\mathrm{IPM}}$，展开得一元二次方程 $x^2 - 5x + (6 - \mu_{\mathrm{IPM}}) = 0$；舍去违背 $x \le 2$ 的大根后，得正松弛分支解析轨迹 $x(\mu_{\mathrm{IPM}}) = \frac{5 - \sqrt{1 + 4\mu_{\mathrm{IPM}}}}{2}$：

| 障碍参数 $\mu_{\mathrm{IPM}}$ | $x(\mu)$ | 松弛 $s = 2 - x$ | 乘子 $\eta = 3 - x$ | 乘积 $s\eta$ |
|---:|---:|---:|---:|---:|
| $2.0000$ | $1.00$ | $1.00$ | $2.00$ | $2.0000$ |
| $0.7500$ | $1.50$ | $0.50$ | $1.50$ | $0.7500$ |
| $0.1100$ | $1.90$ | $0.10$ | $1.10$ | $0.1100$ |
| $0.0101$ | $1.99$ | $0.01$ | $1.01$ | $0.0101$ |
| $\to 0^+$ | $2.00$ | $0.00$ | $1.00$ | $0.0000$ |

!!! example "手算步骤：固定目标 mu = 0.75 的两轮精确分数 Newton"
    设起点 $w^{(0)} = [x, \eta, s]^T = [1, 2, 1]^T$，残差 $G_{0.75} = [x-3+\eta,\; x+s-2,\; s\eta - 0.75]^T$。由前两行线性化 $\Delta x + \Delta\eta = 0$ 与 $\Delta x + \Delta s = 0$ 立即得 $\Delta\eta = \Delta s = -\Delta x$。
    - **第 1 轮**：$G^{(0)} = [0, 0, 1.25]^T$，第三行 $-(1+2)\Delta x = -5/4 \implies \Delta x^{(0)} = 5/12$，更新为 $w^{(1)} = [17/12,\; 19/12,\; 7/12]^T \approx [1.4167,\; 1.5833,\; 0.5833]^T$，互补残差为 $(7/12)(19/12) - 3/4 = 133/144 - 108/144 = 25/144 \approx 0.1736$。
    - **第 2 轮**：第三行 $-(7/12 + 19/12)\Delta x = -\frac{13}{6}\Delta x = -25/144 \implies \Delta x^{(1)} = 25/312 \approx 0.0801$，更新为 $w^{(2)} = [467/312,\; 469/312,\; 157/312]^T \approx [1.4968,\; 1.5032,\; 0.5032]^T$，互补残差二次骤降至 $(\Delta x^{(1)})^2 = (25/312)^2 \approx 0.00642$。

### 4.2 算例 B：同一起点的 Mehrotra 预测–校正步

同样从 $w^{(0)} = [1, 2, 1]^T$（当前 $\mu = s\eta = 2.0$）出发，改用 Mehrotra 预测–校正步直接向真值 $(2, 1, 0)$ 推进：

!!! example "手算步骤：Mehrotra 一步将对偶间隙从 2.0 压至 0.23"
    - **预测步（$\mu_{\mathrm{target}} = 0$）**：第三行 $-(1+2)\Delta x_{\mathrm{aff}} = -2 \implies \Delta x_{\mathrm{aff}} = \frac{2}{3} \approx 0.6667$，$\Delta \eta_{\mathrm{aff}} = \Delta s_{\mathrm{aff}} = -\frac{2}{3}$。满步后 $\eta + \Delta\eta_{\mathrm{aff}} = \frac{4}{3} > 0,\; s + \Delta s_{\mathrm{aff}} = \frac{1}{3} > 0$，故 $\alpha_{\mathrm{aff}} = 1.0$。
    - **自适应中心化参数**：$\mu_{\mathrm{aff}} = \frac{4}{3}\times\frac{1}{3} = \frac{4}{9} \approx 0.4444$，于是 $\sigma = (\mu_{\mathrm{aff}}/\mu)^3 = (2/9)^3 \approx 0.010974$。
    - **校正步（复用同一雅可比阵）**：二阶交叉项 $\Delta s_{\mathrm{aff}}\Delta\eta_{\mathrm{aff}} = \frac{4}{9}$，右端第三分量改为 $-(s\eta + \Delta s_{\mathrm{aff}}\Delta\eta_{\mathrm{aff}} - \sigma\mu) = -(2 + 0.4444 - 0.02195) = -2.4225$，由 $-(1+2)\Delta x = -2.4225$ 解得 $\Delta x = 2.4225/3 = 0.8075$，$\Delta \eta = \Delta s = -0.8075$。
    - **更新结果**：满步 $\alpha = 1.0$ 保持严格正性，==一步即达 $w^{(1)} = [1.8075,\; 1.1925,\; 0.1925]^T$，将对偶间隙从 $2.0$ 压至 $0.2296$==，显著深于固定目标 $\mu = 0.75$ 的两轮普通牛顿步。

将算例 A 的两轮普通牛顿步与算例 B 的单步 Mehrotra 预测–校正叠画在同一条中心路径上（见下图），一步逼近真值的加速度差异一目了然：

![IPM 中心路径上普通牛顿两步与 Mehrotra 一步预测校正对比](../../assets/figures/ipm_central_path_mehrotra.svg)

### 4.3 算例 C：Active Set 正反工作集猜想判号

在同一目标 $\min_x \frac{1}{2}(x-3)^2$（即 $H=1,\; g=-3$）下附加下界 $x \ge 0$（标准型 $-x \le 0$），按 3.1 节的等式 KKT 系统分别检验正反两类工作集猜想：

!!! example "手算步骤：工作集 KKT 联立求解与乘子判号"
    - **正确猜想（激活上界 $x \le 2$，$C_{\mathcal{W}} = 1,\; d_{\mathcal{W}} = 2$）**：由等式 KKT 方程 $x + \eta_{\mathrm{up}} = 3$ 与 $x = 2$ 联立，直接解得 $x = 2,\; \eta_{\mathrm{up}} = +1 \ge 0$。同时满足原始可行（$0 \le 2 \le 2$）与对偶可行，立即确认全局最优解。
    - **错误猜想（激活下界 $-x \le 0$，$C_{\mathcal{W}} = -1,\; d_{\mathcal{W}} = 0$）**：由等式 KKT 方程 $x - \eta_{\mathrm{low}} = 3$ 与 $-x = 0$ 联立，直接解得 $x = 0,\; \eta_{\mathrm{low}} = -3 < 0$。负乘子表明释放下界可立即降低目标值，主动集法据此将其移出工作集并重新搜索。

三组手算定量展示了三大求解器的几何本质差异——一阶 ADMM 依赖低成本交替投影渐近逼近、二阶 IPM（Mehrotra）在可行域内部大步压低对偶间隙、主动集法沿边界直接验证工作集乘子正负。第 5 节据此将第三章全部凸 QP 求解路线收束为统一工程选型矩阵。

## 5. 全章总收束：求解器架构与工程选型矩阵

将第三章全部凸 QP 求解路线收束到统一决策框架——工程落地时直接按问题规模、病态程度、精度要求与热启动特性进行选型（可运行验算脚本见 `code/optimization/test_optimization_solvers.py`）：

```mermaid
flowchart TD
    A["求解凸 QP"] --> B["ADMM / OSQP"]
    A --> C["IPM / HPIPM"]
    A --> D["Active Set / qpOASES"]
    B --> B1["变量分裂 + clip 投影<br/>单步极快，中等精度"]
    C --> C1["对数障碍 + Mehrotra + 中心路径<br/>时间块结构 O(N) Riccati"]
    D --> D1["猜测激活等式工作集<br/>极高精度，参数同伦热启动快"]
```

| 求解器 | 数学核心 | 典型复杂度 / 迭代特点 | 热启动效果 | 精度与病态鲁棒性 | 运控主流搭配 |
|---|---|---|---|---|---|
| **OSQP** | ADMM 算子分裂 + Ruiz 缩放 | 分解 1 次；迭代 $20\text{--}100$ 步（一阶） | 极优 | 中等精度（$10^{-3}\text{--}10^{-5}$），高病态尾速慢 | 定常/半定常 Convex MPC（如 MIT Cheetah 3） |
| **HPIPM** | 原始–对偶 IPM + Mehrotra + Riccati | 每步 $O(N)$ 重分解；$5\text{--}15$ 步（二阶） | 较弱（需居中初值） | 极高（$10^{-8}+$），抗长时域病态极强 | OCS2 / acados 中 NMPC-SQP 内层 OCP-QP |
| **qpOASES** | 参数化有效集（同伦追踪） | 低秩更新；有效集稳定时 $0\text{--}5$ 步 | 极优（同伦） | 机器精度（$10^{-12}+$），超大规模最坏步数指数级 | 中小规模 Weighted WBC / HQP（$< 200$ 约束） |
| **ProxQP** | 近端增广拉格朗日（Proximal ALM） | 稀疏/稠密分解；兼顾半正定 $H$ | 极优 | 高精度（$10^{-6}\text{--}10^{-9}$），对病态较 ADMM 更稳 | 新一代人形/四足 WBC 与全身任务优先级求解 |

最后，将三大求解器在同一道标量 QP 上的收敛曲线叠放对照（见下图），一阶交替投影的渐近收敛、内点法沿内部的二阶跃降与主动集法在边界上的精确落点构成了第三章最凝练的视觉总结：

![同一标量 QP 上 ADMM、IPM 与主动集法三大求解器收敛路径对比](../../assets/figures/qp_solvers_path_compare.svg)

## 6. 易混概念与工程红线

二阶求解器虽然精度高、收敛快，但在实机调试中必须严守以下四条红线：

!!! warning "二阶求解器四项工程红线"
    - **障碍参数 $\mu_{\mathrm{IPM}}$ 不是联立未知量**：在 Newton-KKT 方程中，==$\mu_{\mathrm{IPM}}$ 是外层指定的常数目标==，联立未知量仅为 $[x, \lambda, \eta, s]$。
    - **不能仅凭贴边剔除工作集约束**：即使 $x=0$ 紧贴边界，只有当对偶乘子严格为负（$\eta_k < 0$）时才能移出工作集；盲目剔除退化约束将诱发循环振荡（Cycling）。
    - **“内点法”并非每步均严格原始可行**：实际工业采用的不可行原始–对偶内点法（如 HPIPM 核心）允许等式与不等式残差从非零同步压向零，强制保持严格正性的仅是 $(s>0, \eta>0)$。
    - **热启动并非无条件加速 IPM**：直接将上一拍紧贴边界的最优解（$s_i \approx 0$）作为内点法初值，反而会把迭代困在非中心角落引发步长锁死；IPM 热启动须先将松弛量推回中心或采用专门的居中初始化策略。

至此，第三章完成了从**无约束非线性最小二乘（GN / LM）**、**有约束凸优化与 KKT 对偶理论（标准 QP）**、**非线性轨迹优化（NLP / SQP）**到**三类工业级 QP 求解器（ADMM-OSQP / IPM-HPIPM / Active Set-qpOASES）**的完整体系构建；后续第五章的 [Convex MPC](../../05_控制理论与算法/7.模型预测控制/Convex_MPC.md)、[NMPC 与 SQP](../../05_控制理论与算法/7.模型预测控制/NMPC与SQP.md) 与 [全身控制 WBC 与 HQP](../../05_控制理论与算法/8.全身控制WBC/全身控制WBC与HQP.md) 将直接以本章的建模范式与求解器接口作为在线计算基础。

## 7. 自测题

1. 从四块 Newton-KKT 系统出发，写出消去 $(\Delta s, \Delta\eta)$ 得到对称约化左上块 $H + C^T S^{-1}\Lambda C$ 的两步代数过程。
2. Mehrotra 预测–校正法为何只增加很少的计算量就能大幅加速 IPM 收敛？其二阶修正项 $\Delta s_{\mathrm{aff}}\odot \Delta\eta_{\mathrm{aff}}$ 从何而来？
3. HPIPM 中内点法与 Riccati 递推各自扮演什么角色？为什么它能做到 $O(N)$ 复杂度？
4. 为什么 qpOASES 在高频 WBC 中常在 $0\text{--}3$ 步内完成求解，却很少用于直接求解长时域大规模 NMPC？

??? info "自测参考解析（点击展开核对）"
    - **第 1 题**：由第 3 行 $C\Delta x + \Delta s = -r_i$ 解得 $\Delta s = -r_i - C\Delta x$；代入第 4 行 $S\Delta\eta + \Lambda\Delta s = -r_c$ 得 $\Delta\eta = -S^{-1}r_c + S^{-1}\Lambda(r_i + C\Delta x)$；再代回第 1 行 $H\Delta x + A^T\Delta\lambda + C^T\Delta\eta = -r_d$，合并 $\Delta x$ 系数即得 $H + C^T S^{-1}\Lambda C$。
    - **第 2 题**：预测步与校正步共享完全相同的系数矩阵，只需做一次矩阵分解、两次低成本回代；修正项来自展开 $(s+\Delta s)\odot(\eta+\Delta\eta) = s\odot\eta + S\Delta\eta + \Lambda\Delta s + \Delta s\odot\Delta\eta$ 时被线性化忽略的二阶交叉乘积，用仿射预测步 $\Delta s_{\mathrm{aff}}\odot\Delta\eta_{\mathrm{aff}}$ 近似回填即可贴合弯曲中心路径。
    - **第 3 题**：内点法是外层优化机制，负责压小 $\mu$ 并生成每步约化 Newton-KKT 方程；Riccati 递推是底层线性消元器，利用每拍代价与 $C^T S^{-1}\Lambda C$ 的时间块对角结构以及链式动力学等式，在 $O(N)$ 内完成精确求解。
    - **第 4 题**：WBC 变量与约束少且相邻两拍接触有效集高度稳定，qpOASES 沿参数同伦路径往往无需或仅需极少次工作集增删即可完成求解；而在长时域 NMPC 中约束成百上千且稠密耦合，有效集切换次数剧增且缺乏时间链 $O(N)$ 稀疏利用，性能远逊于 HPIPM。
