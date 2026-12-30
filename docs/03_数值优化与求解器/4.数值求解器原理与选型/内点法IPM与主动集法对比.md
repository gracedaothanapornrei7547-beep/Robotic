# 内点法 IPM、主动集法与求解器选型对比

!!! abstract "本篇定位"
    - **核心问题**：当一阶 ADMM（OSQP）在长时域耦合或高精度需求下尾速停滞时，原始–对偶内点法（HPIPM）与参数化主动集法（qpOASES）如何沿着截然相反的几何路径求解，又为何同一份热启动数据对两者的效果完全相反？（文中频率与轮数均为场景设定或经验值，须在目标硬件实测。）
    - **前置基础**：[标准 QP 与 KKT 条件](../2.凸优化与二次规划/标准QP与KKT条件.md)、[ADMM 变量分裂与 OSQP 原理](ADMM与OSQP原理.md)。
    - **下游去向**：直接服务于 [NMPC 与 SQP](../../05_控制理论与算法/7.模型预测控制/NMPC与SQP.md) 的内层 OCP-QP 消元，以及 [全身控制 WBC 与 HQP](../../05_控制理论与算法/8.全身控制WBC/全身控制WBC与HQP.md) 的高频力矩分配。
    - **验证脚本**：`code/optimization/test_optimization_solvers.py`（`test_ipm_central_path_and_newton`、`test_active_set_kkt`）。

上一篇的 OSQP 有个明确的取舍：结构定常、精度中等时它很便宜；可一旦时域拉长、耦合变强，或者精度要求压得很低，一阶尾速就开始拖后腿——残差降得越来越慢，周期预算先耗尽。另一类场景正相反：问题不大，相邻两拍又几乎一样，要的是把激活集认准、把解算准。

二阶求解器围绕「如何处理不等式互补松弛的折角」分化为两条几何路线。**内点法（IPM / HPIPM）** 用对数障碍把尖角抹圆，从严格可行域内部滑向边界。**主动集法（Active Set / qpOASES）** 直接把激活不等式当作等式，在边界顶点之间跳。这一篇讲清两条路各自的代价，以及为什么同一份热启动数据对它们效果相反。

统一采用 HPIPM 文献的标准凸 QP 记号：$\min_x \frac{1}{2}x^T H x + g^T x\ \text{s.t.}\ Ax = b,\; Cx \le d$（$H \succeq 0$ 对称半正定）。先列出全文符号：

| 符号 | 维度 | 物理与代数含义 |
|---|---|---|
| $x$ | $n\times 1$ | 原始决策变量（接触力、广义加速度或轨迹修正量） |
| $s$ | $m_i\times 1$ | 不等式松弛变量，满足 $Cx + s = d$ |
| $\lambda,\ \eta$ | $m_e\times 1,\ m_i\times 1$ | 等式乘子与不等式乘子 |
| $\mu>0$ | 标量 | 障碍参数；迭代中常用平均互补量 $s^T\eta / m_i$ 度量（仅当原始与对偶均可行时它才等于对偶间隙） |
| $S,\ \Lambda$ | $m_i\times m_i$ | 对角阵 $\operatorname{diag}(s)$ 与 $\operatorname{diag}(\eta)$ |
| $\sigma \in [0, 1]$ | 标量 | Mehrotra 中心化参数（与 OSQP 近端正则 $\sigma$ 无关） |
| $\mathcal{W}$ | 索引集合 | 当前工作集，暂当作等式 $C_{\mathcal{W}}x = d_{\mathcal{W}}$ 处理 |

以下推导默认满足凸性（$H\succeq0$）、最优解存在、存在严格满足不等式的内点（否则中心路径无从谈起）、线性无关约束规范（LICQ）及严格互补性（最优点处每条不等式恰有 $s_i$ 与 $\eta_i$ 之一为零）。这些条件不满足时算法未必立刻失败，但下面的收敛叙述要打折。

## 1. 原始–对偶内点法（IPM）与 HPIPM 结构化加速 {: .derivation-heading }

### 1.1 对数障碍平滑与中心路径

不等式 KKT 中的互补松弛条件 $s_i \eta_i = 0$（$s_i \ge 0,\ \eta_i \ge 0$）在坐标轴原点形成了一条不可微的直角折线，直接阻碍了二阶牛顿法的应用。内点法分两步光滑化：先引入非负松弛变量将不等式改写为等式 $Cx + s = d$；再在目标函数里叠加对数障碍惩罚 $-\mu\sum_{i=1}^{m_i}\ln(s_i)$。一旦任意松弛分量 $s_i\to0^+$ 贴近边界，对数项飙升至 $+\infty$，迫使迭代点留在严格内部 $s_i > 0$。写拉格朗日函数：

$$
\begin{aligned}
\mathcal{L}_\mu(x, s, \lambda, \eta)
&= \frac{1}{2}x^T H x + g^T x - \mu\sum_{i=1}^{m_i}\ln(s_i) \\
&\quad + \lambda^T(Ax - b) + \eta^T(Cx + s - d).
\end{aligned}
$$

对 $s_i$ 求偏导并置零，得 $-\mu/s_i + \eta_i = 0$，即<span class="ekf-key">中心路径（Central Path）方程</span> $s_i\eta_i=\mu$。只要 $s_i>0,\ \mu>0$，乘子自动满足 $\eta_i=\mu/s_i>0$。连同梯度平衡与原始等式约束，得到处处光滑可微的扰动 KKT 系统：

$$
\begin{cases}
Hx + g + A^T\lambda + C^T\eta = 0 \\
Ax - b = 0 \\
Cx + s - d = 0 \\
s \odot \eta - \mu\mathbf{1} = 0
\end{cases}
\tag{1}
$$

随着外层逐步压小 $\mu \to 0^+$，式 (1) 的解在第一象限内部沿着一条光滑双曲线收束至原 QP 的直角 KKT 顶点（图 1）。

![对数障碍平滑互补松弛折角](../../assets/figures/ipm_as_barrier.svg)

*图 1　互补条件 $s\eta=0$ 的直角折角（红线）与 $\mu=2.00,\ 0.75,\ 0.11$ 对应的三条光滑中心路径双曲线（黑点对应 §3 表 1）。*

### 1.2 从四块 Newton-KKT 消元到 Riccati 线性复杂度

记式 (1) 的四块残差为 $r_d = Hx + g + A^T\lambda + C^T\eta$、$r_e = Ax - b$、$r_i = Cx + s - d$、$r_c = s \odot \eta - \mu\mathbf{1}$。对双线性项 $s_i\eta_i$ 取全微分 $\eta_i\Delta s_i+s_i\Delta\eta_i$（矩阵形式 $\Lambda\Delta s+S\Delta\eta$），写出完整的 $n+m_e+2m_i$ 维非对称牛顿线性方程：

$$
\begin{bmatrix}
H & A^T & C^T & 0 \\
A & 0 & 0 & 0 \\
C & 0 & 0 & I \\
0 & 0 & S & \Lambda
\end{bmatrix}
\begin{bmatrix}
\Delta x \\ \Delta \lambda \\ \Delta \eta \\ \Delta s
\end{bmatrix}
=
-
\begin{bmatrix}
r_d \\ r_e \\ r_i \\ r_c
\end{bmatrix}.
$$

直接分解这个庞大的非对称矩阵代价高昂。通过两步精准的代数消元（先后从第 3 行解出 $\Delta s$、代入第 4 行解出 $\Delta \eta$）：

$$
\begin{aligned}
\Delta s &= -r_i - C\Delta x, \\
S\Delta\eta &= -r_c - \Lambda\Delta s = -r_c + \Lambda r_i + \Lambda C\Delta x, \\
\Delta \eta &= -S^{-1}r_c + S^{-1}\Lambda\left(r_i + C\Delta x\right).
\end{aligned}
$$

**注意 $S^{-1}$ 的存在要求每一步严格维持 $s_i > 0$**（一旦某条约束彻底触界，$S$ 即奇异崩溃）。将 $\Delta\eta$ 代回第 1 行 $H\Delta x + A^T\Delta\lambda + C^T\Delta\eta = -r_d$，便压缩成只包含 $(\Delta x,\Delta\lambda)$ 的<span class="ekf-key">对称约化系统</span>：

$$
\begin{aligned}
&\begin{bmatrix}
H + C^T S^{-1}\Lambda C & A^T \\
A & 0
\end{bmatrix}
\begin{bmatrix}
\Delta x \\ \Delta \lambda
\end{bmatrix} \\
&\quad =
-
\begin{bmatrix}
r_d - C^T S^{-1}r_c + C^T S^{-1}\Lambda r_i \\
r_e
\end{bmatrix}.
\end{aligned}
\tag{2}
$$

式 (2) 暴露出 IPM 与 OSQP 的根本算力差异，也说明了 HPIPM 为何适合长时域 MPC：

1. **为什么 IPM 每步必须重新分解？** 左上角矩阵里的对角缩放阵 $S^{-1}\Lambda = \operatorname{diag}(\eta_i/s_i)$ 剧烈依赖于当前迭代点——接近激活处 $\eta_i/s_i \to +\infty$，未激活处 $\eta_i/s_i \to 0$。矩阵每轮都在变，因此不能像 ADMM 那样复用单次分解。
2. **为什么 HPIPM 能以 $O(N)$ 线性复杂度处理长时域 OCP？** 在预测时域 $N$ 的最优控制 QP（OCP-QP）中，第 $k$ 拍约束 $C_k x_k + D_k u_k \le d_k$ 仅作用于当拍变量，使得 $C^T S^{-1}\Lambda C$ 天然保持漂亮的**时间块对角结构**；而等式约束 $Ax=b$ 本质上是马尔可夫动力学链 $x_{k+1} = A_k x_k + B_k u_k + c_k$（块双对角）。于是 HPIPM 直接在式 (2) 上执行前向–后向 **Riccati 递推**（配合 BLASFEO 硬件级小矩阵乘法加速），将单步矩阵消元复杂度从稠密求解的 $O(N^3(n_x+n_u)^3)$ 剧降至 $O(N(n_x+n_u)^3)$！==内点法负责生成约化方程并处理不等式，Riccati 递推负责利用时间链式稀疏性加速消元==；但一旦出现跨越多拍的全局耦合约束（破坏块对角），线性复杂度随即退化（图 2）。

![四块系统消元为对称约化系统](../../assets/figures/ipm_as_elimination.svg)

*图 2　四块非对称牛顿系统经两步精确消元压缩为对称约化系统式 (2)；当问题具时间链式结构时，HPIPM 通过 Riccati 递推实现 $O(N)$ 线性复杂度消元。*

#### Riccati 递推方程：式 (2) 在 OCP 链式结构下的逐拍消元

把式 (2) 按预测时域逐拍展开。先说清变量口径：下面 $x_k\in\mathbb{R}^{n_x}$、$u_k\in\mathbb{R}^{n_u}$ 指本轮牛顿方向的逐拍分量（增量），动力学等式写成 $x_{k+1}=A_kx_k+B_ku_k+b_k$（$k=0,\dots,N-1$），其中常数项 $b_k$ 吸收当前迭代点的动力学残差，初始增量 $x_0$ 由初始状态约束给定（当前点已满足初始约束时 $x_0=0$）。把它读成原始轨迹本身会错位一层。当拍不等式经式 (2) 的对角缩放 $S^{-1}\Lambda$ 折入后，每轮内点迭代要解的都是一个等式约束 QP，其逐拍二次代价可写为 $\frac12\begin{bmatrix}u_k\\x_k\end{bmatrix}^T\begin{bmatrix}R_k&M_k\\M_k^T&Q_k\end{bmatrix}\begin{bmatrix}u_k\\x_k\end{bmatrix}+r_k^Tu_k+q_k^Tx_k$，终端代价为 $\frac12x_N^TQ_Nx_N+q_N^Tx_N$。这里 $(Q_k,R_k,M_k,q_k,r_k)$（$M_k$ 为控制–状态交叉项，与松弛对角阵 $S$ 无关） 已包含障碍折入项，随每轮迭代的 $S^{-1}\Lambda$ 变化，因此下面的递推每轮内点迭代都要重跑一遍——$O(N)$ 是单轮消元的复杂度，不是整个求解的总复杂度。

设从第 $k$ 拍起的最优剩余代价（值函数）为二次型 $V_k(x_k)=\frac12x_k^TP_kx_k+p_k^Tx_k+\text{const}$。由终端条件 $P_N=Q_N$、$p_N=q_N$ 出发，逆时间逐拍消去 $u_k$：先组装控制块的约化海森与梯度

$$
\begin{aligned}
H_{uu,k}&=R_k+B_k^TP_{k+1}B_k,\\
H_{ux,k}&=M_k+B_k^TP_{k+1}A_k,\\
h_{u,k}&=r_k+B_k^T\big(p_{k+1}+P_{k+1}b_k\big),\\
h_{x,k}&=q_k+A_k^T\big(p_{k+1}+P_{k+1}b_k\big),
\end{aligned}
$$

对 $u_k$ 求驻点得仿射反馈律 $u_k=-H_{uu,k}^{-1}\big(H_{ux,k}x_k+h_{u,k}\big)=K_kx_k+\kappa_k$（增益 $K_k=-H_{uu,k}^{-1}H_{ux,k}$、前馈 $\kappa_k=-H_{uu,k}^{-1}h_{u,k}$），回代即得 Riccati 递推

$$
\begin{aligned}
P_k&=Q_k+A_k^TP_{k+1}A_k-H_{ux,k}^TH_{uu,k}^{-1}H_{ux,k},\\
p_k&=h_{x,k}-H_{ux,k}^TH_{uu,k}^{-1}h_{u,k}.
\end{aligned}
$$

逆向递推至 $k=0$ 后，再由给定的 $x_0$ 正向滚动 $u_k=K_kx_k+\kappa_k$、$x_{k+1}=A_kx_k+B_ku_k+b_k$（常数项与上文同一 $b_k$）即得本轮牛顿方向的全部逐拍分量。每拍只涉及 $(n_x+n_u)$ 量级小矩阵的乘法与一次 $n_u\times n_u$ 分解，总量为 $O\big(N(n_x+n_u)^3\big)$，与时域长度 $N$ 成线性关系，这正是 HPIPM 相对稠密消元 $O\big(N^3(n_x+n_u)^3\big)$ 的来源。递推成立的前提是每拍 $H_{uu,k}$ 正定（仅可逆不够：不定则驻点不是极小、Cholesky 分解也会失败；工程实现中以正则化保证正定，$H$ 仅半正定时纯递推可能在某拍失效），且不等式只耦合当拍变量——跨拍全局约束（例如全时域总能量上限）会破坏逐拍可分性，$O(N)$ 随之失效，须另行处理（如把全局约束单独消元或改用一般稀疏求解）。qpOASES 不走这条路线：它面对的是无时间链结构的中小规模稠密 QP，靠式 (5) 的参数同伦与低秩更新摊薄成本，两者的加速来源不可互相替代。

### 1.3 Mehrotra 预测–校正：一次分解，两次回代

如果每轮机械按固定倍率压低 $\mu$，要么因 $\mu$ 降得太快而提前撞壁锁死步长，要么迭代轮数倍增；同时一阶线性化舍弃的二阶交叉项 $\Delta s \odot \Delta\eta$ 也会让步长偏离弯曲的中心路径。工业内点法的标配 **Mehrotra 预测–校正（Predictor–Corrector）** 在复用同一份矩阵分解的前提下，用“两次回代”同时搞定这两件事（图 3）：

![Mehrotra 预测校正闭环](../../assets/figures/ipm_as_mehrotra.svg)

*图 3　Mehrotra 单轮闭环：预测步探测可行余量并定价 $\sigma$，校正步复用分解回填二阶项 $\Delta s_{\mathrm{aff}}\odot\Delta\eta_{\mathrm{aff}}$，最后经分数缩步维持严格正性。*

**步骤 1｜仿射预测步（Predictor）**：激进地把目标障碍置零（$r_c^{\mathrm{aff}} = s \odot \eta$），求解一次式 (2) 获得仿射方向 $(\Delta x_{\mathrm{aff}},\Delta\lambda_{\mathrm{aff}},\Delta\eta_{\mathrm{aff}},\Delta s_{\mathrm{aff}})$，并计算沿该方向保持非负性的最大步长（下面用原始与对偶共用一个步长的简化写法；许多实现对 $s$ 与 $\eta$ 分别取步长 $\alpha_{\mathrm{pri}}$、$\alpha_{\mathrm{dual}}$ 再算 $\mu_{\mathrm{aff}}$，结论同理，抄代码时以所用实现为准）：

$$
\alpha_{\mathrm{aff}} = \min\!\left(1,\; \min_{\Delta s_{\mathrm{aff},i} < 0}\frac{-s_i}{\Delta s_{\mathrm{aff},i}},\; \min_{\Delta \eta_{\mathrm{aff},i} < 0}\frac{-\eta_i}{\Delta \eta_{\mathrm{aff},i}}\right).
$$

**步骤 2｜自适应中心化参数 $\sigma$**：计算仿射步能够达到的剩余平均间隙 $\mu_{\mathrm{aff}} = \frac{1}{m_i}(s + \alpha_{\mathrm{aff}}\Delta s_{\mathrm{aff}})^T(\eta + \alpha_{\mathrm{aff}}\Delta \eta_{\mathrm{aff}})$，对照当前间隙 $\mu = s^T\eta/m_i$，按经验立方律确定中心化权重 $\sigma = (\mu_{\mathrm{aff}}/\mu)^3$。若仿射步畅通无阻（$\mu_{\mathrm{aff}}\ll\mu$），则 $\sigma\approx0$，全力压低对偶间隙；若迅速撞墙（$\mu_{\mathrm{aff}}\approx\mu$），则 $\sigma\approx1$，先把迭代点拉回可行域中心再图前进。

**步骤 3｜二阶校正步（Corrector）与分数缩步**：展开 $(s + \Delta s)\odot(\eta + \Delta \eta) = \sigma\mu\mathbf{1}$，利用预测步结果近似被线性化忽略的二阶交叉项 $\Delta s\odot\Delta\eta$，修改右端项：

$$
r_c^{\mathrm{pc}} = s \odot \eta + \Delta s_{\mathrm{aff}} \odot \Delta \eta_{\mathrm{aff}} - \sigma\mu\mathbf{1}.
\tag{3}
$$

**无需重新分解式 (2) 的系数矩阵**，仅更换右端向量再回代一次即可获得校正后的搜索方向！最后按分数缩步准则留出安全裕量（$\tau$ 接近 1 的常数是通用内点法的常见取法，HPIPM 等实现会随 $\mu$ 自适应调整，不必照抄某个数值），严防 $s_i$ 或 $\eta_i$ 提前触零导致下轮消元失效：

$$
\alpha_{\max} = \min\!\left(1,\; \tau \min_{\Delta s_i < 0}\frac{-s_i}{\Delta s_i},\; \tau \min_{\Delta \eta_i < 0}\frac{-\eta_i}{\Delta \eta_i}\right).
$$

## 2. 主动集法（Active Set）与 qpOASES 参数同伦热启动 {: .derivation-heading }

### 2.1 工作集增删法则：把不等式退化为等式 KKT

与内点法在内部“渐近贴边”完全相反，主动集法直接利用互补松弛的离散组合本质：在最优解处，每一条不等式要么彻底激活（相当于等式），要么彻底松弛（相当于不存在）。算法维护一个当前猜测激活的索引集合——<span class="ekf-key">工作集（Working Set） $\mathcal{W}$</span>，将其暂视作等式 $C_{\mathcal{W}}x = d_{\mathcal{W}}$，求解标准等式 KKT 线性系统：

$$
\begin{bmatrix} H & A^T & C_{\mathcal{W}}^T \\ A & 0 & 0 \\ C_{\mathcal{W}} & 0 & 0 \end{bmatrix}
\begin{bmatrix} x_{\mathrm{cand}} \\ \lambda \\ \eta_{\mathcal{W}} \end{bmatrix}
=
\begin{bmatrix} -g \\ b \\ d_{\mathcal{W}} \end{bmatrix}.
\tag{4}
$$

这套增删法则有两个前提，先说清：当前点 $x^k$ 须原始可行（否则「阻塞步长」无从定义，须先做 Phase-I 或用同伦路径绕开），且式 (4) 的 KKT 系统须非奇异（$H$ 在等式与工作集约束的零空间上正定、工作集行线性无关；$H$ 仅半正定又秩亏时需正则化）。每轮迭代按两条法则增删 $\mathcal{W}$（图 4）：

- **越界阻塞则加入**：记搜索方向 $p = x_{\mathrm{cand}} - x^k$。若候选点越过了当前不在工作集内的某条约束 $j \notin \mathcal{W}$，则按最大可行步长 $\alpha = \min\!\left(1,\ \min_{j \notin \mathcal{W},\ c_j^T p > 0} \frac{d_j - c_j^T x^k}{c_j^T p}\right)$ 推至 $x^{k+1} = x^k + \alpha p$，并将最先挡路的约束 $j^*$ 纳入 $\mathcal{W}$。
- **乘子为负则移出**：若满步 $\alpha=1$ 无阻挡到达候选点，检查所有工作集乘子 $\eta_{\mathcal{W}}$。若存在 $\eta_k < 0$，说明该边界正在“拉住”而非“推住”最优解，释放它能进一步降低代价，于是将其中一条（通常取乘子最负者）从 $\mathcal{W}$ 中剔除——一次只移一条，多条同时移出会失去下降方向的保证；若所有 $\eta_{\mathcal{W}}\ge0$，全部 KKT 条件精确成立，**零间隙停机**！

![工作集增删分支](../../assets/figures/ipm_as_active_set.svg)

*图 4　工作集增删决策流：越界拦截加入阻塞约束（左支），满步可行后检查乘子符号，存在负乘子则移出（右支），全非负即精确最优。*

主动集法猜对工作集时一击命中，但猜错时最坏情况下工作集切换次数可能呈指数级增长（无多项式时间复杂度保障）；此外退化顶点处多条约束重合时，朴素增删可能发生循环震荡，工业代码需引入 Bland 最小索引规则或词典序微小扰动。

### 2.2 参数化同伦热启动：相邻拍越像，优势越大

以高频全身控制（WBC）为场景：相邻两个周期之间构型与接触状态变化很小，QP 参数只是连续微小漂移 $(g_0, b_0, d_0) \to (g_1, b_1, d_1)$（频率与漂移量级都是场景设定，实际以你的系统为准）。如果像传统主动集法那样直接拿旧解当起点，一旦新边界稍微收紧，旧解就变成“原始不可行”，被迫耗费大量算力重跑 Phase-I 寻找可行起点，热启动优势荡然无存。

**qpOASES** 提出的<span class="ekf-key">参数化同伦（Parametric Active-Set）</span>彻底改写了这一局面。它引入标量同伦参数 $\tau \in [0, 1]$，构造从上一拍已解问题线性过渡到当前拍新问题的连续路径：

$$
\begin{aligned}
g(\tau) &= g_0 + \tau(g_1 - g_0),\\
b(\tau) &= b_0 + \tau(b_1 - b_0),\\
d(\tau) &= d_0 + \tau(d_1 - d_0).
\end{aligned}
\tag{5}
$$

==只要工作集 $\mathcal{W}$ 不变，式 (4) 左侧的系数矩阵完全恒定，右端项随 $\tau$ 线性变化，因此最优解 $x^*(\tau)$ 与对偶乘子 $\eta^*(\tau)$ 都是 $\tau$ 的精确分段线性函数==！算法沿着 $\tau: 0 \to 1$ 推进，解析算出下一个触发约束越界或乘子归零的临界点 $\tau_{\mathrm{crit}}$，仅在该处执行一次低秩分解更新（Cholesky / nullspace 更新），便继续沿下一段线性轨迹滑动（图 5）。

![参数同伦分段线性追踪](../../assets/figures/ipm_as_homotopy.svg)

*图 5　qpOASES 参数同伦路径追踪（横轴为同伦参数 $\tau\in[0,1]$）：工作集不变区间内解随 $\tau$ 严格线性滑动，仅在临界点切换一次工作集。*

这一机制深刻解释了**为什么同一套“热启动”思路在 `qpOASES`（相邻拍相似的中小问题）与 `HPIPM`（长时域 MPC）上效果截然相反**：

- **为什么 qpOASES 在这类场景热启动占便宜？** 若相邻拍的接触状态与激活集不变（$\mathcal{W}_1 = \mathcal{W}_0$），同伦路径上没有临界点，$\tau$ 一步直达 $1$，0 次工作集切换即可给出新解（精度由分解与容差决定，不预设「机器精度」），跳过 Phase-I。激活集一旦频繁变化，这个便宜就迅速缩水。但注意式 (5) 假设左侧矩阵 $(H,A,C)$ 不变（若进入高速运动或 NMPC 中 $H,A,C$ 随工作点大变，qpOASES 必须先做矩阵重映射或退回重算）。
- **为什么长时域 MPC 中 `HPIPM` 不怕冷启动、反而忌讳朴素边界热启动？** 长时域 MPC 规模大，相邻两拍的激活约束可能跨越多个未来时间步批量变更，主动集切换次数随之膨胀；而把上一拍紧贴边界的最优解（某些 $s_i\approx0,\ \eta_i\gg0$）直接喂给内点法作热启动初值，会让 `HPIPM` 落入非中心角落——一方面 $S^{-1}\Lambda$ 极端病态，另一方面分数缩步准则会立刻把最大步长 $\alpha_{\max}$ 锁死在 $0$ 附近。因此 **HPIPM 通常采用适度居中的初始化（或把松弛初值向内抬升）配合 Riccati 递推，靠二阶收敛在较少轮数内压低对偶间隙**；带中心化保障的热启动策略也有人用，但朴素地把边界旧解原样喂入是明确的坑。轮数方面，文献与工程经验中常见约 8–15 轮的说法，属经验值：本章未做同机基准，实际轮数与耗时随规模、条件数与容差变化，须以目标硬件上的最坏耗时实测为准。

## 3. 数值手算对比：同一标量 QP 上的 IPM、Mehrotra 与主动集

继续使用前两篇的标量算例 $\min_x \frac{1}{2}(x-3)^2\ \text{s.t.}\ x \le 2$（真解 $x^* = 2,\ s^* = 0,\ \eta^* = 1$，满足严格互补），将三组手算结果并置对照（对应 `code/optimization/test_optimization_solvers.py` 的 `test_ipm_central_path_and_newton` 与 `test_active_set_kkt`）。

### 3.1 算例 A：中心路径解析解与两轮普通牛顿步

将 $s = 2 - x$ 与驻点条件 $\eta = 3 - x$ 代入中心路径方程 $s\eta = \mu$，整理得 $x^2 - 5x + (6 - \mu) = 0$。舍去违背 $x\le2$ 的大根，得解析中心路径 $x(\mu) = \frac{5 - \sqrt{1 + 4\mu}}{2}$。表 1 列出了五个典型 $\mu$ 值处的坐标，对应图 1 上的三个黑点。

*表 1　中心路径解析点（每行严格满足 $s\eta=\mu$）。*

| $\mu$ | $x(\mu)$ | $s = 2 - x$ | $\eta = 3 - x$ | $s\eta$ |
|---:|---:|---:|---:|---:|
| $2.0000$ | $1.00$ | $1.00$ | $2.00$ | $2.0000$ |
| $0.7500$ | $1.50$ | $0.50$ | $1.50$ | $0.7500$ |
| $0.1100$ | $1.90$ | $0.10$ | $1.10$ | $0.1100$ |
| $0.0101$ | $1.99$ | $0.01$ | $1.01$ | $0.0101$ |
| $\to 0^+$ | $2.00$ | $0.00$ | $1.00$ | $0.0000$ |

固定目标 $\mu = 0.75$，从起点 $w^{(0)} = [x, \eta, s]^T = [1, 2, 1]^T$ 走两轮普通牛顿步：线性化残差 $G_{0.75}=[x-3+\eta,\ x+s-2,\ s\eta-0.75]^T$ 给出 $\Delta\eta=\Delta s=-\Delta x$。
- **第 1 轮**：$G^{(0)}=[0,0,1.25]^T$，由 $-(1+2)\Delta x=-5/4$ 得 $\Delta x=5/12$，更新为 $[17/12,\,19/12,\,7/12]^T\approx[1.4167,\,1.5833,\,0.5833]^T$，互补残差 $(7/12)(19/12)-3/4=25/144\approx0.1736$。
- **第 2 轮**：由 $-\frac{13}{6}\Delta x=-25/144$ 得 $\Delta x=25/312\approx0.0801$，更新为 $[467/312,\,469/312,\,157/312]^T\approx[1.4968,\,1.5032,\,0.5032]^T$，互补残差平方级压缩至 $(25/312)^2\approx0.00642$。

### 3.2 算例 B：同一起点的 Mehrotra 一步跨越

同样从 $w^{(0)} = [1, 2, 1]^T$（当前 $\mu = 2.0$）出发，改走 Mehrotra 预测–校正：
- **预测步**令目标为零：$-3\Delta x_{\mathrm{aff}}=-2\implies \Delta x_{\mathrm{aff}}=2/3,\ \Delta\eta_{\mathrm{aff}}=\Delta s_{\mathrm{aff}}=-2/3$，满步后仍全正（$\alpha_{\mathrm{aff}}=1.0$），算得 $\mu_{\mathrm{aff}}=\frac{4}{3}\times\frac{1}{3}=0.4444$，中心化参数 $\sigma=(2/9)^3\approx0.010974$。
- **校正步**按式 (3) 回填交叉项 $\Delta s_{\mathrm{aff}}\Delta\eta_{\mathrm{aff}}=4/9$，右端第三分量为 $-(2+0.4444-0.02195)=-2.4225$，解得 $\Delta x=0.8075$（经检查 $1/0.8075\approx1.24>1$，满步安全不触界）。

仅用**一步（1 次分解 + 2 次回代）**，迭代点便跨至 $[1.8075,\ 1.1925,\ 0.1925]^T$，平均互补量从 $2.0$ 降至 $0.2296$。与普通牛顿两步后的 $0.7564$ 对比时要注意口径：后者瞄准的是固定目标 $\mu=0.75$，本就不会压到更低；这个对比说明的是 Mehrotra 能自适应地把目标压低并补回二阶项，而不是「牛顿法本身慢」（图 6）。

![普通牛顿两步与 Mehrotra 一步对比](../../assets/figures/ipm_as_scalar_compare.svg)

*图 6　标量 QP 迭代对比：所有点沿可行直线 $\eta=s+1$ 向原点方向逼近，Mehrotra 一步的落点显著超越两轮固定 $\mu$ 牛顿步。*

### 3.3 算例 C：主动集工作集猜想判号

同目标（$H=1,\ g=-3$）增加下界 $x\ge0$（标准型 $-x\le0$），调用式 (4)：
- **猜激活上界 $x\le2$**：$x+\eta_{\mathrm{up}}=3$ 与 $x=2$ 给出 $\eta_{\mathrm{up}}=+1\ge0$，原始与对偶可行同时满足，精确命中真解；
- **误猜激活下界 $-x\le0$**：$x-\eta_{\mathrm{low}}=3$ 与 $x=0$ 给出 $\eta_{\mathrm{low}}=-3<0$，负乘子立刻发出警报，指示移出下界并切换工作集。

## 4. 全章收束：工业求解器选型矩阵

第三章的四类核心解法（GN/LM、ADMM、IPM、Active Set）在实机工程中并不互相取代，而是依据**问题规模、精度诉求、矩阵稀疏结构与相邻拍相似性**各司其职（图 7、表 2）。

![求解器选型三问](../../assets/figures/ipm_as_selection.svg)

*图 7　求解器选型三问：定常中等精度优先 OSQP，长时域链式 OCP 优先 HPIPM，中小规模激活集稳定优先 qpOASES；定型前须在真实工况下压测最坏尾延迟。*

*表 2　第三章工业级 QP 求解器选型矩阵（典型收敛阶与步数须以实机工况的最坏耗时分布为准）。*

| 求解器 | 数学内核 | 矩阵分解与复杂度特性 | 热启动行为 | 精度与病态鲁棒性 | 主流运控搭配 |
|---|---|---|---|---|---|
| **OSQP** | ADMM 变量分裂 + Ruiz 缩放 | 准定 KKT 初始化分解 1 次；每轮仅回代 + 截断 | 可复用因子、支持热启动 | 中等精度（默认容差 $10^{-3}$ 量级），高病态尾速慢 | 定常/半定常 Convex MPC |
| **HPIPM** | 原始–对偶 IPM + Mehrotra + Riccati | 每轮重分解但总轮数通常较少（约 8–15 步为经验值，待实测）；OCP 单轮消元复杂度 $O(N)$ | 忌边界紧贴初值（须居中） | 高精度（由容差决定）；长时域链式结构是其主场 | NMPC-SQP（acados）内层 OCP-QP |
| **qpOASES** | 参数化主动集（同伦追踪） | 低秩更新；有效集不变时 0 次切换 | 占便宜（同伦直达 $\tau=1$） | 高精度（由容差决定）；大规模最坏切换次数无保障 | 中小规模、相邻拍相似的 WBC / HQP |
| **ProxQP** | 近端增广拉格朗日 | 稀疏/稠密分解 | 支持热启动（效果待实测） | 定位为高精度；与 ADMM 的相对表现须同机对比 | WBC 任务分配（候选） |

（注：ProxQP 列入表 2 仅供架构选型时知道有这个选项，其算法推导未在本章展开，表中关于它的判断未经本章验证，定型前须查其文献并同机实测。）

## 5. 工程红线

!!! warning "二阶 QP 求解器部署的四项硬性红线"
    - **障碍参数 $\mu$ 是外层调度量，不是待求未知数**：式 (1) 中只有 $(x,\lambda,\eta,s)$ 是线性化求解变量；误把 $\mu$ 塞入联立未知量会导致求解崩溃。
    - **贴边不等于可以移出工作集**：即使当前约束激活紧贴边界，也必须等待乘子严格为负（$\eta_k<0$）才可移出；在退化角点盲目剔除约束会触发增删死循环。
    - **不可行内点法不要求每步原始可行**：工业原始–对偶 IPM 允许等式与不等式残差在迭代初期非零，并在迭代中同步压向零，唯一严格死守的是 $s>0,\ \eta>0$；切勿误以为步中违背等式就是出错。
    - **严禁把同一份边界热启动盲目喂给 IPM 与主动集**：紧贴边界的旧最优解对 `qpOASES` 是完美的同伦起跑线，却会让 `HPIPM` 陷在非中心角落、步长被锁死在零附近；向内点法热启动务必先将松弛量与乘子向中心路径抬升。

至此，第三章完成了从无约束非线性最小二乘（GN/LM）、标准凸 QP 与 KKT 条件（含 SOCP 权衡）、非线性规划与 SQP 离散化到三类工业求解器（OSQP / HPIPM / qpOASES）的完整链路构建，直接支撑第五章 [Convex MPC](../../05_控制理论与算法/7.模型预测控制/Convex_MPC.md)、[NMPC 与 SQP](../../05_控制理论与算法/7.模型预测控制/NMPC与SQP.md) 与 [全身控制 WBC 与 HQP](../../05_控制理论与算法/8.全身控制WBC/全身控制WBC与HQP.md) 的实时优化内核。

## 6. 参考资料

- Nocedal, J. & Wright, S. J. *Numerical Optimization*, 2nd ed. Springer, 2006.（原始–对偶内点法、Mehrotra 预测–校正与主动集法，第 16、14 章）
- Boyd, S. & Vandenberghe, L. *Convex Optimization*. Cambridge University Press, 2004.（对数障碍函数与中心路径，第 11 章）
- Frison, G. & Diehl, M. "HPIPM: a high-performance quadratic programming framework for model predictive control." *IFAC-PapersOnLine*, 2020.（OCP-QP 与 Riccati 结构化消元）
- Ferreau, H. J., Kirches, C., Potschka, A., Bock, H. G. & Diehl, M. "qpOASES: a parametric active-set algorithm for quadratic programming." *Mathematical Programming Computation*, 2014.（参数化同伦热启动）
- Bambade, A., El-Kazdadi, S., Taylor, S. & Carpentier, J. "PROX-QP: Yet another Quadratic Programming Solver for Robotics and beyond." *RSS*, 2022.
