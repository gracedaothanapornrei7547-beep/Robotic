# 高斯–牛顿与 Levenberg–Marquardt 非线性最小二乘

!!! abstract "本章定位"
    - **本课唯一核心主旨**：围绕**“如何把无约束非线性最小二乘从会振荡、会过冲、二阶导昂贵的朴素迭代，逐层构建为 Ceres / g2o 级别的自适应 LM + 鲁棒核求解器”**展开，全篇所有小节均服务于这一条演进主线。
    - **知识递进链路**：梯度下降的病态锯齿（§1.1）→ 精确牛顿的二阶曲率与新瓶颈（§1.2）→ 线搜索与信赖域步长约束（§1.3）→ 利用残差平方和结构的 Gauss-Newton 近似（§2）→ 解决秩亏、过冲与外点的 LM 阻尼与鲁棒核 IRLS（§3）→ 手算验证与工程落地选型（§4–§6）。
    - **范围、前置与验算**：聚焦无约束光滑目标与加权非线性最小二乘（硬约束优化见后续 QP 与 SQP 专题）；前置 [矩阵求导与泰勒展开](../../01_数学基础/2.微积分与矩阵求导/矩阵求导与泰勒展开.md) 与 [最小二乘与估计同源性](../../01_数学基础/5.概率统计与随机过程/最小二乘与估计同源性.md)；下游支撑 [IMU 预积分与因子图联合优化](../../04_感知与状态估计/3.优化式状态估计/IMU预积分与因子图联合优化.md)；双精度验算脚本 `code/optimization/test_optimization_solvers.py`（`test_gn_vs_exact_newton_and_lm`）。

## 1. 无约束优化基础：从梯度下降到牛顿法

在激光 SLAM 点云配准、视觉重投影平差与机械臂数值逆运动学（IK）中，核心数学问题高度统一：**在 $1\text{--}2\,\mathrm{ms}$ 内求出一组状态参数 $z \in \mathbb{R}^n$，使非线性测量误差代价 $J(z)$ 达到最小**。由于观测模型非线性，无法一步写出解析闭式解，只能从初值 $z_0$ 出发逐轮迭代。本节先厘清无约束优化最基础的两代方法为何在机器人任务中失效，并给出通用的全局化步长控制框架，为第 2 节引出 Gauss-Newton 奠定完整动机。

### 1.1 最速梯度下降与病态锯齿瓶颈

面对无约束最小化 $\min_{z\in\mathbb{R}^n} J(z)$，最直接的构造思路是仅利用一阶局部信息：对目标作一阶泰勒展开 $J(z+\Delta z) \approx J(z) + g^T\Delta z$（其中梯度 $g = \nabla J(z)$）。由 Cauchy-Schwarz 不等式可知，单位步长下使一阶项下降最快的方向为负梯度 $d = -g$，迭代格式为 $z_{k+1} = z_k - \alpha_k g_k$。

梯度下降在机器人任务中的核心失效机理源于**多量纲病态曲率**：状态向量通常混杂米级平移、弧度级姿态或不同刚度轴的关节角，使目标等高线被拉伸为高偏心率椭球。为量化该几何畸变，定义海森矩阵 $H = \nabla^2 J$ 的**条件数（Condition Number）** $\kappa = \lambda_{\max}/\lambda_{\min}$。

考察病态二次型 $J(x) = \frac{1}{2}x^T H x$（$\kappa \gg 1$）。若每步沿负梯度做精确线搜索 $\phi(\alpha) = J(x_k - \alpha g_k)$，一阶极值条件 $\phi'(\alpha_k) = -\nabla J(x_{k+1})^T g_k = 0$ 给出最优步长 $\alpha_k = \frac{g_k^T g_k}{g_k^T H g_k}$，同时也迫使==相邻两步的梯度严格正交（$g_{k+1}^T g_k = 0$）==。迭代点只能在狭长谷壁两侧反复折返，最坏单步能量收缩率被卡在：

$$
J(x^{(k+1)}) \le \left(\frac{\kappa - 1}{\kappa + 1}\right)^2 J(x^{(k)})
$$

当 $\kappa = 10^3$ 时，单步衰减系数高达 $0.996$，需上千次迭代才能下降一个数量级，完全无法满足高频状态估计与控制的实时节拍。

!!! example "手算算例：条件数 κ = 10 狭长山谷上的锯齿振荡"
    取 $J(x) = \frac{1}{2}(10x_1^2 + x_2^2)$（$\kappa = 10$），初值 $x^{(0)} = [1.0,\; 10.0]^T$，$J(x^{(0)}) = 55.0$。
    - 梯度 $g_0 = [10x_1, x_2]^T = [10, 10]^T$，精确线搜索步长 $\alpha_0 = \frac{10^2+10^2}{10(10^2)+1(10^2)} = \frac{200}{1100} \approx 0.1818$，落点 $x^{(1)} = x^{(0)} - \alpha_0 g_0 = [-0.8182,\; 8.1818]^T$，$J(x^{(1)}) = 36.8182$。
    - 后续步长恒为 $0.1818$，第一分量 $x_1$ 符号反复正负翻转，每步能量精确按 $\left(\frac{10-1}{10+1}\right)^2 = \frac{81}{121} \approx 0.6694$ 衰减（前 5 步：$55.00 \to 36.82 \to 24.65 \to 16.50 \to 11.04 \to 7.39$）。

既然一阶导数因丢失方向曲率差异而陷入锯齿振荡，要消除坐标量纲与病态条件数的影响，就必须把二阶曲率信息引入搜索方向——这正是精确牛顿法的出发点。

### 1.2 精确牛顿法及其二阶导与非正定难题

为了同时刻画目标函数在各个主轴方向上的弯曲程度，将 $J(z)$ 在当前点展开至二阶泰勒近似：

$$
J(z + p) \approx J(z) + g^T p + \frac{1}{2} p^T H p
$$

其中 $H = \nabla^2 J(z)$ 为精确海森矩阵。直接令该局部二次模型的梯度 $\nabla_p \bigl(g^T p + \frac{1}{2}p^T H p\bigr) = 0$，即得**精确牛顿方程**：

$$
H p = -g
$$

当 $H \succ 0$ 且初值足够接近局部极小点时，牛顿法具备==局部二次收敛（每轮有效数字约翻倍）且对线性坐标缩放完全不变==——对照下图即可直观看到：在 1.1 节 $\kappa = 10$ 的狭长山谷上，梯度下降在谷壁间反复折返，而引入曲率后的精确牛顿一步便从 $(1, 10)$ 直达谷底 $(0, 0)$。

![病态二次型上梯度下降锯齿振荡与精确牛顿一步收敛对比](../../assets/figures/gd_zigzag_vs_newton.svg)

但在真实机器人非线性估计中，纯牛顿法很快暴露出两项结构性瓶颈：

- **非局部区域步长过冲**：远离极小点时，局部抛物面与真实非线性曲面偏差显著，直接迈出满步长 $z + p$ 反而可能越过谷底、导致真实代价不降反升。
- **精确海森昂贵且可能非正定**：组装完整二阶导数张量的开销极高；更致命的是，远离极小点时 $H$ 可能出现负特征值，此时 $g^T p = -g^T H^{-1} g$ 不再保证为负，搜索方向甚至会被推向鞍点或极大值点。

围绕“高速且稳健地收敛”这一核心目标，接下来逐一击破这两道障碍：1.3 节先为步长加上安全护栏，防止非线性区过冲；第 2 节再利用最小二乘结构，彻底绕开昂贵且危险的精确二阶海森。

### 1.3 步长控制机制：线搜索（Armijo / Wolfe）与信赖域

针对“局部二次模型仅在当前点邻域内有效、满步长易过冲”的问题，数值优化建立了两类互补的**全局化策略（Globalization）**，其核心作用都是确保算法从任意较远初值出发仍能稳定单调下降。

**路线一：线搜索（Line Search）——先定方向，再缩步长**

在已求得严格下降方向 $p$（满足 $g^T p < 0$）的前提下，从满步长 $\alpha = 1$ 开始按比例回溯折半缩放 $\alpha \in (0,1]$，令 $z^+ = z + \alpha p$，直至实际代价下降量达到一阶线性预期下降量的固定比例，即满足 **Armijo 充分下降条件**（工程常用 $c_1 = 10^{-4}$）：

$$
J(z + \alpha p) \le J(z) + c_1 \alpha\, g^T p
$$

若配合 BFGS 等拟牛顿法使用，还需叠加 **Wolfe 曲率条件** $\nabla J(z+\alpha p)^T p \ge c_2 g^T p$（$c_1 < c_2 < 1$，常用 $c_2 = 0.9$），要求新落点处的方向导数绝对值足够减小，以防步长过短停滞并保证拟牛顿海森更新维持正定。==简言之：Armijo 条件防止步长过长引发过冲，Wolfe 条件防止步长过短并保护海森正定性。==下图展示了沿搜索方向从满步长 $\alpha=1$ 折半回溯、直至落入 Armijo 直线下方接受区的完整过程：

![Armijo 充分下降条件与回溯折半线搜索过程示意图](../../assets/figures/armijo_backtracking_line_search.svg)

**路线二：信赖域（Trust Region）——先定范围，再求方向与步长**

与线搜索相反，信赖域先将局部二次模型的有效范围显式限定在半径 $\delta > 0$ 的超球内，直接求解带球约束的二次子问题：

$$
\min_{p} \; J(z) + g^T p + \frac{1}{2}p^T H p \quad \text{s.t.} \; \|p\|_2 \le \delta
$$

该子问题的一阶 KKT 最优性条件表明：==必存在非负拉格朗日乘子 $\lambda \ge 0$，使得 $(H + \lambda I)p = -g$ 且满足互补条件 $\lambda(\|p\|_2 - \delta) = 0$==。当球约束激活时，调节 $\lambda$ 不仅缩短步长，还会同步将搜索方向从牛顿步向负梯度方向偏转——这一结论正是第 3 节 Levenberg–Marquardt 阻尼方程的严格数学源头。

| 术语 | 含义与作用 | 常见混淆辨析 |
|---|---|---|
| $\Delta t$ | 动力学预测或数值积分时间步长 | 属于物理系统离散化参数，并非优化迭代步长 |
| $\Delta z$（或 $p$） | 单轮求解得到的局部优化搜索方向 | 在非线性区域直接满步更新可能越过极小点 |
| $\alpha \in (0, 1]$ | Line Search 步长缩放系数 $z^+ = z + \alpha\Delta z$ | 沿固定方向回溯折半直至满足下降条件 |
| $\delta$（或 $1/\lambda$） | Trust Region 信赖域半径限制 | 先限制信任半径，再求方向与长度联合修正的步长 |

全局化步长控制解决了满步过冲，但计算完整二阶海森 $\nabla^2 J$ 依然开销过大且可能非正定。第 2 节利用机器人估计与标定任务特有的残差平方和结构，推导出免二阶导且天然半正定的 Gauss-Newton 近似。

## 2. Gauss-Newton 非线性最小二乘推导

机器人的绝大多数无约束优化问题（点云 ICP、视觉 BA、IMU 预积分因子图、数值 IK）并非任意一般函数，而是具有明确结构的**加权非线性最小二乘**：

$$
\min_{z \in \mathbb{R}^n} \; J(z) = \frac{1}{2} r(z)^T W r(z)
$$

其中 $r(z) \in \mathbb{R}^m$ 为各传感器预测与观测之间的残差向量，对称半正定信息权重阵 $W = W^T \succeq 0$ 用于统一多传感器量纲与噪声置信度（统计最优取观测协方差逆 $W = \Sigma^{-1}$）。本节的唯一核心任务，是**通过分量展开拆解精确海森的内部结构，证明为何只用一阶残差雅可比就能构造出高质量、恒半正定的近似海森 $H_{\mathrm{GN}}$**。

| 符号 | 维度 | 物理意义 | 说明 |
|---|---|---|---|
| $z \in \mathbb{R}^n$ | $n\times 1$ | 待优化状态参数向量 | 李群姿态在其切空间定义局部扰动 $\delta z$ |
| $r(z)$ | $m\times 1$ | 测量残差向量 | 如 $r_i(z) = h_i(z) - y_i$（预测减去测量 $y_i$） |
| $W$ | $m\times m$ | 对称半正定信息权重阵 | 统计最优取协方差逆 $W = \Sigma^{-1}$ |
| $J_r(z)$ | $m\times n$ | 残差一阶 Jacobian | $(J_r)_{ij} = \partial r_i / \partial z_j$ |
| $g(z)$ | $n\times 1$ | 目标函数一阶梯度 | $g = J_r^T W r$ |
| $H_{\mathrm{GN}}$ | $n\times n$ | GN 近似海森矩阵 | $H_{\mathrm{GN}} = J_r^T W J_r \succeq 0$ |
| $\lambda$ | 标量 | LM 阻尼调节因子 | $\lambda > 0$ 保证线性系统严格正定 |

### 2.1 分量展开求梯度与精确 Hessian

为了看清精确海森究竟由哪两部分组成、哪一部分才是计算负担与非正定性的根源，将 $J(z) = \frac{1}{2}\sum_{i=1}^m\sum_{j=1}^m r_i(z) W_{ij} r_j(z)$ 按分量对第 $k$ 个优化变量 $z_k$ 求一阶偏导，并利用权重阵对称性 $W_{ij} = W_{ji}$ 合并同类项：

$$
\begin{aligned}
\frac{\partial J}{\partial z_k}
&= \frac{1}{2} \sum_{i,j} \left(\frac{\partial r_i}{\partial z_k} W_{ij} r_j + r_i W_{ij} \frac{\partial r_j}{\partial z_k}\right) \\
&= \sum_{i=1}^m \frac{\partial r_i}{\partial z_k} \left(\sum_{j=1}^m W_{ij} r_j\right)
= \sum_{i=1}^m (J_r^T)_{ki} (W r)_i = \left(J_r^T W r\right)_k
\end{aligned}
$$

竖直堆叠即得一阶梯度 $g = \nabla_z J(z) = J_r^T W r$。继续对第 $l$ 个变量 $z_l$ 按乘积法则求二阶偏导：

$$
\frac{\partial^2 J}{\partial z_k \partial z_l}
= \sum_{i=1}^m \sum_{j=1}^m \frac{\partial r_i}{\partial z_k} W_{ij} \frac{\partial r_j}{\partial z_l}
+ \sum_{i=1}^m \left(\sum_{j=1}^m W_{ij} r_j\right) \frac{\partial^2 r_i}{\partial z_k \partial z_l}
$$

写成紧凑矩阵形式，即得加权非线性最小二乘的精确海森矩阵分解：

$$
\nabla_z^2 J(z) = J_r^T W J_r + \sum_{i=1}^m (Wr)_i \nabla_z^2 r_i(z)
$$

由此可见，精确海森由两项截然不同的部分组成：第一项 $J_r^T W J_r$ 仅依赖一阶雅可比且恒半正定；第二项 $\sum_i (Wr)_i \nabla_z^2 r_i(z)$ 称为**残差二阶曲率项**，==它既是二阶导数张量的计算瓶颈，也是大残差或外点条件下引入负特征值、破坏海森正定性的直接根源==。这为设计低成本近似提供了精确切入点。

### 2.2 Gauss-Newton 线性化近似与适用边界

既然二阶曲率项既昂贵又危险，Gauss-Newton（GN）法直接退回残差向量层面作一阶泰勒线性化 $r(z + \Delta z) \approx r(z) + J_r(z)\Delta z$，再代回二次代价函数构造局部二次代理模型：

$$
\begin{aligned}
\widetilde J(\Delta z)
&= \frac{1}{2}(r + J_r\Delta z)^T W (r + J_r\Delta z) \\
&= \frac{1}{2} r^T W r + \left(J_r^T W r\right)^T \Delta z + \frac{1}{2} \Delta z^T \left(J_r^T W J_r\right) \Delta z
\end{aligned}
$$

令局部二次代理模型关于 $\Delta z$ 的梯度 $\nabla_{\Delta z} \widetilde J(\Delta z) = 0$，即得 **Gauss-Newton 正规方程**：

$$
(J_r^T W J_r)\Delta z = -J_r^T W r
$$

对照 2.1 节的精确海森可知，==Gauss-Newton 在数学上严格等价于舍弃残差二阶曲率项，仅保留恒半正定的一阶近似海森 $H_{\mathrm{GN}} = J_r^T W J_r \succeq 0$==。

!!! derivation "核心推导结论 1 · Gauss-Newton 近似的成立条件与适用边界"
    1. **免二阶导且天然半正定**：仅需一阶雅可比 $J_r$ 即可组装 $H_{\mathrm{GN}} = J_r^T W J_r \succeq 0$；只要 $J_r$ 列满秩且 $W \succ 0$，则 $g^T \Delta z_{\mathrm{GN}} = -g^T H_{\mathrm{GN}}^{-1} g < 0$，搜索方向必为严格下降方向。
    2. **准二阶收敛边界**：当迭代进入低残差区（$r_i \to 0$）或残差函数近似线性（$\nabla^2 r_i \approx 0$）时，被舍弃的二阶曲率项趋近于零，GN 的收敛速率逼近精确牛顿法；反之在大残差且强非线性的问题上，舍弃曲率项会导致 GN 退化为线性收敛甚至发散。

下图将残差一阶线性化与精确海森的二阶曲率剥离过程对照呈现，清晰标出了 $H_{\mathrm{GN}}$ 省去的计算项与成立边界：

![Gauss-Newton 残差一阶线性化与精确 Hessian 二阶曲率拆解过程](../../assets/figures/gn_hessian_linearization_flow.svg)

Gauss-Newton 漂亮地甩掉了二阶导数包袱，但将其直接放到真实机器人上仍会碰到两类典型现场故障：当激光雷达驶入无特征长走廊或机械臂接近奇异位形时，$J_r$ 列秩亏会使 $H_{\mathrm{GN}}$ 直接奇异不可逆，初值偏远时满步仍会过冲；同时，哪怕混入少量动态障碍物误匹配，平方损失也会将其梯度无限放大、把整套状态估计拉偏。第 3 节引入 LM 阻尼与鲁棒核函数，为求解器补齐最后两道防线。

## 3. Levenberg-Marquardt 阻尼与鲁棒核函数

本节解决 Gauss-Newton 落地的最后两道工程障碍：3.1 节把 1.3 节的信赖域对偶机制与 2.2 节的 $H_{\mathrm{GN}}$ 融为一体，构造出抗秩亏、自适应步长的 **Levenberg–Marquardt（LM）算法**；3.2 节通过 **Huber 鲁棒核与 IRLS** 在不改动底层线性求解器的前提下抑制传感器外点。

### 3.1 LM 阻尼更新与信赖域等价关系

当 $J_r$ 列秩亏导致 $H_{\mathrm{GN}}$ 奇异，或当前点线性化有效半径过窄导致 GN 满步过冲时，Levenberg–Marquardt（LM）算法在近似海森对角线上叠加正阻尼项 $\lambda I$（尺度跨度极大时采用曲率缩放阵 $\lambda \operatorname{diag}(H_{\mathrm{GN}})$）：

$$
(H_{\mathrm{GN}} + \lambda I)\Delta z = -g
$$

对照 1.3 节信赖域子问题的 KKT 条件可知，阻尼因子 $\lambda > 0$ 同时承担两项关键作用：一方面保证系数矩阵 $H_{\mathrm{GN}} + \lambda I \succ 0$ 恒可逆（消除秩亏报错）；另一方面在两类经典步长间连续插值——==$\lambda \to 0^+$ 时逼近二阶加速的 Gauss-Newton 步，$\lambda \to +\infty$ 时退化为保守的最速负梯度步 $\Delta z \approx -\frac{1}{\lambda} g$==。

由于固定 $\lambda$ 无法兼顾远端稳定性与近端收敛速度，求解器必须在每轮迭代量化局部二次代理模型对真实曲面的逼近质量。为此引入**增益比（Gain Ratio）** $\rho$——真实代价下降量与局部二次代理模型预测下降量之比，作为闭环调节 $\lambda$ 的反馈判据：

$$
\rho = \frac{J(z) - J(z + \Delta z)}{\widetilde J(0) - \widetilde J(\Delta z)}
= \frac{\frac{1}{2}\|r(z)\|_W^2 - \frac{1}{2}\|r(z + \Delta z)\|_W^2}{-\frac{1}{2}\Delta z^T(2g + H_{\mathrm{GN}}\Delta z)}
$$

将阻尼方程改写为 $H_{\mathrm{GN}}\Delta z = -g - \lambda\Delta z$ 并代回分母，可严格证明预测下降量恒为正（非零步长下）：

$$
\begin{aligned}
\widetilde J(0) - \widetilde J(\Delta z)
&= -g^T \Delta z - \frac{1}{2}\Delta z^T H_{\mathrm{GN}}\Delta z \\
&= \frac{1}{2}\Delta z^T(\lambda \Delta z - g)
= \frac{1}{2}\Delta z^T(H_{\mathrm{GN}} + 2\lambda I)\Delta z > 0
\end{aligned}
$$

由于分母严格为正，$\rho$ 的符号完全由真实代价是否下降决定：==当 $\rho$ 接近 $1$ 时表明局部二次模型高度可信，接受该步并缩小 $\lambda$ 以向 GN 加速；当 $\rho \le 0$ 时表明真实代价上升，拒绝该步并放大 $\lambda$ 收缩信赖域重算==。工业求解器（如 Ceres、g2o）通常采用 **Nielsen 平滑更新律**：接受步长时令 $\lambda \leftarrow \lambda\max\bigl(\frac{1}{3}, 1 - (2\rho - 1)^3\bigr)$，避免 $\lambda$ 出现剧烈阶跃振荡。

!!! derivation "核心推导结论 2 · LM 阻尼与信赖域的数学统一"
    1. **增益比判据稳健性**：分母预测下降量恒正，使 $\rho > 0$ 严格等价于真实代价下降，无需额外符号修正。
    2. **隐式信赖域对偶**：动态调节 $\lambda$ 在数学上严格等价于自适应伸缩信赖域半径 $\delta$，无需显式求解带球约束的二次子问题。

如下图所示，随着阻尼 $\lambda$ 从 $0$ 连续增大，LM 步长沿着一条光滑弧线从 Gauss-Newton 步连续折向最速负梯度方向，每一点都精确切于对应半径的信赖域圆边界：

![信赖域球约束与 LM 阻尼插值轨迹的几何对偶](../../assets/figures/lm_trust_region_interp.svg)

### 3.2 外点抑制：鲁棒核函数与 IRLS 等价权重

LM 解决了秩亏奇异与非线性过冲，但实际传感器观测中必然存在误匹配外点（如动态障碍物遮挡、错误回环检测）。在标准二次损失 $\frac{1}{2}r_i^2$ 下，单条残差的梯度大小 $|r_i|$ 无上界，单个大外点即可主导梯度方向并将整套估计拉离真值。

为此，需将二次损失替换为在大残差区间呈线性或次线性增长的**鲁棒核函数（Robust Loss / M-estimator）** $\rho_H(r_i)$。以工程最常用的 **Huber 核**（阈值 $\delta_H > 0$）为例：

$$
\rho_H(r) = \begin{cases}
\frac{1}{2} r^2, & |r| \le \delta_H \\
\delta_H\left(|r| - \frac{1}{2}\delta_H\right), & |r| > \delta_H
\end{cases}
$$

引入 Huber 核后，目标在大残差区不再是二次函数，不能直接代入 GN/LM 正规方程。为在不改动底层稀疏线性求解架构的前提下复用 LM，工程上采用**迭代重加权最小二乘（IRLS）**：将非二次一阶导数 $\rho_H'(r_i)$ 改写为等效加权二次残差梯度 $w_i r_i$，即令动态权重 $w_i = \rho_H'(r_i)/r_i$：

$$
w_i = \begin{cases}
1, & |r_i| \le \delta_H \\
\delta_H / |r_i|, & |r_i| > \delta_H
\end{cases}
$$

==内点保持单位权重，外点权重按 $\delta_H / |r_i|$ 衰减，从而将任意外点的最大梯度拉力锁死在常数 $\delta_H$ 以内==。每轮仅需将 $w_i$ 乘入对应观测的信息权重阵 $W$，即可无缝复用标准 LM 线性方程。对照下图可以看到，一旦残差跨过阈值 $|r| = \delta_H$，Huber 损失由抛物线平缓过渡为直线，对应的 IRLS 权重随即反比衰减，从根源上剥夺外点对梯度的主导权：

![Huber 鲁棒核函数与 IRLS 等价权重衰减曲线](../../assets/figures/huber_irls_weight.svg)

至此，无约束非线性最小二乘的进化主线全部走通：从梯度下降的病态锯齿出发，经精确牛顿引入曲率、线搜索与信赖域守住全局收敛、Gauss-Newton 免去二阶导，最终借 LM 阻尼与 Huber-IRLS 炼成抗秩亏、抗外点的工业级求解器。第 4 节用两组双精度手算，把这些机制的真实落点与数值收益摆在台面上检验。

## 4. 数值手算验证

本节用一维单步对比与二维多轮迭代两组算例，直接验证精确牛顿为何过冲、Armijo 回溯如何拦截、以及 LM 阻尼如何先拒步放大 $\lambda$ 再接步缩小 $\lambda$ 切回准二阶收敛。

### 4.1 算例 A：一维残差单步对比（GN / Newton / LM）与 Armijo 回溯

取单变量残差 $r(z) = z^2 - 2$，最小化 $J(z) = \frac{1}{2}(z^2 - 2)^2$（真值 $z^* = \sqrt{2} \approx 1.4142$），初始点 $z_0 = 1.0$。

!!! example "手算步骤：z0 = 1.0 处的三种单步与 Armijo 回溯检验"
    先算基点导数：$r(1) = -1$，$J_r(1) = 2$，$\nabla^2 r(1) = 2$，故梯度 $g = J_r r = -2$，初值代价 $J(1) = 0.5$。
    - **Gauss-Newton 步**：$H_{\mathrm{GN}} = 2^2 = 4$，$\Delta z_{\mathrm{GN}} = -(-2)/4 = +0.5$，落点 $z_1^{\mathrm{GN}} = 1.5$（$J(1.5) = 0.03125$）。
    - **精确 Newton 步**：代入 2.1 节精确海森公式得 $H_{\mathrm{exact}} = J_r^2 + r\nabla^2 r = 4 + (-1)\times 2 = 2$，$\Delta z_{\mathrm{Newton}} = -(-2)/2 = +1.0$，过冲至 $z_1^{\mathrm{Newton}} = 2.0$（$J(2.0) = 2.0$，代价反升 4 倍）。
    - **对 Newton 步做 Armijo 回溯（$c_1 = 10^{-4}$）**：$\alpha=1.0$ 时 $J(2.0)=2.0 > 0.5 + 10^{-4}(1)(-2) = 0.4998$，拒绝；折半 $\alpha=0.5$ 时 $z=1.5$，$J(1.5)=0.03125 \le 0.4999$，接受。
    - **LM 阻尼步（取 $\lambda = 1$）**：$\Delta z_{\mathrm{LM}} = -(-2)/(4+1) = +0.4$，落点 $z_1^{\mathrm{LM}} = 1.4$，代价降至 $J(1.4) = \frac{1}{2}(1.4^2-2)^2 = 0.0008$；按 3.1 节公式算预测下降量 $\widetilde J(0) - \widetilde J(\Delta z) = \frac{1}{2}(0.4)\bigl(1\times 0.4 - (-2)\bigr) = 0.4800$，故增益比 $\rho = (0.5-0.0008)/0.4800 = 1.04 > 0$。

将上述三个单步落点标绘在同一条代价曲线上（见下图），精确牛顿在 $z=2.0$ 处的剧烈过冲与 GN、LM 精准落入真值 $\sqrt{2}$ 邻域的差距一目了然：

![一维代价函数上精确 Newton、GN 与 LM 单步落点对比](../../assets/figures/gn_lm_convergence_compare.svg)

### 4.2 算例 B：二维非线性最小二乘迭代验证

验证脚本 `code/optimization/test_optimization_solvers.py` 求解二维耦合残差：

$$
\begin{aligned}
r(x_1, x_2) &= \begin{bmatrix} x_1^2 + x_2 - 2 \\ x_1 - x_2 \end{bmatrix}, \\
J_r(x) &= \begin{bmatrix} 2x_1 & 1 \\ 1 & -1 \end{bmatrix}
\end{aligned}
$$

从初始点 $x^{(0)} = [0.2, 1.5]^T$（初值残差范数 $\|r^{(0)}\|_2 \approx 1.379$）、初始阻尼 $\lambda_0 = 0.01$ 出发，前 5 轮完整迭代历程清晰呈现了==先拒步放大 $\lambda$ 稳定信赖域，再接步缩小 $\lambda$ 切回 GN 准二阶加速==的闭环动态：

| 迭代轮次 | 当前估计 $(x_1, x_2)$ | 残差范数 $\|r\|_2$ | 当前阻尼 $\lambda$ | 步长动作 |
|---:|---|---:|---:|---|
| 0 | $(0.20000, 1.50000)$ | $1.379 \times 10^{0}$ | $1.00 \times 10^{-2}$ | 过冲拒绝，$\lambda \times 5$ |
| 1 | $(0.20000, 1.50000)$ | $1.379 \times 10^{0}$ | $5.00 \times 10^{-2}$ | 仍偏大拒绝，$\lambda \times 5$ |
| 2 | $(0.20000, 1.50000)$ | $1.379 \times 10^{0}$ | $2.50 \times 10^{-1}$ | 接受并更新，$\lambda \times 0.3$ |
| 3 | $(1.20800, 1.39547)$ | $8.750 \times 10^{-1}$ | $7.50 \times 10^{-2}$ | 接受并加速，$\lambda \times 0.3$ |
| 4 | $(1.01183, 1.02707)$ | $5.311 \times 10^{-2}$ | $2.25 \times 10^{-2}$ | 接受并加速，$\lambda \times 0.3$ |
| 5 | $(1.00004, 1.00035)$ | $5.293 \times 10^{-4}$ | $6.75 \times 10^{-3}$ | 逼近二阶收敛至 $(1, 1)$ |

## 5. 算法流程与底层线性分解选型

将第 2–3 节的核心组件（残差与雅可比装配 → 阻尼正规方程求解 → 增益比 $\rho$ 闭环调节）串成标准迭代流程，并按问题规模与病态程度选择底层线性分解器（可运行验算脚本见 `code/optimization/test_optimization_solvers.py`）：

```mermaid
flowchart TD
    A["给定当前估计 z 与初始阻尼 lambda"] --> B["计算残差 r(z) 与一阶雅可比 J_r(z)"]
    B --> C["组装 g = J_r^T W r 与 H_GN = J_r^T W J_r"]
    C --> D{"梯度或步长收敛?"}
    D -- "是" --> E["输出最优估计 z*"]
    D -- "否" --> F["解线性系统 (H_GN + lambda I) dz = -g"]
    F --> G["计算试探点 z_try = z (+) dz 与增益比 rho"]
    G --> H{"rho > 0 下降成功?"}
    H -- "是" --> I["接受 z <- z_try，缩小阻尼 lambda"]
    I --> B
    H -- "否" --> J["拒绝试探，放大阻尼 lambda"]
    J --> F
```

| 场景与问题特征 | 推荐策略 | 底层线性分解 | 关键工程注意点 |
|---|---|---|---|
| 低残差、良态实时配准（ICP / IK） | GN 或小阻尼 LM | 稠密 `LLT` / `LDLT` | 避免显式求逆 `H^-1`；监控条件数 |
| 大残差、强非线性或走廊退化（BA / 因子图） | 自适应阻尼 LM | 稀疏 Cholesky + Schur 补 | 结合 Huber / Cauchy 核抑制外点 |
| 雅可比列秩亏或尺度跨度极大 | 对角缩放 LM $\lambda\operatorname{diag}(H_{\mathrm{GN}})$ | QR 或 SVD | 避免 $J^TJ$ 平方恶化条件数 |
| 含 $SO(3)/SE(3)$ 姿态变量 | 流形切空间扰动 LM | 局部切空间增量 | 更新必须经 $\operatorname{Exp}$ 回映流形 |

## 6. 易混概念与工程红线

工程实现中的典型故障往往源于违背数值线性代数或流形几何边界，落实以下四条红线可规避绝大多数现场异常：

!!! warning "工程实现四项硬性红线"
    - **禁止显式求逆 `H^-1`**：求解 $(H_{\mathrm{GN}} + \lambda I)\Delta z = -g$ 时必须直接调用 `LLT`/`LDLT` 或 QR 分解；显式求逆不仅使计算量增至约 3 倍，还会恶化条件数并破坏稀疏矩阵结构。
    - **李群姿态更新必须经指数映射回映**：位姿切空间增量解出后严禁做欧氏向量相加 $R \leftarrow R + \delta R$，必须按左右扰动约定通过 $\operatorname{Exp}([\delta\theta]_\times)$ 回映至 $SO(3)/SE(3)$ 流形。
    - **LM 阻尼无法修复几何不可观**：在长走廊等传感器退化方向，==$\lambda I$ 仅将步长约束在零附近以防止除零报错，不能凭空制造观测信息==。
    - **GN 不能替代有约束 QP**：若问题包含动力学等式 $c(z)=0$ 或摩擦锥不等式 $a(z)\le 0$，GN 仅提供目标的近似海森 $H_{\mathrm{GN}} = J_r^T W J_r$，约束线性化仍必须送入内层 QP 求解器（见 [NLP 与 SQP 序列二次规划](../3.非线性规划与轨迹优化/NLP与SQP序列二次规划.md)）。

!!! tip "与滤波式估计（EKF / IEKF）的理论同源性"
    将先验分布残差与非线性观测残差联合构造为加权最小二乘问题时，**单轮无阻尼 Gauss-Newton 步严格等价于 EKF 量测更新**，而迭代至收敛的 Gauss-Newton 严格等价于迭代扩展卡尔曼滤波（IEKF）。这一联系构成了第 4 章“滤波式估计”向“优化式因子图”过渡的数学桥梁。

至此，无约束非线性优化的完整工具箱已构建完毕。但在机器人运动控制中，关节力矩有物理限幅、足端反力须满足摩擦锥与单边接触约束、全身加速度须服从刚体动力学等式——这些硬约束超出了无约束 LM 的能力边界，下一篇 [标准 QP 与 KKT 条件](../2.凸优化与二次规划/标准QP与KKT条件.md) 正式进入有约束优化。

## 7. 自测题

1. 为什么最速梯度下降法在条件数 $\kappa \gg 1$ 的狭长山谷中收敛极慢？如何从相邻步梯度正交性解释？
2. 推导 $\nabla_z(\frac{1}{2}r^T W r) = J_r^T W r$ 及精确 Hessian 中的残差二阶曲率项。
3. 信赖域子问题 $\min \widetilde J(p)\text{ s.t. } \|p\|_2 \le \delta$ 与 LM 阻尼方程 $(H_{\mathrm{GN}}+\lambda I)p = -g$ 之间是什么数学关系？
4. 在 SQP 中采用 $H_{\mathrm{GN}} = J_r^T W J_r$ 后，为什么仍不能省略线性化约束 $J_c \Delta z = -c$？

??? info "自测参考解析（点击展开核对）"
    - **第 1 题**：精确线搜索下相邻步梯度满足 $g_{k+1}^T g_k = 0$，在狭长山谷中每步都垂直于等高线来回折返，呈锯齿前进，每步函数值仅能按 $\left(\frac{\kappa-1}{\kappa+1}\right)^2$ 缓慢下降。
    - **第 2 题**：将 $J(z)=\frac{1}{2}\sum_{i,j} r_i W_{ij} r_j$ 对 $z_k$ 求偏导并利用 $W_{ij}=W_{ji}$ 合并两项得 $(J_r^T W r)_k$；再对 $z_l$ 用乘积法则求导，除一阶项 $(J_r^T W J_r)_{kl}$ 外多出二阶残差曲率项 $\sum_i (Wr)_i \frac{\partial^2 r_i}{\partial z_k \partial z_l}$。
    - **第 3 题**：信赖域子问题关于 $p$ 的拉格朗日函数为 $\widetilde J(p) + \frac{\lambda}{2}(\|p\|_2^2 - \delta^2)$，其 KKT 驻点条件正是 $(H_{\mathrm{GN}}+\lambda I)p = -g$，因此 LM 阻尼 $\lambda$ 就是信赖域球约束的对偶乘子。
    - **第 4 题**：$H_{\mathrm{GN}}$ 只替代了目标函数的二阶曲率近似；约束 $c(z)=0$ 刻画动力学守恒或几何闭合边界，若省略 $J_c\Delta z=-c$ 就把有约束问题错改成无约束问题，求解结果会违背物理约束。
