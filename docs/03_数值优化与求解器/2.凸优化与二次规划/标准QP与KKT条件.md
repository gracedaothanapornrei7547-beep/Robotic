# 标准二次规划与 KKT 最优性条件

!!! abstract "本章定位"
    - **核心问题**：如何将带动力学等式、力矩限幅与接触摩擦锥约束的机器人控制问题建模为保证全局最优的标准凸二次规划（QP），权衡精确二阶锥（SOCP）与线性化四棱锥的求解代价，并用 KKT 条件与强对偶严格认证求解结果？
    - **前置基础**：[分块矩阵、伪逆与零空间投影](../../01_数学基础/1.线性代数与矩阵计算/分块矩阵伪逆与零空间投影.md)、[矩阵求导与泰勒展开](../../01_数学基础/2.微积分与矩阵求导/矩阵求导与泰勒展开.md)；上承无约束求解器 [高斯–牛顿与 LM 方法](../1.无约束优化与非线性最小二乘/高斯牛顿与LM方法.md)。
    - **下游去向**：非凸动力学线性化见 [NLP 与 SQP 序列二次规划](../3.非线性规划与轨迹优化/NLP与SQP序列二次规划.md)；内层高速求解见 [ADMM 与 OSQP 原理](../4.数值求解器原理与选型/ADMM与OSQP原理.md) 与 [内点法 IPM 与主动集法对比](../4.数值求解器原理与选型/内点法IPM与主动集法对比.md)；控制端直接支撑 [Convex MPC](../../05_控制理论与算法/7.模型预测控制/Convex_MPC.md) 与 [全身控制 WBC 与 HQP](../../05_控制理论与算法/8.全身控制WBC/全身控制WBC与HQP.md)。
    - **验证脚本**：`code/optimization/test_optimization_solvers.py`（`test_qp_kkt_examples`、`test_qp_kkt_licq_duality_and_convexity`、`test_socp_vs_friction_pyramid`）。

在 1 kHz 人形机器人全身控制（WBC）或 500 Hz 四足 Convex MPC 中，控制器每个周期都要为多条支撑腿分配反作用力与关节力矩：目标函数要求质心和末端精确跟踪参考轨迹，约束则硬性要求支撑足不抬起、不滑移、电机不超限。无约束的 Gauss–Newton 无法阻挡求解器算出“向下拉扯地面的负法向力”，更无法限制关节力矩。更棘手的是，如果问题存在多个局部极小，相邻两拍极微小的传感器噪声就会让最优解在不同谷底间跳变，直接表现为真机关节高频啸叫与剧烈抖振。

把实时控制问题构造为**凸二次规划（Convex QP）**，不仅是为了接入 OSQP、qpOASES 或 HPIPM 等高速求解器，更是为了在数学上拿到“局部极小即全局最优”的确定性保障。下文从凸性判据与标准矩阵接口出发，深入摩擦锥线性化的工程权衡，再完整推导等式与不等式 KKT 条件及强对偶停机认证。

## 1. 凸性保证与标准 QP 建模

### 1.1 凸集、凸函数与“局部即全局”的承诺

集合 $\mathcal{C}$ 称为凸集，若其中任意两点 $x,y\in\mathcal{C}$ 的连线段完全留在集合内：$\theta x+(1-\theta)y\in\mathcal{C}$ 对一切 $\theta\in[0,1]$ 成立。线性等式超平面、半空间、多面体（如内接摩擦四棱锥）以及真实的 Coulomb 二阶摩擦锥都是凸集。

函数 $f$ 称为凸函数，若定义域为凸集且满足 Jensen 不等式 $f(\theta x+(1-\theta)y)\le\theta f(x)+(1-\theta)f(y)$。当 $f$ 二阶光滑时，凸性有两条直观判据：一阶判据 $f(y)\ge f(x)+\nabla f(x)^T(y-x)$（函数曲面恒处于任意切超平面上方）；二阶判据 $\nabla^2 f(x)\succeq 0$（海森矩阵处处半正定）。

为什么凸性消除了多极小陷阱？设 $x^*$ 是凸可行域上的局部极小点、$y$ 是域内任一可行点。取线段 $x^*+\theta(y-x^*)$，当 $\theta>0$ 足够小时该点仍在 $x^*$ 的局部邻域内，于是

$$
f(x^*)\le f(x^*+\theta(y-x^*))\le(1-\theta)f(x^*)+\theta f(y)
\ \Longrightarrow\ f(x^*)\le f(y).
$$

注意这一论证仅说明“局部极小必为全局极小”，并未保证解必然存在或唯一。对二次目标 $J(U)=\frac12 U^T HU+g^T U$（$H$ 对称），海森矩阵恒为 $H$。==二次规划为凸优化，当且仅当 $H\succeq 0$ 且全部约束为仿射函数==：

- **$H\succ 0$ 且可行域非空**：目标函数具有强制性（$\|U\|\to\infty$ 时 $J\to\infty$），全局最优解存在且唯一。
- **$H\succeq 0$ 仅半正定**：解可能不唯一（如零空间方向代价平坦），若线性项 $g$ 在退化方向有分量且该方向无界，问题甚至可能无界（例如 $\min -U$ 受限于 $U\ge 0$）。

图 1 直观对比了凸函数与非凸多谷函数的拓扑差异：实时控制要求每一拍的优化地形都像左图一样只有唯一最低点。

![凸函数切线判据与非凸局部极小对比](../../assets/figures/qpkkt_convexity.svg)

*图 1　左：凸函数任意切线恒托在曲面下方，局部极小即全局极小；右：非凸曲面多谷并存，停机点随初值跳变。*

### 1.2 物理跟踪任务向标准 QP 接口的映射

工业 QP 求解器接收统一的矩阵接口。全文采用如下标准型：

$$
\begin{aligned}
\min_{U\in\mathbb{R}^n}\quad & J(U)=\frac12 U^T HU+g^T U\\
\text{s.t.}\quad & A_eU=b,\\
& A_iU\le d
\end{aligned}
\tag{1}
$$

| 符号 | 维度 | 物理与代数含义 |
|---|---|---|
| $U$ | $n\times1$ | 决策变量，如足端反作用力序列、广义加速度与关节力矩 |
| $H=H^T\succeq0$ | $n\times n$ | 海森矩阵；$H\succ0$ 且可行域非空时最优解唯一 |
| $g$ | $n\times1$ | 线性代价向量；目标梯度 $\nabla J(U)=HU+g$ |
| $A_e,\ b$ | $m_e\times n,\ m_e\times1$ | 等式约束矩阵与右端项（浮动基座动力学、支撑足零加速度） |
| $A_i,\ d$ | $m_i\times n,\ m_i\times1$ | 不等式约束矩阵与右端项，统一写成 $A_iU-d\le0$ |
| $\lambda$ | $m_e\times1$ | 等式乘子，自由符号（与 LM 阻尼标量 $\lambda>0$ 无关） |
| $\eta$ | $m_i\times1$ | 不等式乘子，必须满足 $\eta\ge0$ |

控制器里的跟踪目标通常写成加权最小二乘 $\|A_{\mathrm{task}}U-b_{\mathrm{task}}\|_W^2+\|U\|_R^2$，其中 $A_{\mathrm{task}}$ 为任务雅可比或映射阵，$b_{\mathrm{task}}$ 为期望任务量，权重 $W,R\succeq 0$ 对称半正定。整体乘以 $\frac12$ 不改变最优点位置，展开并合并交叉项：

$$
\begin{aligned}
&\frac12\Big[(A_{\mathrm{task}}U-b_{\mathrm{task}})^T W(A_{\mathrm{task}}U-b_{\mathrm{task}})+U^T RU\Big]\\
&\quad=\frac12\Big[U^T A_{\mathrm{task}}^T WA_{\mathrm{task}}U
-2\,b_{\mathrm{task}}^T WA_{\mathrm{task}}U\\
&\qquad\quad+b_{\mathrm{task}}^T Wb_{\mathrm{task}}+U^T RU\Big]\\
&\quad=\frac12U^T\underbrace{(A_{\mathrm{task}}^T WA_{\mathrm{task}}+R)}_{H}U
+\underbrace{(-A_{\mathrm{task}}^T Wb_{\mathrm{task}})^T}_{g^T}U\\
&\qquad\quad+\frac12b_{\mathrm{task}}^T Wb_{\mathrm{task}}
\end{aligned}
\tag{2}
$$

常数项 $\frac12b_{\mathrm{task}}^T Wb_{\mathrm{task}}$ 不影响优化梯度，组装矩阵接口时可直接丢弃（但在计算绝对对偶间隙或合并多阶段目标值时须记得补回同一口径）。**只要 $W,R\succeq0$，式 (2) 组装出的 $H$ 天然半正定**（对任意 $v$ 有 $v^T A_{\mathrm{task}}^T WA_{\mathrm{task}}v=\|W^{1/2}A_{\mathrm{task}}v\|_2^2\ge0$）；工程实现中由于浮点累加可能引入微弱非对称性，入库前习惯显式执行 $H\leftarrow\frac12(H+H^T)$。图 2 梳理了物理任务与约束向式 (1) 矩阵块的数据映射。

![物理任务组装为标准 QP 接口](../../assets/figures/qpkkt_interface_mapping.svg)

*图 2　标准接口映射：任务跟踪误差与正则项经式 (2) 展开为 $H,g$，动力学与物理限幅分别汇编为 $A_e,b$ 与 $A_i,d$。*

### 1.3 足式与操作接触约束：二阶锥（SOCP）vs 线性四棱锥的工程权衡

在足式机器人跑跳或机械手抓握的接触控制中，单点接触力 $f=[f_x,\,f_y,\,f_z]^T\in\mathbb{R}^3$（$z$ 向为接触法向）必须满足单边无拉力条件 $f_z\ge0$ 以及各向同性的 **Coulomb 摩擦锥约束**：

$$
\sqrt{f_x^2+f_y^2}\le \mu f_z,\qquad f_z\ge 0.
$$

这是一个标准的**二阶锥（Second-Order Cone, SOC）**，依然保持凸集性质！若直接保留二阶锥形式，问题就从凸 QP 升级为<span class="ekf-key">二阶锥规划（SOCP）</span>。但在工业级 Convex MPC 与 WBC 中，工程师绝大多数时候却选择用 **4 条线性不等式构成的四棱锥**来替换它。为什么愿意牺牲几何精确性去换取线性化？两种方案在真实物理断面上的代价比例如下：

- **精确 SOCP（$\sqrt{f_x^2+f_y^2}\le \mu f_z$）**：切向最大合力在 $360^\circ$ 任意方向严格等于 $\mu f_z$，无方向畸变；但在求解器层面无法直接套用 OSQP、qpOASES 或 HPIPM 等纯 QP 内核，必须调用支持锥规划的内点法求解器（如 ECOS、Clarabel、Mosek 或一阶锥求解器 SCS）。虽然单步内点分解复杂度也是多项式级，但处理二阶锥块（Jordan 代数缩放）在高频小规模矩阵上的常数开销通常高于热启动极致的 `qpOASES` 或单次分解的 `OSQP`。
- **保守内接四棱锥（$|f_x|\le \frac{\mu}{\sqrt{2}} f_z,\ |f_y|\le \frac{\mu}{\sqrt{2}} f_z$）**：把光滑圆锥内接为 4 条线性半空间不等式，直接落入式 (1) 的 $A_i U\le d$ 标准型，无缝解锁高速热启动 QP 求解器。代价是**各向异性保守**：正方形四角在 $45^\circ$ 对角线方向恰好触及圆锥边界 $\mu f_z$，但在正 $x$ 或正 $y$ 轴方向，最大可用切向力被压缩至 $\frac{\mu}{\sqrt{2}}f_z\approx 0.7071\,\mu f_z$——==沿着机器人前进（$x$）与侧向（$y$）主轴损失了 $29.3\%$ 的切向附着能力==，总可行水平截面积也缩水为圆面积的 $2/\pi\approx 63.7\%$。
- **危险外切方盒（$|f_x|\le \mu f_z,\ |f_y|\le \mu f_z$，工程常见误用）**：看似在 $x,y$ 轴保留了全部 $\mu f_z$，但在 $45^\circ$ 斜向对角线处，合切向力可达 $\sqrt{2}\mu f_z\approx 1.4142\,\mu f_z$，**越出真实摩擦锥 $+41.4\%$**。若机器人急转弯或斜向蹬地时落在这个角区，真机必然瞬间打滑。

以典型地面摩擦系数 $\mu=0.6$、支撑腿法向反力 $f_z=100\ \mathrm{N}$ 为例：真实圆锥极限为 $60.0\ \mathrm{N}$；保守内接四棱锥把单轴上限压低至 $42.43\ \mathrm{N}$；而外切方盒的对角线竟允许高达 $84.85\ \mathrm{N}$ 的切向力。图 3 并排绘制了这一截面几何关系与求解器生态权衡。

![库仑二阶摩擦锥与四棱锥线性化对比](../../assets/figures/ch03_socp_vs_pyramid.svg)

*图 3　$\mu=0.6,\ f_z=100\ \mathrm{N}$ 时的水平切向力断面（左）与 SOCP / 线性四棱锥工程权衡（右）。*

工程选型因此十分清晰：**在 500 Hz–1 kHz 的常规双足/四足步态控制中，优先采用保守内接四棱锥 $\mu_{\mathrm{eff}}=\mu/\sqrt{2}$（或者旋转八边形多面体逼近，正轴仅损失 $7.6\%$ 但约束行数翻倍），以换取纯 QP 的微秒级热启动速度；仅在低摩擦冰面跑跳、灵巧手精细多指抓握等极端贴近摩擦极限的场景，才升级至 Clarabel / ECOS 求解精确 SOCP。**

## 2. 等式约束 QP 与分块 KKT 系统 {: .derivation-heading }

组装完标准 QP 接口后，下一步是刻画最优解必须满足的方程。先考虑只有线性等式约束 $A_eU=b$ 的情形（如不计力矩限幅的任务空间逆动力学分配）。

### 2.1 拉格朗日乘子法与分块 KKT 线性方程

引入拉格朗日乘子向量 $\lambda\in\mathbb{R}^{m_e}$，构造拉格朗日函数：

$$
\mathcal{L}(U,\lambda)=\frac12U^T HU+g^T U+\lambda^T(A_eU-b).
$$

对 $U$ 与 $\lambda$ 分别求偏导并置零，即得等式 QP 的分块 KKT 线性系统：

$$
\begin{bmatrix}H & A_e^T\\ A_e & 0\end{bmatrix}
\begin{bmatrix}U\\ \lambda\end{bmatrix}
=
\begin{bmatrix}-g\\ b\end{bmatrix}
\tag{3}
$$

第一行 $HU+g+A_e^T\lambda=0$ 在力学上意义极为直观：目标梯度 $\nabla J(U)=HU+g$ 试图把变量拉向无约束谷底，而约束流形施加的广义法向力 $A_e^T\lambda$ 与之等大反向、实现静力平衡。由于右下角存在零块，式 (3) 的系数矩阵虽然对称但不定（必有负特征值），不可使用标准 Cholesky（LLT），工程上需采用对称不定 $LDL^T$ 分解。式 (3) 有唯一解的充要条件是：**$H$ 在 $\ker(A_e)$ 上严格正定，且 $A_e$ 行满秩**。

当 $H\succ0$ 且决策变量远多于等式约束（$n\gg m_e$）时，可以用 Schur 补消元降维。由式 (3) 第一行解出 $U=-H^{-1}(g+A_e^T\lambda)$，代入第二行 $A_eU=b$ 整理：

$$
\begin{aligned}
-A_eH^{-1}g-A_eH^{-1}A_e^T\lambda&=b\\
\Longrightarrow\quad (A_eH^{-1}A_e^T)\lambda&=-A_eH^{-1}g-b,\\
U&=-H^{-1}(g+A_e^T\lambda)
\end{aligned}
\tag{4}
$$

当 $A_e$ 行满秩时，Schur 补矩阵 $A_eH^{-1}A_e^T$ 对称正定（对任意 $v\ne0$ 有 $v^T A_eH^{-1}A_e^T v=\|H^{-1/2}A_e^T v\|_2^2>0$），可唯一求出乘子 $\lambda$ 并回代得 $U$。反之，**只要 $A_e$ 存在冗余或彼此冲突的行，Schur 补就会立刻奇异**——这正是实机步态切换时忘记剥离冗余接触约束导致求解器报错的直接代数根源。

### 2.2 几何本质：切向归零、法向平衡与约束规范

为什么约束最优点处的目标梯度必能写成约束法向量的线性组合？考察一般光滑等式约束 $c(z)=0$（$z\in\mathbb{R}^n$，$c:\mathbb{R}^n\to\mathbb{R}^{m_e}$）。取一条经过局部最优点 $z^*$ 且始终留在可行流形上的光滑曲线 $z(t)$，满足 $z(0)=z^*$、$c(z(t))\equiv0$。对该恒等式在 $t=0$ 处求导：

$$
\begin{aligned}
\frac{d}{dt}c(z(t))&=J_c(z(t))\dot z(t)=0\\
\Longrightarrow\quad d&:=\dot z(0)\in\ker\big(J_c(z^*)\big).
\end{aligned}
$$

一切可行切方向构成了约束雅可比的零空间。由于 $z^*$ 是局部极小点，沿任一可行切方向 $d$ 的方向导数必须为零，即 $\nabla J(z^*)^T d=0$ 对一切 $d\in\ker(J_c(z^*))$ 成立。由线性代数基本正交补定理 $(\ker J_c)^\perp=\mathcal{R}(J_c^T)$，与零空间处处正交的目标梯度必完全落入行空间中，于是存在乘子 $\lambda$ 使得

$$
\nabla J(z^*)+J_c(z^*)^T\lambda=0.
$$

这一几何结构把两个常见控制概念统一起来了：WBC 的零空间投影是在 $\ker(J_c)$ 内自由分配次级任务，而 KKT 驻点条件要求主任务剩余梯度完全由 $J_c^T\lambda$ 吸收。

> **不能跳过的隐含前提：约束规范（CQ）**。上述几何证明要求 $\ker(J_c(z^*))$ 中的每一个向量都能实现为某条真实可行曲线的切向量，这需要线性无关约束规范（**LICQ**：$J_c(z^*)$ 行满秩）。若退化写法破坏了 CQ，乘子甚至可以不存在——例如 $\min_z z\ \text{s.t.}\ c(z)=z^2=0$，唯一可行点 $z^*=0$ 处 $J_c(0)=0$，驻点方程 $1+0\cdot\lambda=0$ 无解。幸运的是，标准 QP 的线性等式 $A_eU=b$ 属于仿射约束，**自动满足约束规范**，驻点条件恒为必要（仅在 $A_e$ 行秩亏时乘子不唯一）。

图 4 用几何图像展示了等式约束最优点处切空间与法空间的正交平衡。

![等式最优点处切空间与法空间正交分解](../../assets/figures/qpkkt_tangent_normal.svg)

*图 4　等式约束最优点处的正交分解：沿可行流形切向方向导数为零，法向梯度由约束反力 $J_c^T\lambda$ 平衡。*

## 3. 不等式约束 KKT 条件与拉格朗日对偶 {: .derivation-heading }

真实世界中的摩擦锥、单边地面支撑与关节力矩限幅都是单边不等式 $A_iU\le d$：最优解可能落在可行域内部（约束不起作用），也可能紧紧顶在边界上。本节将等式力平衡推广为不等式 KKT 条件，并借助对偶下界构建实时停机认证。

### 3.1 五条 KKT 条件及其三层适用边界

对标准 QP 式 (1) 引入不等式乘子 $\eta\in\mathbb{R}^{m_i}$，写广义拉格朗日函数：

$$
\mathcal{L}(U,\lambda,\eta)=\frac12U^T HU+g^T U+\lambda^T(A_eU-b)+\eta^T(A_iU-d).
$$

考察第 $k$ 条不等式 $a_k^T U\le d_k$（$a_k^T$ 为 $A_i$ 第 $k$ 行）。在最优点 $U^*$ 处只有两种互斥情形：

1. **未激活（$a_k^T U^*<d_k$，严格内部）**：边界没有顶住当前解，等效于这条约束不存在，对应约束反力为零，即 $\eta_k=0$。
2. **激活（$a_k^T U^*=d_k$，紧贴边界）**：设最优点处的激活不等式索引集为 $\mathcal{A}(U^*)$，且满足线性无关约束规范（LICQ，即 $A_e$ 的各行与 $\{a_j^T\}_{j\in\mathcal{A}(U^*)}$ 线性无关）。由满行秩性必存在方向 $v\in\mathbb{R}^n$，使得 $A_e v=0$、对所有其余激活约束 $j\in\mathcal{A}(U^*)\setminus\{k\}$ 满足 $a_j^T v=0$、且对当前约束满足 $a_k^T v<0$；取足够小的 $\alpha>0$ 时，未激活约束仍保持 $a_i^T(U^*+\alpha v)<d_i$，故 $U^*+\alpha v$ 为可行微移。由于 $U^*$ 是局部极小，沿 $v$ 移动不得降低目标，即 $\nabla J(U^*)^T v\ge0$。将未激活项乘子置零后代入驻点平衡式 $\nabla J(U^*)=-A_e^T\lambda-\eta_k a_k-\sum_{j\in\mathcal{A}(U^*)\setminus\{k\}}\eta_j a_j$，其中 $A_e v=0$ 与所有 $j\neq k$ 的 $a_j^T v=0$ 项严格消去，仅余 $\nabla J(U^*)^T v=-\eta_k(a_k^T v)\ge0$。因 $a_k^T v<0$，故必有 $\eta_k\ge0$——**物理上单边边界只能向域内推，不能向外拉**。

将驻点平衡、原始可行、对偶非负与互补松弛合并，便得到<span class="ekf-key">五条 KKT 最优性条件</span>（$\odot$ 表示逐分量乘积）：

$$
\begin{cases}
HU+g+A_e^T\lambda+A_i^T\eta=0 & \text{（1）驻点梯度平衡}\\
A_eU-b=0 & \text{（2a）等式原始可行}\\
A_iU-d\le0 & \text{（2b）不等式原始可行}\\
\eta\ge0 & \text{（3）对偶可行（乘子非负）}\\
\eta\odot(A_iU-d)=0 & \text{（4）互补松弛}
\end{cases}
\tag{5}
$$

??? derivation "完整推导：Schur 补消元、正交补定理与 KKT 必要性 LICQ 构造"
    **步骤 1｜等式约束 Schur 补消元与对称正定性（式 (3) 到式 (4)）**：

    当 $H\succ 0$ 时，由式 (3) 第一行 $HU + A_e^T\lambda = -g$ 两边左乘 $H^{-1}$，解出原变量显式表达式 $U = -H^{-1}(g + A_e^T\lambda)$。将其代入式 (3) 第二行 $A_e U = b$：

    $$
    \begin{aligned}
    A_e\big[-H^{-1}(g + A_e^T\lambda)\big] &= b \\
    \Longrightarrow\ (A_e H^{-1} A_e^T)\lambda &= -A_e H^{-1} g - b
    \end{aligned}
    $$

    记 Schur 补矩阵 $S := A_e H^{-1} A_e^T \in \mathbb{R}^{m_e\times m_e}$。因 $H\succ 0$ 蕴含 $H^{-1}\succ 0$，存在对称正定平方根 $H^{-1/2}$。若 $A_e$ 行满秩，则对任意非零向量 $v\in\mathbb{R}^{m_e}\setminus\{0\}$ 必有 $A_e^T v \ne 0$，从而：

    $$
    v^T S v = (A_e^T v)^T H^{-1} (A_e^T v) = \|H^{-1/2} A_e^T v\|_2^2 > 0
    $$

    故 $S$ 严格对称正定，可唯一求逆解出 $\lambda$ 并回代得式 (4)。

    **步骤 2｜光滑约束切空间与正交补定理**：

    对一般等式约束 $c(z)=0$，设 $z(t)$ 为流形上过局部极小点 $z^*=z(0)$ 的任意光滑曲线，对 $c(z(t))\equiv 0$ 在 $t=0$ 处求导得 $J_c(z^*)\dot z(0)=0$，故切向量 $d:=\dot z(0)\in\ker(J_c(z^*))$。由一阶最优性，目标函数沿曲线的导数 $\left.\frac{d}{dt}J(z(t))\right|_{t=0} = \nabla J(z^*)^T d = 0$。在 LICQ（$J_c(z^*)$ 行满秩）下，$\ker(J_c(z^*))$ 中每个向量均可由某条可行曲线实现，于是 $\nabla J(z^*)\perp\ker(J_c(z^*))$。由线性代数基本正交补分解 $\ker(J_c)\oplus\mathcal{R}(J_c^T)=\mathbb{R}^n$ 可知 $\big(\ker J_c(z^*)\big)^\perp = \mathcal{R}(J_c(z^*)^T)$，因此必存在乘子向量 $\lambda\in\mathbb{R}^{m_e}$ 使 $\nabla J(z^*) = -J_c(z^*)^T\lambda$。

    **步骤 3｜不等式激活集下的 LICQ 可行方向构造与乘子非负性证明**：

    设最优点 $U^*$ 的激活不等式索引集为 $\mathcal{A}(U^*) = \{j\mid a_j^T U^* = d_j\}$，未激活约束满足 $a_i^T U^* < d_i$（$i\notin\mathcal{A}(U^*)$）。记等式行与激活不等式行拼接矩阵为 $A_{\mathrm{act}}$（由 $A_e$ 与 $A_{\mathcal{A}}$ 纵向堆叠）。在 LICQ 下 $A_{\mathrm{act}}$ 行满秩，故对任一激活索引 $k\in\mathcal{A}(U^*)$，线性方程组：

    $$
    \begin{aligned}
    A_e v &= 0 \\
    a_j^T v &= 0,\qquad \forall\, j\in\mathcal{A}(U^*)\setminus\{k\} \\
    a_k^T v &= -1 < 0
    \end{aligned}
    $$

    在 $\mathbb{R}^n$ 中必有至少一个解 $v$。考察微扰点 $U(\alpha) = U^* + \alpha v$（$\alpha > 0$）：等式项 $A_e U(\alpha) = b$ 严格保持；其余激活项 $a_j^T U(\alpha) = d_j$ 保持紧贴；第 $k$ 项满足 $a_k^T U(\alpha) = d_k - \alpha < d_k$；对有限条未激活约束，因连续性可取充分小 $\alpha > 0$ 使 $a_i^T(U^* + \alpha v) < d_i$。故 $v$ 为局部可行下降测试方向，极小性要求 $\nabla J(U^*)^T v \ge 0$。

    再将 $U^*$ 限制在激活流形上应用步骤 2 的等式结果（未激活乘子 $\eta_i=0$），得 $\nabla J(U^*) = -A_e^T\lambda - \sum_{j\in\mathcal{A}}\eta_j a_j$。两边与构造出的 $v$ 做内积，所有 $A_e v = 0$ 与 $j\neq k$ 的 $a_j^T v = 0$ 项精确消去：

    $$
    \nabla J(U^*)^T v
    = -\lambda^T(A_e v) - \sum_{j\neq k}\eta_j(a_j^T v) - \eta_k(a_k^T v)
    = -\eta_k(a_k^T v) = \eta_k \ge 0
    $$

    即证每个激活不等式对应的乘子必满足 $\eta_k \ge 0$（与 `test_qp_kkt_licq_duality_and_convexity` 的双激活隔离方向检验一致）。

式 (5) 的“必要”与“充分”边界必须按三层严格区分，切不可混为一谈：

- **第 1 层｜凸 QP 充分性（无需 CQ）**：只要 $H\succeq 0$，任何满足式 (5) 的点 $(U^*,\lambda,\eta)$ 中 $U^*$ 必为全局最优。对任意可行点 $U$ 作精确二阶泰勒展开并代入驻点平衡、等式可行与互补松弛条件，可直接化简为

$$
J(U)-J(U^*)=-\eta^T(A_iU-d)+\frac12(U-U^*)^T H(U-U^*)\ \ge\ 0,
$$

其中 $\eta\ge0$、$A_iU-d\le0$ 与 $H\succeq0$ 保证两项均非负（完整分步代数代换见 §3.2 折叠推导）。三项条件缺一不可：$H$ 若不定，最后一项可能为负，KKT 点便可能是鞍点。

- **第 2 层｜凸 QP 必要性（仿射约束自动满足 CQ）**：只要原 QP 的最优解存在（既非不可行也非无界），就必定存在乘子 $(\lambda,\eta)$ 使式 (5) 成立，无需额外验证 Slater 条件或 LICQ（仅当激活约束梯度线性相关时乘子不唯一）。
- **第 3 层｜一般非凸 NLP**：KKT 仅是满足约束规范（如 LICQ）时的一阶必要条件，满足点也可能是鞍点或局部极大；确认局部极小还需二阶充分条件（SOSC：拉格朗日海森在临界切锥上严格正定）。这正是下一篇 SQP 序列二次规划的工作范畴。

图 5 对比了互补松弛方程 $\eta_k(a_k^T U-d_k)=0$ 所统一的两种物理状态。

![互补松弛的未激活与激活两态](../../assets/figures/qpkkt_complementary.svg)

*图 5　互补松弛两态：左为未激活（松弛间隙 $>0$、乘子 $=0$）；右为激活（间隙 $=0$、非负推力 $\eta_k\ge0$ 平衡外拉梯度）。*

### 3.2 拉格朗日对偶、弱对偶与强对偶停机认证

迭代求解器在运行过程中并不知道真实最优值 $p^*$，如何严格量化“当前解离最优还差多少”？拉格朗日对偶给出了不依赖原问题真值的实时下界。将约束作为乘子加权罚项并入目标，对 $U$ 无约束取下确界，定义<span class="ekf-key">拉格朗日对偶函数</span>：

$$
d(\lambda,\eta)=\inf_{U\in\mathbb{R}^n}\mathcal{L}(U,\lambda,\eta).
\tag{6}
$$

对于任意原始可行点 $U$ 和任意对偶可行乘子 $\eta\ge0$，由于 $\lambda^T(A_eU-b)=0$ 且 $\eta^T(A_iU-d)\le0$，天然成立**弱对偶定理**：

$$
d(\lambda,\eta)\le\mathcal{L}(U,\lambda,\eta)
=J(U)+\underbrace{\lambda^T(A_eU-b)}_{=0}+\underbrace{\eta^T(A_iU-d)}_{\le0}
\le J(U).
$$

对两端分别取极值，得 $d^*:=\max_{\lambda,\eta\ge0}d(\lambda,\eta)\le p^*$。**无论原问题是否凸，弱对偶永远成立**；并且因为 $\mathcal{L}$ 关于 $(\lambda,\eta)$ 仿射，一族仿射函数的逐点下确界必为凹函数，因此对偶最大化问题恒为凸优化。在迭代过程中，==实时对偶间隙 $J(U)-d(\lambda,\eta)\ge 0$ 直接给出了当前可行解次优性误差的严格上界==（注意若建模时丢弃了式 (2) 的常数项，计算间隙时原目标与对偶目标必须保持同一口径）。

当 $H\succ0$ 时，对式 (6) 令 $\nabla_U\mathcal{L}=0$ 解得 $U=-H^{-1}(g+A_e^T\lambda+A_i^T\eta)$ 并回代，即可获得显式对偶函数：

$$
\begin{aligned}
d(\lambda,\eta)
&=-\frac12\big(g+A_e^T\lambda+A_i^T\eta\big)^T H^{-1}\big(g+A_e^T\lambda+A_i^T\eta\big)\\
&\quad-b^T\lambda-d^T\eta.
\end{aligned}
\tag{7}
$$

若 $H$ 仅半正定而奇异，式 (7) 无法求逆；仅当 $g+A_e^T\lambda+A_i^T\eta\in\mathcal{R}(H)$ 时 $d(\lambda,\eta)$ 才有限，否则取 $-\infty$。

一般凸优化需要 Slater 条件（存在严格满足不等式的内点）才能保证零间隙的**强对偶**（$p^*=d^*$）。而对于标准凸 QP 式 (1)，结论更为强健：==只要原 QP 最优值有限且可达，KKT 乘子必然存在，其对应的对偶最优值严格满足 $d^*=p^*$==。正是这一性质，让 HPIPM 等内点法和 OSQP 等分裂求解器得以把原始可行残差、驻点残差与互补/对偶间隙作为严谨的停机认证。

??? derivation "完整推导：二次型 Taylor 充分性证明与显式拉格朗日对偶回代"
    **步骤 1｜二次型精确泰勒展开与 KKT 充分性恒等式**：

    因目标函数 $J(U)=\frac12 U^T H U + g^T U$ 为二次多项式，三阶及以上导数恒为零，故在满足式 (5) 的 KKT 点 $U^*$ 处二阶泰勒展开严格精确（无高阶余项）。对任意满足 $A_e U = b$ 与 $A_i U \le d$ 的可行点 $U$，记 $\Delta U := U - U^*$：

    $$
    J(U) - J(U^*) = \nabla J(U^*)^T \Delta U + \frac12 \Delta U^T H \Delta U
    $$

    由式 (5) 第一条驻点梯度平衡，将 $\nabla J(U^*) = HU^* + g = -A_e^T\lambda - A_i^T\eta$ 代入一次项：

    $$
    \begin{aligned}
    \nabla J(U^*)^T \Delta U
    &= -\lambda^T A_e(U - U^*) - \eta^T A_i(U - U^*) \\
    &= -\lambda^T(b - b) - \eta^T\big[(A_i U - d) - (A_i U^* - d)\big] \\
    &= -\eta^T(A_i U - d) + \eta^T(A_i U^* - d)
    \end{aligned}
    $$

    由互补松弛 $\eta\odot(A_i U^* - d) = 0$ 得内积 $\eta^T(A_i U^* - d) = 0$，回代即得精确差值恒等式：

    $$
    J(U) - J(U^*) = -\eta^T(A_i U - d) + \frac12(U - U^*)^T H (U - U^*)
    $$

    最后逐项判号：因对偶可行 $\eta \ge 0$ 且原始可行 $A_i U - d \le 0$，第一项 $-\eta^T(A_i U - d) \ge 0$；因海森半正定 $H \succeq 0$，第二项 $\frac12\Delta U^T H \Delta U \ge 0$。故对可行域内一切 $U$ 恒有 $J(U) \ge J(U^*)$，证明 $U^*$ 为全局极小（参见 `test_qp_kkt_licq_duality_and_convexity` 的随机可行点校验）。

    **步骤 2｜无约束下确界驻点求解与显式对偶回代（式 (6) 到式 (7)）**：

    将拉格朗日函数按 $U$ 的二次项、一次项与常数项重组，记复合线性向量 $w := g + A_e^T\lambda + A_i^T\eta$：

    $$
    \mathcal{L}(U,\lambda,\eta) = \frac12 U^T H U + w^T U - b^T\lambda - d^T\eta
    $$

    当 $H \succ 0$ 时，$\mathcal{L}(\cdot,\lambda,\eta)$ 关于 $U$ 在 $\mathbb{R}^n$ 上严格凸且无约束，唯一极小点由驻点方程 $\nabla_U\mathcal{L} = HU + w = 0$ 给出，即 $U_{\mathrm{in}} = -H^{-1}w$。将其代回 $\mathcal{L}$ 合并二次项与一次项：

    $$
    \begin{aligned}
    d(\lambda,\eta)
    &= \frac12(-H^{-1}w)^T H(-H^{-1}w) + w^T(-H^{-1}w) - b^T\lambda - d^T\eta \\
    &= \frac12 w^T H^{-1} w - w^T H^{-1} w - b^T\lambda - d^T\eta \\
    &= -\frac12 w^T H^{-1} w - b^T\lambda - d^T\eta
    \end{aligned}
    $$

    把 $w = g + A_e^T\lambda + A_i^T\eta$ 展开回写，即得显式拉格朗日对偶函数式 (7)。若 $H \succeq 0$ 奇异，当且仅当 $w \in \mathcal{R}(H)$ 时存在有限驻点（取伪逆 $H^\dagger$ 得 $-\frac12 w^T H^\dagger w - b^T\lambda - d^T\eta$）；若 $w$ 在 $\ker(H)$ 上有非零投影，沿零特征方向线性项 $w^T U \to -\infty$，对偶函数取值 $-\infty$。

## 4. 数值手算验证

高维 MPC 与 WBC 每次迭代做的本质上是与以下三个低维算例完全同构的代数消元、乘子判号与间隙检验（对应 `code/optimization/test_optimization_solvers.py` 的 `test_qp_kkt_examples`）。

### 4.1 算例 A：等式约束 QP 与 Schur 补交叉验证

求 $\min_{x,y}(x^2+y^2)$，约束 $x+y=2$。化为式 (1)：$H=\operatorname{diag}(2,2)$、$g=0$、$A_e=[1\ \ 1]$、$b=2$。

列式 (3) 分块方程：$2x+\lambda=0$，$2y+\lambda=0$，$x+y=2$。前两式得 $x=y=-\lambda/2$，代入第三式 $-\lambda=2$，即 $\lambda^*=-2$，$x^*=y^*=1$，最优值 $p^*=2$。

- **Schur 补式 (4) 复算**：$A_eH^{-1}A_e^T=\frac12+\frac12=1$，$-A_eH^{-1}g-b=-2$，解得 $1\cdot\lambda=-2$，完全一致。
- **几何正交检验**：梯度 $\nabla J=(2,2)\ne0$，恰好被约束法向力 $A_e^T\lambda^*=(-2,-2)$ 平衡；沿切方向 $d=(1,-1)$，$\nabla J^T d=2-2=0$。如图 6 所示，等高圆与约束直线相切于 $(1,1)$。

![算例 A 等高圆与约束直线相切](../../assets/figures/qpkkt_eq_example.svg)

*图 6　算例 A：半径 $\sqrt2$ 的等高圆与直线 $x+y=2$ 相切于 $(1,1)$，梯度与法向力等大反向、切向归零。*

### 4.2 算例 B：一维不等式激活判定与零对偶间隙

求 $\min_x\frac12(x-3)^2$，约束 $x\le2$。驻点方程为 $x-3+\eta=0$。

先判激活状态：若假定未激活，互补松弛要求 $\eta=0$，驻点式给出 $x=3$，违反 $x\le2$；故约束必激活，$x^*=2$，$\eta^*=3-2=1\ge0$，满足全部五条 KKT 条件，最优值 $p^*=\frac12(2-3)^2=0.5$。

计算对偶函数：$\mathcal{L}=\frac12(x-3)^2+\eta(x-2)$，令 $\nabla_x\mathcal{L}=0$ 得 $x=3-\eta$，代回化简得

$$
d(\eta)=\frac12(-\eta)^2+\eta\big[(3-\eta)-2\big]=-\frac12\eta^2+\eta,\qquad \eta\ge0.
$$

由 $d'(\eta)=1-\eta=0$ 解得对偶最优乘子 $\eta^*=1$，$d^*=-\frac12+1=0.5=p^*$，对偶间隙严格为零。图 7 将原问题抛物线与凹对偶抛物线并置，直观呈现强对偶的“两峰相顶”几何意义。

![一维不等式 QP 原问题与对偶函数对照](../../assets/figures/qpkkt_strong_duality.svg)

*图 7　算例 B：原问题谷底被边界拦在 $x=2$ 处（左），与凹对偶顶点 $\eta=1$ 高度同为 $0.5$（右），对偶间隙为零。*

### 4.3 算例 C：二维不等式与激活集乘子检验

求 $\min\frac12(x_1^2+x_2^2)-3x_1-2x_2$，约束 $x_1+x_2\le3$、$x_1\ge0$、$x_2\ge0$。对照式 (1)：$H=I_2$、$g=(-3,-2)$，三条不等式化为标准型 $[1\ \ 1]x\le3$、$[-1\ \ 0]x\le0$、$[0\ \ -1]x\le0$。

先算无约束解 $x_{\mathrm{unc}}=-H^{-1}g=(3,2)$，因 $3+2=5>3$ 越界，斜边约束必然激活。暂将斜边视为等式并调用 Schur 补式 (4)：$A_iH^{-1}A_i^T=[1\ \ 1]I_2[1\ \ 1]^T=2$，$-A_iH^{-1}g-d=5-3=2$，故 $2\eta=2$、$\eta^*=1\ge0$，判号通过！回代驻点式得 $x^*=-g-\eta(1,1)=(3,2)-(1,1)=(2,1)$。

逐条核对式 (5)：梯度 $\nabla J(x^*)=(-1,-1)$ 与斜边法向推力 $\eta^*(1,1)=(1,1)$ 之和为零；三条原始约束 $2+1\le3$、$x_1^*=2>0$、$x_2^*=1>0$ 全部可行；斜边乘子 $\eta^*=1\ge0$，两条未触及的坐标轴约束乘子为 $0$，互补松弛全部成立；最优值 $p^*=-5.5$。图 8 标出了可行域、无约束极小点与斜边边界上的力平衡关系。

![算例 C 二维不等式边界力平衡](../../assets/figures/qpkkt_2d_example.svg)

*图 8　算例 C：无约束极小 $(3,2)$ 落在可行域外，斜边将最优解截停于 $(2,1)$ 并以法向推力 $(1,1)$ 平衡梯度。*

## 5. 求解架构与实机故障速查

无论底层采用解析 Schur 消元、一阶 ADMM、内点法还是主动集，求解器输出前都必须经过同一套 KKT 条件（式 (5)）的残差验收（图 9）。

![从建模到 KKT 验收的执行流程](../../assets/figures/qpkkt_solve_flow.svg)

*图 9　凸 QP 求解统一闭环：构建矩阵接口后按规模与实时性选定求解器，出口处统一以 KKT 残差验收。*

实机接入后一旦发生求解异常或力矩反号，可对照下表直接定位对应的 KKT 违背根因：

| 故障现象 | KKT 根因 | 典型运控场景 | 修复措施 |
|---|---|---|---|
| `PRIMAL_INFEASIBLE` | 可行域为空或等式矛盾，式 (5) 无解 | 支撑足静止等式与腾空抬腿指令同时生效 | 离地前精确剥离接触等式；或改为软约束松弛 $+w_s\|s\|^2$ 并监控松弛量 |
| `DUAL_INFEASIBLE` / 无界 | 可行方向上目标无下界，对偶不可行 | 腾空腿残余力变量忘记加正则，相关方向 $H$ 为零 | 补充微小正则 $\epsilon I$（如 $10^{-6}I$），并注意匹配代价量级 |
| 分块 KKT 分解奇异 | $A_e$ 行秩亏，Schur 补奇异（式 (4)） | 重复写入了线性相关的动力学等式 | 剔除冗余行；或采用正则化对称不定 $LDL^T$ 并监控乘子幅值 |
| 乘子符号反转 | 约束写成 $A_iU\ge d$ 却沿用 $+\eta^T(A_iU-d)$ | 手写关节下限或摩擦锥不等式时写反方向 | 严格归一化为 $A_iU\le d$，并在单元测试中用式 (5) 断言校验 |

## 6. 工程红线

!!! warning "QP 建模与接口四项硬性红线"
    - **勿将有约束最优混同于梯度归零**：仅当解落在可行域严格内部时 $\nabla J=0$；边界最优点处 $-\nabla J$ 必须由激活约束的法向反力平衡（图 4、图 8）。
    - **勿将凸 QP 的充分性无条件推广至非凸 NLP**：一般非线性规划中 KKT 只是满足 CQ 时的一阶必要条件，KKT 点可能是鞍点；凸 QP 的“必要且充分”严格依赖 $H\succeq0$ 与仿射约束（§3.1）。
    - **严守不等式方向约定**：在 $A_iU-d\le0$ 约定下对偶可行要求 $\eta\ge0$；若代码里把某条约束写成 $A_iU\ge d$ 却不取反号，验收逻辑会把正确的解判错，甚至导致主动集删错约束。
    - **步态切换与接触约束同步更新**：支撑腿离地瞬间若未同步撤除零加速度等式，$A_e$ 必定与目标或其它约束冲突，诱发式 (3) 奇异或无解崩溃。

当动力学或避障约束从仿射变为强非线性时，单次 QP 不再够用，需要进入下一篇 [NLP 与 SQP 序列二次规划](../3.非线性规划与轨迹优化/NLP与SQP序列二次规划.md) 逐轮线性化构建 QP 序列；而如何在微秒至毫秒级算力预算内把本篇的标准 QP 真正算出来，则是第 4 节 [ADMM 与 OSQP 原理](../4.数值求解器原理与选型/ADMM与OSQP原理.md) 与 [内点法 IPM 与主动集法对比](../4.数值求解器原理与选型/内点法IPM与主动集法对比.md) 的核心议题。

## 7. 自测题

1. 为什么 $J(U)=\frac12U^T HU+g^T U$ 为凸函数的充要条件是 $H\succeq0$？满足 $H\succeq0$ 是否就能保证最优解存在且唯一？
2. 某四足控制器的足端摩擦系数 $\mu=0.6$、法向反力 $f_z=100\ \mathrm{N}$。若在 QP 中误用了 $|f_x|\le \mu f_z,\ |f_y|\le \mu f_z$ 而非内接四棱锥 $|f_x|,|f_y|\le \frac{\mu}{\sqrt{2}} f_z$，机器人在沿 $45^\circ$ 对角线蹬地时会出现什么物理后果？若改用精确 SOCP 又面临什么求解代价？
3. 如何利用可行曲线 $c(z(t))\equiv0$ 证明等式约束最优点处 $\nabla J(z^*)\in\mathcal{R}(J_c^T)$？证明过程中哪一步依赖约束规范（CQ）？
4. 不等式 $a_k^T U\le d_k$ 激活时为何乘子 $\eta_k$ 必须非负？若误写成 $a_k^T U\ge d_k$ 而不改拉格朗日函数符号，判号条件会变成什么？
5. 求解器返回 `PRIMAL_INFEASIBLE` 与分解分块 KKT 时报矩阵奇异，分别对应式 (5) 与式 (3) 的什么故障？工程上第一步应排查什么？

??? info "参考解析（点击展开核对）"
    - **第 1 题**：海森恒为 $H$，由二阶凸性判据即得 $H\succeq0$。但存在性与唯一性须另查：$H\succ0$ 且可行域非空才保证存在且唯一；若 $H$ 仅半正定，零空间方向可能无界（如 $\min -U,\ U\ge0$）或存在无穷多个最优解。
    - **第 2 题**：外切方盒在 $45^\circ$ 对角线允许切向合力达到 $\sqrt{2}\mu f_z\approx84.85\ \mathrm{N}$，超出真圆锥上限 $60.0\ \mathrm{N}$ 达 $+41.4\%$，真机必然打滑失稳；内接四棱锥虽安全但正轴损失 $29.3\%$ 切向力。改用精确 SOCP 虽能消除各向异性保守，但会失去纯 QP 热启动优势，必须切换至 ECOS/Clarabel 等锥内点求解器，常数耗时通常高于热启动 QP。
    - **第 3 题**：对 $c(z(t))\equiv0$ 求导得切向量 $d=\dot z(0)\in\ker(J_c)$，极小性要求 $\nabla J^T d=0$ 即 $\nabla J\perp\ker(J_c)$，由正交补定理得 $\nabla J\in\mathcal{R}(J_c^T)$。依赖 CQ 的是“$\ker(J_c)$ 中任一向量都能实现为可行曲线切向量”；若 $J_c$ 退化（如 $z^2=0$ 在 $z=0$ 处 $J_c=0$），乘子可能根本不存在。
    - **第 4 题**：向域内可行微移 $v$ 满足 $a_k^T v<0$，极小性 $\nabla J^T v=-\eta_k(a_k^T v)\ge0$ 迫使 $\eta_k\ge0$（只推不拉）。若方向写反为 $a_k^T U\ge d_k$ 而不改拉格朗日项，则等价于对 $-a_k^T U\le -d_k$ 取负号乘子，判号条件反转为 $\eta_k\le0$。
    - **第 5 题**：`PRIMAL_INFEASIBLE` 说明可行域为空、式 (5) 无解，优先排查接触状态机是否将互斥约束（支撑静止 vs 腾空）同时写入；KKT 分解奇异说明 $A_e$ 行秩亏导致 Schur 补不可逆，优先排查是否重复写入了冗余动力学等式。

## 8. 参考资料

- Boyd, S. & Vandenberghe, L. *Convex Optimization*. Cambridge University Press, 2004.（凸集/凸函数、SOCP、KKT 与拉格朗日对偶，第 3、4、5 章）
- Nocedal, J. & Wright, S. J. *Numerical Optimization*, 2nd ed. Springer, 2006.（约束规范 LICQ、二阶充分条件与等式 QP，第 12、16 章）
- Di Carlo, J. et al. "Dynamic Locomotion in the MIT Cheetah 3 Through Convex Model-Predictive Control." *IEEE/RSJ IROS*, 2018.（足式 Convex MPC 中的线性化四棱锥摩擦约束实践）
- Stellato, B. et al. "OSQP: An Operator Splitting Solver for Quadratic Programs." *Mathematical Programming Computation*, 2020.（标准 QP 接口与双残差停机）
