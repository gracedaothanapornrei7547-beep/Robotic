# 非线性规划与 SQP 序列二次规划

!!! abstract "本章定位"
    - **核心问题**：当刚体大角度旋转、接触切换与避障约束打破线性假设时，如何将连续轨迹优化离散化为有限维非线性规划（NLP），并通过逐轮线性化 KKT 条件构造局部 QP 序列（SQP），在降低目标代价的同时修复弯曲流形上的动力学缺陷？
    - **前置基础**：[高斯–牛顿与 LM 方法](../1.无约束优化与非线性最小二乘/高斯牛顿与LM方法.md)（残差雅可比与 Gram 阵）、[标准 QP 与 KKT 条件](../2.凸优化与二次规划/标准QP与KKT条件.md)（等式/不等式 KKT 与分块消元）。
    - **下游去向**：内层局部 QP 的高速求解见 [ADMM 与 OSQP 原理](../4.数值求解器原理与选型/ADMM与OSQP原理.md) 与 [内点法 IPM 与主动集法对比](../4.数值求解器原理与选型/内点法IPM与主动集法对比.md)；闭环滚动时域控制与轨迹优化见第五章 [迭代 LQR 与微分动态规划 iLQR / DDP](../../05_控制理论与算法/6.最优控制理论/迭代LQR与微分动态规划iLQR.md) 与 [NMPC 与 SQP](../../05_控制理论与算法/7.模型预测控制/NMPC与SQP.md)。
    - **验证脚本**：`code/optimization/test_optimization_solvers.py`（`test_two_round_gn_sqp`）。

凸二次规划（Convex QP）之所以能在单个周期内给出全局最优解，前提是动力学必须写成线性递推 $x_{k+1}=Ax_k+Bu_k$。然而一旦四足机器人做出高跳空翻等大角度姿态机动、机械臂在狭窄障碍间绕行，或足地接触相位在未知时刻切换，系统状态方程 $\dot x=f(x,u)$ 与约束流形便会显著弯曲。如果只在初值处做一次线性化就解 QP，算出的步长顺着切线跨出去，代回真实非线性动力学后立刻暴露出巨大的积分偏差（称为“动力学缺陷”）。

要沿弯曲的约束流形真正逼近最优轨迹，必须把连续时间最优控制压缩为有限维非线性规划（NLP），并在每次更新轨迹与乘子后重新线性化——这就是**序列二次规划（Sequential Quadratic Programming, SQP）**。

## 1. 从连续轨迹优化到有限维 NLP：三类离散化范式

连续最优控制寻找的是无穷维控制函数 $u(t)$，计算机只能优化有限维向量。在时间网格 $t_0<t_1<\dots<t_N$ 上离散化后，问题化为标准有限维 NLP：

$$
\begin{aligned}
\min_{z\in\mathbb R^n}\quad & J(z)\\
\text{s.t.}\quad & c(z)=0,\qquad a(z)\le 0
\end{aligned}
\tag{1}
$$

其中 $z\in\mathbb R^n$ 为堆叠的决策向量，$J(z)$ 为标量代价，$c:\mathbb R^n\to\mathbb R^{m_e}$ 为等式约束（动力学缺陷、初末边值），$a:\mathbb R^n\to\mathbb R^{m_i}$ 为不等式约束（关节力矩限幅、避障、线性化摩擦锥）。

### 1.1 Single Shooting、Multiple Shooting 与 Direct Collocation 的深层权衡

三类主流直接转录（Direct Transcription）范式的分歧，集中在一件事上：**中间时刻状态 $x_k$ 是通过前向积分被隐式消去，还是作为独立决策变量显式暴露给优化器？** 这一选择决定了敏感度条件数、并行化能力与热启动效率。

**1. 单次射击（Direct Single Shooting）**：决策向量只保留控制序列 $z=[u_0^\top,\dots,u_{N-1}^\top]^\top$，状态 $x_k$ 完全从 $x_0$ 出发沿 $\dot x=f(x,u)$ 串行积分递推。表面上看变量数最少，但对长时域强非线性或不稳定系统（如倒立摆、足式躯干俯仰）却是灾难性的：初期控制量 $u_0$ 的微小扰动经链式法则连乘敏感度矩阵 $\frac{\partial x_N}{\partial u_0}=\left(\prod_{k=1}^{N-1}\frac{\partial F_k}{\partial x_k}\right)\frac{\partial F_0}{\partial u_0}$ 后会呈指数级放大。结果是目标与终端约束的雅可比极其稠密且条件数极差，更无法用已知的参考状态轨迹做热启动。

**2. 多重射击（Direct Multiple Shooting）**：将每个网格点的状态与控制一同放入决策向量 $z=[x_0^\top,u_0^\top,\dots,x_N^\top]^\top$，同时施加段间连续性**缺陷约束（Defect Constraints）**：

$$
x_{k+1}-F_k(x_k,u_k)=0,\qquad k=0,\dots,N-1,
$$

其中 $F_k(x_k,u_k)$ 是第 $k$ 段短时域 $[t_k,t_{k+1}]$ 的数值积分映射。这一改动带来了三项决定性的工程收益：
- **切断指数级敏感度传播**：每个积分段彼此独立，敏感度局部化在单步内，极大改善了高维长时域优化的条件数；
- **天然多核并行**：各段 $F_k(x_k,u_k)$ 及其雅可比 $\frac{\partial F_k}{\partial x_k},\frac{\partial F_k}{\partial u_k}$ 的积分计算完全解耦，可并行加速；
- **支持状态轨迹热启动与块带状稀疏**：进入滚动时域 NMPC 时，可以直接把上一拍平移后的状态–控制轨迹喂入初值（哪怕暂不满足非线性缺陷，SQP 也能逐步缝合），且 KKT 矩阵呈漂亮的**块带状/块三对角稀疏结构**，直接匹配 HPIPM 等 Riccati 求解器（见第五章 [NMPC 与 SQP](../../05_控制理论与算法/7.模型预测控制/NMPC与SQP.md)）。

**3. 直接配点（Direct Collocation）**：进一步把短时域数值积分器也拆成代数等式，用分段低阶多项式直接逼近区间内的状态演化与导数，无需在优化循环内反复调用 ODE 积分器。其 KKT 矩阵最为稀疏（每行仅耦合相邻节点），但变量和等式总数最多，适合离线全身复杂接触或大尺度绕障规划。

| 离散化范式 | 决策变量 $z$ | 动力学处理 | 雅可比结构与条件数 | 并行与热启动能力 | 主流适用场景 |
|---|---|---|---|---|---|
| 单次射击 | 仅控制 $[u_0,\dots,u_{N-1}]$ | 串行前向积分消去状态 | 稠密；敏感度连乘指数恶化 | 难并行；无法状态热启动 | 极短时域稳定系统、原型验证 |
| 多重射击 | 状态与控制 $[x_0,u_0,\dots,x_N]$ | 显式缺陷 $x_{k+1}-F_k(x_k,u_k)=0$ | 块带状稀疏；条件数良态 | 各段积分全并行；支持状态热启动 | **在线 NMPC（acados / OCS2）首选** |
| 直接配点 | 节点状态、控制（及中点量） | 多项式配点代数缺陷 $=0$ | 最稀疏（仅耦合邻近节点） | 约束求值全并行；支持全状态初猜 | 离线复杂全身轨迹规划（GPOPS / Drake） |

图 1 将三种范式在时间轴上的变量布局与缺陷约束位置并置，可以清晰看出决策变量（蓝点）与段间缝合等式是如何演变的。

![三种离散化范式对比](../../assets/figures/sqp_discretization.svg)

*图 1　三种离散化布局：单次射击（上）仅优化控制量；多重射击（中）显式保留节点状态并用积分缺陷缝合；直接配点（下）用中点与多项式代数替代数值积分。*

### 1.2 直接配点公式：梯形法与 Hermite–Simpson 法

记离散时间步长 $h=t_{k+1}-t_k$（单位 $\mathrm{s}$），节点斜率 $f_k=f(x_k,u_k)$（状态量纲除以 $\mathrm{s}$）。

**梯形配点**假定区间内状态导数呈线性变化，要求状态增量等于两端斜率的平均乘以步长：

$$
x_{k+1}-x_k=\frac{h}{2}\bigl(f_k+f_{k+1}\bigr),
$$

其局部截断误差为 $O(h^3)$、全局积分精度二阶。**Hermite–Simpson 配点**则用三次多项式拟合状态轨迹：先用两端状态与斜率插值出中点状态

$$
x_c=\frac12\bigl(x_k+x_{k+1}\bigr)+\frac{h}{8}\bigl(f_k-f_{k+1}\bigr),
$$

中点控制 $u_c$ 取线性插值 $\tfrac12(u_k+u_{k+1})$ 或直接新增为独立变量，再施加 Simpson 积分缺陷等式：

$$
x_{k+1}-x_k=\frac{h}{6}\bigl(f_k+4f(x_c,u_c)+f_{k+1}\bigr).
$$

该格式局部误差降至 $O(h^5)$、全局达四阶精度（图 2）。务必明确：这里的精度阶数是 $h\to0$ 时离散轨迹逼近连续 ODE 的速度，粗网格下上述代数缺陷并不会自动归零，它们依然作为式 (1) 中 $c(z)=0$ 的一部分交由 SQP 迭代压低至容差以内。

![梯形与 Hermite–Simpson 配点](../../assets/figures/sqp_collocation.svg)

*图 2　直接配点代数缺陷：梯形法取两端斜率均分（左），Hermite–Simpson 构造中点并赋予 $1:4:1$ 积分权重（右）。*

## 2. SQP 核心推导：从非线性 KKT 到局部 QP {: .derivation-heading }

拿到有限维 NLP 式 (1) 后，SQP 的每一轮迭代围绕四个紧密衔接的问题展开：目标二阶曲率该用谁（§2.1）？线性化 KKT 如何化为标准 QP（§2.2）？海森非正定或太昂贵怎么处理（§2.3）？步长既要降目标又要修缺陷该怎么评判（§2.4）？先统一全篇符号：

| 符号 | 维度 | 物理与代数含义 |
|---|---|---|
| $z$，$\Delta z$ | $n\times1$ | 决策向量与本轮搜索步长 |
| $c(z)$，$a(z)$ | $m_e\times1$，$m_i\times1$ | 非线性等式与不等式约束 |
| $J_c$，$J_a$ | $m_e\times n$，$m_i\times n$ | 约束雅可比，$J_c=\partial c/\partial z$ |
| $\lambda$，$\eta$ | $m_e\times1$，$m_i\times1$ | 等式乘子与不等式乘子（$\eta\ge0$） |
| $H_{\mathcal L}$ | $n\times n$ | 精确拉格朗日海森，式 (2) |
| $H$ | $n\times n$ | 局部 QP 实际传入的海森（精确或保凸近似） |
| $\lambda_{\mathrm{QP}}$ | $m_e\times1$ | 内层 QP 返回的新乘子估计，等于 $\lambda+\Delta\lambda$ |
| $\alpha\in(0,1]$ | 标量 | 线搜索回溯比例，切勿与物理积分步长 $h$ 混淆 |
| $\phi_\nu$，$\nu$ | 标量 | L1 精确价值函数与罚权重，§2.4 |

以下推导成立的默认前提为：$J$、$c$、$a$ 二阶连续可微；解附近满足线性无关约束规范（LICQ）；每轮构造的局部 QP 可行。特别提醒：SQP 是一类局部收敛算法，即使加入价值函数线搜索实现“全局化（即从较远初值也能单调推进）”，收敛终点依然是满足 KKT 条件的局部驻点，而非保证全局最优。

### 2.1 拉格朗日海森中的约束曲率项

在平直约束上优化时，目标曲率完全由 $\nabla^2 J$ 描述；但在弯曲流形 $c(z)=0$ 上行走时，约束边界自身的弯曲会改变沿流形切线观察到的有效曲率。因此二阶导必须对包含约束项的拉格朗日函数求导。以等式约束 $\mathcal L(z,\lambda)=J(z)+\lambda^\top c(z)$ 为例（求二阶导时视乘子 $\lambda$ 固定）：

$$
\begin{aligned}
\nabla_z\mathcal L(z,\lambda)
&=\nabla J(z)+\sum_{i=1}^{m_e}\lambda_i\nabla c_i(z)
=\nabla J(z)+J_c(z)^\top\lambda,\\
H_{\mathcal L}(z,\lambda)
&=\nabla_z^2\mathcal L(z,\lambda)
=\nabla^2 J(z)+\sum_{i=1}^{m_e}\lambda_i\nabla^2 c_i(z)
\end{aligned}
\tag{2}
$$

含不等式约束 $\eta^\top a(z)$ 时再叠加 $\sum_j\eta_j\nabla^2a_j(z)$。第二项 $\sum_i\lambda_i\nabla^2c_i$ 便是<span class="ekf-key">约束曲率项</span>：乘子绝对值越大、约束弯曲越剧烈，忽略它越会丧失局部二次收敛。

但精确组装 $H_{\mathcal L}$ 会立刻遇到两个棘手问题：第一，刚体动力学本身已是一阶导数的嵌套，其二阶导数张量 $\nabla^2 c_i$ 的计算极其耗时；第二，由于乘子 $\lambda_i$ 可正可负，$H_{\mathcal L}$ 在全空间完全可能**非正定**！例如取 $J=z_1^2+z_2^2$、$c=z_1^2+z_2-1=0$，则

$$
H_{\mathcal L}
=\begin{bmatrix}2&0\\0&2\end{bmatrix}
+\lambda\begin{bmatrix}2&0\\0&0\end{bmatrix}
=\begin{bmatrix}2+2\lambda&0\\0&2\end{bmatrix}.
$$

当 $\lambda<-1$ 时左上角元素为负。虽然根据二阶充分条件，原问题只需约化海森（即限制在切空间 $\ker(J_c)$ 上）正定即可保证局部极小，但绝大多数凸 QP 求解器强制要求整个传入矩阵 $H\succeq0$，否则立即报错或输出无界步。先记住这一冲突，我们接下来看 Newton–KKT 系统如何自然化出局部 QP。

### 2.2 等价性证明：Newton–KKT 线性化就是局部 QP

暂看等式约束 NLP 的一阶 KKT 条件，把驻点方程与原始可行方程堆叠为关于联合变量 $w=(z,\lambda)$ 的非线性求根系统：

$$
G(z,\lambda)=
\begin{bmatrix}
\nabla J(z)+J_c(z)^\top\lambda\\
c(z)
\end{bmatrix}=0.
$$

对其施加牛顿迭代 $G+J_G\Delta w=0$。逐块求雅可比：左上块是 $\nabla_z\mathcal L$ 对 $z$ 的导数（即式 (2) 的 $H_{\mathcal L}$），右上块是对 $\lambda$ 的导数 $J_c^\top$，左下块是 $c$ 对 $z$ 的导数 $J_c$，右下块为零。由此得到四块牛顿方程：

$$
\begin{bmatrix}
H_{\mathcal L} & J_c^\top\\
J_c & 0
\end{bmatrix}
\begin{bmatrix}
\Delta z\\
\Delta\lambda
\end{bmatrix}
=
-\begin{bmatrix}
\nabla J(z)+J_c^\top\lambda\\
c(z)
\end{bmatrix}.
\tag{3}
$$

将式 (3) 拆开并定义更新后的乘子 $\lambda_{\mathrm{QP}}:=\lambda+\Delta\lambda$，把右端旧乘子项 $-J_c^\top\lambda$ 移至左端合并：

$$
\begin{aligned}
H_{\mathcal L}\Delta z+J_c^\top\Delta\lambda
&=-\nabla J(z)-J_c^\top\lambda,\\
\nabla J(z)+H_{\mathcal L}\Delta z+J_c^\top\lambda_{\mathrm{QP}}&=0,\\
J_c\Delta z+c(z)&=0.
\end{aligned}
$$

对照 [标准 QP 与 KKT 条件](../2.凸优化与二次规划/标准QP与KKT条件.md) 中的等式 KKT 系统：上面两行恰好对应二次目标 $\frac12\Delta z^\top H_{\mathcal L}\Delta z+\nabla J(z)^\top\Delta z$ 与线性约束 $J_c(z)\Delta z=-c(z)$ 的最优性条件！再把线性化的不等式约束 $a(z)+J_a(z)\Delta z\le0$ 一并加入，即得一般 SQP 每轮求解的<span class="ekf-key">局部 QP 子问题</span>：

$$
\begin{aligned}
\min_{\Delta z}\quad & \frac12\Delta z^\top H\Delta z+\nabla J(z)^\top\Delta z\\
\text{s.t.}\quad & J_c(z)\Delta z=-c(z),\\
& J_a(z)\Delta z\le -a(z)
\end{aligned}
\tag{4}
$$

这一等价转化揭示了两条极为实用的工程推论：其一，**内层 QP 返回的乘子 $\lambda_{\mathrm{QP}}$ 本身就是牛顿更新后的新乘子**，无需再做额外叠加；其二，非线性不等式的激活集切换全权交由内层 QP 求解器自动判决，外层 SQP 无需手动猜测约束起停。图 3 完整梳理了这条从非线性 KKT 到局部 QP 的代数转化链。

![Newton–KKT 等价转化为局部 QP](../../assets/figures/sqp_newton_kkt_qp.svg)

*图 3　Newton–KKT 系统与局部 QP 的等价转换：将旧乘子合并入 $\lambda_{\mathrm{QP}}$ 后，右端线性项仅剩目标梯度 $\nabla J$。*

### 2.3 工业海森近似：GN-SQP 与 Powell 阻尼 BFGS

为绕开精确海森 $H_{\mathcal L}$ 的高昂二阶导与非正定陷阱，机器人轨迹优化常采用两类保凸近似方案（图 4）。

![三类海森选择对比](../../assets/figures/sqp_hessian_choices.svg)

*图 4　海森构造的三条路线对比：无论采用哪类海森近似，式 (4) 中的线性化动力学与不等式约束一行都不能省。*

**方案一｜高斯–牛顿近似（GN-SQP）**：追踪型 MPC 的目标几乎总是加权残差平方和 $J(z)=\frac12 r(z)^\top W r(z)$（$W\succeq0$）。如上一节所述，直接舍弃目标二阶曲率与约束曲率，取 $H_{\mathrm{GN}}=J_r^\top W J_r$。由于 $v^\top H_{\mathrm{GN}}v=\|W^{1/2}J_rv\|_2^2\ge0$，==$H_{\mathrm{GN}}$ 天生恒半正定、免二阶导，是 `acados` 和 `OCS2` 在线 NMPC 的默认海森==。需警惕两点：若 $J_r$ 列不满秩，$H_{\mathrm{GN}}$ 仍会奇异导致步长不唯一，工程上须叠加微小正则 $\delta I$；此外 GN-SQP 的收敛阶通常为线性（仅在零残差时逼近二次），切莫将其与精确牛顿的二次收敛混为一谈。

**方案二｜Powell 阻尼 BFGS**：对于非最小二乘的通用目标（如最短时间、最小能耗），利用前后两轮的步差 $s_k=z_{k+1}-z_k$ 与同乘子下的拉格朗日梯度差

$$
y_k=\nabla_z\mathcal L(z_{k+1},\lambda_{k+1})-\nabla_z\mathcal L(z_k,\lambda_{k+1})
$$

维护对称正定阵 $B_k$。由于非凸约束可能导致 $s_k^\top y_k\le0$ 破坏正定性，Powell 阻尼在检测到 $s_k^\top y_k<0.2\,s_k^\top B_ks_k$ 时，沿 $B_ks_k$ 与 $y_k$ 构造凸组合 $r_k=\theta_ky_k+(1-\theta_k)B_ks_k$，迫使修正后严格满足 $s_k^\top r_k=0.2\,s_k^\top B_ks_k$：

$$
\begin{aligned}
\theta_k s_k^\top y_k+(1-\theta_k)s_k^\top B_ks_k&=0.2\,s_k^\top B_ks_k,\\
\theta_k\bigl(s_k^\top y_k-s_k^\top B_ks_k\bigr)&=-0.8\,s_k^\top B_ks_k,\\
\theta_k&=\frac{0.8\,s_k^\top B_ks_k}{s_k^\top B_ks_k-s_k^\top y_k}.
\end{aligned}
$$

随后代入标准 BFGS 公式 $B_{k+1}=B_k-\frac{B_ks_ks_k^\top B_k}{s_k^\top B_ks_k}+\frac{r_kr_k^\top}{s_k^\top r_k}$。只要 $B_k\succ0$ 且 $s_k\ne0$，就有 $s_k^\top r_k=0.2\,s_k^\top B_ks_k>0$，保证 $B_{k+1}\succ0$。例如当 $s_k^\top B_ks_k=0.2$、$s_k^\top y_k=-0.14$ 时，算出 $\theta_k=0.16/0.34\approx0.4706$，修正后 $s_k^\top r_k=0.04>0$。在二阶充分条件成立下，阻尼 BFGS-SQP 可获得超线性收敛。

### 2.4 L1 精确价值函数：在目标下降与缺陷修复之间做裁判

解出局部 QP 步长 $\Delta z$ 后，初值偏远时满步 $z+\Delta z$ 仍可能发散。但有约束优化无法单靠目标函数 $J(z)$ 决定是否接受步长：步长可能大幅降低了 $J$ 却把轨迹扯离动力学流形，而把轨迹拉回流形时 $J$ 又可能短暂升高。为此引入兼具两项度量的 **L1 精确价值函数（Merit Function）**：

$$
\phi_\nu(z)=J(z)+\nu\|c(z)\|_1,
$$

其中罚权重 $\nu>0$（量纲为目标量纲除以约束量纲）。沿 $\Delta z$ 求方向导数：由式 (4) 等式约束 $J_c\Delta z=-c(z)$，有 $c_i(z+\alpha\Delta z)=c_i+\alpha(J_c\Delta z)_i+o(\alpha)=(1-\alpha)c_i+o(\alpha)$，故 $\frac{d}{d\alpha}\big|_{\alpha=0^+}\|c(z+\alpha\Delta z)\|_1=-\|c(z)\|_1$。再利用式 (4) 驻点条件 $\nabla J=-H\Delta z-J_c^\top\lambda_{\mathrm{QP}}$ 左乘 $\Delta z^\top$ 并代入 $J_c\Delta z=-c$：

$$
\begin{aligned}
\nabla J^\top\Delta z
&=-\Delta z^\top H\Delta z-\lambda_{\mathrm{QP}}^\top J_c\Delta z
=-\Delta z^\top H\Delta z+\lambda_{\mathrm{QP}}^\top c,\\
D(\phi_\nu;\Delta z)
&=\nabla J^\top\Delta z-\nu\|c\|_1
=-\Delta z^\top H\Delta z+\lambda_{\mathrm{QP}}^\top c-\nu\|c\|_1\\
&\le -\Delta z^\top H\Delta z-\bigl(\nu-\|\lambda_{\mathrm{QP}}\|_\infty\bigr)\|c\|_1.
\end{aligned}
\tag{5}
$$

最后一步应用了 Hölder 不等式 $\lambda_{\mathrm{QP}}^\top c\le\|\lambda_{\mathrm{QP}}\|_\infty\|c\|_1$。==式 (5) 给出了步长检验的核心门槛：当 $H\succ0$ 且罚权重选定 $\nu>\|\lambda_{\mathrm{QP}}\|_\infty$ 时，除已达驻点（$\Delta z=0,c=0$）外，$D(\phi_\nu;\Delta z)<0$ 严格成立==，保证 Armijo 回溯必能在有限次折半内找到可接受步长 $\alpha\in(0,1]$。

> **两个不可忽视的边界**：第一，若 $H$ 仅半正定（如未正则化 GN），$\Delta z^\top H\Delta z$ 可能为零，此时式 (5) 仅靠 $\nu>\|\lambda_{\mathrm{QP}}\|_\infty$ 无法在 $c=0$ 处保证严格下降；第二，在接近最优解的最后几步，L1 价值函数折角可能诱发 **Maratos 效应**——拒绝本可二次收敛的满步长 $\alpha=1$，将收敛速度拖慢为线性。工程上常辅以二阶可行性修正（SOC）或 Filter 滤波器法来消除 Maratos 障碍。

含不等式约束时价值函数相应扩展为 $\phi_\nu(z)=J(z)+\nu\bigl(\|c(z)\|_1+\|[a(z)]_+\|_1\bigr)$，阈值同时受乘子 $\lambda_{\mathrm{QP}}$ 与 $\eta_{\mathrm{QP}}$ 控制。图 5 显示了方向导数上界随 $\nu$ 跨越乘子无穷范数阈值后的变化。

![L1 价值函数罚权重阈值](../../assets/figures/sqp_l1_merit.svg)

*图 5　L1 价值函数方向导数上界：当罚权重 $\nu$ 超过对偶乘子无穷范数 $\|\lambda_{\mathrm{QP}}\|_\infty$ 时（充分条件），上界被压入负区。*

## 3. 数值手算：抛物线流形上的两轮 GN-SQP

下面通过一道无量纲两变量算例，完整手算两轮 GN-SQP，亲眼见证线性化切线跨步如何留下缺陷、下一轮重线性化又如何快速缝合（对应 `code/optimization/test_optimization_solvers.py` 的 `test_two_round_gn_sqp`）。

考察目标 $J(x_1,u)=\tfrac12(x_1-2)^2+\tfrac12u^2$，受限于抛物线流形 $c(z)=u^2-x_1=0$，决策变量 $z=[x_1,u]^\top$。若对比线性基线 $x_1=u$，一次 QP 即得 $x_1^*=u^*=1$。面对非线性约束，梯度 $\nabla J=[x_1-2,\;u]^\top$、残差即 $[x_1-2,\;u]^\top$（$H_{\mathrm{GN}}=I_2$）、约束雅可比 $J_c=[-1,\;2u]$。从初值 $(x_1,u,\lambda)=(1,1,0)$ 出发，取满步 $\alpha=1$：

**第 1 轮迭代**：初值在流形上（$c=0$），$\nabla_z\mathcal L=[-1,1]^\top$，$J_c=[-1,2]$。代入式 (3)（以 $H_{\mathrm{GN}}=I_2$ 替代 $H_{\mathcal L}$；注意首轮因 $\lambda=0$ 使 $H_{\mathcal L}=I_2$ 与 GN 巧合相等）：

$$
\begin{aligned}
\Delta x_1-\Delta\lambda&=1,\\
\Delta u+2\Delta\lambda&=-1,\\
-\Delta x_1+2\Delta u&=0.
\end{aligned}
$$

解得 $\Delta u=0.2$、$\Delta x_1=0.4$、$\Delta\lambda=-0.6$，更新至 $(1.4,\;1.2,\;-0.6)$。回代真实约束发现**缺陷 $c=1.2^2-1.4=0.04$**——线性化只保证了切线上的可行性，流形弯曲留下了 $0.04$ 偏差！此时驻点残差为 $\nabla_z\mathcal L=[x_1-2-\lambda,\;u+2u\lambda]^\top=[0,\;-0.24]^\top$。

**第 2 轮迭代**：在新点处重线性化得 $J_c=[-1,2.4]$，式 (3) 更新为：

$$
\begin{aligned}
\Delta x_1-\Delta\lambda&=0,\\
\Delta u+2.4\Delta\lambda&=0.24,\\
-\Delta x_1+2.4\Delta u&=-0.04.
\end{aligned}
$$

解得 $6.76\Delta u=0.144 \implies \Delta u\approx0.021302$、$\Delta x_1=\Delta\lambda\approx0.091124$，状态推进至 $(1.491124,\;1.221302,\;-0.508876)$。缺陷骤降近两个数量级至 $0.000454$，已极度逼近解析真值 $(1.5,\;\sqrt{1.5}\approx1.224745,\;-0.5)$。

这里正好印证 §2.1 的讨论：第 2 轮起点 $\lambda=-0.6$，此时精确海森 $H_{\mathcal L}=\operatorname{diag}(1,\,1+2\lambda)=\operatorname{diag}(1,\,-0.2)$ **在全空间非正定**；但在约束切方向 $d=[2.4,1]^\top$（满足 $J_cd=0$）上，约化海森 $d^\top H_{\mathcal L}d=2.4^2-0.2=5.56>0$，切空间仍是严格凸的。GN-SQP 用 $I_2$ 规避了全空间非正定性，换来稳健推进。

| 轮次 | $x_1$ | $u$ | $\lambda$ | 缺陷 $u^2-x_1$ | $\phi_1(z)=J(z)+\lvert c(z)\rvert$ |
|---:|---:|---:|---:|---:|---:|
| 0（初值） | 1.000000 | 1.000000 | 0.000000 | 0.000000 | 1.0000 |
| 1 | 1.400000 | 1.200000 | −0.600000 | 0.040000 | 0.9400 |
| 2 | 1.491124 | 1.221302 | −0.508876 | 0.000454 | 0.8757 |
| 收敛真值 | 1.500000 | 1.224745 | −0.500000 | 0.000000 | 0.8750 |

验证 §2.4 价值函数门槛：第 1 轮 $\lambda_{\mathrm{QP}}=-0.6$，取 $\nu=1.0>0.6$ 满足式 (5)。表中 $\phi_1$ 单调递减 $1.0000\to0.9400\to0.8757\to0.8750$——尽管第 1 轮产生了 $0.04$ 缺陷，综合价值仍显著下降，满步长 $\alpha=1$ 顺利获批。图 6 绘出了这两轮在 $(u,x_1)$ 平面上的切线跨步与流形回归轨迹。

![两轮 GN-SQP 迭代轨迹](../../assets/figures/sqp_gn_manifold_example.svg)

*图 6　两轮 GN-SQP 在抛物线流形上的演化（横轴 $u$、纵轴 $x_1$）：第 1 轮沿切线走出 $0.04$ 缺陷，第 2 轮迅速压回真解附近。*

## 4. 迭代闭环、实时迭代（RTI）与非线性优化选型

把 KKT 残差检查、海森构造、局部 QP 求解、L1 价值函数线搜索与重线性化连成一体，便得到图 7 的完整 SQP 闭环。需特别留意两条工程机制：第一，收敛出口必须在“更新后重新计算 KKT 残差”处检验（确保驻点平衡与真实流形缺陷同时达标）；第二，若强非线性导致线性化后的不等式与等式相互冲突（局部 QP 不可行），必须转入**弹性松弛恢复（Feasibility Restoration）**，引入高罚权重的松弛变量拿到回归步，切勿直接报错停机。

![SQP 迭代闭环](../../assets/figures/sqp_iteration_loop.svg)

*图 7　SQP 完整闭环：每轮更新轨迹与乘子后重新线性化并复核 KKT 残差；局部 QP 不可行时触发弹性松弛恢复。*

进入在线闭环控制时，不同频率与约束特征决定了三条主流非线性规划路线的分工（闭环集成与多拍时域调度细节见第五章 [NMPC 与 SQP](../../05_控制理论与算法/7.模型预测控制/NMPC与SQP.md)）：

| 算法路线 | 海森近似 | 动力学可行性维护 | 硬不等式支持 | 典型框架与适用场景 |
|---|---|---|---|---|
| 精确海森 SQP | $H_{\mathcal L}$ + 正定修正 | 多重射击显式缺陷 | 原生（内层 QP） | IPOPT / SNOPT（离线高精度轨迹生成） |
| **GN-SQP + RTI** | $H_{\mathrm{GN}}$（+微小正则） | 每拍一轮线性化 + 轨迹移位热启动 | 原生（HPIPM 等内层 QP） | **acados / OCS2（50–250 Hz 在线 NMPC）** |
| [iLQR / DDP（SLQ）](../../05_控制理论与算法/6.最优控制理论/迭代LQR与微分动态规划iLQR.md) | GN + Riccati 反向传播 | 前向 Rollout 强制动力学可行 | 弱（需 AL / 投影外层包装） | Crocoddyl / OCS2-SLQ（软约束高速全身追踪） |

其中 **实时迭代（Real-Time Iteration, RTI）** 是嵌入式 NMPC 突破算力天花板的关键策略：控制线程不在单拍内死等 SQP 迭代 10 轮至收敛，而是每个控制周期仅组装并求解**一轮**局部 QP，立即截取首拍控制量下发执行器，同时利用上一个周期的预测轨迹与乘子移位热启动，沿着时间轴实现“边滚动、边收敛”。

## 5. 工程红线

!!! warning "SQP 轨迹优化部署的五项硬性红线"
    - **禁止在实时回调中死等完全收敛**：在线 NMPC 务必采用 RTI 策略或设定严格迭代上限与超时保护，超时则返回移位后的上一拍可行控制序列。
    - **勿被首轮 $\lambda=0$ 的巧合误导**：只有初值乘子为零时 GN 才恰好与精确 $H_{\mathcal L}$ 相等；第二轮起约束曲率立即生效，切勿误以为 GN-SQP 具备精确牛顿的二阶收敛阶。
    - **严防非正定海森直传凸 QP**：若选用精确 $H_{\mathcal L}$ 而未做特征值截断或对角正定修正，遇到负乘子时内层凸 QP 求解器会直接报无界故障；反之采用 $H_{\mathrm{GN}}$ 时若雅可比秩亏仍需加 $\delta I$ 正则。
    - **局部 QP 不可行先松弛而非停机**：线性化约束冲突并不等价于原 NLP 无解；对动力学以外的软/安全边界增设弹性松弛变量，并在收敛监测中确认松弛量随迭代归零。
    - **严禁混用三个“步长”**：物理离散时间步长 $h$（$\mathrm{s}$）、优化步长向量 $\Delta z$ 与线搜索缩放标量 $\alpha\in(0,1]$ 分属不同层级，命名与调参时务必严格隔离。

无论每轮线性化出多复杂的局部 QP，最终毫秒级的性能瓶颈都落在内层凸 QP 求解器身上。下一篇 [ADMM 与 OSQP 原理](../4.数值求解器原理与选型/ADMM与OSQP原理.md) 与 [内点法 IPM 与主动集法对比](../4.数值求解器原理与选型/内点法IPM与主动集法对比.md) 将彻底拆解这些求解器内核。

## 6. 自测题

1. 对比 Direct Single Shooting、Multiple Shooting 与 Direct Collocation：为何长时域强非线性机器人任务几乎不用单次射击？多重射击如何改善条件数并支持热启动？
2. 从四块 Newton–KKT 方程（式 (3)）出发，通过定义 $\lambda_{\mathrm{QP}}=\lambda+\Delta\lambda$ 推导局部 QP 的一阶条件，并说明为什么外层 SQP 可直接覆盖更新乘子？
3. 在 GN-SQP 中用 $H_{\mathrm{GN}}$ 替换精确拉格朗日海森后，为何线性化约束 $J_c\Delta z=-c(z)$ 一行也不能省略？$H_{\mathrm{GN}}$ 恒半正定为何工程上仍常叠加 $\delta I$？
4. 式 (5) 给出 L1 价值函数的保证门槛 $\nu>\|\lambda_{\mathrm{QP}}\|_\infty$。这是充分条件还是必要条件？若接近解时满步 $\alpha=1$ 频繁被拒、收敛突然变慢，最先怀疑什么现象？
5. §3 手算算例第 1 轮在原流形上出发，更新后反而留下了 $0.04$ 的动力学缺陷，为何价值函数依然批准了满步长？

??? info "参考解析（点击展开核对）"
    - **第 1 题**：单次射击通过前向积分消去状态，导致对早期控制的敏感度经雅可比连乘指数放大，条件数极差且无法使用参考状态热启动；多重射击将各网格点状态作为决策变量并施加段间缺陷等式，切断了长程敏感度链、实现各段并行积分与块带状稀疏，同时天然接受参考状态初猜。
    - **第 2 题**：将式 (3) 上行 $-J_c^\top\lambda$ 移至左侧与 $J_c^\top\Delta\lambda$ 合并为 $J_c^\top\lambda_{\mathrm{QP}}$，与下行 $J_c\Delta z=-c$ 联立恰好是局部 QP 式 (4) 的 KKT 条件；由于 $\lambda_{\mathrm{QP}}=\lambda+\Delta\lambda$ 本就是牛顿更新后的新乘子，可直接覆盖旧乘子。
    - **第 3 题**：$H_{\mathrm{GN}}$ 仅近似目标二阶曲率，无法感知动力学与几何约束流形的弯曲，省略线性化约束会使步长脱离可行流形。$J_r$ 列不满秩时 $H_{\mathrm{GN}}$ 奇异（半正定但零特征值），会导致局部 QP 解不唯一，故常加 $\delta I$ 正则保正定。
    - **第 4 题**：充分条件（基于 Hölder 不等式放缩得到的上界）。接近解时满步长被频繁拒绝并退化为线性收敛，最先怀疑 L1 价值函数折角引起的 **Maratos 效应**，而非一味增大 $\nu$。
    - **第 5 题**：$\phi_1(z)=J(z)+|c(z)|$ 综合衡量目标与违背。第 1 轮目标 $J$ 的下降幅度远远盖过了 $0.04$ 的缺陷罚项（$\phi_1$ 从 $1.0000$ 降至 $0.9400$），且 $\nu=1.0>|\lambda_{\mathrm{QP}}|=0.6$ 严格满足式 (5) 的下降保证。

## 7. 参考资料

- Nocedal, J. & Wright, S. J. *Numerical Optimization*, 2nd ed., Springer, 2006.（SQP 理论、L1 价值函数与 Maratos 效应，第 18 章）
- Betts, J. T. *Practical Methods for Optimal Control and Estimation Using Nonlinear Programming*, 2nd ed., SIAM, 2010.（单次/多重射击与直接配点法权威专著）
- Diehl, M., Ferreau, H. J. & Haverbeke, N. "Efficient Numerical Methods for Nonlinear MPC and Moving Horizon Estimation." *Nonlinear Model Predictive Control*, Springer, 2009.（多重射击与实时迭代 RTI 原创文献）
- Verschueren, R. et al. "acados — a modular open-source framework for fast embedded optimal control." *Mathematical Programming Computation*, 2022.
- Mastalli, C. et al. "Crocoddyl: An Efficient and Versatile Framework for Multi-Contact Optimal Control." *IEEE ICRA*, 2020.
