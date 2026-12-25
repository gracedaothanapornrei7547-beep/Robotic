# 操作空间控制 OSC 与动态一致零空间

!!! abstract "本章定位"
    - **本课唯一核心重点**：将关节空间刚体动力学完整投影至末端笛卡尔任务空间，建立操作空间动力学 $\Lambda(q)\dot V + \eta(q,\dot q) = F$ 以消除各向异性惯量畸变，并从动能度规极小化严格导出**动态一致广义逆 $\bar J$ 与力矩层零空间投影 $N^T$**，实现冗余次任务对主任务加速度的零泄漏解耦。
    - **承上启下**：上承 [计算力矩控制 CTC 与反馈线性化](计算力矩控制CTC与反馈线性化.md) 与 [雅可比矩阵 Jacobian](../../02_运动学与动力学/2.微分运动学与静力学/雅可比矩阵Jacobian.md)；下启第 4 节接触交互控制 [阻抗控制与导纳控制](../4.交互与力控制/阻抗控制与导纳控制.md)。

## 1. 从关节空间到任务空间的动力学控制需求

在机械臂末端作业任务中，期望轨迹与物理交互条件通常直接在笛卡尔任务空间（TCP 位姿、速度、加速度与接触力）中定义。将末端任务需求转化为关节驱动力矩，工程上存在三条递进路线，各自具有明确的适用边界：

- **逆运动学（IK）+ 关节空间 CTC**：先通过逆运动学将末端轨迹映射为关节轨迹 $q_d(t)$，再用上一章的关节 CTC 进行跟踪。该方法在无接触纯定位任务中结构成熟，但存在两类固有局限：一是面对冗余机械臂或临近奇异构型时，IK 解不唯一且易产生关节速度突变；二是由于反馈闭环建立在关节坐标下，难以沿笛卡尔主轴方向独立设定末端刚度与阻尼特性。
- **任务空间简化 PD + G（虚功映射）**：直接在末端构造虚拟弹簧–阻尼力 $F_{\mathrm{cmd}} = K_x e_x + D_x e_V$，通过虚功原理映射为关节力矩 $\tau = J^T F_{\mathrm{cmd}} + G(q)$（足式机器人虚拟模型控制 VMC 亦基于此思想）。该方法避开了逆运动学求解，但未补偿末端等效惯量矩阵 $\Lambda(q)$ 与雅可比变化偏置 $\eta(q,\dot q)$，因此同一任务力在不同笛卡尔方向和不同构型下产生的末端加速度差异悬殊，高速动态跟踪精度有限。
- **操作空间控制（Operational Space Control, OSC）**：将关节空间刚体动力学完整投影至任务空间，建立任务力与末端加速度之间的精确动力学方程 $\Lambda(q)\dot V + \eta(q,\dot q) = F$，随后在末端加速度层实施反馈线性化，并在动能意义下对冗余自由度进行零空间解耦。

从结构上看，OSC 本质上是上一章关节空间 CTC 反馈线性化在末端任务空间上的严格推广。

## 2. 操作空间动力学推导与惯量各向异性

第 1 节的三路线对比指出，仅用 $\tau = J^T F_{\mathrm{PD}} + G(q)$（路线 B）之所以无法在全工作空间获得一致的末端响应，根源在于关节空间的构型耦合惯量 $M(q)$ 映射到末端后会呈现强烈的方向与构型依赖性。要实现任务空间层的精确反馈线性化，首要任务是将关节动力学严格投影至末端任务空间，导出**操作空间等效惯量 $\Lambda(q)$** 与**非线性偏置力 $\eta(q, \dot q)$**。

设任务雅可比矩阵 $J(q) \in \mathbb{R}^{m\times n}$ 满行秩（$\operatorname{rank}(J) = m \le n$），关节质量矩阵 $M(q) \succ 0$，且任务速度 $V = J\dot q$ 与任务广义力 $F$ 定义在相同的参考点与坐标系下。首先不计外部环境接触力，将虚功力矩映射 $\tau = J^T F$ 代入关节动力学方程 $M(q)\ddot q + h(q,\dot q) = \tau$，解出关节加速度：

$$
\ddot q = M^{-1}\big(J^T F - h\big)
$$

对微分运动学关系 $V = J(q)\dot q$ 求时间全导数，得到末端任务加速度：

$$
\dot V = J\ddot q + \dot J \dot q
$$

将 $\ddot q$ 代入上式，消去关节加速度变量：

$$
\dot V = J M^{-1} J^T F - J M^{-1} h + \dot J \dot q
$$

由于 $M^{-1}(q) \succ 0$ 且 $J(q)$ 满行秩，对称矩阵 $A_{\mathrm{task}}(q) = J M^{-1} J^T \in \mathbb{R}^{m\times m}$ 严格正定可逆。由此定义**操作空间惯量矩阵（Operational Space Inertia Matrix）**：

$$
\boxed{\Lambda(q) = \big(J M^{-1} J^T\big)^{-1}}
$$

从力学与几何两个层面理解 $\Lambda(q)$ 的物理含义：

- **动能等价性**：在一维标量情形 $V = J\dot q$ 下，关节侧质量 $M$ 折算到末端的等效质量为 $\Lambda = M / J^2 = (J M^{-1} J^T)^{-1}$；在多自由度情形下，当关节速度取最小动能映射 $\dot q = \bar J V$ 时，系统动能恰好等于 $\frac{1}{2}\dot q^T M \dot q = \frac{1}{2}V^T \Lambda(q) V$。
- **动态各向异性（惯量椭球）**：$\Lambda(q)$ 为对称正定矩阵，其特征值与特征向量定义了末端在当前构型下的**操作空间惯量椭球**，定量刻画了沿不同笛卡尔方向施加单位力时所呈现的等效质量差异。

将末端加速度方程两端同时左乘 $\Lambda(q)$，左侧 $J M^{-1} J^T$ 精确消去为单位阵 $I_m$：

$$
\Lambda \dot V = F - \Lambda\big(J M^{-1} h - \dot J \dot q\big)
$$

移项合并即得完整的**操作空间动力学方程**：

$$
\boxed{
\begin{aligned}
\Lambda(q)\dot V + \eta(q, \dot q) &= F \\
\eta(q, \dot q) &= \Lambda\big(J M^{-1} h - \dot J \dot q\big)
\end{aligned}
}
$$

操作空间非线性偏置力 $\eta(q,\dot q)$ 包含三项物理贡献：广义重力与关节科氏/离心力经惯性投影到末端任务空间的等效偏置力 $\Lambda J M^{-1} h$，以及由连杆转动导致的雅可比几何变化项 $-\Lambda \dot J \dot q$。若末端 TCP 同时承受外部环境交互力 $F_{\mathrm{ext}}$（与 $F$ 同参考系和正方向约定），方程右端修正为 $F + F_{\mathrm{ext}}$。

![平面 2R 直角构型操作空间惯量椭圆与等效质量各向异性](../../assets/figures/ctrl_osc_inertia_ellipsoid.svg)

如上图直角 2R 构型的惯量椭球所示：沿 X 轴方向末端等效质量为 $0.333\ \mathrm{kg}$，沿 Y 轴方向等效质量为 $1.667\ \mathrm{kg}$，**两个正交方向的等效惯量相差 5 倍**。若仅采用未补偿 $\Lambda(q)$ 的 Task-Space PD，施加 $1\ \mathrm{N}$ 净任务力在 X 方向产生 $3.00\ \mathrm{m/s^2}$ 加速度，在 Y 方向仅产生 $0.60\ \mathrm{m/s^2}$；OSC 通过 $F = \Lambda a^* + \eta$ 按各向惯量矩阵对任务力进行精确缩放，消除了构型与方向引起的加速度响应畸变。

## 3. OSC 闭环控制律与三维姿态误差边界

在操作空间动力学 $\Lambda(q)\dot V + \eta(q,\dot q) = F$ 的基础上，与关节空间 CTC 对称，先在末端加速度层规定期望闭环动态：

$$
a^* = \dot V_d + K_x e_x + D_x (V_d - V)
$$

将其代入操作空间动力学迫使 $\dot V = a^*$，解出所需任务广义力 $F$ 并通过虚功映射得到关节驱动力矩：

$$
F = \Lambda a^* + \eta, \qquad \boxed{\tau = J^T\big(\Lambda a^* + \eta\big)}
$$

在模型精确且无外力、非奇异条件下，平动自由度闭环满足完全解耦的常系数二阶线性方程 $\ddot e_p + D_p \dot e_p + K_p e_p = 0$，增益 $K_p, D_p$ 可按二阶标准型直接配置期望自然频率与阻尼比。

!!! important "平动线性化与 SO(3) 姿态微分差异"
    平动坐标属于欧氏空间 $\mathbb{R}^3$，直接满足全局线性误差方程；但若任务包含三维旋转姿态（$R \in SO(3)$），姿态误差必须采用李群对数映射 $e_R = \operatorname{Log}(R_d R^T)$（参见 [SO(3)/SE(3) 与李代数扰动](../../01_数学基础/3.空间数学与李群李代数/SO3与SE3李代数扰动.md)）构造，并与角速度 $\omega$ 保持表达框架严格一致。由于对数误差导数 $\dot e_R$ 与角速度误差 $\omega_d - \omega$ 之间存在 $SO(3)$ 右雅可比逆矩阵的非线性耦合，大姿态误差下不可直接视为全局欧氏线性误差系统。

## 4. 冗余自由度与动态一致零空间投影

第 3 节已经实现了末端主任务的加速度级解耦，但在实际机械臂应用中，关节数往往大于主任务维度（$n > m$，例如 7 自由度机械臂执行 6 维末端位姿任务，或 6 自由度机械臂仅控制 3 维末端位置）。若直接套用微分运动学中的零空间投影往冗余关节里叠加次任务力矩（如保持舒适中位 $q_{\mathrm{rest}}$、远离限位或连杆避障），非但无法隔离干扰，反而会通过质量矩阵耦合把刚刚解耦好的末端主任务重新拉偏。

记期望辅助关节力矩经零空间投影算子 $P$ 映射后的分量为：

$$
\tau_{\mathrm{null}} = P \tau_0, \qquad \tau_0 = K_0(q_{\mathrm{rest}} - q) - D_0 \dot q
$$

本节首先揭示普通运动学零空间投影在力矩层产生加速度泄漏的力学根源，再从动能度规极小化推导出唯一保证零泄漏的**动态一致投影算子**。

### 4.1 运动学伪逆零空间在力矩层产生加速度泄漏的机理

在微分运动学中，欧氏最小范数伪逆 $J^\dagger = J^T(J J^T)^{-1}$ 对应的对称正交零空间投影矩阵 $N_k = I - J^\dagger J$ 满足 $J N_k = 0$。若直接将其用于力矩层叠加 $\tau = J^T F + N_k^T \tau_0$，会导致严重的**主任务加速度泄漏**。

根源在于速度空间与力矩空间的映射关系不同：$J N_k = 0$ 仅保证速度投影不产生末端速度（$J \dot q_{\mathrm{null}} = 0$），但附加关节力矩 $\tau_{\mathrm{null}}$ 必须先经由**逆质量矩阵 $M^{-1}(q)$** 产生关节加速度 $\Delta\ddot q = M^{-1}\tau_{\mathrm{null}}$，再经雅可比映射为末端加速度 $\Delta \dot V = J M^{-1}\tau_{\mathrm{null}}$。因此，使次任务力矩在当前瞬时对主任务末端加速度产生零干扰的充要条件是**动态解耦条件**：

$$
J M^{-1} \tau_{\mathrm{null}} = 0
$$

除非质量矩阵 $M(q)$ 恰好是单位阵的标量倍，否则 $J M^{-1} N_k^T \ne 0$，运动学伪逆零空间必然通过惯性耦合向主任务注入虚假加速度。

### 4.2 动能度规极小化与动态一致广义逆推导

为了在包含惯量度规的构型空间中构造与主任务动态正交的广义逆，考虑在关节动能度规 $\frac{1}{2}v^T M v$ 下求解满足末端速度约束 $J v = V$ 的最小动能速度反解问题：

$$
\min_v \;\frac{1}{2} v^T M v \qquad \text{s.t.}\quad J v = V
$$

构造拉格朗日函数（乘子向量 $\ell \in \mathbb{R}^m$）：

$$
\mathcal{L}(v, \ell) = \frac{1}{2} v^T M v + \ell^T(V - J v)
$$

对 $v$ 求梯度并令为零：

$$
\nabla_v \mathcal{L} = M v - J^T \ell = 0 \implies v = M^{-1} J^T \ell
$$

代入运动学约束 $J v = V$ 解出拉格朗日乘子 $\ell$：

$$
J M^{-1} J^T \ell = V \implies \ell = \big(J M^{-1} J^T\big)^{-1} V = \Lambda V
$$

此处乘子 $\ell = \Lambda V$ 的物理含义恰好为末端任务空间的**广义动量（瞬时冲量）**。回代即得唯一最小动能速度映射 $v = M^{-1} J^T \Lambda V$，由此严格定义**动态一致广义逆（Dynamically Consistent Generalized Inverse）**：

$$
\boxed{\bar J = M^{-1} J^T \Lambda}
$$

易验证其满足右逆恒等式 $J \bar J = (J M^{-1} J^T)\Lambda = I_m$。据此定义速度层的动态一致零空间投影算子：

$$
N = I - \bar J J = I - M^{-1} J^T \Lambda J
$$

它满足幂等性 $N^2 = N$ 与速度正交性 $J N = 0$。由于广义力位于广义速度的对偶空间，力矩层的投影算子为 $N$ 的转置（伴随算子）$N^T$，从而得到含零空间次任务的完整 OSC 控制律：

$$
\boxed{\tau = J^T F + N^T \tau_0}
$$

**主任务加速度零泄漏严格证明**：直接检验次任务力矩 $N^T \tau_0$ 经 $M^{-1}$ 投向主任务空间的加速度贡献：

$$
\begin{aligned}
J M^{-1} N^T
&= J M^{-1} \big(I - \bar J J\big)^T \\
&= J M^{-1} \big(I - J^T \Lambda J M^{-1}\big) \\
&= J M^{-1} - \underbrace{\big(J M^{-1} J^T\big) \Lambda}_{I_m} J M^{-1} \\
&= J M^{-1} - J M^{-1} = 0
\end{aligned}
$$

由此证明，对任意辅助关节力矩 $\tau_0 \in \mathbb{R}^n$，经 $N^T$ 投影后的次任务力矩 $N^T \tau_0$ 在理想瞬时动力学下对主任务末端加速度的干扰恒为零。

!!! warning "零空间投影算子的转置警告"
    欧氏正交投影 $N_k = I - J^\dagger J$ 对称（$N_k^T = N_k$），但动态一致零空间矩阵 $N = I - M^{-1} J^T \Lambda J$ 是黎曼度规 $M(q)$ 下的斜投影算子，**在欧氏内积下通常不对称（$N^T \ne N$）**。速度层投影必须使用 $N$，力矩层（对偶空间）投影必须使用 $N^T$；若在代码中误写为 $N \tau_0$，将彻底破坏 $J M^{-1} N^T = 0$ 恒等式。

## 5. 2R 直角构型全链路手算与零空间泄漏定量对比

继续沿用前两章同一平面 2R 刚体模型（$q = [0, \pi/2]^T,\; \dot q = [0, 0]^T$），定量验算全维 2D OSC 及 1D 退化任务的零空间泄漏。

### 5.1 全维 2D 操作空间 OSC 计算

当前构型下的雅可比、质量逆矩阵与广义重力为：

$$
\begin{aligned}
J &= \begin{bmatrix} -0.4 & -0.4 \\ 0.5 & 0 \end{bmatrix}, \\
M^{-1} &= \begin{bmatrix} 2.4 & -2.4 \\ -2.4 & 21.15 \end{bmatrix}, \\
h &= G = \begin{bmatrix} 9.81 \\ 0 \end{bmatrix}
\end{aligned}
$$

逐步计算 $J M^{-1}$、操作空间惯量 $\Lambda$ 与重力偏置力 $\eta$：

$$
\begin{aligned}
J M^{-1} &=
\begin{bmatrix}
0 & -7.5 \\
1.2 & -1.2
\end{bmatrix} \\
J M^{-1} J^T &=
\begin{bmatrix}
3 & 0 \\
0 & 0.6
\end{bmatrix} \\
\Lambda &= \operatorname{diag}\left(\frac{1}{3},\; \frac{5}{3}\right)
\end{aligned}
$$

$$
\eta = \Lambda (J M^{-1} h) =
\begin{bmatrix}
1/3 & 0 \\
0 & 5/3
\end{bmatrix}
\begin{bmatrix}
0 \\
11.772
\end{bmatrix}
=
\begin{bmatrix}
0 \\
19.62
\end{bmatrix}\ \mathrm{N}
$$

给定末端位置误差 $e_p = [0.02, 0.01]^T\ \mathrm{m}$、$K_x = 100 I$，速度与参考加速度为零，则目标加速度 $a^* = [2, 1]^T\ \mathrm{m/s^2}$，算得任务力与关节力矩：

$$
\begin{aligned}
F &= \Lambda a^* + \eta =
\begin{bmatrix}
0.666667 \\
21.286667
\end{bmatrix}\ \mathrm{N} \\
\tau &= J^T F =
\begin{bmatrix}
10.376667 \\
-0.266667
\end{bmatrix}\ \mathrm{N\cdot m}
\end{aligned}
$$

回代动力学方程验算实际关节加速度 $\ddot q = M^{-1}(\tau - h) = [2, -7]^T\ \mathrm{rad/s^2}$，再映射回任务空间得 $J \ddot q = [2, 1]^T = a^*$，与期望末端加速度严格一致。

### 5.2 退化为 1D X-任务下的三种零空间投影对照

现将主任务退化为仅约束末端 X 坐标（$J_x = [-0.4, -0.4]$），释放 1 维冗余零空间并施加次任务力矩 $\tau_0 = [1, 0]^T\ \mathrm{N\cdot m}$，定量对比三种投影对主任务 X 轴加速度的泄漏量：

![1D-X 任务零空间力矩投影的末端加速度泄漏对比](../../assets/figures/ctrl_osc_nullspace_leakage.svg)

- **情形 A（误用运动学伪逆零空间 $N_k^T \tau_0$）**：由 $J_x^\dagger = [-1.25, -1.25]^T$ 算得欧氏零空间矩阵与投影力矩：

$$
\begin{aligned}
N_k &= \begin{bmatrix} 0.5 & -0.5 \\ -0.5 & 0.5 \end{bmatrix}, \\
\tau_{\mathrm{null},k} &= N_k^T \tau_0 = \begin{bmatrix} 0.5 \\ -0.5 \end{bmatrix}
\end{aligned}
$$

向主任务 X 轴产生的加速度泄漏为：

$$
J_x M^{-1} \tau_{\mathrm{null},k} = \begin{bmatrix} 0 & -7.5 \end{bmatrix}
\begin{bmatrix} 0.5 \\ -0.5 \end{bmatrix} = +3.75\ \mathrm{m/s^2} \ne 0
$$

- **情形 B（动态一致零空间 $N_{\mathrm{dyn}}^T \tau_0$）**：由 $\Lambda_x = 1/3$ 得 $\bar J_x = M^{-1} J_x^T \Lambda_x = [0, -2.5]^T$，相应投影矩阵与力矩为：

$$
\begin{aligned}
N_{\mathrm{dyn}} &= I_2 - \bar J_x J_x = \begin{bmatrix} 1 & 0 \\ -1 & 0 \end{bmatrix}, \\
N_{\mathrm{dyn}}^T \tau_0 &= \begin{bmatrix} 1 \\ 0 \end{bmatrix}
\end{aligned}
$$

检验加速度泄漏：$J_x M^{-1} N_{\mathrm{dyn}}^T \tau_0 = [0, -7.5]\,[1, 0]^T = 0$，实现**严格零泄漏**。

- **情形 C（漏写转置误用 $N_{\mathrm{dyn}} \tau_0$）**：算得 $N_{\mathrm{dyn}} \tau_0 = [1, -1]^T$，向主任务 X 轴注入的虚假加速度高达 $J_x M^{-1}(N_{\mathrm{dyn}} \tau_0) = +7.50\ \mathrm{m/s^2}$，误差幅度达到运动学伪逆的两倍。

从矩阵结构可直接验证该物理结果：因 $J_x M^{-1} = [0, -7.5]$ 的第一列恰好为零，唯有仅在关节 1 上施加次任务力矩、关节 2 施加零附加力矩时，连杆才仅沿 Y 方向产生加速度而不干扰 X 方向。

## 6. 高效数值实现、奇异阻尼与向交互控制的衔接

### 6.1 避免显式矩阵求逆的 4 步 Cholesky 流水线

在高频实时控制线程中，对大维质量矩阵 $M(q)$ 与任务惯量逆 $A = J M^{-1} J^T$ 直接求显式逆矩阵既耗时又易损失数值精度。工程标准实现通过 Cholesky / LDLT 分解按如下 4 步完成：

1. 求解多右端线性方程组 $M Y = J^T$，得到 $Y = M^{-1} J^T$；
2. 组装对称正定小矩阵 $A = J Y \in \mathbb{R}^{m\times m}$ 并做 Cholesky 分解；
3. 复用该分解直接求解 $A F = a^* + J M^{-1} h - \dot J \dot q$ 得到任务广义力 $F$（全程不对 $\Lambda$ 显式求逆）；
4. 复用同一分解求解 $A \bar J^T = Y^T$（利用对称性 $A = A^T$），转置即得动态一致广义逆 $\bar J$。

### 6.2 奇异阻尼边界与向交互控制的过渡

当机械臂逼近运动学奇异构型（$A = J M^{-1} J^T$ 的最小特征值趋近 0）时，为防止任务力与关节力矩发散，工程上常引入阻尼正则化 $\Lambda_\epsilon = (A + \epsilon I)^{-1}$ 或自适应 SVD 奇异值阈值裁剪。需要明确其理论代价：**加入正则阻尼 $\epsilon > 0$ 后，右逆恒等式变为 $J \bar J_\epsilon = A(A + \epsilon I)^{-1} \ne I$，主次任务间的零空间解耦退化为近似隔离**；若同时需要严格满足电机力矩上限、关节限位或地面摩擦锥等不等式约束，则应升级至第 8 节的 [全身控制 WBC 与 HQP](../8.全身控制WBC/全身控制WBC与HQP.md)。

此外，纯位置/轨迹跟踪型 OSC 与主动柔顺交互控制存在明确分界。当末端接触刚性环境承受外力 $F_{\mathrm{ext}}$ 时，若仍采用纯加速度目标 $a^* = \dot V_d + K_x e_x + D_x e_V$，代回带外力的操作空间动力学 $\Lambda \dot V + \eta = F + F_{\mathrm{ext}}$ 得闭环误差方程（令 $\delta x = x - x_d$）：

$$
\delta \ddot x + D_x \delta \dot x + K_x \delta x = \Lambda^{-1}(q) F_{\mathrm{ext}}
$$

可见纯轨迹 OSC 在受外力时呈现出的等效交互惯量就是随构型变化的自然惯量 $\Lambda(q)$，且刚性跟踪目标在面对位置定位误差或硬接触面时极易产生过大接触冲击力。若要主动塑造末端对外力的等效质量—阻尼—刚度响应，或同时控制法向接触力与切向位置，则自然进入第 4 节的 [阻抗控制与导纳控制](../4.交互与力控制/阻抗控制与导纳控制.md) 与 [力控制与力位混合控制](../4.交互与力控制/力控制与力位混合控制.md)。

## 7. 易混概念与工程红线

| 易混点 / 红线 | 常见错误理解 | 严格结论与工程处理 |
|---|---|---|
| Task-Space PD+G vs OSC | 认为 $\tau = J^T(K_x e_x + D_x e_V) + G(q)$ 已实现末端解耦 | 简化虚拟力映射未乘 $\Lambda(q)$ 也未补 $-\Lambda\dot J\dot q$，各方向等效惯量相差悬殊；完整动态解耦须用 OSC |
| 速度零空间 $N$ vs 力矩零空间 $N^T$ | 仿照运动学对称伪逆直接写 $N \tau_0$ 叠加次任务力矩 | 动态一致算子 $N = I - \bar J J$ 不对称；速度投影用 $N$，力矩层必须写 $N^T\tau_0$，漏写转置会严重泄漏加速度 |
| OSC vs 主动阻抗控制 | 以为 OSC 本身已经规定了末端柔顺交互惯量 | 纯轨迹 OSC 呈现的是随构型变化的自然惯量 $\Lambda(q)$；主动塑造期望交互参数 $(M_d, D_d, K_d)$ 须接入阻抗/导纳控制 |

## 8. 自测题

1. 从 $\ddot q = M^{-1}(J^T F - h)$ 推导 $\Lambda \dot V + \eta = F$ 时，偏置项 $\eta = \Lambda(J M^{-1} h - \dot J \dot q)$ 中为何包含 $-\Lambda \dot J \dot q$？其物理含义是什么？
2. 在动能度规极小化 $\frac{1}{2}v^T M v$ 的拉格朗日推导中，拉格朗日乘子解为 $\ell = \Lambda V$，其量纲与物理含义是什么？
3. 为什么代码实现中既不能用运动学伪逆零空间 $N_k^T \tau_0$，也不能将动态一致投影漏写转置写成 $N_{\mathrm{dyn}} \tau_0$？引入奇异阻尼 $\Lambda_\epsilon = (J M^{-1} J^T + \epsilon I)^{-1}$ 后，零泄漏性质会发生什么变化？
4. 若 6 轴 UR5e 机械臂仅控制末端 3 维空间位置（$m=3$）而放开姿态自由度，其冗余零空间维度是多少？若精确控制 6 维末端位姿（$m=6$），6 轴 UR5e 与 7 轴 Panda 的零空间维度各为多少？

??? info "自测参考解析（点击展开核对）"
    - **第 1 题**：对末端速度 $V = J\dot q$ 求时间导数得 $\dot V = J\ddot q + \dot J\dot q$；代入 $\ddot q$ 并左乘 $\Lambda$ 消去 $J M^{-1} J^T$ 后移项，即得 $\eta = \Lambda(J M^{-1} h - \dot J \dot q)$。其中 $-\Lambda \dot J \dot q$ 表示在当前关节速度下，为抵消雅可比随构型变化产生的几何/向心附加加速度所需要的任务广义力。
    - **第 2 题**：$\ell = \Lambda V$ 的平动分量单位为 $\mathrm{kg\cdot m/s} = \mathrm{N\cdot s}$、转动分量单位为 $\mathrm{N\cdot m\cdot s}$，物理含义是使末端从静止瞬时加速至任务速度 $V$ 所需的**任务空间广义动量（瞬时冲量）**。
    - **第 3 题**：欧氏内积下 $N_{\mathrm{dyn}}$ 不对称，漏写转置直接破坏 $J M^{-1} N_{\mathrm{dyn}}^T = 0$；运动学伪逆 $N_k^T$ 仅保证速度正交，力矩经 $M^{-1}$ 后仍向主任务泄漏加速度。引入奇异阻尼 $\epsilon I$ 后 $J \bar J_\epsilon = A(A + \epsilon I)^{-1} \ne I$，主次任务不再严格零泄漏，仅保留近似隔离。
    - **第 4 题**：UR5e（$n=6$）仅控 3D 位置（$m=3$）时拥有 `6 - 3 = 3` 维冗余零空间；精确控制 6D 位姿（$m=6$）且处于满秩非奇异构型时，UR5e 零空间维度为 `0`，7 轴 Panda（$n=7$）的零空间维度为 `1`。
