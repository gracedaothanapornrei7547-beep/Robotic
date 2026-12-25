# 雅可比矩阵 Jacobian

!!! abstract "本章定位"
    - **解决什么问题**：围绕关节空间与任务空间之间的一阶微分映射，把同一个雅可比矩阵 $J(q)$ 展开为四把控制工具——**速度映射 $V = J\dot q$、加速度偏置 $\dot V = J\ddot q + \dot J\dot q$、虚功静力矩对偶 $\tau = J^T F$，以及 SVD 奇异谱/可操作度椭球/冗余零空间**。
    - **范围与前置**：前置 [正运动学与 DH 参数](../1.刚体与串联运动学/正运动学与DH参数.md)、[分块矩阵、伪逆与零空间投影](../../01_数学基础/1.线性代数与矩阵计算/分块矩阵伪逆与零空间投影.md) 与 [$SO(3)$、$SE(3)$ 与李代数局部扰动](../../01_数学基础/3.空间数学与李群李代数/SO3与SE3李代数扰动.md)；正文聚焦串联机构（闭链五杆见 [闭链动力学与 MPC+WBC 核心算法](../../09_个人项目集合/2.十二自由度并联腿四足/闭链动力学与MPC_WBC核心算法.md)），数值算例均在 `code/kinematics/test_jacobian.py` 通过双精度核验。
    - **下游衔接**：质心雅可比直连 [拉格朗日动力学](../4.刚体动力学与递归算法/拉格朗日动力学.md) 的 $M(q)$ 组装，虚功项 $J_c^T F_c$ 与无滑移约束 $J_c\ddot q + \dot J_c\dot q = 0$ 直连 [浮动基座全身动力学](../5.浮动基座与接触动力学/浮动基座全身动力学.md) 与 WBC。

## 1. 全章主线与符号约定

正运动学 $p = f(q)$ 只能回答“末端此刻位于何处”，而实时控制必须同时回答四个瞬时问题：关节速度如何映射为末端速度、高速运动时末端加速度会产生怎样的偏置项、末端施加广义力 $F$ 时关节需提供多大静力矩、以及奇异构型与冗余自由度如何量化和利用。这四个问题的共同枢纽正是<span class="ekf-key">雅可比矩阵（Jacobian）</span>，全章按五步依次展开：

- **§2.1 2R 位置雅可比**：从平面 2R 直接求导，建立“第 $j$ 列 = 单关节单位转速对应的末端速度”与“两列共线即奇异”的几何直觉。
- **§2.2 三维 6D 几何/空间/解析 Jacobian**：用 FK 副产物 $(z_{i-1}, p_{i-1})$ 叉乘组装三维雅可比，并厘清伴随互换与欧拉角解析奇异。
- **§2.3 加速度映射与 $\dot J\dot q$**：对速度式再求一次导，分离出 CTC/OSC/WBC 不可漏掉的向心/科氏偏置加速度。
- **§2.4 虚功原理与静力对偶**：用虚功守恒三步导出 $\tau = J^T F$，打通 VMC 与笛卡尔阻抗的力矩分配。
- **§2.5 SVD 奇异谱、椭球对偶与零空间**：揭示速度椭球（$\sigma_i$）与静力椭球（$1/\sigma_i$）的互逆关系，以及冗余臂如何用 $(I - J^+ J)\dot q_0$ 叠加次级任务。

| 符号 | 维度 | 物理意义 | 单位 |
|---|---|---|---|
| $q$ | $n\times 1$ | 转动关节广义位置向量 | $\mathrm{rad}$ |
| $\dot q, \ddot q$ | $n\times 1$ | 关节速度与加速度向量 | $\mathrm{rad/s},\;\mathrm{rad/s^2}$ |
| $p$ | $m\times 1$ | 末端位置向量（2R 中 $m=2$，三维空间 $m=3$） | $\mathrm{m}$ |
| $V = [v^T, \omega^T]^T$ | $6\times 1$ | 三维末端线速度与角速度旋量 | $\mathrm{m/s},\;\mathrm{rad/s}$ |
| $J(q)$ | $6\times n$（或 $m\times n$） | 雅可比矩阵（分块 $J = [J_v;\, J_\omega]$） | $\mathrm{m/rad},\;1$ |
| $F$ | $6\times 1$（或 $m\times 1$） | 机器人对环境施加的末端广义力（与 $V$ 同向约定） | $\mathrm{N},\;\mathrm{N\cdot m}$ |
| $\tau$ | $n\times 1$ | 平衡该末端作用力所需的关节驱动力矩 | $\mathrm{N\cdot m}$ |

基准推导采用刚体无变形、无间隙的平面 2R 机械臂（连杆长 $l_1, l_2$，相对转角 $q_1, q_2$），其正运动学为：

$$
\begin{aligned}
x &= l_1\cos q_1 + l_2\cos(q_1 + q_2) \\
y &= l_1\sin q_1 + l_2\sin(q_1 + q_2)
\end{aligned}
$$

## 2. 核心数学推导

### 2.1 平面 2R 位置雅可比与行列式

为了直观揭示“关节角速度如何线性映射到末端速度”以及“伸直构型为何丧失自由度”，先对平面 2R 正运动学求一次时间导数，建立最简位置雅可比 $J_p(q)$。设关节轨迹为 $q = q(t)$，末端轨迹为 $p(t) = f(q(t))$，对时间应用多元复合函数链式法则：

$$
\begin{aligned}
\dot x &= \frac{\partial x}{\partial q_1}\dot q_1 + \frac{\partial x}{\partial q_2}\dot q_2 \\
\dot y &= \frac{\partial y}{\partial q_1}\dot q_1 + \frac{\partial y}{\partial q_2}\dot q_2
\end{aligned}
$$

写成矩阵形式，定义位置雅可比 $J_p(q) = \partial f(q)/\partial q$，即 $\dot p = J_p(q)\dot q$。记 $s_1=\sin q_1$、$c_1=\cos q_1$、$s_{12}=\sin(q_1+q_2)$、$c_{12}=\cos(q_1+q_2)$，逐项求偏导组装得：

$$
J_p(q) =
\begin{bmatrix}
-l_1 s_1 - l_2 s_{12} & -l_2 s_{12} \\
l_1 c_1 + l_2 c_{12} & l_2 c_{12}
\end{bmatrix}
$$

按二阶行列式展开、消去交叉项并应用差角正弦公式：

$$
\begin{aligned}
\det J_p(q)
&= (-l_1 s_1 - l_2 s_{12})(l_2 c_{12}) \\
&\quad - (-l_2 s_{12})(l_1 c_1 + l_2 c_{12}) \\
&= l_1 l_2 (s_{12} c_1 - c_{12} s_1) = l_1 l_2 \sin q_2
\end{aligned}
$$

把 $J_p = [J_1\;\; J_2]$ 按列拆开，$\dot p = J_1\dot q_1 + J_2\dot q_2$。第 $j$ 列的物理意义就是锁死其余关节、仅令第 $j$ 关节以 $1\;\mathrm{rad/s}$ 旋转时末端的速度矢量；<span class="ekf-key">当两列共线（$\det J_p = l_1 l_2 \sin q_2 = 0$，即伸直或折叠）时，雅可比降秩奇异</span>。

![平面 2R 位置雅可比逐列几何意义](../../assets/figures/jacobian_2r_columns.svg)

### 2.2 三维六维几何雅可比、空间/体 Jacobian 与解析 Jacobian 换算

直接对位置方程求偏导只适合 2R 这类低维平面机构；对于三维 6 轴/7 轴机械臂，旋转矩阵无法直接按标量求偏导且符号展开极其繁琐。沿用上一节“第 $i$ 列即单关节单位转速带来的末端速度”这一直觉，工程上直接用正运动学递推出的关节轴 $z_{i-1}$ 与原点 $p_{i-1}$ 按叉乘逐列组装**六维几何雅可比**，再经伴随变换与欧拉角雅可比打通不同参考系之间的换算。在三维空间中，末端线速度 $v \in \mathbb{R}^3$ 与角速度 $\omega \in \mathbb{R}^3$ 构成六维速度旋量：

$$
\begin{aligned}
V &= \begin{bmatrix} v \\ \omega \end{bmatrix} = \begin{bmatrix} J_v(q) \\ J_\omega(q) \end{bmatrix}\dot q = J(q)\dot q, \\
J(q) &\in \mathbb{R}^{6\times n}
\end{aligned}
$$

冻结其余所有关节，仅令第 $i$ 个转动关节旋转。设其在基座系下的单位旋转轴为 $z_{i-1}$，关节原点为 $p_{i-1}$，末端参考点为 $p_e$。由刚体定轴转动关系与线性叠加原理，<span class="ekf-key">几何 Jacobian 的转动关节第 $i$ 列</span>为：

$$
J_i =
\begin{bmatrix}
z_{i-1} \times (p_e - p_{i-1}) \\
z_{i-1}
\end{bmatrix}
$$

若第 $i$ 个关节为移动（棱柱）关节，它不产生角速度，对应列为 $[z_{i-1};\, 0_{3\times 1}]$。使用 URDF 等非 DH 坐标系时，直接取各关节在基座系下的真实转轴方向与原点坐标代入叉乘即可。

**空间 Jacobian $J_s$ 与体 Jacobian $J_b$ 的伴随互换**：在旋量指数积（PoE）表述中，若把速度旋量分别表达在基座空间系 $\{s\}$ 与末端随体系 $\{b\}$ 下（顺序记为**线速度在前** $[v^T, \omega^T]^T$，与第一章 [SO(3)、SE(3) 与李代数局部扰动](../../01_数学基础/3.空间数学与李群李代数/SO3与SE3李代数扰动.md) 及 Pinocchio / WBC 一致），两者的 Jacobian 直接通过 $SE(3)$ 伴随矩阵 $\operatorname{Ad}_{T_{sb}}$ 互换：

$$
\begin{aligned}
J_s(q) &= \operatorname{Ad}_{T_{sb}(q)}\, J_b(q), \\
\operatorname{Ad}_{T_{sb}} &= \begin{bmatrix} R_{sb} & [p_{sb}]_\times R_{sb} \\ 0 & R_{sb} \end{bmatrix}
\end{aligned}
$$

注意：后续第 4 节（[牛顿欧拉与 RNEA](../4.刚体动力学与递归算法/牛顿欧拉与RNEA.md) 与 [CRBA 与 ABA 正动力学](../4.刚体动力学与递归算法/CRBA与ABA正动力学.md)）采用 Featherstone 经典的**角速度在前**排列 $v = [\omega^T, v_O^T]^T$，此时对应的 $6\times 6$ 运动变换矩阵非对角块位于左下角而非右上角；在跨章对照或写代码时务必先核对上下 3 维的排列顺序。

**几何 Jacobian 与解析 Jacobian 的显式换算**：解析 Jacobian $J_a(q) = \partial \chi/\partial q$ 映射到最小姿态参数（如 ZYX 欧拉角 $\Theta = [\phi, \theta, \psi]^T$）的导数 $\dot\Theta$。由第一章 §3.5 已推导的 $\omega^W = E_W(\Theta)\dot\Theta$ 可知，两者满足：

$$
\begin{aligned}
J_{\mathrm{geom}}(q) &= \begin{bmatrix} I_3 & 0 \\ 0 & E_W(\Theta) \end{bmatrix} J_a(q) \\[6pt]
J_a(q) &= \begin{bmatrix} I_3 & 0 \\ 0 & E_W(\Theta)^{-1} \end{bmatrix} J_{\mathrm{geom}}(q)
\end{aligned}
$$

可见当俯仰角 $\theta \to \pm 90^\circ$ 时，$E_W(\Theta)^{-1}$ 奇异，解析 Jacobian 会引入表示奇异（万向节锁）；而<span class="ekf-key">几何 Jacobian 始终只反映真实的机构运动学奇异性</span>，可直接用于虚功映射 $\tau = J^T F$ 与动力学建模。下图对比了三维几何 Jacobian 的叉乘杠杆直观及三种常用参考系约定：

![三维几何 Jacobian 叉乘杠杆直观与三种参考系对比](../../assets/figures/jacobian_3d_screw_and_frames.svg)

### 2.3 加速度映射与向心附加项

一阶速度映射 $V = J\dot q$ 足以支撑速度控制与数值 IK；但进入计算力矩（CTC）、操作空间控制（OSC）或全身控制（WBC）后，控制器必须把任务空间期望加速度 $\dot V_d$ 约束到关节加速度 $\ddot q$。为此对速度方程再求一次时间导数，显式分离出连杆旋转引起的向心/科氏偏置加速度 $\dot J\dot q$。对 $V(t) = J(q(t))\dot q(t)$ 关于时间求导：

$$
\dot V = J(q)\ddot q + \dot J(q,\dot q)\dot q
$$

附加项 $\dot J\dot q$ 来自机器人运动时各连杆坐标系的旋转与伸缩。对平面 2R 的 $J_p(q)$ 逐元素求时间导数再乘以 $\dot q$，可得显式向心加速度项：

$$
\dot J_p(q, \dot q)\dot q =
\begin{bmatrix}
-l_1 c_1 \dot q_1^2 - l_2 c_{12}(\dot q_1 + \dot q_2)^2 \\
-l_1 s_1 \dot q_1^2 - l_2 s_{12}(\dot q_1 + \dot q_2)^2
\end{bmatrix}
$$

即使关节加速度 $\ddot q = 0$，只要 $\dot q \neq 0$，末端加速度 $\dot V$ 通常仍不为零。在现代三维刚体库（如 Pinocchio）中，工程上通常**不显式构造三维矩阵 $\dot J$**，而是<span class="ekf-key">令 $\ddot q = 0$ 调用一次运动学前向递推即可直接拿到末端偏置加速度 $a_{\mathrm{bias}} = \dot J(q, \dot q)\dot q$</span>，在 CTC、OSC 和 WBC 中直接复用。

### 2.4 虚功原理与静力矩对偶

位置、速度、加速度三条运动传递链齐备后，把方向反过来——在足式虚拟模型控制（VMC）与机械臂笛卡尔阻抗控制中，核心问题是“末端要对环境输出期望广义力 $F$，各关节电机应出多大静力矩 $\tau$”。借助分析力学的**虚功原理**，无需重新建力学方程，直接复用同一个雅可比矩阵的转置即可建立力与力矩的对偶关系。考虑无摩擦理想机构，当末端向环境施加广义力 $F$ 并产生虚位移 $\delta x = J(q)\delta q$ 时，任务空间与关节空间虚功相等：

$$
\begin{aligned}
F^T \delta x &= \tau^T \delta q && \text{（虚功守恒）} \\
F^T J(q)\delta q &= \tau^T \delta q && \text{（代入 } \delta x = J\delta q \text{）} \\
\bigl(\tau - J^T(q)F\bigr)^T \delta q &= 0 && \text{（移项并转置内积）}
\end{aligned}
$$

由于各广义虚位移分量相互独立，括号内必为零，得到机器人力控制的核心对偶式：<span class="ekf-key">静力矩映射 $\tau = J^T(q) F$</span>。该式只映射静态末端外力（足式 VMC 与笛卡尔阻抗外环的直接接口），高速大惯量工况仍需叠加重力 $g(q)$、科氏力 $C(q,\dot q)\dot q$ 与惯性项 $M(q)\ddot q$。下图汇总了二阶加速度拆分与虚功静力矩的对偶关系：

![末端加速度拆分与虚功静力矩对偶映射](../../assets/figures/jacobian_acc_and_virtual_work.svg)

### 2.5 SVD 奇异谱、四个基本子空间、可操作度椭球与冗余零空间

运动链（$J$）与静力链（$J^T$）闭合后，还剩“诊断与调优”两个关键问题：如何定量刻画奇异构型下“哪个方向丧失运动能力、却能承受极大静力”，以及 7 轴冗余臂多出的自由度如何用于避限位、避障而不破坏末端主任务。对 $J \in \mathbb{R}^{m\times n}$ 做奇异值分解 $J = U\Sigma V^T$，即可将奇异谱、速度/静力椭球对偶与冗余零空间系统阐明。Moore-Penrose 伪逆与阻尼最小二乘（DLS）在奇异值谱上的作用为：

$$
\begin{aligned}
J^+ &= \sum_{i=1}^{r}\frac{1}{\sigma_i} v_i u_i^T \\
J_{\mathrm{DLS}} &= \sum_{i=1}^{r}\frac{\sigma_i}{\sigma_i^2 + \lambda^2} v_i u_i^T
\end{aligned}
$$

结合第一章 [分块矩阵、伪逆与零空间投影](../../01_数学基础/1.线性代数与矩阵计算/分块矩阵伪逆与零空间投影.md) 的**四个基本子空间**，可以清晰把握奇异构型的双面性：

- **可达速度空间 $\mathcal{R}(J)$ 与奇异受力空间 $\ker(J^T)$**：当 $\sigma_i \to 0$ 时，机械臂沿左奇异方向 $u_i$ 输出有限速度需要无穷大关节转速；相反，沿该方向施加外力落在 $\ker(J^T)$ 内（$J^T F = 0$），可由结构内力承受而不消耗电机力矩。
- **速度椭球与静力椭球的互逆对偶**：在单位关节速度球 $\|\dot q\|_2^2 = 1$ 下，末端速度满足 $V^T (JJ^T)^{-1} V = 1$，椭球半轴长为 $\sigma_i$；在单位关节力矩球 $\|\tau\|_2^2 = 1$ 下，末端最大输出静力满足 $F^T (JJ^T) F = 1$，椭球半轴长为 $1/\sigma_i$。两者主轴完全重合但长短严格倒置——<span class="ekf-key">运动能力最强的方向，恰恰是静力输出能力最弱的方向</span>。

工程上常用 Yoshikawa 可操作度 $w(q) = \sqrt{\det(JJ^T)} = \prod_{i=1}^m \sigma_i$（正比于速度椭球体积）衡量远离奇异点的程度，或用各向同性指标 $1/\kappa(J) = \sigma_{\min}/\sigma_{\max}$ 评估方向均匀性。下图对照了常规满秩构型与边界奇异构型下的可操作度椭圆退化形态：

![常规满秩构型与边界奇异构型的可操作度椭圆对比](../../assets/figures/jacobian_manipulability_compare.svg)

对于冗余机械臂（$n > m$）在满行秩条件下的运动学通解为：

$$
\dot q = J^+ V_d + \bigl(I - J^+ J\bigr)\dot q_0
$$

第二项<span class="ekf-key">将辅助速度 $\dot q_0$（避限位、避障、姿态优化）投影到运动学零空间 $\ker(J)$，在不破坏主任务 $J\dot q = V_d$ 的前提下利用冗余自由度</span>。DLS 正则化推导与自适应阻尼策略详见 [逆运动学与奇异性](../1.刚体与串联运动学/逆运动学与奇异性.md)。

!!! derivation "核心推导结论 · 微分运动学与静力学四组核心关系"
    1. **一阶与二阶运动学**：$V = J(q)\dot q$、$\dot V = J(q)\ddot q + \dot J(q,\dot q)\dot q$，其中 $J_s = \operatorname{Ad}_{T_{sb}} J_b$。
    2. **静力对偶与子空间**：虚功守恒导出 $\tau = J^T(q)F$；奇异处 $\ker(J^T)$ 承载结构反力而不耗电机力矩，冗余臂以 $(I - J^+ J)\dot q_0$ 在 $\ker(J)$ 内执行次级任务。

## 3. 核心关系速查

将第 2 节推导的六组核心映射按物理含义与典型控制场景集中汇总，方便写控制器与代码核对时直接查阅：

| 核心关系式 | 物理意义 | 典型应用场景 |
|---|---|---|
| $p = f(q)$ | 非线性几何位置映射 | 正运动学求解、碰撞包络计算 |
| $V = J(q)\dot q$ | 局部线性速度映射 | 速度控制、雅可比迭代逆解、观测线性化 |
| $\dot V = J\ddot q + \dot J\dot q$ | 二阶加速度映射 | CTC、OSC、WBC 任务空间加速度约束 |
| $\tau = J^T(q)F$ | 虚功静力与力矩对偶映射 | VMC、笛卡尔阻抗控制、地面反力映射 |
| $J_s = \operatorname{Ad}_{T_{sb}} J_b$ | 空间系与体坐标系旋量 Jacobian 转换 | PoE 现代机器人学、不同参考系间映射 |
| $\dot q = J^+ V_d + (I-J^+J)\dot q_0$ | 最小范数逆解与零空间投影 | 冗余机械臂避限位、主次运动学任务 |

## 4. 完整数值算例

已知平面 2R 参数 $l_1 = 0.3\;\mathrm{m}$、$l_2 = 0.2\;\mathrm{m}$（此处取独立简化尺寸以便与 `test_jacobian.py` 对应；后续动力学章节统一取 $L_1=0.5,\; L_2=0.4\;\mathrm{m}$），构型 $q = [0,\; \pi/2]^T\;\mathrm{rad}$，关节速度 $\dot q = [1,\; 2]^T\;\mathrm{rad/s}$，末端输出力 $F = [10,\; 20]^T\;\mathrm{N}$。

**步骤 1：组装位置雅可比**。因 $q_1 = 0,\; q_1+q_2 = \pi/2$，有 $s_1=0,\; c_1=1,\; s_{12}=1,\; c_{12}=0$：

$$
J_p =
\begin{bmatrix}
-0.3(0) - 0.2(1) & -0.2(1) \\
0.3(1) + 0.2(0) & 0.2(0)
\end{bmatrix}
=
\begin{bmatrix}
-0.2 & -0.2 \\
0.3 & 0
\end{bmatrix}
$$

**步骤 2：末端线速度与平衡力矩**。

$$
\begin{aligned}
\dot p &= J_p\dot q =
\begin{bmatrix} -0.2 & -0.2 \\ 0.3 & 0 \end{bmatrix}
\begin{bmatrix} 1 \\ 2 \end{bmatrix}
= \begin{bmatrix} -0.6 \\ 0.3 \end{bmatrix}\;\mathrm{m/s} \\[6pt]
\tau &= J_p^T F =
\begin{bmatrix} -0.2 & 0.3 \\ -0.2 & 0 \end{bmatrix}
\begin{bmatrix} 10 \\ 20 \end{bmatrix}
= \begin{bmatrix} 4 \\ -2 \end{bmatrix}\;\mathrm{N\cdot m}
\end{aligned}
$$

**步骤 3：瞬时功率核验**。$F^T\dot p = 10(-0.6)+20(0.3) = 0\;\mathrm{W}$，$\tau^T\dot q = 4(1)+(-2)(2) = 0\;\mathrm{W}$（该力恰好与速度正交）。为排除零值掩盖负号错误，另取非正交外力 $F' = [10,\; 0]^T\;\mathrm{N}$，得 $\tau' = J_p^T F' = [-2,\; -2]^T\;\mathrm{N\cdot m}$，两侧功率均为 $F'^T\dot p = \tau'^T\dot q = -6.0\;\mathrm{W}$。

**步骤 4：向心附加加速度（设 $\ddot q = 0$）**。代入 §2.3 得 $\dot J_p\dot q = [-0.3(1)(1^2),\; -0.2(1)(1+2)^2]^T = [-0.3,\; -1.8]^T\;\mathrm{m/s^2}$。

![算例：直角构型速度、外力与虚功功率守恒](../../assets/figures/jacobian_2r_duality_example.svg)

## 5. 算法流程与代码验证

### 5.1 任务空间力控闭环数据流

将第 2 节的运动映射 $V = J\dot q$ 与静力对偶 $\tau = J^T F$ 落地到机械臂笛卡尔阻抗或足式 VMC 控制器时，闭环按“**编码器实测 $(q,\dot q)$ → FK 与几何 $J(q)$ 计算当前位姿和速度 → 任务空间虚拟弹簧-阻尼算出期望末端力 $F$ → 经 $\tau = J(q)^T F + G(q)$ 映射并叠加重力补偿下发电机**”实时循环：

![任务空间力控 / 笛卡尔阻抗闭环数据流](../../assets/figures/jacobian_force_control_loop.svg)

### 5.2 有限差分校验与自动化测试

手推任何复杂机械臂或并联腿的解析 Jacobian 后，都应使用中心有限差分逐列比对：

$$
J_{:,i}(q) \approx \frac{f(q + \varepsilon e_i) - f(q - \varepsilon e_i)}{2\varepsilon}
$$

对应可运行校验脚本已收归仓库 `code/kinematics/test_jacobian.py`，测试覆盖项如下：

| 验证项目 | 验证方法 | 当前状态 |
|---|---|---|
| 2R 解析 Jacobian | 20 组随机构型中心有限差分（$\varepsilon=10^{-6}$，容差 $10^{-8}$） | 已通过 `pytest` |
| 算例速度与力矩 | 手算 `[-0.6, 0.3]` 与 `[4.0, -2.0]` 比对 | 已通过 `pytest` |
| 虚功功率守恒 | 随机输入检验 $F^T\dot p = \tau^T\dot q$ | 已通过 `pytest` |
| 奇异构型检测 | $q_2 \in \{0,\pm\pi\}$ 时 $\det J = 0$ 且 $\sigma_{\min}=0$ | 已通过 `pytest` |
| 6D 空间 Jacobian | Pinocchio `computeFrameJacobian` / MuJoCo `mj_jac` 对齐 | 见模块 08 工程对齐章节 |

## 6. 参考系选型与工程衔接

Pinocchio 和 MuJoCo 提供三种常见 Jacobian 参考系表达，调用 $\tau = J^T F$ 时<span class="ekf-key">$F$ 必须与 $J$ 处于同一参考点与轴向</span>：

| 参考系约定 | 参考点与轴向定义 | 适用控制场景 | 易错风险 |
|---|---|---|---|
| `LOCAL`（随体局部系） | 原点在末端、轴随末端旋转 | 装配插孔柔顺控制、腕部力传感器反馈 | 不可直接与世界系重力/地面反力 $F_W$ 相乘 |
| `LOCAL_WORLD_ALIGNED` | 原点在末端、轴与世界系平行 | 足式地面反力映射 $\tau = J_c^T F_c$、笛卡尔阻抗 | 线速度直接为 $\dot p_e$，是 WBC/MPC 最常用表达 |
| `WORLD`（空间旋量系） | 原点在世界原点、轴与世界系平行 | 旋量指数积 PoE 推导、全局动量空间映射 | 线速度含 $p_e \times \omega$，勿直接当末端点速度 |

### 承上启下：从微分运动学直连动力学与 WBC

本章导出的速度、加速度与静力对偶三组关系，是跨越进入后半章（第 4、5 节动力学）的三个直接接口：

1. **质心雅可比 $\to$ [拉格朗日动力学](../4.刚体动力学与递归算法/拉格朗日动力学.md) 质量矩阵**：将每根连杆的质心线/角速度写成 $v_{ci}=J_{v,i}\dot q,\; \omega_i=J_{\omega,i}\dot q$ 并代入动能求和，直接得到对称正定质量阵 $M(q) = \sum_{i=1}^n (m_i J_{v,i}^T J_{v,i} + J_{\omega,i}^T R_i I_{ci}^B R_i^T J_{\omega,i})$。
2. **虚功映射 $\tau = J^T F$ $\to$ [浮动基座全身动力学](../5.浮动基座与接触动力学/浮动基座全身动力学.md) 接触力注入**：当足端受地面反力 $F_c$ 时，虚功项直接并入全身方程右端，构成 $M\ddot q + h = S^T\tau + J_c^T F_c$。
3. **二阶加速度与零空间 $\to$ WBC-QP 约束与动态一致解耦**：本章 $\dot V = J\ddot q + \dot J\dot q$ 对支撑足取零即得无滑移等式 $J_c\ddot q + \dot J_c\dot q = 0$；而本章欧氏零空间 $I - J^+ J$ 在引入质量矩阵 $M$ 加权后，即升级为浮动基座中互不干扰接触点的动态一致伪逆 $\bar J_c = M^{-1}J_c^T(J_c M^{-1}J_c^T)^{-1}$。

## 7. 易混概念与工程红线

!!! warning "高频错误排查清单"
    1. **作用力与反作用力符号弄反**：若 $F$ 定义为“地面给足端的支持力”而非“足端对地面施加的力”，$\tau = J^T F$ 整体缺少一个负号，上电后极易引发反向剧烈冲击。
    2. **误用期望角计算雅可比**：在柔性驱动或存在碰撞阻挡时，<span class="ekf-key">必须用编码器实测关节角 $q$ 计算 $J(q)$</span>；误用 $J(q_d)^T F$ 会导致实际输出力方向偏斜。
    3. **把欧拉角解析 Jacobian 当几何 Jacobian 用**：在俯仰角 $\pm 90^\circ$ 附近会引入虚假无穷大力矩。
    4. **加速段漏掉 $\dot J\dot q$**：WBC 或 CTC 任务中漏算 $-\dot J\dot q$ 会造成高速圆弧轨迹明显跟踪滞后。
    5. **未量纲归一化直接比条件数**：同时包含位置（米）与姿态（弧度）的 $6\times n$ 矩阵不可直接计算未加权的 $\sqrt{\det(JJ^T)}$ 或条件数。

## 8. 自测题

1. 为什么几何 Jacobian 与基于 ZYX 欧拉角的解析 Jacobian 在旋转部分不相等？哪种可以直接用于 $\tau = J^T F$？
2. 仅给定 $V = J(q)\dot q$ 和功率守恒 $F^T V = \tau^T \dot q$，如何三步推出 $\tau = J^T F$？
3. 为什么在奇异构型 $\det(J) = 0$ 时，某个末端方向无法输出速度，却能承受很大的外部静力而不消耗电机力矩？
4. 在 $\dot V = J\ddot q + \dot J\dot q$ 中，若 $\ddot q = 0$ 且 $\dot q \neq 0$，末端为什么仍有非零加速度？
5. 如何用代码独立验证自己手推的复杂机械臂或并联腿解析 Jacobian 完全正确？
6. 速度可操作度椭球与静力可操作度椭球的主轴和半轴长有什么关系？

??? info "自测参考解析（点击展开核对）"
    - **第 1 题**：欧拉角时间导数 $\dot\Theta$ 与物理三维角速度 $\omega$ 之间相差一个依赖姿态的非线性矩阵 $E_W(\Theta)$。可直接用于虚功映射 $\tau = J^T F$ 的是**几何 Jacobian**。
    - **第 2 题**：① 写出 $F^T V = \tau^T \dot q$；② 代入 $V = J\dot q$ 得 $F^T J\dot q = \tau^T \dot q$；③ 移项 $(\tau - J^T F)^T\dot q = 0$，由 $\dot q$ 各分量独立任意性得 $\tau = J^T F$。
    - **第 3 题**：奇异处 $J$ 降秩，存在非零末端力 $F$ 落在左零空间 $\ker(J^T)$ 内（$J^T F = 0$），外力由机械结构轴承反力承受；同时该方向不在列空间 $\mathcal{R}(J)$ 内，无法输出速度。
    - **第 4 题**：运动过程中各连杆坐标系随时间旋转与平移，Jacobian 本身导数 $\dot J(q,\dot q) \neq 0$，附加项 $\dot J\dot q$ 体现向心加速度与几何方向改变带来的末端加速度。
    - **第 5 题**：在多组随机构型下逐列计算中心有限差分 $J_{:,i}^{\mathrm{fd}} = \frac{f(q+\varepsilon e_i)-f(q-\varepsilon e_i)}{2\varepsilon}$（如 $\varepsilon=10^{-6}$），断言 $\|J - J^{\mathrm{fd}}\|_\infty < 10^{-8}$，并抽样检验功率守恒 $F^T(J\dot q) = (J^T F)^T\dot q$。
    - **第 6 题**：二者主轴方向完全重合（均由 $U$ 的列给出），但半轴长互为倒数（速度椭球为 $\sigma_i$，静力椭球为 $1/\sigma_i$），即末端运动能力最强的方向恰恰是最大静力输出能力最弱的方向。
