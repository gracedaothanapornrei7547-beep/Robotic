# 雅可比矩阵 Jacobian

!!! abstract "本章定位"
    - **核心问题与动机**：正运动学只回答“末端此刻在哪”，而实时控制发生在速度、加速度与力层面——如何用同一个矩阵 $J(q)$ 统领关节速度映射、$\dot J\dot q$ 偏置加速度、虚功静力对偶 $\tau = J^T F$ 以及奇异可操作度诊断？
    - **前置依赖**：[正运动学与 DH 参数](../1.刚体与串联运动学/正运动学与DH参数.md)、[旋量理论与指数积 PoE 正运动学](../1.刚体与串联运动学/旋量理论与指数积PoE正运动学.md)、[逆运动学与奇异性](../1.刚体与串联运动学/逆运动学与奇异性.md)、[分块矩阵、伪逆与零空间投影](../../01_数学基础/1.线性代数与矩阵计算/分块矩阵伪逆与零空间投影.md) 与 [SO(3)、SE(3) 与李代数局部扰动](../../01_数学基础/3.空间数学与李群李代数/SO3与SE3李代数扰动.md)。
    - **下游衔接**：质心雅可比直接组装 [拉格朗日动力学](../4.刚体动力学与递归算法/拉格朗日动力学.md) 的质量矩阵 $M(q)$；接触雅可比转置 $J_c^T F_c$ 与加速度无滑移约束直连 [浮动基座全身动力学](../5.浮动基座与接触动力学/浮动基座全身动力学.md)；并联五杆隐函数雅可比见 [闭链动力学与 MPC+WBC 核心算法](../../09_个人项目集合/2.十二自由度并联腿四足/闭链动力学与MPC_WBC核心算法.md)。
    - **配套验证**：`code/kinematics/test_jacobian.py`（20 组随机有限差分校验 $<10^{-8}$、虚功功率守恒与奇异行列式测试）。

## 1. 一个矩阵，控制全链条的五种读法

在工业机械臂高速画圆弧、或者四足机器人用足端力抗拒地面冲击时，最常遇到的两类“玄学故障”其实都源自同一个矩阵：第一类是机器人高速过弯时末端轨迹明显往弯心外侧“飘”，即使关节加速度跟踪完美也不顶用——这是控制器漏掉了加速度映射里的**偏置项 $\dot J\dot q$**；第二类是足式虚拟模型控制（VMC）或机械臂笛卡尔阻抗上电的一瞬间，关节猛地向反方向弹飞——往往是因为把“环境作用在末端的外力 $F_{\mathrm{ext}}$”和“末端向外输出的作用力 $F$”符号写反，或者混用了 Pinocchio 的 `WORLD` 与 `LOCAL_WORLD_ALIGNED` 参考系。

正运动学 $p = f(q)$ 只是静态的几何位置映射，把它在当前构型处一阶线性化，得到的**雅可比矩阵（Jacobian）$J(q)$** 才是连接关节空间与任务空间的物理枢纽：
- 正向乘 $J$，把关节转速变成末端线/角速度；
- 对时间再求一次导，分离出高速运动时的离心与科氏偏置 $\dot J\dot q$；
- 借助虚功原理反向乘 $J^T$，把末端接触力直接分配成关节力矩；
- 对 $J$ 做奇异值分解（SVD），立刻量化哪条方向会“动不了却白承力”，以及冗余自由度能在哪个零空间里自由调整姿态。

## 2. 旋量顺序、力符号与适用边界

在推导五组核心映射之前，必须先把工程实现中最易引发灾难的**旋量排列顺序**与**广义力符号方向**完全锁死：

- **6D 速度排列约定（线量在前）**：本章沿用第一章李代数与 PoE 篇的约定，六维速度旋量取先线量后角量 $V = [v^T,\ \omega^T]^T$，与 Pinocchio、MuJoCo 及 WBC 一致；而后续 [牛顿欧拉与 RNEA](../4.刚体动力学与递归算法/牛顿欧拉与RNEA.md) 及 [CRBA 与 ABA 正动力学](../4.刚体动力学与递归算法/CRBA与ABA正动力学.md) 沿用 Featherstone 教材的角量在前 $[\omega^T,\ v_O^T]^T$。跨节拼接代码时必须做上下三维分块置换。
- **力方向约定**：本篇中的 $F$ 统一定义为**机器人对环境主动施加的末端广义力**，$\tau$ 是产生该输出力所需的关节驱动力矩，对应虚功对偶 $\tau = J^T F$。若输入量是**环境反作用于机器人的外力 $F_{\mathrm{ext}}$**（例如地面支撑力或六维力传感器读数），则 $F_{\mathrm{ext}} = -F$：此时在动力学方程右侧它贡献广义推力 $+J^T F_{\mathrm{ext}}$，而电机为平衡它需要输出的静态力矩为 $-J^T F_{\mathrm{ext}}$。

| 符号 | 维度 | 物理意义 | 单位 |
|---|---|---|---|
| $q,\ \dot q,\ \ddot q$ | $n\times 1$ | 关节位置、速度、加速度 | $\mathrm{rad},\ \mathrm{rad/s},\ \mathrm{rad/s^2}$ |
| $p,\ \dot p$ | $m\times 1$ | 末端位置与线速度（平面 2R 取 $m=2$） | $\mathrm{m},\ \mathrm{m/s}$ |
| $V = [v^T,\ \omega^T]^T$ | $6\times 1$ | 六维末端线速度与角速度旋量（线量在前） | $\mathrm{m/s},\ \mathrm{rad/s}$ |
| $J(q) = [J_v;\ J_\omega]$ | $6\times n$（或 $m\times n$） | 几何雅可比矩阵，上块对应线量、下块对应角量 | $\mathrm{m/rad}$ 与 $1$ |
| $F,\ \tau$ | $6\times 1,\ n\times 1$ | 机器人对外输出广义力与对应平衡关节力矩 | $\mathrm{N},\ \mathrm{N\cdot m}$ |
| $z_{i-1},\ p_{i-1},\ p_e$ | $3\times 1$ | 第 $i$ 关节单位轴向、关节原点与末端参考点（基座系） | $1,\ \mathrm{m},\ \mathrm{m}$ |

本章以理想刚体、无弹性、无背隙的光滑机构为前提，重点围绕平面 2R（正运动学 $x = l_1\cos q_1 + l_2\cos(q_1+q_2)$，$y = l_1\sin q_1 + l_2\sin(q_1+q_2)$）与通用三维串联链展开。$J(q)$ 是当前构型处的局部一阶线性化，只对瞬时速度和无穷小虚位移严格成立，有限步位移必须通过积分或迭代处理。

## 3. 核心推导 {: .derivation-heading }

### 3.1 平面 2R 位置雅可比：列的几何直觉与奇异本质

直接对平面 2R 正运动学 $p(t) = f(q(t))$ 应用多元链式求导，得 $\dot p = J_p(q)\dot q$。记 $s_1=\sin q_1,\, c_1=\cos q_1,\, s_{12}=\sin(q_1+q_2),\, c_{12}=\cos(q_1+q_2)$，逐项求偏导：

$$
J_p(q) = \frac{\partial f(q)}{\partial q} =
\begin{bmatrix}
-l_1 s_1 - l_2 s_{12} & -l_2 s_{12} \\
\phantom{-}l_1 c_1 + l_2 c_{12} & \phantom{-}l_2 c_{12}
\end{bmatrix}.
$$

如果将 $J_p = [J_1\ \ J_2]$ 按列拆解，$\dot p = J_1\dot q_1 + J_2\dot q_2$ 立刻展现出极强的几何直觉：令 $\dot q = e_j$（仅让第 $j$ 关节以 $1\ \mathrm{rad/s}$ 旋转、其余锁死），则 $\dot p = J_j$。也就是说，==**雅可比矩阵的第 $j$ 列，正是第 $j$ 关节单独作单位转速运动时所贡献的末端速度**==。具体到 2R：$J_1$ 是末端绕肩关节 $O$ 刚性旋转的切向速度（垂直于肩-腕连线）；$J_2$ 是末端绕肘关节 $P_1$ 旋转的切向速度（垂直于小臂）。

展开 $J_p$ 的行列式并用正弦差角公式化简（$l_2^2 s_{12}c_{12}$ 精确抵消）：

$$
\begin{aligned}
\det J_p(q)
&= (-l_1 s_1 - l_2 s_{12})(l_2 c_{12}) - (-l_2 s_{12})(l_1 c_1 + l_2 c_{12}) \\
&= l_1 l_2\,(s_{12}c_1 - c_{12}s_1) = l_1 l_2 \sin q_2 .
\end{aligned}
$$

当肘角 $q_2 = 0$（手臂全伸直）或 $q_2 = \pm\pi$（全折叠）时，$\det J_p = 0$：此时肩-腕连线与小臂重合，$J_1$ 与 $J_2$ 两列向量严格共线，无论电机转得多快，末端沿臂杆径向的速度输出都恒为零——这就是运动学奇异的纯粹几何来源（见图 1）。

![平面 2R 位置雅可比逐列几何意义](../../assets/figures/jacobian_2r_columns.svg)

*图 1　平面 2R 位置雅可比列的几何意义（$l_1=0.3, l_2=0.2, q=[35^\circ, 55^\circ]$）：$J_1$ 垂直于肩到末端连线，$J_2$ 垂直于第二连杆*

### 3.2 三维六维几何雅可比：叉乘组装、伴随换系与解析雅可比

面对三维空间机械臂的 $3\times 3$ 旋转矩阵时，对欧拉角或旋转矩阵逐元素求导极其冗长。直接沿用“第 $i$ 列等于第 $i$ 关节单独单位转动产生的末端旋量”这把钥匙，三维六维<span class="ekf-key">几何雅可比</span>可以一行写就。

令线量在前的 6D 速度旋量满足：

$$
\boxed{
\begin{aligned}
V &= \begin{bmatrix}v \\ \omega\end{bmatrix} = J(q)\dot q, \\
J(q) &= \begin{bmatrix}J_v(q) \\ J_\omega(q)\end{bmatrix} \in \mathbb{R}^{6\times n}
\end{aligned}
} \tag{1}
$$

在任意瞬时构型下，冻结其余所有关节，只让第 $i$ 个转动关节以角速度 $\dot q_i$ 绕轴 $z_{i-1}$（经过点 $p_{i-1}$）旋转。此时整段下游连杆携末端 $p_e$ 作纯刚体定轴转动：其角速度为 $z_{i-1}\dot q_i$，而末端点相对于转轴点的位置矢量为 $p_e - p_{i-1}$，由刚体速度公式 $v = \omega \times r$ 得线速度贡献为 $\bigl[z_{i-1}\times(p_e-p_{i-1})\bigr]\dot q_i$。令 $\dot q_i = 1$ 即得第 $i$ 列；对于移动（棱柱）关节，由于不产生角速度，列向量为 $[z_{i-1};\ 0_{3\times 1}]$：

$$
\boxed{
\begin{aligned}
J_i^{\mathrm{rot}} &= \begin{bmatrix}z_{i-1}\times(p_e-p_{i-1}) \\ z_{i-1}\end{bmatrix}, \\
J_i^{\mathrm{pris}} &= \begin{bmatrix}z_{i-1} \\ 0_{3\times 1}\end{bmatrix}
\end{aligned}
} \tag{2}
$$

式 (2) 直接消费正运动学保存的中间帧 $T_{0,i-1}$ 数据（若基于 URDF，则直接取基座系下的真实关节轴向与原点），所得到的线速度是末端参考点 $p_e$ 在世界方向下的瞬时速度，对应于 Pinocchio 中的 `LOCAL_WORLD_ALIGNED` 参考系约定。

如果控制器需要切换在 **空间固定系 $\{s\}$（`WORLD`）** 与 **末端随体系 $\{b\}$（`LOCAL`）** 之间表达速度旋量，则通过我们在 [旋量理论与指数积 PoE 正运动学](../1.刚体与串联运动学/旋量理论与指数积PoE正运动学.md) 已推得的 $SE(3)$ 伴随矩阵（位姿 $T_{sb}=(R_{sb}, p_{sb})$）完成转换：

$$
\boxed{
\begin{aligned}
J_s(q) &= \operatorname{Ad}_{T_{sb}(q)}\,J_b(q), \\
\operatorname{Ad}_{T_{sb}} &= \begin{bmatrix}R_{sb} & [p_{sb}]_\times R_{sb} \\ 0 & R_{sb}\end{bmatrix}
\end{aligned}
}\tag{3}
$$

务必注意右上耦合块 $[p_{sb}]_\times R_{sb}$ 的物理含义：`WORLD` 空间系线速度 $v_s = R_{sb}v_b + p_{sb}\times(R_{sb}\omega_b)$ 描述的是刚体上经过世界原点处的速度，比末端点真实速度 $\dot p_e = R_{sb}v_b$ 多出了杠杆叉乘项 $p_{sb}\times\omega$。切勿直接拿 `WORLD` 雅可比的上三行去控制末端点轨迹！

此外，还需严格区分**几何雅可比 $J_{\mathrm{geom}}$** 与**解析雅可比 $J_a(q) = \partial\chi/\partial q$**。后者是对某套最小姿态参数（如 ZYX 欧拉角 $\Theta=[\phi,\theta,\psi]^T$）直接求偏导，输出的下半块是 $\dot\Theta$ 而非物理角速度 $\omega$。由 $\omega^W = E_W(\Theta)\dot\Theta$ 可得两者换算：

$$
\begin{aligned}
J_{\mathrm{geom}}(q) &= \begin{bmatrix}I_3 & 0 \\ 0 & E_W(\Theta)\end{bmatrix} J_a(q), \\
J_a(q) &= \begin{bmatrix}I_3 & 0 \\ 0 & E_W(\Theta)^{-1}\end{bmatrix} J_{\mathrm{geom}}(q).
\end{aligned}
$$

在俯仰角 $\theta = \pm 90^\circ$ 的万向节锁处，$E_W(\Theta)^{-1}$ 奇异导致 $J_a$ 虚假发散，但机械臂机构本身并未奇异。因此，动力学计算与虚功静力映射必须始终使用几何雅可比（三种参考系对比见图 2）。

![三维几何雅可比的叉乘杠杆与三种参考系](../../assets/figures/jacobian_3d_screw_and_frames.svg)

*图 2　三维几何雅可比的叉乘组装（左）及 `LOCAL`、`LOCAL_WORLD_ALIGNED` 与 `WORLD` 三种参考系表达差异（右）*

### 3.3 二阶加速度映射：偏置加速度 $\dot J\dot q$ 从何而来

速度级控制只用到式 (1)，但在计算力矩控制（CTC）、操作空间控制（OSC）和全身控制（WBC）中，期望轨迹直接给定在任务空间加速度 $\dot V_d$ 上。对 $V(t) = J(q(t))\dot q(t)$ 按时间应用乘积法则，由于 $J(q)$ 的每一列随连杆转动都在实时旋转，求导后必然多出第二项：

$$
\boxed{\dot V = J(q)\ddot q + \dot J(q,\dot q)\dot q.} \tag{4}
$$

其中 $\dot J(q,\dot q)\dot q$ 称为<span class="ekf-key">偏置加速度（Bias Acceleration）</span>。即便所有电机停止加速（$\ddot q = 0$），只要关节在高速匀速转动（$\dot q \ne 0$），末端速度方向仍会不断转向，从而产生非零的向心与科氏加速度。

以平面 2R 为例对 $J_p$ 逐元素求时间导数再右乘 $\dot q$：

$$
\begin{aligned}
\dot J_p\dot q
&=\begin{bmatrix}
-l_1 c_1 \dot q_1 - l_2 c_{12}(\dot q_1 + \dot q_2) & -l_2 c_{12}(\dot q_1 + \dot q_2) \\
-l_1 s_1 \dot q_1 - l_2 s_{12}(\dot q_1 + \dot q_2) & -l_2 s_{12}(\dot q_1 + \dot q_2)
\end{bmatrix}
\begin{bmatrix}\dot q_1 \\ \dot q_2\end{bmatrix} \\
&=\begin{bmatrix}
-l_1 c_1 \dot q_1^2 - l_2 c_{12}(\dot q_1 + \dot q_2)^2 \\
-l_1 s_1 \dot q_1^2 - l_2 s_{12}(\dot q_1 + \dot q_2)^2
\end{bmatrix}.
\end{aligned}
$$

结果正是两根连杆各自的向心加速度之和（分别沿连杆指向肩关节与肘关节，见图 3）。在复杂三维多自由度机器人中，工程代码通常不显式构造三维张量 $\partial J/\partial q$，而是在刚体运动学库（如 Pinocchio）中置 $\ddot q = 0$ 跑一趟正向运动学，直接取经典加速度（`getFrameClassicalAcceleration`）作为 $a_{\mathrm{bias}} = \dot J\dot q$，从而避免高速圆弧运动时出现系统性的离心外飘滞后。

![关节匀速转动时末端仍有偏置加速度](../../assets/figures/jacobian_acc_and_virtual_work.svg)

*图 3　当 $\ddot q = 0$ 但 $\dot q \ne 0$ 时，末端速度方向持续偏转，产生指向转心的偏置加速度 $\dot J\dot q$*

### 3.4 虚功原理与静力对偶：$\tau = J^T F$

无论是四足机器人的足端虚拟模型控制（VMC），还是机械臂的笛卡尔柔顺阻抗控制，都需要回答同一个逆向力映射问题：要让末端向环境输出期望广义力 $F$，各关节电机应输出多大力矩 $\tau$？利用**虚功原理**，我们不需要建立额外的力学方程即可证明答案就是 $J$ 的转置。

考虑理想无摩擦刚体机构，给关节施加一组无穷小虚位移 $\delta q$，末端对应产生一阶虚位移 $\delta x = J(q)\delta q$。由于理想机构内部不储存或耗散能量，电机做的虚功必须严格等于末端对环境做的虚功：

$$
\begin{aligned}
\tau^T \delta q &= F^T \delta x \\
&= F^T J(q)\delta q = \bigl(J^T(q)F\bigr)^T \delta q \\
\implies \bigl(\tau - J^T(q)F\bigr)^T \delta q &= 0 .
\end{aligned}
$$

因为广义虚位移 $\delta q$ 的各分量相互独立且任意（可逐次取标准基向量 $e_i$），括号内向量必恒为零：

$$
\boxed{\tau = J^T(q) F.} \tag{5}
$$

式 (5) 与速度映射式 (1) 构成完美的线性代数对偶（见图 4），其标量功率形式为 $F^T V = \tau^T \dot q$。务必谨记两项使用边界：第一，式 (5) 仅描述**静态或准静态力平衡**，一旦进入高速高加速度运动，必须叠加惯性项 $M\ddot q$、科氏项 $C\dot q$ 与重力补偿 $G(q)$；第二，如 §2 所约定的，若输入的向量是环境作用于机器人的外力 $F_{\mathrm{ext}}$，则需按 $-J^T F_{\mathrm{ext}}$ 计算平衡电机力矩，或在动力学方程右端写为 $+J^T F_{\mathrm{ext}}$。

![虚功对偶：速度正向乘 J，静力反向乘 J 的转置](../../assets/figures/jacobian_virtual_work_duality.svg)

*图 4　速度映射与静力映射的虚功对偶：矩阵互为转置，能量功率 $F^T V = \tau^T \dot q$ 严格守恒*

### 3.5 SVD 奇异谱、可操作度椭球与冗余零空间

对一般 $J \in \mathbb{R}^{m\times n}$ 作奇异值分解 $J = U\Sigma V^T$（非零奇异值 $\sigma_1 \ge \cdots \ge \sigma_r > 0$，$r=\operatorname{rank} J$），能同时揭示机器人构型的运动极限、静力承载极限与冗余自运动潜力。

**速度椭球与静力椭球的几何互逆性**：设 $J$ 满行秩（$r=m$），考虑单位关节速度超球 $\|\dot q\|_2 = 1$。作正交坐标变换 $\alpha = V^T\dot q$（同样满足 $\|\alpha\|_2 = 1$），则末端速度 $V_{\mathrm{task}} = U\Sigma\alpha$ 在各左奇异向量 $u_i$ 上的分量为 $\sigma_i \alpha_i$。换言之，单位关节速度映射到任务空间后，形成以 $u_i$ 为主轴、以奇异值 $\sigma_i$ 为半轴长的**速度可操作度椭球**：

$$
V_{\mathrm{task}}^T \bigl(J J^T\bigr)^{-1} V_{\mathrm{task}} = 1 .
$$

反过来，考察单位关节力矩约束 $\|\tau\|_2 \le 1$，经由式 (5) 代入得 $F^T (J J^T) F \le 1$——这是一个主轴完全重合于同一组 $u_i$、但**半轴长恰为倒数 $1/\sigma_i$ 的静力椭球**！

这个几何互逆性给出了一条深刻的机械设计直觉：**机器人运动最灵活的方向（$\sigma_i$ 最大），恰恰是承受外力耗力矩最多、力放大比最小的方向；反之，当构型退化至奇异（$\sigma_i \to 0$），速度椭球沿 $u_i$ 压扁成零厚度，无法输出瞬时速度，但静力椭球却沿 $u_i$ 无限拉长——因为沿 $u_i$ 方向的外力完全落在了 $\ker(J^T)$ 之中（$J^T F = 0$），载荷全部由连杆机械结构内力硬扛，不消耗一丝电机力矩！**（例如人腿站直锁定膝盖时，地面竖直反力几乎不费大腿肌肉力气。）

**Yoshikawa 可操作度**：为了用单个标量定量衡量构型远离奇异的程度，Yoshikawa 定义可操作度指标为速度椭球体积的归一化度量：

$$
\boxed{w(q) = \sqrt{\det\bigl(J(q)J(q)^T\bigr)} = \prod_{i=1}^{m}\sigma_i .} \tag{6}
$$

以及评估各向同性均匀度的条件数倒数 $1/\kappa(J) = \sigma_{\min}/\sigma_{\max}$（图 5）。在计算六维任务雅可比的 $w(q)$ 或 $\kappa(J)$ 时，务必先引入特征长度（例如机械臂臂展）把线速度行与角速度行缩放到统一无量纲口径，否则改变长度单位（米换毫米）会人为扭曲奇异值排序。

![可操作度椭圆：满秩构型与奇异构型](../../assets/figures/jacobian_manipulability_compare.svg)

*图 5　平面 2R 可操作度椭圆对比（$l_1=0.3, l_2=0.2$）：左侧健康构型长短半轴为 $0.397, 0.150$；右侧全伸奇异时椭圆压扁为切向线段，径向成为纯结构承力方向*

**冗余臂的零空间投影**：当自由度过剩（$n > m$ 且 $J$ 满行秩）时，利用右伪逆 $J^+ = J^T(JJ^T)^{-1}$（满足 $JJ^+ = I_m$），任意次级任务关节速度 $\dot q_0$（例如梯度下降避关节限位或避障）都可以通过正交投影矩阵 $(I_n - J^+ J)$ 注入，而不干扰主任务 $V_d$：

$$
\boxed{\dot q = J^+ V_d + \bigl(I_n - J^+ J\bigr)\dot q_0 .} \tag{7}
$$

验证只需左乘 $J$：$J(I_n - J^+ J) = J - (J J^+)J = 0$。需要留意的是，式 (7) 给出的是纯运动学欧氏度量下的零空间隔离；若进入加速力矩层控制，则需引入质量矩阵 $M(q)$ 加权升级为动力学一致零空间（详见 [浮动基座全身动力学](../5.浮动基座与接触动力学/浮动基座全身动力学.md)）；此外，若将 $J^+$ 替换为阻尼伪逆 $J_{\mathrm{DLS}}$，由于 $J J_{\mathrm{DLS}} \ne I_m$，零空间严格隔离性质也会随之打破。

## 4. 完整数值算例与有限差分校验

采用平面 2R 简化几何尺寸 $l_1 = 0.3\ \mathrm{m},\ l_2 = 0.2\ \mathrm{m}$（对应 `code/kinematics/test_jacobian.py`；后续第 4 节动力学统一采用 $L_1=0.5, L_2=0.4$，请注意区分）。设构型 $q = [0,\ \pi/2]^T\ \mathrm{rad}$，关节速度 $\dot q = [1,\ 2]^T\ \mathrm{rad/s}$，末端输出力 $F = [10,\ 20]^T\ \mathrm{N}$。

**步骤 1｜组装位置雅可比与可操作度分析**：此时 $q_1=0,\, q_1+q_2=\pi/2$，故 $s_1=0, c_1=1, s_{12}=1, c_{12}=0$，末端位于 $p = [0.3, 0.2]^T\ \mathrm{m}$。代入 §3.1 矩阵得：

$$
J_p = \begin{bmatrix}
-0.3(0) - 0.2(1) & -0.2(1) \\
\phantom{-}0.3(1) + 0.2(0) & \phantom{-}0.2(0)
\end{bmatrix}
= \begin{bmatrix}-0.2 & -0.2 \\ 0.3 & 0\end{bmatrix}\ \mathrm{m/rad}.
$$

其奇异值为 $\sigma_1 \approx 0.381,\ \sigma_2 \approx 0.157$，条件数 $\kappa \approx 2.42$，Yoshikawa 可操作度 $w = 0.381\times 0.157 = 0.060 = |\det J_p| = l_1 l_2 \sin(\pi/2)$。

**步骤 2｜末端速度与静力平衡力矩计算**：

$$
\begin{aligned}
\dot p &= J_p \dot q = \begin{bmatrix}-0.2 & -0.2 \\ 0.3 & 0\end{bmatrix} \dot q \\
&= \begin{bmatrix}-0.6 \\ 0.3\end{bmatrix}\ \mathrm{m/s}, \\
\tau &= J_p^T F = \begin{bmatrix}-0.2 & 0.3 \\ -0.2 & 0\end{bmatrix} F \\
&= \begin{bmatrix}4.0 \\ -2.0\end{bmatrix}\ \mathrm{N\cdot m}.
\end{aligned}
$$

**步骤 3｜虚功功率守恒核验（含非正交力防零值盲区复核）**：计算末端输出功率与关节输入功率，$F^T \dot p = 10(-0.6) + 20(0.3) = 0\ \mathrm{W}$，$\tau^T \dot q = 4(1) + (-2)(2) = 0\ \mathrm{W}$。由于当前 $F$ 恰巧垂直于 $\dot p$，零功率点积容易掩盖全局负号错误！工程自检必须换用非正交外力复核：取 $F' = [10, 0]^T\ \mathrm{N}$，则 $\tau' = J_p^T F' = [-2, -2]^T\ \mathrm{N\cdot m}$，两端功率同为 $F'^T \dot p = -6.0\ \mathrm{W} = \tau'^T \dot q$（非零且严格相等），彻底排除符号反写隐患。

**步骤 4｜匀速关节转动下的偏置加速度 $\dot J_p \dot q$**：令 $\ddot q = 0$，代入 §3.3 显式展开式：

$$
\dot J_p \dot q = \begin{bmatrix}
-0.3(1)(1^2) - 0.2(0)(1+2)^2 \\
-0.3(0)(1^2) - 0.2(1)(1+2)^2
\end{bmatrix}
= \begin{bmatrix}-0.3 \\ -1.8\end{bmatrix}\ \mathrm{m/s^2}.
$$

可见第二杆角速度叠加上第一杆后达到 $3\ \mathrm{rad/s}$，向心加速度按平方放大 $9$ 倍，主导了 $y$ 方向的 $-1.8\ \mathrm{m/s^2}$ 偏置项；沿轨迹 $q(t)=q+\dot q t$ 对 $\dot p(t)$ 作中心差分同样给出 $[-0.300, -1.800]^T\ \mathrm{m/s^2}$。

**步骤 5｜中心有限差分逐列校验**：采用步长 $\varepsilon = 10^{-6}\ \mathrm{rad}$ 计算 $J_{:,i}^{\mathrm{fd}} = [f(q+\varepsilon e_i)-f(q-\varepsilon e_i)]/(2\varepsilon)$，与步骤 1 解析 $J_p$ 的最大元素偏差仅为 $2.2\times 10^{-11}$（本算例的映射与功率验证见图 6）。**对于手推的任何复杂连杆或闭链雅可比，有限差分逐列比对是不可或缺的上线前验收门禁。**

![算例：直角构型的速度、外力与功率守恒](../../assets/figures/jacobian_2r_duality_example.svg)

*图 6　平面 2R 直角算例（$q=[0^\circ, 90^\circ]$）：速度、力矩映射及非正交力非零功率交叉验证*

## 5. 闭环工程实现与参考系选型

将式 (1) 与式 (5) 组装为足式 VMC 或机械臂笛卡尔阻抗控制器时，雅可比矩阵在单一控制周期内会被同时调用两次——先正向计算末端速度误差，再转置将虚拟弹簧-阻尼力映射回关节电机（闭环见图 7）：

![任务空间力控闭环：雅可比在环内出现两次](../../assets/figures/jacobian_force_control_loop.svg)

*图 7　笛卡尔阻抗 / VMC 实时力控闭环：$J(q)$ 必须基于编码器实测关节角 $q$ 同步更新*

与 Pinocchio、MuJoCo 等工业引擎对接时，必须根据物理场景严格选定以下三种参考系表达之一，确保作用力 $F$ 与雅可比 $J$ 处于同一参考点、同一轴向与同一线角排列顺序：

| 参考系约定 | 参考点与坐标轴朝向 | 适用场景 | 常见工程陷阱 |
|---|---|---|---|
| `LOCAL`（体坐标系） | 原点在末端，轴随末端转动 | 轴孔装配柔顺控制、对齐腕部六维力传感器 | 不能直接与世界系重力或地面反力相乘 |
| `LOCAL_WORLD_ALIGNED` | 原点在末端，轴平行于世界系 | **足式地面反力映射、笛卡尔轨迹跟踪、WBC/MPC** | MuJoCo `mj_jac` 默认输出此类；日常工程首选 |
| `WORLD`（空间旋量系） | 原点在世界原点，轴平行于世界系 | PoE 旋量表达、全局伴随变换 | 线量含 $p_e \times \omega$ 杠杆项（式 (3)），切勿当作 $\dot p_e$ |

`code/kinematics/test_jacobian.py` 已通过 `pytest` 对上述 20 组随机有限差分校验（容差 $10^{-8}$）、算例速度力矩值、随机功率守恒以及奇异构型特征值进行了全自动验证；6D 空间雅可比的跨引擎对齐测试见 [Pinocchio 与 MuJoCo 与 IsaacLab 跨引擎对齐](../../08_机器人工程与系统实现/4.仿真平台与跨引擎验证/Pinocchio与MuJoCo与IsaacLab跨引擎对齐.md)。

## 6. 工程红线与自测

!!! warning "微分运动学七条工程红线"
    1. **作用力与反作用力符号反写**：式 (5) 的 $F$ 为机器人对外输出力；遇到环境作用力 $F_{\mathrm{ext}}$（如地面支持力）时，平衡驱动力矩为 $-J^T F_{\mathrm{ext}}$。
    2. **跨章线角顺序混插**：本章及 Pinocchio 采用 $[v;\ \omega]$，Featherstone RNEA/ABA 章节采用 $[\omega;\ v_O]$，混接代码必先互换上下 3 维块。
    3. **力与雅可比参考系错配**：`LOCAL` 雅可比配世界系力、或误把 `WORLD` 线速度当成末端点速度 $\dot p_e$，都会造成整体力臂偏差。
    4. **用期望关节角 $q_d$ 计算实时雅可比**：物理交互时一旦受阻产生跟踪偏差，必须用编码器实测 $q$ 算 $J(q)$，否则输出力方向严重偏斜。
    5. **拿解析雅可比 $J_a$ 直接做虚功力映射**：除在万向节锁处虚假发散外，其角量输出为 $\dot\Theta$ 而非物理角速度 $\omega$。
    6. **高速轨道路漏掉偏置加速度 $\dot J\dot q$**：CTC/OSC/WBC 必须通过 $\ddot q=0$ 递归读取经典加速度以补偿离心/科氏效应。
    7. **未做特征长度归一化直接对比 $w(q)$ 或 $\kappa(J)$**：对混量纲 $6\times n$ 矩阵直接求奇异值会使结果随米/毫米单位选取而剧变。

### 自测题

1. 为何几何雅可比与 ZYX 欧拉角解析雅可比的旋转半块不相等？哪个能直接用于 $\tau = J^T F$？
2. 如何从功率守恒 $F^T V = \tau^T \dot q$ 三步推出 $\tau = J^T F$？若 $F$ 改定义为环境作用于末端的力，结论如何变化？
3. 用奇异值分解与子空间语言解释：为何奇异方向上末端无法运动，却能在不耗电机力矩的情况下承受巨大外部静力？
4. 为什么 $\ddot q = 0$ 而 $\dot q \ne 0$ 时末端仍存在偏置加速度 $\dot J\dot q$？在 §4 算例中该值是多少？
5. 手推完一套多连杆解析雅可比后，最可靠的自动化验证手段是什么？速度椭球与静力椭球有何几何对偶关系？

??? example "参考解析"
    - **第 1 题**：欧拉角速率 $\dot\Theta$ 与空间物理角速度 $\omega$ 之间相差依赖姿态的变换阵 $E_W(\Theta)$，即 $J_{\mathrm{geom}}=\operatorname{diag}(I_3, E_W)J_a$。只有几何雅可比能直接用于虚功映射，因为虚功 $F^T V$ 对应物理旋量 $V$，且解析雅可比在 $\theta=\pm 90^\circ$ 引入万向节锁奇异。
    - **第 2 题**：① $F^T V = \tau^T \dot q$；② 代入 $V = J\dot q$ 得 $F^T J \dot q = \tau^T \dot q$；③ 移项得 $(\tau - J^T F)^T \dot q = 0$，由 $\dot q$ 任意性得 $\tau = J^T F$。若 $F_{\mathrm{ext}} = -F$ 为环境反力，则平衡电机力矩为 $-J^T F_{\mathrm{ext}}$，外力广义力为 $+J^T F_{\mathrm{ext}}$。
    - **第 3 题**：奇异方向对应的左奇异向量 $u_i$ 满足 $\sigma_i = 0$，速度椭球在该方向半轴压扁为零（$u_i \notin \mathcal{R}(J)$），无法产生运动；同时沿 $u_i$ 的外力位于左零空间 $\ker(J^T)$，满足 $J^T F = 0$，载荷完全由连杆机械内力承载，静力椭球半轴 $1/\sigma_i \to \infty$。
    - **第 4 题**：旋转运动使 $J(q)$ 的列方向持续转动，从而产生 $\dot J\dot q \ne 0$（承载向心与科氏加速度）。§4 算例中 $\dot J_p \dot q = [-0.3, -1.8]^T\ \mathrm{m/s^2}$，可用速度中心差分独立校验一致。
    - **第 5 题**：在多组随机构型下用中心有限差分 $J_{:,i}^{\mathrm{fd}}=[f(q+\varepsilon e_i)-f(q-\varepsilon e_i)]/(2\varepsilon)$ 逐列验证误差 $<10^{-8}$，并抽样检验功率守恒 $F^T V = \tau^T \dot q$。两椭球的主轴完全重合（均为 $U$ 的列），半轴长度严格互为倒数（$\sigma_i$ 对 $1/\sigma_i$）。

## 7. 参考资料

- Lynch, K. M., Park, F. C. *Modern Robotics: Mechanics, Planning, and Control*. Cambridge University Press.（空间/体雅可比、伴随变换与静力对偶）
- Craig, J. J. *Introduction to Robotics: Mechanics and Control*. Pearson.（几何雅可比组装与奇异性）
- Yoshikawa, T. "Manipulability of Robotic Mechanisms." *The International Journal of Robotics Research*, 1985.（可操作度与式 (6) 出处）
- Featherstone, R. *Rigid Body Dynamics Algorithms*. Springer.（角量在前的空间向量约定对照）
