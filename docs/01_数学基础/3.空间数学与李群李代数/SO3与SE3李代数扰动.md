# SO(3)、SE(3) 与李代数局部扰动

!!! abstract "本篇定位"
    - **核心问题**：三维旋转与刚体位姿被非线性正交约束限制在弯曲流形上，无法直接进行欧氏加法或简单求导；如何在平坦切空间（李代数）里计算无约束微调量，再精确卷回流形并导出一致的解析 Jacobian？
    - **前置与下游**：承接 [矩阵求导、链式法则与泰勒展开](../2.微积分与矩阵求导/矩阵求导与泰勒展开.md)；直通 [正运动学与 DH 参数](../../02_运动学与动力学/1.刚体与串联运动学/正运动学与DH参数.md)、[旋量理论与指数积 PoE 正运动学](../../02_运动学与动力学/1.刚体与串联运动学/旋量理论与指数积PoE正运动学.md)、[牛顿欧拉与 RNEA](../../02_运动学与动力学/4.刚体动力学与递归算法/牛顿欧拉与RNEA.md)、[单刚体动力学 SRBD](../../02_运动学与动力学/5.浮动基座与接触动力学/单刚体动力学SRBD.md) 与 [误差状态卡尔曼滤波（ESKF）](../../04_感知与状态估计/1.滤波式状态估计/误差状态卡尔曼滤波ESKF.md)。
    - **代码验证**：`code/math_foundations/test_math_foundations.py`（`test_so3_se3_and_point_to_plane_jacobian`、`test_so3_se3_jacobians_bch_and_wrench`）。

## 1. 为什么 IMU 姿态积分与激光配准会离开旋转流形

想象一台四足机器人正以 $400\,\mathrm{Hz}$ 运行机载 IMU 航迹推算，同时以 $10\,\mathrm{Hz}$ 执行激光雷达点云到地图平面的配准。如果在姿态积分中直接按照欧氏微积分的直觉写出：

$$
R_{k+1} = R_k + R_k [\omega^B]_\times \Delta t = R_k\left(I_3 + [\omega^B\Delta t]_\times\right)
$$

仅仅几秒钟后，机器人甚至不需要发生剧烈碰撞，刚体坐标系的三个正交基向量就会悄悄拉长并发生斜交——点云投影到地图上出现尺度膨胀，机械臂末端位姿误差与日俱增。根源在于三维旋转矩阵 $R \in \mathbb{R}^{3\times 3}$ 虽然拥有 $9$ 个矩阵元，独立自由度却只有 $3$ 个，被严格限制在弯曲的<span class="ekf-key">特殊正交群 $SO(3)$</span> 上：

$$
R^T R = I_3, \qquad \det(R) = +1
$$

对矩阵做线性加法 $R + \Delta R$ 会沿切线方向直接穿出曲面，哪怕增量只有 $0.15\,\mathrm{rad}$，正交误差 $\|\tilde R^T\tilde R - I_3\|_F$ 就已达 $0.033$ 量级（§4.2 算例 $0.1526\,\mathrm{rad}$ 时为 $0.03295$），行列式也膨胀到 $1.0233$。同样地，如果改用三参数欧拉角做常规线性减法 $\Theta_1 - \Theta_2$，又会在俯仰角接近 $\pm 90^\circ$ 时撞上万向节锁死（Gimbal Lock），且角速度根本不等于欧拉角时间导数。

先把一句容易说过头的话说准：指数映射 $\operatorname{Exp}$ 是满射——每个旋转都能写成某个旋转向量的指数；但它不是单射，$\phi$ 与 $\phi + 2\pi\hat u$ 给出同一个旋转。所以「用切空间就没有奇异」只对了一半：万向节那种坐标奇异确实没了，但对数映射在转角 $\pi$ 处的轴符号二义、左右雅可比在转角为 $2\pi$ 非零整数倍处的退化都还在（§3.3–§3.4），只是被推到了离工作点更远的地方。现代机器人状态估计（ESKF、LIO/VIO）与现代运动学（旋量理论与指数积 PoE）遵循一条统一的几何范式：**在平坦的切空间（李代数 $\mathfrak{so}(3)$ / $\mathfrak{se}(3)$）里构造无约束微调量与概率分布，再用指数映射 $\operatorname{Exp}$ 把切向量严格卷回李群流形上做乘法更新**。

## 2. 坐标系约定与 Hat / Vee 算子

三维几何运算中最隐蔽的 Bug 来自坐标系变换方向与反对称记号混用。全库锁定下标消去约定：$T_{AB}$ 将 $B$ 系下的点坐标映射至 $A$ 系，连续左乘时相邻相同下标自动消去（如 $T_{WL} = T_{WB} T_{BL}$）。

| 符号 | 所属空间 / 维度 | 物理意义与约束 |
|---|---|---|
| $R = R_{WB}$ | $SO(3) \subset \mathbb{R}^{3\times 3}$ | 旋转矩阵，$p^W = R_{WB}p^B$；满足 $R^TR=I_3,\;\det R=+1$ |
| $T_{WB}$ | $SE(3) \subset \mathbb{R}^{4\times 4}$ | 齐次变换 $\begin{bmatrix}R_{WB} & t_{WB} \\ 0 & 1\end{bmatrix}$，$t_{WB}$ 为机身原点在世界系下的坐标（$\mathrm{m}$） |
| $[a]_\times$ 或 $a^\wedge$ | $\mathfrak{so}(3) \subset \mathbb{R}^{3\times 3}$ | 叉乘反对称矩阵，满足 $[a]_\times b = a \times b$ 与 $[a]_\times^T = -[a]_\times$ |
| $(S)^\vee$ | $\mathbb{R}^3$ | 反对称矩阵逆映射，提取三维轴向量 $[S_{32}, S_{13}, S_{21}]^T$ |
| $\delta\xi = [\delta\rho^T, \delta\theta^T]^T$ | $\mathbb{R}^6$ | 六维位姿局部扰动（先线量后角量）；帽算子 $\delta\xi^\wedge = \begin{bmatrix}[\delta\theta]_\times & \delta\rho \\ 0 & 0\end{bmatrix} \in \mathfrak{se}(3)$ |
| $\operatorname{Ad}_T$ | $\mathbb{R}^{6\times 6}$ | $SE(3)$ 伴随矩阵，在两坐标系之间线性搬移 6D 旋量或扰动 |
| $J_l(\phi),\, J_r(\phi)$ | $\mathbb{R}^{3\times 3}$ | $SO(3)$ 左/右雅可比，连接李代数加法扰动与群上乘性扰动 |

对于三维向量 $a = [a_x, a_y, a_z]^T$，帽算子（Hat）定义为：

$$
[a]_\times =
\begin{bmatrix}
0 & -a_z & a_y \\
a_z & 0 & -a_x \\
-a_y & a_x & 0
\end{bmatrix}
$$

> 全文对角量记号作如下区分：一般有限旋转向量记为 $\phi \in \mathbb{R}^3$，转角大小 $\theta = \|\phi\|_2$（$\mathrm{rad}$），扰动量统一带 $\delta$ 前缀（$\delta\theta$、$\delta\rho$、$\delta\xi$）；仅在 ZYX 欧拉角小节中 $\Theta = [\phi, \theta, \psi]^T$ 依惯例分别表示横滚、俯仰与偏航角。

## 3. 李群运动学、映射与扰动求导 {: .derivation-heading }

### 3.1 SE(3) 复合、逆变换、叉乘搬移与伴随矩阵

给定世界系 $W$、机身系 $B$ 与激光雷达系 $L$，连续刚体变换按相邻下标消去写为 $T_{WL} = T_{WB} T_{BL}$（齐次坐标满足 $\tilde p^W = T_{WB}T_{BL}\tilde p^L$），分块展开即得复合位姿：

$$
T_{WL}
= \begin{bmatrix} R_{WB} & t_{WB} \\ 0 & 1 \end{bmatrix}
\begin{bmatrix} R_{BL} & t_{BL} \\ 0 & 1 \end{bmatrix}
= \begin{bmatrix} R_{WB} R_{BL} & R_{WB} t_{BL} + t_{WB} \\ 0 & 1 \end{bmatrix}
$$

可见平移并非直接相加：$t_{BL}$ 在机身系度量，必须先由 $R_{WB}$ 旋入世界系，再叠加 $t_{WB}$。反向变换 $T_{BW} = T_{WB}^{-1}$ 同理由 $p^W = R p^B + t \implies p^B = R^T p^W - R^T t$ 直接读出，免去 $4\times 4$ 通用矩阵求逆：

$$
T_{WB}^{-1} = \begin{bmatrix} R_{WB}^T & -R_{WB}^T t_{WB} \\ 0 & 1 \end{bmatrix}
$$

进一步考察三维叉乘在纯旋转下的几何不变性：对任意 $Q \in SO(3)$ 与 $a, b \in \mathbb{R}^3$，右手系旋转保持叉乘不变，即 $Q(a \times b) = (Qa) \times (Qb)$。令 $v = Qb$（$b = Q^T v$）代入得 $(Q[a]_\times Q^T)v = Q([a]_\times Q^T v) = [Qa]_\times v$，由 $v$ 的任意性立得<span class="ekf-key">叉乘搬移恒等式</span>：

$$
Q [a]_\times Q^T = [Qa]_\times \iff Q[a]_\times = [Qa]_\times Q
$$

在实际机器人系统里，我们不仅需要变换三维点，还需要将某坐标系下表达的 6 维刚体速度（Twist）或局部微扰 $\xi = [\rho^T, \theta^T]^T$ 搬移至另一坐标系。由共轭作用 $(\operatorname{Ad}_T \xi)^\wedge = T \xi^\wedge T^{-1}$ 逐块相乘展开：

$$
\begin{aligned}
T\xi^\wedge T^{-1}
&= \begin{bmatrix} R[\theta]_\times & R\rho \\ 0 & 0 \end{bmatrix}
\begin{bmatrix} R^T & -R^T t \\ 0 & 1 \end{bmatrix} \\
&= \begin{bmatrix} R[\theta]_\times R^T & -R[\theta]_\times R^T t + R\rho \\ 0 & 0 \end{bmatrix} \\
&= \begin{bmatrix} [R\theta]_\times & R\rho + [t]_\times R\theta \\ 0 & 0 \end{bmatrix}
\end{aligned}
$$

最后一步应用了叉乘搬移恒等式及 $-[R\theta]_\times t = [t]_\times R\theta$。读出帽算子内部向量，即得 $SE(3)$ 伴随矩阵（Adjoint）：

$$
\operatorname{Ad}_T = \begin{bmatrix} R & [t]_\times R \\ 0 & R \end{bmatrix}
\tag{1}
$$

式 (1) 右上块 $[t]_\times R$ 正是刚体力臂效应的代数体现：更换坐标系时，角运动 $\theta$ 会通过原点偏移 $t$ 额外诱发一份线量变化。伴随矩阵直接满足群共轭恒等式 $T\operatorname{Exp}(\xi^\wedge)T^{-1} = \operatorname{Exp}((\operatorname{Ad}_T \xi)^\wedge)$，是串联机械臂[旋量理论与指数积（PoE）](../../02_运动学与动力学/1.刚体与串联运动学/旋量理论与指数积PoE正运动学.md)中构建空间/体雅可比矩阵的核心算子（见图 1）。

![多坐标系复合、逆变换与六维伴随搬移](../../assets/figures/se3_frame_chain_inverse.svg)

*图 1　多坐标系齐次变换链按相邻下标消去，逆变换须将平移矢量投影回局部系，6D 旋量跨系搬移由伴随矩阵式 (1) 完成。*

对应地，在 [牛顿欧拉与 RNEA](../../02_运动学与动力学/4.刚体动力学与递归算法/牛顿欧拉与RNEA.md) 与 [CRBA 与 ABA 正动力学](../../02_运动学与动力学/4.刚体动力学与递归算法/CRBA与ABA正动力学.md) 中，6D 空间速度在连杆间的 Featherstone 变换阵与式 (1) 的伴随矩阵同源，但不能只做行/列置换就直接套：Featherstone 采用先角后线 $[\omega^T, v^T]^T$ 顺序，且其线量是「与刚体固连的坐标系原点处的速度」这类空间向量定义，与本文先线后角的 $\xi = [\rho^T, \theta^T]^T$ 在原点选取上也可能差一层。对接时先拿一个已知位姿做数值对拍，确认置换与原点定义都对，再进递推。对于 6D 空间力旋量（Wrench），设 $T = T_{AB}$ 将运动旋量由 $B$ 系映至 $A$ 系（$v_A = \operatorname{Ad}_{T_{AB}} v_B$），由虚功不变性 $f_B^T v_B = f_A^T v_A = f_A^T \operatorname{Ad}_{T_{AB}} v_B$ 导出双向变换：$A \to B$ 为 $f_B = \operatorname{Ad}_{T_{AB}}^T f_A$，而反向 $B \to A$（与速度变换同向）则按逆转置变换，即 $f_A = \operatorname{Ad}_{T_{AB}}^{-T} f_B = \operatorname{Ad}_{T_{BA}}^T f_B$。

### 3.2 泊松运动学方程与角速度坐标转换

刚体运动时旋转矩阵 $R(t)$ 必须时刻留在 $SO(3)$ 上。对正交恒等式 $R(t) R(t)^T = I_3$ 两边关于时间 $t$ 求导：

$$
\dot R R^T + R \dot R^T = 0 \implies \dot R R^T = -\left(\dot R R^T\right)^T
$$

这表明 $\dot R R^T$ 必为 $3\times 3$ 反对称矩阵，故存在唯一三维世界系角速度 $\omega^W \in \mathbb{R}^3$（$\mathrm{rad/s}$）使 $\dot R R^T = [\omega^W]_\times$。两边右乘 $R$，再利用叉乘搬移恒等式与机体系角速度定义 $\omega^B = R^T\omega^W$：

$$
\dot R = [\omega^W]_\times R = R \left(R^T [\omega^W]_\times R\right) = R [\omega^B]_\times
$$

整理即得刚体旋转的<span class="ekf-key">泊松运动学方程（Poisson Kinematics）</span>（见图 2）：

$$
\dot R = [\omega^W]_\times R = R [\omega^B]_\times, \qquad \omega^W = R\omega^B
\tag{2}
$$

式 (2) 的记忆口诀极为简洁：**世界系角速度左乘，机体系角速度右乘**。IMU 陀螺仪直接测量机体系角速度 $\omega^B$，因此姿态积分采用右乘形式；而在世界系中分析角动量演化 $\dot I_W$ 时，则通过 $\dot R^T = -R^T [\omega^W]_\times$ 导出世界系惯量导数 $\dot I_W = [\omega^W]_\times I_W - I_W [\omega^W]_\times$。

![泊松运动学：世界系左乘与机体系右乘的等价互换](../../assets/figures/so3_poisson_adjoint.svg)

*图 2　正交约束求导决定 $\dot R$ 只能写作反对称矩阵与 $R$ 的乘积；世界系左乘与机体系右乘通过搬移恒等式严格互换。*

### 3.3 Rodrigues 指数/对数映射与一阶截断缺陷

离散采样周期 $\Delta t$ 内，IMU 测得切空间旋转矢量 $\delta\theta = \omega^B \Delta t = \theta \hat u$（转角 $\theta = \|\delta\theta\|_2 \ge 0$，单位轴 $\|\hat u\|_2 = 1$，记 $U = [\hat u]_\times$）。要将 $\delta\theta$ 精确卷回 $SO(3)$ 流形，需对矩阵指数 $\operatorname{Exp}([\delta\theta]_\times) = e^{\theta U}$ 求闭合解。

关键代数桥梁在于三维单位轴叉乘满足三重叉乘缩并律 $U^2 = \hat u\hat u^T - I_3$ 与 4 阶幂次循环律 $U^3 = -U$：无限幂级数 $e^{\theta U} = \sum_{k=0}^\infty \frac{\theta^k}{k!} U^k$ 只需按奇偶次幂分组，即可分别收敛为 $\sin\theta\,U$ 与 $(1-\cos\theta)U^2$，代入 $[\hat u]_\times = [\delta\theta]_\times / \theta$ 即得 **Rodrigues 旋转公式**：

$$
\operatorname{Exp}([\delta\theta]_\times) = I_3 + \frac{\sin\theta}{\theta}[\delta\theta]_\times + \frac{1 - \cos\theta}{\theta^2}[\delta\theta]_\times^2
\tag{3}
$$

其逆过程对数映射 $\operatorname{Log}(R)^\vee$ 则由 $\operatorname{tr}(R) = 1 + 2\cos\theta$ 与 $R - R^T = 2\sin\theta[\hat u]_\times$ 联立反解出主值旋转角 $\theta \in [0, \pi]$ 与旋转矢量：

$$
\begin{aligned}
\theta &= \arccos\!\left(\frac{\operatorname{tr}(R) - 1}{2}\right), \\
\operatorname{Log}(R)^\vee &= \frac{\theta}{2\sin\theta}(R - R^T)^\vee
\end{aligned}
$$

??? derivation "完整推导：SO(3) Rodrigues 幂次循环律与对数映射主值反演"
    **步骤 1｜三重叉乘与 4 阶幂次循环律**：

    对任意 $v \in \mathbb{R}^3$ 应用三重叉乘公式 $a \times (b \times c) = (a^T c)b - (a^T b)c$，结合单位轴条件 $\|\hat u\|_2 = 1$：

    $$
    \begin{aligned}
    U^2 v &= \hat u \times (\hat u \times v) = (\hat u^T v)\hat u - (\hat u^T \hat u)v = (\hat u \hat u^T - I_3)v \\
    U^3 v &= [\hat u]_\times (\hat u \hat u^T - I_3)v = (\hat u \times \hat u)(\hat u^T v) - [\hat u]_\times v = -U v
    \end{aligned}
    $$

    因此 $U^2 = \hat u\hat u^T - I_3$ 且 $U^3 = -U$，递推可得 $U^4 = -U^2$、$U^5 = U$，高次幂满足 $U^{2m+1} = (-1)^m U$ 与 $U^{2m+2} = (-1)^m U^2$（$m \ge 0$）。

    **步骤 2｜矩阵指数幂级数奇偶分组求和**：

    将幂次循环律代入 $\operatorname{Exp}([\delta\theta]_\times) = e^{\theta U} = \sum_{k=0}^\infty \frac{\theta^k}{k!} U^k$，分离出 $I_3$、奇次幂与偶次幂：

    $$
    \begin{aligned}
    e^{\theta U} &= I_3 + \sum_{m=0}^\infty \frac{(-1)^m \theta^{2m+1}}{(2m+1)!} U + \sum_{m=0}^\infty \frac{(-1)^m \theta^{2m+2}}{(2m+2)!} U^2 \\
    &= I_3 + \sin\theta\, U + (1 - \cos\theta) U^2
    \end{aligned}
    $$

    其中偶次幂系数 $\sum_{m=0}^\infty \frac{(-1)^m\theta^{2m+2}}{(2m+2)!} = 1 - \cos\theta$。再将 $U = [\delta\theta]_\times/\theta$ 回代即得式 (3)。

    **步骤 3｜矩阵迹与反对称差导出对数主值反演**：

    因为 $\operatorname{tr}(U) = 0$ 且 $\operatorname{tr}(U^2) = \operatorname{tr}(\hat u\hat u^T - I_3) = 1 - 3 = -2$，对 $R = I_3 + \sin\theta\,U + (1-\cos\theta)U^2$ 取迹得：

    $$
    \begin{aligned}
    \operatorname{tr}(R) &= 3 + (1-\cos\theta)(-2) = 1 + 2\cos\theta \\
    &\implies \theta = \arccos\!\left(\frac{\operatorname{tr}(R)-1}{2}\right)
    \end{aligned}
    $$

    又因为 $U^T = -U$ 且 $(U^2)^T = U^2$ 对称，做差消去对称部分得 $R - R^T = 2\sin\theta\,U = 2\sin\theta\,[\hat u]_\times$，从而 $\delta\theta = \theta\hat u = \frac{\theta}{2\sin\theta}(R - R^T)^\vee$。

    **步骤 4｜小角零点与 180 度反演数值保护**：

    当 $\theta \to 0$ 时，先将 $\frac{\operatorname{tr}(R)-1}{2}$ 限幅至 $[-1, 1]$，并利用 $\sin\theta = \theta - \frac{\theta^3}{6} + O(\theta^5)$ 取 $\frac{\theta}{2\sin\theta} \approx \frac{1}{2}(1 + \frac{\theta^2}{6})$（`Exp` 同步用 $\frac{\sin\theta}{\theta} \approx 1 - \frac{\theta^2}{6}$ 与 $\frac{1-\cos\theta}{\theta^2} \approx \frac{1}{2} - \frac{\theta^2}{24}$）。当 $\theta \to \pi$ 时，$\sin\theta \to 0$ 使 $R - R^T$ 退化且 $\hat u$ 与 $-\hat u$ 对应同一旋转，此时由式 (3) 在 $\theta=\pi$ 处化简为 $R + I_3 = 2I_3 + 2U^2 = 2\hat u\hat u^T$，从 $R + I_3$ 模最大的非零列归一化即可稳定提取单位转轴 $\hat u$，最终 $\operatorname{Log}$ 返回主值区间 $\theta \in [0, \pi]$。

图 3 揭示了为什么不能用一阶截断 $\tilde R = I_3 + [\delta\theta]_\times$ 更新姿态：直接计算 $\tilde R^T \tilde R = I_3 - [\delta\theta]_\times^2 = I_3 + \theta^2(I_3 - \hat u\hat u^T) \neq I_3$，一阶截断会沿垂直于转轴的平面产生 $\|\delta\theta\|^2$ 量级的尺度膨胀，使矩阵迅速滑出流形。因此，==一阶近似 $I_3 + [\delta\theta]_\times$ 只允许用于推导解析 Jacobian；实际姿态积分与状态更新必须使用 Rodrigues 指数映射式 (3) 或单位四元数乘法==。

![SO(3) 流形、切空间与 Exp / Log 映射](../../assets/figures/so3_exp_log_manifold.svg)

*图 3　指数映射 $\operatorname{Exp}$ 将切空间步长严格卷回 $SO(3)$ 流形，而一阶截断沿切线穿出流形引起尺度畸变。*

> 注意对数映射的两处边界：$\theta \to 0$ 时用小角泰勒展开 $\theta/(2\sin\theta) \approx \frac{1}{2}(1 + \theta^2/6)$（并在 $\arccos$ 前将 $\frac{\operatorname{tr}(R)-1}{2}$ 限幅至 $[-1,1]$）；$\theta \to \pi$ 时 $\sin\theta \to 0$ 且转轴符号出现二义性，工程上需从 $R + I_3$ 的最大模列提取转轴，且 $\operatorname{Log}$ 只返回主值 $\theta \in [0, \pi]$。还有一层数值上的事：$\arccos$ 在自变量接近 $\pm1$ 时导数发散，迹里一点浮点误差会被放大成转角误差；更稳的写法是 $\theta = \operatorname{atan2}\!\left(\frac{1}{2}\|(R-R^T)^\vee\|_2,\, \frac{\operatorname{tr}(R)-1}{2}\right)$，分子分母同时用上，小角与近 $\pi$ 两端条件数都更好。

### 3.4 左右雅可比、BCH 近似与 SE(3) 点面残差 Jacobian

一旦进入实际优化器（如 LiDAR 点面配准或因子图预积分），由于三维旋转不可交换，两个大难题接踵而至：大旋转 $\phi$ 处李代数微扰如何映射到群乘法？以及具体观测残差对 6 维位姿扰动的解析导数如何统一？

在旋转向量 $\phi$ 处（$\theta = \|\phi\|_2$），定义级数 $J_l(\phi) = \sum_{k=0}^\infty \frac{1}{(k+1)!}[\phi]_\times^k$。借助 $[\phi]_\times^3 = -\theta^2[\phi]_\times$ 按幂次分组求和，即得 $SO(3)$ 左/右雅可比及其逆的闭合公式：

$$
\begin{aligned}
J_l(\phi) &= I_3 + \frac{1 - \cos\theta}{\theta^2}[\phi]_\times + \frac{\theta - \sin\theta}{\theta^3}[\phi]_\times^2 \\
J_r(\phi) &= J_l(-\phi) = \operatorname{Exp}([\phi]_\times)^T J_l(\phi) \\
J_r^{-1}(\phi) &= I_3 + \frac{1}{2}[\phi]_\times + \left(\frac{1}{\theta^2} - \frac{1 + \cos\theta}{2\theta\sin\theta}\right)[\phi]_\times^2
\end{aligned}
\tag{4}
$$

右雅可比 $J_r(\phi)$ 刻画了流形在 $\phi$ 处的局部弯曲畸变因子。对应的 **Baker-Campbell-Hausdorff（BCH）一阶近似** 沟通了群乘性与代数加法：

$$
\begin{aligned}
\operatorname{Log}\!\left(\operatorname{Exp}([\phi]_\times)\operatorname{Exp}([\delta\phi]_\times)\right)^\vee &\approx \phi + J_r^{-1}(\phi)\delta\phi \\[4pt]
\operatorname{Exp}([\phi + \delta\phi]_\times) &\approx \operatorname{Exp}([\phi]_\times)\operatorname{Exp}([J_r(\phi)\delta\phi]_\times)
\end{aligned}
\tag{5}
$$

仅当 $\|\phi\| \to 0$ 时 $J_r(\phi) \approx I_3$；在 IMU 预积分与大转角因子图残差求导中，必须完整保留 $J_r^{-1}(\phi)$。式 (5) 的余项是 $O(\|\delta\phi\|^2)$，但系数随 $\phi$ 变化：$\theta = \|\phi\|$ 接近 $2\pi$ 的非零整数倍时 $J_r$ 退化、$J_r^{-1}$ 发散（$\theta = 0$ 处 $J_r = I_3$，不退化），一阶近似随之失效；同时左端取的是主值 $\operatorname{Log}$，复合旋转的主值转角跨过 $\pi$ 时分支会跳，近似式默认没跨。

??? derivation "完整推导：左右雅可比 Jl / Jr / Jr⁻¹ 幂级数闭合求和与 BCH 一阶近似"
    **步骤 1｜左雅可比幂级数按奇偶幂闭合求和**：

    记 $K = [\phi]_\times$、$\theta = \|\phi\|_2$，则 $K^3 = -\theta^2 K$，从而 $K^{2m+1} = (-1)^m \theta^{2m} K$、$K^{2m+2} = (-1)^m \theta^{2m} K^2$（$m \ge 0$）。代入定义级数 $J_l(\phi) = \sum_{k=0}^\infty \frac{K^k}{(k+1)!}$ 并分离出 $k=0$ 项与奇偶幂：

    $$
    \begin{aligned}
    J_l(\phi) &= I_3 + \sum_{m=0}^\infty \frac{(-1)^m\theta^{2m}}{(2m+2)!} K + \sum_{m=0}^\infty \frac{(-1)^m\theta^{2m}}{(2m+3)!} K^2 \\
    &= I_3 + \frac{1 - \cos\theta}{\theta^2} K + \frac{\theta - \sin\theta}{\theta^3} K^2
    \end{aligned}
    $$

    当 $\theta \to 0$ 时，截断前两项泰勒展开给出无奇异保护公式：$\frac{1-\cos\theta}{\theta^2} \approx \frac{1}{2} - \frac{\theta^2}{24}$ 与 $\frac{\theta-\sin\theta}{\theta^3} \approx \frac{1}{6} - \frac{\theta^2}{120}$。

    **步骤 2｜右雅可比对称恒等式推导**：

    由级数定义可知 $J_r(\phi) = J_l(-\phi)$ 仅翻转奇次幂 $K$ 的符号。为验证 $R_\phi^T J_l(\phi) = J_l(-\phi)$，令 $s = \frac{\sin\theta}{\theta}$、$c_1 = \frac{1-\cos\theta}{\theta^2}$、$c_2 = \frac{\theta-\sin\theta}{\theta^3}$，将 $R_\phi^T = I_3 - sK + c_1 K^2$ 与 $J_l(\phi) = I_3 + c_1 K + c_2 K^2$ 相乘，并利用 $K^3 = -\theta^2 K$ 与 $K^4 = -\theta^2 K^2$ 合并同类项：

    $$
    \begin{aligned}
    R_\phi^T J_l(\phi) &= I_3 + \big(c_1 - s + \theta^2(s c_2 - c_1^2)\big) K \\
    &\quad + \big(c_2 + c_1 - s c_1 - \theta^2 c_1 c_2\big) K^2
    \end{aligned}
    $$

    分别化简两项系数：$K$ 项分子为 $(1-\cos\theta) - \theta\sin\theta + \sin\theta(\theta-\sin\theta) - (1-\cos\theta)^2$，整理如下：

    $$
    \begin{aligned}
    K\text{ 项分子} &= (1-\cos\theta) - \sin^2\theta - (1-\cos\theta)^2 \\
    &= (1-\cos\theta)\big(1 - (1+\cos\theta) - (1-\cos\theta)\big) \\
    &= -(1-\cos\theta)
    \end{aligned}
    $$

    故 $K$ 项系数等于 $-c_1$；同理化简 $K^2$ 项分子：

    $$
    \begin{aligned}
    K^2\text{ 项分子} &= (\theta-\sin\theta) + (1-\cos\theta)(\theta - \sin\theta - \theta + \sin\theta) \\
    &= \theta - \sin\theta
    \end{aligned}
    $$

    故 $K^2$ 项系数等于 $c_2$，从而严格成立 $J_r(\phi) = J_l(-\phi) = R_\phi^T J_l(\phi)$。

    **步骤 3｜待定系数法求解右雅可比逆矩阵**：

    设待定形式 $J_r^{-1}(\phi) = I_3 + a K + b K^2$，代入 $J_r(\phi) J_r^{-1}(\phi) = I_3$ 并按 $I_3, K, K^2$ 展开（仍用 $K^3=-\theta^2 K,\; K^4=-\theta^2 K^2$）：

    $$
    \begin{aligned}
    J_r(\phi)J_r^{-1}(\phi) &= I_3 + \big((1-\theta^2 c_2)a + \theta^2 c_1 b - c_1\big) K \\
    &\quad + \big(-c_1 a + (1-\theta^2 c_2)b + c_2\big) K^2 = I_3
    \end{aligned}
    $$

    注意 $1 - \theta^2 c_2 = 1 - \frac{\theta-\sin\theta}{\theta} = \frac{\sin\theta}{\theta}$。联立两标量方程使 $K$ 与 $K^2$ 系数同时归零：直接试代 $a = \frac{1}{2}$，由第一式解得：

    $$
    \begin{aligned}
    b &= \frac{c_1 - \frac{\sin\theta}{2\theta}}{\theta^2 c_1}
      = \frac{1}{\theta^2} - \frac{\sin\theta}{2\theta(1-\cos\theta)} \\
      &= \frac{1}{\theta^2} - \frac{1+\cos\theta}{2\theta\sin\theta}
    \end{aligned}
    $$

    将 $a = \frac{1}{2}$ 与 $b$ 回代第二式验证，系数恒等归零：

    $$
    \begin{aligned}
    -\frac{1}{2}c_1 + \frac{\sin\theta}{\theta}b &= -\frac{1-\cos\theta}{2\theta^2} + \frac{\sin\theta}{\theta^3} - \frac{1+\cos\theta}{2\theta^2} \\
    &= \frac{\sin\theta}{\theta^3} - \frac{1}{\theta^2} = -c_2
    \end{aligned}
    $$

    当 $\theta \to 0$ 时，泰勒展开给出 $b \approx \frac{1}{12} + \frac{\theta^2}{720}$。

    **步骤 4｜BCH 一阶近似的群方向导数推导**：

    考察矩阵指数在 $\phi$ 处沿方向 $\eta$ 的右乘切向微扰，由矩阵指数导数积分公式有：

    $$
    \begin{aligned}
    &\operatorname{Exp}([\phi]_\times)^T \left.\frac{d}{d\tau}\right|_{\tau=0}\!\operatorname{Exp}([\phi + \tau\eta]_\times) \\
    &\quad = \int_0^1 \operatorname{Exp}([-s\phi]_\times) [\eta]_\times \operatorname{Exp}([s\phi]_\times)\,ds \\
    &\quad = \left[\left(\int_0^1 \operatorname{Exp}([-s\phi]_\times)\,ds\right)\eta\right]_\times
    \end{aligned}
    $$

    其中最后一步反复应用叉乘搬移恒等式 $Q[\eta]_\times Q^T = [Q\eta]_\times$。对被积矩阵逐项积分：

    $$
    \int_0^1 \sum_{k=0}^\infty \frac{(-s)^k}{k!}[\phi]_\times^k\,ds = \sum_{k=0}^\infty \frac{[-\phi]_\times^k}{(k+1)!} = J_l(-\phi) = J_r(\phi)
    $$

    由此立得前向一阶展开与（令 $\delta\phi \leftarrow J_r^{-1}(\phi)\delta\phi$ 并取对数映射后的）BCH 逆近似：

    $$
    \begin{aligned}
    &\operatorname{Exp}([\phi + \delta\phi]_\times) \\
    &\quad = \operatorname{Exp}([\phi]_\times)\operatorname{Exp}([J_r(\phi)\delta\phi]_\times + O(\|\delta\phi\|^2)) \\[4pt]
    &\operatorname{Log}\!\left(\operatorname{Exp}([\phi]_\times)\operatorname{Exp}([\delta\phi]_\times)\right)^\vee \\
    &\quad = \phi + J_r^{-1}(\phi)\delta\phi + O(\|\delta\phi\|^2)
    \end{aligned}
    $$

#### SE(3) 指数映射与点到平面残差 Jacobian

在 $SE(3)$ 上，对 6 维向量 $\delta\xi = [\delta\rho^T, \delta\theta^T]^T$ 求矩阵指数级数可得 $\operatorname{Exp}(\delta\xi^\wedge) = \begin{bmatrix}\operatorname{Exp}([\delta\theta]_\times) & J_l(\delta\theta)\delta\rho \\ 0 & 1\end{bmatrix}$——可见有限位移上旋转与平移通过 $J_l(\delta\theta)$ 发生螺旋耦合，这正是刚体螺旋运动（Screw Motion）与机械臂指数积（PoE）正运动学的核心构件：在多连杆机械臂中，串联各关节的螺旋指数映射连乘 $T(\theta) = \operatorname{Exp}((\mathcal{S}_1\theta_1)^\wedge)\cdots \operatorname{Exp}((\mathcal{S}_n\theta_n)^\wedge) M$（其中 $\mathcal{S}_i \in \mathbb{R}^6$ 为关节旋量轴的六维向量，$(\cdot)^\wedge$ 为其帽算子），无需反复设定 DH 局部坐标系，正运动学公式对全部关节角全局光滑有定义（这只消除坐标参数化奇异，不消除机构本身的雅可比奇异：奇异构型下空间雅可比仍降秩、逆运动学仍可多解或无解；且 $\operatorname{Log}$ 在转角 $\pi$ 处有轴符号二义、左右雅可比在转角为 $2\pi$ 非零整数倍处退化，见 §3.3–§3.4），并在 [正运动学与 DH 参数](../../02_运动学与动力学/1.刚体与串联运动学/正运动学与DH参数.md) 及后续旋量运动学中直接应用。

在一阶微扰范围内，$J_l(\delta\theta) \approx I_3$ 且 $\operatorname{Exp}(\delta\xi^\wedge) \approx I_4 + \delta\xi^\wedge$。对位姿施加**机体系右扰动** $T^+ = T\operatorname{Exp}(\delta\xi^\wedge)$ 并分块展开：

$$
T^+
\approx \begin{bmatrix} R & t \\ 0 & 1 \end{bmatrix}
\begin{bmatrix} I_3 + [\delta\theta]_\times & \delta\rho \\ 0 & 1 \end{bmatrix}
= \begin{bmatrix} R(I_3 + [\delta\theta]_\times) & t + R\delta\rho \\ 0 & 1 \end{bmatrix}
$$

考虑激光 SLAM 最经典的点到平面残差：已知转换到机身系 $B$ 下的扫描点 $p_i$，地图参考点 $q_i$ 及单位法向 $n_i$，残差 $r_i(T) = n_i^T(Rp_i + t - q_i)$（$\mathrm{m}$）。代入一阶右扰动，利用 $[\delta\theta]_\times p_i = -[p_i]_\times \delta\theta$ 将扰动量移至最右侧：

$$
\begin{aligned}
r_i(T^+)
&\approx n_i^T \left(R(I_3 + [\delta\theta]_\times)p_i + (t + R\delta\rho) - q_i\right) \\
&= r_i(T) + n_i^T R\,\delta\rho - n_i^T R [p_i]_\times \delta\theta
\end{aligned}
$$

直接读出 $1\times 6$ 解析 Jacobian（前三列对 $\delta\rho$、后三列对 $\delta\theta$）：

$$
J_i = \frac{\partial r_i}{\partial \delta\xi} = n_i^T \begin{bmatrix} R & -R[p_i]_\times \end{bmatrix}
\tag{6}
$$

若求解器改用左扰动（世界系微扰），则须严格区分两种写法（见图 4）：**解耦左扰动**（$R^+ \approx (I_3 + [\delta\theta^W]_\times)R,\; t^+ = t + \delta\rho^W$）给出 $J_i^W = n_i^T[I_3,\; -[Rp_i]_\times]$；而严格的**群左乘** $T^+ = \operatorname{Exp}(\delta\xi^\wedge)T$ 会令 $t^+ \approx t + \delta\rho^W + [\delta\theta^W]_\times t$，多出平移耦合力臂，使 Jacobian 变为 $n_i^T[I_3,\; -[Rp_i + t]_\times]$。==同一优化器内，求导步与更新步必须严格锁定同一种扰动约定==。

![点到平面残差几何与扰动约定对比](../../assets/figures/se3_point_to_plane_jacobian.svg)

*图 4　点面残差的几何投影（左）及右扰动、解耦左扰动、群左乘三种扰动约定下的 Jacobian 结构差异（右）。*

??? derivation "完整推导：SE(3) 指数映射平移耦合项 Jl δρ 与点面左右扰动差异"
    **步骤 1｜SE(3) 幂次递推与右上角平移耦合项求和**：

    对 $\delta\xi^\wedge = \begin{bmatrix} [\delta\theta]_\times & \delta\rho \\ 0 & 0 \end{bmatrix}$ 做数学归纳：当 $k = 1$ 时右上块为 $I_3\,\delta\rho = [\delta\theta]_\times^0 \delta\rho$；若 $k$ 阶幂满足 $(\delta\xi^\wedge)^k = \begin{bmatrix} [\delta\theta]_\times^k & [\delta\theta]_\times^{k-1}\delta\rho \\ 0 & 0 \end{bmatrix}$，再右乘一次 $\delta\xi^\wedge$ 即得：

    $$
    (\delta\xi^\wedge)^{k+1} = \begin{bmatrix} [\delta\theta]_\times^{k+1} & [\delta\theta]_\times^k\delta\rho \\ 0 & 0 \end{bmatrix}
    $$

    将其代入矩阵指数级数 $\operatorname{Exp}(\delta\xi^\wedge) = I_4 + \sum_{k=1}^\infty \frac{(\delta\xi^\wedge)^k}{k!}$，左上 $3\times 3$ 块收敛为 $\operatorname{Exp}([\delta\theta]_\times)$，而右上 $3\times 1$ 平移块为：

    $$
    \left(\sum_{k=1}^\infty \frac{[\delta\theta]_\times^{k-1}}{k!}\right)\delta\rho = \left(\sum_{m=0}^\infty \frac{[\delta\theta]_\times^m}{(m+1)!}\right)\delta\rho = J_l(\delta\theta)\delta\rho
    $$

    可见只有当旋转 $\delta\theta = 0$ 或取一阶线性化 $J_l(\delta\theta) \approx I_3$ 时，平移块才退化为单纯的 $\delta\rho$。

    **步骤 2｜机体系右扰动点面残差展开**：

    右扰动 $T^+ = T\operatorname{Exp}(\delta\xi^\wedge)$ 在一阶近似下为 $R^+ \approx R(I_3 + [\delta\theta]_\times)$、$t^+ \approx t + R\delta\rho$。代入 $r_i(T^+) = n_i^T(R^+ p_i + t^+ - q_i)$ 并利用叉乘反对称交换 $[\delta\theta]_\times p_i = \delta\theta \times p_i = -p_i \times \delta\theta = -[p_i]_\times \delta\theta$：

    $$
    \begin{aligned}
    r_i(T^+) &\approx n_i^T(Rp_i + t - q_i) + n_i^T R\,\delta\rho + n_i^T R[\delta\theta]_\times p_i \\
    &= r_i(T) + n_i^T R\,\delta\rho - n_i^T R[p_i]_\times \delta\theta
    \end{aligned}
    $$

    由此读出式 (6) 的 $1\times 6$ 解析雅可比 $J_i = n_i^T[R,\; -R[p_i]_\times]$。

    **步骤 3｜解耦左扰动与严格群左乘的耦合差异**：

    若改在世界系下施加**严格群左乘** $T^+ = \operatorname{Exp}(\delta\xi^\wedge)T$，一阶展开变为：

    $$
    \begin{aligned}
    T^+ &\approx \begin{bmatrix} I_3 + [\delta\theta^W]_\times & \delta\rho^W \\ 0 & 1 \end{bmatrix}
    \begin{bmatrix} R & t \\ 0 & 1 \end{bmatrix} \\
    &= \begin{bmatrix} (I_3 + [\delta\theta^W]_\times)R & t + \delta\rho^W + [\delta\theta^W]_\times t \\ 0 & 1 \end{bmatrix}
    \end{aligned}
    $$

    与右扰动不同，群左乘在平移项中额外耦合了角扰动通过位置矢量 $t$ 产生的力臂 $[\delta\theta^W]_\times t$。代入残差后得：

    $$
    \begin{aligned}
    r_i(T^+) &\approx r_i(T) + n_i^T\delta\rho^W + n_i^T[\delta\theta^W]_\times(Rp_i + t) \\
    &= r_i(T) + n_i^T\delta\rho^W - n_i^T[Rp_i + t]_\times\delta\theta^W
    \end{aligned}
    $$

    对应旋转块力臂为世界系点坐标 $Rp_i + t$；而工程中常用的**解耦左扰动**（直接令 $t^+ = t + \delta\rho^W$）刻意舍弃了 $[\delta\theta^W]_\times t$ 项，导致旋转块力臂变为 $Rp_i$（图 4 右）。二者仅在求导与状态更新使用同一套约定且步长足够小时才能各自收敛至同一极小点，切忌混用。

### 3.5 单位四元数、ZYX 欧拉速率与惯量张量旋转

在工程存储与动力学建模中，除 $3\times 3$ 旋转矩阵外还常用单位四元数与 ZYX 欧拉角：

**单位四元数与 ESKF 误差注入**：Hamilton 单位四元数 $q = [q_w, q_v^T]^T = [\cos(\theta/2),\; \hat u\sin(\theta/2)]^T$（$\|q\|_2 = 1$）仅占 4 个浮点数，且没有欧拉角式的万向节奇异；但它不是全局唯一的三参数表示——$q$ 与 $-q$ 对应同一旋转（双覆盖），且须持续维持单位模长约束，插值与误差比较时要处理符号翻转，与旋转矩阵通过 $R(q) = I_3 + 2q_w[q_v]_\times + 2[q_v]_\times^2$ 严格等价。其运动学微分方程与右乘流形更新为：

$$
\begin{aligned}
\dot q &= \frac{1}{2} q \otimes \begin{bmatrix} 0 \\ \omega^B \end{bmatrix}, \\
q^+ &= q \otimes \begin{bmatrix} \cos(\|\delta\theta\|/2) \\ \dfrac{\delta\theta}{\|\delta\theta\|}\sin(\|\delta\theta\|/2) \end{bmatrix}
\end{aligned}
\tag{7}
$$

式 (7) 右端在 $\|\delta\theta\| \to 0$ 时有 $0/0$，实现时小角改用 $\left[1,\; \delta\theta^T/2\right]^T$ 再归一化，与 $\operatorname{Exp}$ 的小角保护同一套路。式 (7) 正是 [误差状态卡尔曼滤波（ESKF）](../../04_感知与状态估计/1.滤波式状态估计/误差状态卡尔曼滤波ESKF.md) 的核心状态更新式：滤波协方差与线性化在 3 维无约束切空间 $\delta\theta \in \mathbb{R}^3$ 上递推，更新时刻再按式 (7) 乘性注入 4 维单位四元数（并定期重归一化消除浮点漂移）。

**ZYX 欧拉速率映射与万向节奇异**：足式 Convex MPC 常采用 ZYX 欧拉角 $\Theta = [\phi, \theta, \psi]^T$ 构造 $R = R_z(\psi)R_y(\theta)R_x(\phi)$。三个欧拉角在世界系下的瞬时转轴依次为 $R_z(\psi)R_y(\theta)e_x$、$R_z(\psi)e_y$ 与 $e_z$，由式 (2) 角速度叠加得 $\omega^W = E_W(\Theta)\dot\Theta$。两边左乘 $R_z(\psi)^T$ 并逐行反解：

$$
R_z(\psi)^T \omega^W =
\begin{bmatrix}
\cos\theta & 0 & 0 \\
0 & 1 & 0 \\
-\sin\theta & 0 & 1
\end{bmatrix}
\begin{bmatrix} \dot\phi \\ \dot\theta \\ \dot\psi \end{bmatrix}
\implies
\begin{aligned}
\dot\phi &= \frac{(R_z^T \omega^W)_x}{\cos\theta} \\
\dot\theta &= (R_z^T \omega^W)_y \\
\dot\psi &= (R_z^T \omega^W)_z + \sin\theta\,\dot\phi
\end{aligned}
$$

仅当俯仰角 $\theta$ 很小时才能退化为 Convex MPC 的常用简化式 $\dot\Theta \approx R_z(\psi)^T \omega^W$——「很小」可以量化：$1/\cos\theta$ 的相对偏差约为 $\theta^2/2$，$\theta = 10^\circ$ 时约 $1.5\%$，$\theta = 30^\circ$ 时已达 $15\%$ 且 $\dot\psi$ 的耦合项 $\sin\theta\,\dot\phi$ 不再可忽略；当 $\theta \to \pm 90^\circ$ 时 $1/\cos\theta \to \infty$，横滚与偏航轴重合引发万向节奇异（图 5 左）。

**世界系惯量张量旋转**：机体系惯量 $I_B$ 随刚体固连为常量，而在世界系角动量方程中，由转动动能标量不变性 $T_{\mathrm{rot}} = \frac{1}{2}(\omega^B)^T I_B \omega^B = \frac{1}{2}(\omega^W)^T (R I_B R^T) \omega^W$ 立即读出世界系惯量张量（见 [单刚体动力学 SRBD](../../02_运动学与动力学/5.浮动基座与接触动力学/单刚体动力学SRBD.md)）：

$$
I_W = R I_B R^T
\tag{8}
$$

式 (8) 为相似变换（图 5 右）：主轴惯量特征值不变，但随姿态旋转，主轴在世界系各坐标轴上的投影会发生耦合与互换。

![ZYX 欧拉角速率万向节奇异与世界系惯量张量旋转](../../assets/figures/euler_gimbal_and_inertia.svg)

*图 5　左：ZYX 欧拉速率放大系数 $1/\cos\theta$ 在 $\theta \to \pm 90^\circ$ 时发散；右：偏航 $90^\circ$ 使 $X/Y$ 主轴惯量互换。*

## 4. 数值手算与脚本核验

以下四组算例与 `code/math_foundations/test_math_foundations.py` 中的 `test_so3_se3_and_point_to_plane_jacobian` 双精度同步校验。

### 4.1 算例 A：叉乘矩阵与偏航 $90^\circ$ 惯量张量变换

取 $a = [1, 0, 0]^T$、$b = [0, 0, 2]^T$，由 $[a]_\times = \begin{bmatrix}0 & 0 & 0 \\ 0 & 0 & -1 \\ 0 & 1 & 0\end{bmatrix}$ 算得 $[a]_\times b = [0, -2, 0]^T = a \times b$。设机体系主轴惯量 $I_B = \operatorname{diag}(1, 2, 3)\,\mathrm{kg\cdot m^2}$，绕世界 $Z$ 轴旋转 $\psi = 90^\circ$（$R_z(90^\circ) = \begin{bmatrix}0 & -1 & 0 \\ 1 & 0 & 0 \\ 0 & 0 & 1\end{bmatrix}$），按式 (8) 算得 $I_W = R_z(90^\circ) I_B R_z(90^\circ)^T = \operatorname{diag}(2, 1, 3)$，机体 $X$ 轴与 $Y$ 轴惯量在世界系下完成互换（图 5 右）。

### 4.2 算例 B：Rodrigues 正交保距与点面 Jacobian 有限差分核验

取扰动 $\delta\theta = [0.08, -0.05, 0.12]^T$（$\|\delta\theta\|_2 \approx 0.1526\,\mathrm{rad} \approx 8.75^\circ$）：

**步骤 1｜正交偏差对比**：完整 Rodrigues 映射 $R = \operatorname{Exp}([\delta\theta]_\times)$ 满足 $\|R^T R - I_3\|_F \approx 2\times 10^{-17}$ 且 $\det(R) = 1.0000000000$；而一阶截断 $\tilde R = I_3 + [\delta\theta]_\times$ 的正交误差高达 $\|\tilde R^T \tilde R - I_3\|_F = 0.03295$、行列式膨胀至 $\det(\tilde R) = 1.0233$，二者相差 $15$ 个数量级。

**步骤 2｜点面右扰动 Jacobian 核验**：取姿态 $R = \operatorname{Exp}([0.3, -0.2, 0.5]_\times)$、机身点 $p_i = [0.7, -0.3, 0.5]^T$ 与单位法向 $n_i = [1, -2, 2]^T/3$，式 (6) 解析算出 $J_i = n_i^T[R, -R[p_i]_\times]$；沿右扰动方向取步长 $10^{-7}$ 作中心有限差分，与解析解的误差在 $10^{-9}$ 量级内完全重合。

### 4.3 算例 C：大俯仰角 ZYX 欧拉速率与小角近似偏差

设 $\psi = 0$、$\theta = 60^\circ$（$\cos\theta = 0.5,\;\sin\theta = \frac{\sqrt{3}}{2}$），世界系角速度仅为 $\omega^W = [1, 0, 0]^T\,\mathrm{rad/s}$。精确映射给出 $\dot\phi = 1/0.5 = 2.0$、$\dot\theta = 0$、$\dot\psi = \frac{\sqrt{3}}{2}\times 2.0 \approx 1.732\,\mathrm{rad/s}$；而小角简化公式 $R_z^T \omega^W = [1.0, 0, 0]^T$ 不仅将横滚速率低估了一半，还完全遗漏了俯仰耦合诱发的偏航角速度（对应图 5 左蓝点）。

### 4.4 算例 D：BCH 一阶近似、左右雅可比与伴随恒等式

取大旋转 $\phi = [0.3, -0.4, 0.5]^T$（$\|\phi\|_2 \approx 40.5^\circ$）、微扰 $\delta\phi = [10^{-4}, -2\times 10^{-4}, 1.5\times 10^{-4}]^T$ 及平移 $t = [1.0, -0.5, 2.0]^T$。按式 (4) 算得 $\|J_r(\phi) - R_\phi^T J_l(\phi)\|_F \approx 1.6\times 10^{-16}$、$\|J_r(\phi)J_r^{-1}(\phi) - I_3\|_F \approx 1.4\times 10^{-16}$。精确复合对数 $\operatorname{Log}(\operatorname{Exp}([\phi]_\times)\operatorname{Exp}([\delta\phi]_\times))^\vee$ 为 $[0.3001205, -0.4001953, 0.5001415]^T$，式 (5) 的 BCH 预测 $\phi + J_r^{-1}(\phi)\delta\phi$ 误差仅 $1.04\times 10^{-9}$，比直接欧氏相加 $\phi + \delta\phi$ 的误差（$2.27\times 10^{-5}$）小四个数量级；同时对任意 6D 旋量 $\xi$ 验证 $\|\operatorname{Ad}_T\xi - (T\xi^\wedge T^{-1})^\vee\|_2 \approx 1.1\times 10^{-16}$。

## 5. 工程实现与数值保护要点

| 实现环节 | 推荐阈值 / 保护策略 | 失效风险与工程说明 |
|---|---|---|
| `Exp` / $J_l$ 小角保护 | $\theta < 10^{-6}\,\mathrm{rad}$ 时改用泰勒展开（$1-\theta^2/6$、$\frac{1}{2}-\theta^2/24$） | 防止 $\sin\theta/\theta$ 等项出现 $0/0$ 奇异导致 `NaN` |
| `Log` 边界保护 | `arccos` 前将 $\frac{\operatorname{tr}(R)-1}{2}$ 限幅至 $[-1,1]$；$\theta \to \pi$ 从 $R+I_3$ 最大模列提取转轴 | 消除浮点微越界引发的 `NaN` 与 $\theta=\pi$ 除零奇异 |
| 长期姿态积分正交修正 | 定期对 $R$ 做 SVD 投影 $U\operatorname{diag}(1,1,\det(UV^T))V^T$（只写 $UV^T$ 可能落到 $\det=-1$ 的反射上）或底层采用单位四元数定期归一化 | 高频 IMU 积分累积的浮点舍入误差会缓慢破坏正交性 |
| 扰动约定统一 | 机载 IMU / ESKF / LIO 优先右扰动；全局位姿图可统一左扰动 | 严禁在同一优化器内混用左右扰动或混淆解耦左扰动与群左乘 |

!!! warning "三类高频参考系与扰动误区"
    1. **世界系角速度不等于欧拉角导数**：仅当俯仰角很小时才近似有 $\dot\Theta \approx R_z^T \omega^W$，大角度机动必须使用精确逆映射或改用四元数/李群参数化。
    2. **激光点云未转入机身系直接套用式 (6)**：式 (6) 要求点 $p_i$ 已通过外参 $p_i^B = R_{BL}p_i^L + t_{BL}$ 转换到受扰动的机身系 $B$，直接代入原始雷达系坐标会丢失外参力臂并导致旋转 Jacobian 系统性偏错。
    3. **混用先线后角与 Featherstone 先角后线顺序**：本文 $\xi = [\rho^T, \theta^T]^T$（先线后角）与刚体递归动力学库（先角后线）顺序相反，对接伴随矩阵 $\operatorname{Ad}_T$ 时务必执行分块行/列置换。

## 6. 总结

本篇围绕“切空间微调、流形乘法卷回”的核心范式，依次建立了 $SE(3)$ 坐标链与 6D 伴随搬移（式 (1)）、泊松角速度方程（式 (2)）、Rodrigues 指数/对数映射（式 (3)）、左右雅可比与 BCH 近似（式 (4)–(5)）、右扰动点面 Jacobian（式 (6)）以及四元数误差注入与惯量旋转（式 (7)–(8)），既是后续多体旋量运动学（PoE）的代数底座，也是 ESKF 与激光 SLAM 后端的共同语言。

## 7. 参考资料

- Solà, J., Deray, J., Atchrome, D. "A micro Lie theory for state estimation in robotics", arXiv:1812.01537, 2018.（左右扰动与李群微积分约定；注意对比组件顺序）
- Barfoot, T. D. *State Estimation for Robotics*, Cambridge University Press, 2017.（$SO(3)/SE(3)$ 与状态估计理论）
- Murray, R. M., Li, Z., Sastry, S. S. *A Mathematical Introduction to Robotic Manipulation*, CRC Press, 1994.（旋量理论与指数映射经典教材）
- Featherstone, R. *Rigid Body Dynamics Algorithms*, Springer, 2008.（6D 空间向量与动力学递归变换）
