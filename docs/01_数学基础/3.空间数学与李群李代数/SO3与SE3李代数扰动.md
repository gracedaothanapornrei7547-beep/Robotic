# SO(3)、SE(3) 与李代数局部扰动

!!! abstract "本章定位"
    - **解决什么问题**：解决前两篇“欧氏空间直接做加法 $x + \Delta x$”在三维旋转上彻底失效的痛点——沿着“**$SE(3)$ 复合/逆变换与伴随搬移 $\operatorname{Ad}_T$ → 泊松运动学（切空间角速度）→ Rodrigues 指数/对数映射（卷回流形）→ BCH 左右雅可比与点面解析扰动求导 → 四元数、ZYX 欧拉速率与世界系惯量旋转**”五道关卡，打通三维姿态的表示、求导与无奇异更新。
    - **阅读脉络**：上一篇 [矩阵求导、链式法则与泰勒展开](../2.微积分与矩阵求导/矩阵求导与泰勒展开.md) → 本篇 → 下一篇 [状态空间模型与零阶保持离散化 ZOH](../4.微分方程与动态系统/状态空间与ZOH离散化.md)；文中算例均与 `code/math_foundations/test_math_foundations.py` 双精度对齐。
    - **下游衔接**：$\operatorname{Ad}_T$ 直接对应 [牛顿欧拉与 RNEA](../../02_运动学与动力学/4.刚体动力学与递归算法/牛顿欧拉与RNEA.md) 与 [CRBA 与 ABA 正动力学](../../02_运动学与动力学/4.刚体动力学与递归算法/CRBA与ABA正动力学.md) 中的 6D 空间变换 ${}^B X_A$；$I_W$ 与 ZYX 欧拉速率衔接 [单刚体动力学 SRBD](../../02_运动学与动力学/5.浮动基座与接触动力学/单刚体动力学SRBD.md)；四元数误差注入与点面雅可比衔接 [误差状态卡尔曼滤波（ESKF）](../../04_感知与状态估计/1.滤波式状态估计/误差状态卡尔曼滤波ESKF.md)。

## 1. 全章主线：为什么三维旋转不能直接做矩阵加法

前两篇的矩阵运算与求导都默认状态位于平坦的欧氏空间 $\mathbb{R}^n$ 上，优化或滤波更新时直接做加法 $x \leftarrow x + \Delta x$ 即可。但三维旋转矩阵 $R \in \mathbb{R}^{3\times 3}$ 虽然有 $9$ 个元素，独立自由度却只有 $3$ 个，被 $6$ 条正交与单位行列式约束牢牢绑在弯曲的流形 $SO(3)$ 上：

$$
R^T R = I_3, \qquad \det(R) = +1
$$

如果像普通向量一样做加法 $R \leftarrow R + \Delta R$，哪怕加上极小增量也会立刻破坏 $R^T R = I_3$，引起缩放畸变并丧失刚体保距性。工程上的核心范式是 ==在平坦的切空间（李代数）里算无约束微调步长 $\delta\theta$，再用指数映射把切向量严格卷回弯曲流形（李群）上==。

顺着三维状态估计（ESKF/SLAM）与足式控制（SRBD/MPC）的实际需求，你会依次穿过五道关卡：

```mermaid
flowchart TD
    S0["工程起点: 旋转矩阵 R 位于弯曲流形 SO(3), 直接加法破坏正交性"] --> S1["关卡 1 (§3.1): 雷达/IMU/机身/世界系嵌套, 坐标与 6D 速度怎么搬移?<br/>→ 引入 SE(3) 复合与逆变换 / 叉乘搬移 / 伴随矩阵 Ad_T"]
    S1 --> S2["关卡 2 (§3.2): 刚体旋转随时间变化, R_dot 长什么样?<br/>→ 引入 泊松运动学方程 (把流形速度落进 3D 切空间)"]
    S2 --> S3["关卡 3 (§3.3): 切空间算出步长 delta_theta 后, 一阶截断破坏正交性怎么办?<br/>→ 引入 Rodrigues Exp / Log 映射 (保距卷回流形)"]
    S3 --> S4["关卡 4 (§3.4): 旋转不可交换, SLAM / ESKF 残差怎么对位姿求解析导数?<br/>→ 引入 BCH 与左右雅可比 J_l, J_r / 点面右扰动 Jacobian"]
    S4 --> S5["关卡 5 (§3.5): 工程存储/线性 MPC 用四元数与欧拉角, 惯量如何随姿态转?<br/>→ 梳理 单位四元数 / ZYX 欧拉角万向节边界 / I_W = R I_B R^T"]
```

## 2. 坐标系约定与 Hat / Vee 算子

三维刚体运算中最隐蔽的 Bug 来自坐标系方向与反对称矩阵记号混用。全库固定下标消去约定：==$T_{AB}$ 将 $B$ 坐标系中的点坐标变换到 $A$ 坐标系（左乘链条中相邻相同下标直接消去）==。

| 符号 | 所属空间 / 维度 | 物理意义与约束 |
|---|---|---|
| $R = R_{WB}$ | $SO(3) \subset \mathbb{R}^{3\times 3}$ | 旋转矩阵，$p^W = R_{WB}p^B$；满足 $R^TR=I_3,\;\det R=+1$ |
| $T_{WB}$ | $SE(3) \subset \mathbb{R}^{4\times 4}$ | 齐次变换矩阵 $\begin{bmatrix}R_{WB} & t_{WB} \\ 0 & 1\end{bmatrix}$，齐次点 $\tilde p=[x,y,z,1]^T$ |
| $[a]_\times$ 或 $a^\wedge$ | $\mathfrak{so}(3) \subset \mathbb{R}^{3\times 3}$ | 叉乘反对称矩阵，满足 $[a]_\times b = a \times b$ 与 $[a]_\times^T = -[a]_\times$ |
| $(S)^\vee$ | $\mathbb{R}^3$ | 反对称矩阵逆映射，提取三维轴向量 $[S_{32}, S_{13}, S_{21}]^T$ |
| $\delta\xi = [\delta\rho^T, \delta\theta^T]^T$ | $\mathbb{R}^6$ | 六维位姿局部扰动；帽算子 $\delta\xi^\wedge = \begin{bmatrix}[\delta\theta]_\times & \delta\rho \\ 0 & 0\end{bmatrix} \in \mathfrak{se}(3)$ |
| $\operatorname{Ad}_T$ | $\mathbb{R}^{6\times 6}$ | $SE(3)$ 伴随矩阵，在两坐标系之间搬移 6D 旋量/扰动 |
| $J_l(\phi),\, J_r(\phi)$ | $\mathbb{R}^{3\times 3}$ | $SO(3)$ 左/右雅可比，连接 $\mathfrak{so}(3)$ 加法扰动与群上乘性扰动 |

三维向量 $a = [a_x, a_y, a_z]^T$ 的帽算子（Hat）定义为：

$$
[a]_\times =
\begin{bmatrix}
0 & -a_z & a_y \\
a_z & 0 & -a_x \\
-a_y & a_x & 0
\end{bmatrix}
$$

## 3. 核心推导与几何算子

### 3.1 SE(3) 复合、逆变换、叉乘搬移与伴随矩阵

**为什么会走到这里**：机器人身上装了激光雷达、相机、IMU 和多条机械腿，第一步就是把任意传感器坐标下的点统一变换到世界系（复合与逆变换）；紧接着在动力学和滤波里，我们还要把某个坐标系下的 6 维速度或位姿微扰搬移到另一个坐标系，这就直接引出**叉乘搬移恒等式**与 **$SE(3)$ 伴随矩阵 $\operatorname{Ad}_T$**。

给定世界系 $W$、机身系 $B$ 与激光雷达系 $L$，连续变换按相邻下标消去规则写为 $T_{WL} = T_{WB} T_{BL}$（其中 $T_{BL}$ 为雷达相对机身的外参，齐次点满足 $\tilde p^W = T_{WB}T_{BL}\tilde p^L$）：

$$
T_{WL}
= \begin{bmatrix} R_{WB} & t_{WB} \\ 0 & 1 \end{bmatrix}
\begin{bmatrix} R_{BL} & t_{BL} \\ 0 & 1 \end{bmatrix}
= \begin{bmatrix} R_{WB} R_{BL} & R_{WB} t_{BL} + t_{WB} \\ 0 & 1 \end{bmatrix}
$$

求反向变换 $T_{BW} = T_{WB}^{-1}$ 时，由 $p^W = R p^B + t$ 反解得 $p^B = R^T(p^W - t) = R^T p^W - R^T t$，直接验证块乘积：

$$
\begin{bmatrix} R & t \\ 0 & 1 \end{bmatrix}
\begin{bmatrix} R^T & -R^T t \\ 0 & 1 \end{bmatrix}
= \begin{bmatrix} R R^T & -R R^T t + t \\ 0 & 1 \end{bmatrix}
= \begin{bmatrix} I_3 & 0 \\ 0 & 1 \end{bmatrix}
\implies
\boxed{T_{WB}^{-1} = \begin{bmatrix} R_{WB}^T & -R_{WB}^T t_{WB} \\ 0 & 1 \end{bmatrix}}
$$

**$SO(3)$ 叉乘搬移恒等式**：对任意 $Q \in SO(3)$ 与 $a, b \in \mathbb{R}^3$，右手系纯旋转保持叉乘几何不变，即 $Q(a\times b) = (Qa)\times(Qb)$。令 $v = Qb$（即 $b = Q^T v$）：

$$
\left(Q[a]_\times Q^T\right) v = Q\left([a]_\times Q^T v\right) = Q(a \times b) = (Qa) \times (Qb) = [Qa]_\times v
$$

由 $v$ 的任意性得后续推导最常用的搬移恒等式（等价于 $Q[a]_\times = [Qa]_\times Q$）：

$$
\boxed{Q [a]_\times Q^T = [Qa]_\times}
$$

**$SE(3)$ 伴随矩阵（Adjoint）**：它是 **6 维旋量的坐标系线性变换算子**——把在 $B$ 系下表达的 6 维刚体速度或微扰向量 $\xi$，直接换算成在 $A$ 系下描述同一个物理运动的 6 维向量。将上述搬移推广到 6D 李代数 $\xi = [\rho^T, \theta^T]^T$，直接展开 $T \xi^\wedge T^{-1}$ 并利用 $[t]_\times R\theta = -[R\theta]_\times t$：

$$
T\xi^\wedge T^{-1}
= \begin{bmatrix} R[\theta]_\times R^T & -R[\theta]_\times R^T t + R\rho \\ 0 & 0 \end{bmatrix}
= \begin{bmatrix} [R\theta]_\times & R\rho + [t]_\times R\theta \\ 0 & 0 \end{bmatrix}
\implies
\boxed{\operatorname{Ad}_T = \begin{bmatrix} R & [t]_\times R \\ 0 & R \end{bmatrix}}
$$

满足 $T\operatorname{Exp}(\xi^\wedge)T^{-1} = \operatorname{Exp}((\operatorname{Ad}_T\xi)^\wedge)$。在模块 02 [牛顿欧拉与 RNEA](../../02_运动学与动力学/4.刚体动力学与递归算法/牛顿欧拉与RNEA.md) 与 [CRBA 与 ABA 正动力学](../../02_运动学与动力学/4.刚体动力学与递归算法/CRBA与ABA正动力学.md) 中，刚体 6D 空间速度（Twist）在相邻连杆间搬移的 Featherstone 变换矩阵 ${}^B X_A$（采用 $[\omega^T, v^T]^T$ 顺序）本质上就是这里的 $\operatorname{Ad}_{T_{BA}}$；对应的 6D 空间力旋量（Wrench）变换则由虚功不变性导出为其逆转置 $\operatorname{Ad}_{T_{BA}}^{-T}$。

下图展示了世界系 $W$、机身系 $B$ 与传感器系 $L$ 之间的链式下标消去及逆变换几何关系：

![SE(3) 多坐标系复合下标消去与逆变换原理](../../assets/figures/se3_frame_chain_inverse.svg)

!!! tip "本节重点：下标消去与 6D 伴随搬移"
    齐次变换链严格遵循相邻下标消去（$T_{WL} = T_{WB}T_{BL}$），求逆用 $T^{-1} = \begin{bmatrix}R^T & -R^T t \\ 0 & 1\end{bmatrix}$ 避免 $4\times 4$ 通用求逆；6D 空间速度跨系搬移由伴随矩阵 $\operatorname{Ad}_T$ 完成，对应的 6D 力旋量变换为其逆转置 $\operatorname{Ad}_T^{-T}$。

### 3.2 泊松运动学方程与角速度坐标转换

**为什么会走到这里**：建立静态坐标系变换与伴随搬移后，刚体一旦运动，$R(t)$ 便随时间连续演化。由于 $R(t)$ 必须始终保持在 $SO(3)$ 流形上，它的时间导数 $\dot R$ 不能是任意 $3\times 3$ 矩阵。本节对正交约束求导，直接揭示 $\dot R$ 与 3 维角速度向量（切空间元素）的精确关系。

对正交恒等式 $R(t) R(t)^T = I_3$ 两边关于时间 $t$ 求导：

$$
\dot R R^T + R \dot R^T = 0 \implies \dot R R^T = -\left(\dot R R^T\right)^T
$$

矩阵等于其自身转置的负号，说明 $\dot R R^T$ 必为 $3\times 3$ 反对称矩阵，故存在唯一三维角速度向量 $\omega^W \in \mathbb{R}^3$ 使得 $\dot R R^T = [\omega^W]_\times$。两边右乘 $R$，再用搬移恒等式 $R^T [\omega^W]_\times R = [R^T \omega^W]_\times = [\omega^B]_\times$：

$$
\dot R = [\omega^W]_\times R = R \left(R^T [\omega^W]_\times R\right) = R [\omega^B]_\times
$$

整理即得泊松运动学方程与两系角速度映射：

$$
\boxed{\dot R = [\omega^W]_\times R = R [\omega^B]_\times, \qquad \omega^W = R\omega^B}
$$

对 $\dot R = [\omega^W]_\times R$ 两边转置并利用 $[\omega^W]_\times^T = -[\omega^W]_\times$，立刻得 $\dot R^T = -R^T [\omega^W]_\times$，它将在模块 02 中直接导出世界系惯量张量导数 $\dot I_W = [\omega^W]_\times I_W - I_W [\omega^W]_\times$。下图展示了世界系左乘 $[\omega^W]_\times R$ 与机体系右乘 $R[\omega^B]_\times$ 经伴随搬移恒等式等价互换的几何关系：

![泊松运动学：世界系左乘与机体系右乘的等价互换](../../assets/figures/so3_poisson_adjoint.svg)

!!! tip "本节重点：世界系左乘与机体系右乘的等价性"
    旋转矩阵的时间导数满足 $\dot R = [\omega^W]_\times R = R[\omega^B]_\times$，两者通过搬移恒等式严格互换；记住“**世界系左乘、机体系右乘**”，即可在 IMU 积分与惯量导数推导中避免坐标系写反。

### 3.3 Rodrigues 指数/对数映射与一阶截断缺陷

**为什么会走到这里**：泊松方程告诉我们瞬时变化率 $\dot R = R[\omega^B]_\times$，但在离散控制或优化步长内，把切空间步长 $\delta\theta = \omega^B \Delta t$ 直接按一阶截断 $\tilde R = I_3 + [\delta\theta]_\times$ 乘上去，会立刻破坏正交性。我们需要一个闭式工具，把任意切向量 $\delta\theta$ 精确“卷回” $SO(3)$ 流形上（以及把两个旋转的差值“摊平”回切空间），这就是 **Rodrigues 指数映射 $\operatorname{Exp}$ 与对数映射 $\operatorname{Log}$**。

记 $\delta\theta = \theta \hat u$（转角 $\theta = \|\delta\theta\|_2 \ge 0$，单位轴 $\|\hat u\|_2 = 1$）与 $U = [\hat u]_\times$，需求矩阵指数 $\operatorname{Exp}([\delta\theta]_\times) = e^{\theta U}$。对任意向量 $v \in \mathbb{R}^3$ 应用三重叉乘公式 $a\times(b\times c) = (a^T c)b - (a^T b)c$：

$$
\begin{aligned}
U^2 v &= \hat u \times (\hat u \times v) = (\hat u^T v)\hat u - (\hat u^T \hat u)v = (\hat u \hat u^T - I_3)v && \text{（三重叉乘且 } \|\hat u\|=1 \text{）} \\
U^3 v &= [\hat u]_\times (\hat u \hat u^T - I_3)v = \underbrace{(\hat u \times \hat u)}_{=0}(\hat u^T v) - [\hat u]_\times v = -U v && \text{（导出 4 阶循环律）}
\end{aligned}
$$

由此得幂次 4 阶循环律：$U^3 = -U$、$U^4 = -U^2$、$U^5 = U \dots$。将其代入幂级数 $e^{\theta U} = \sum_{k=0}^\infty \frac{\theta^k}{k!}U^k$，按奇偶次幂分组求和：

$$
\begin{aligned}
\operatorname{Exp}([\delta\theta]_\times)
&= I_3 + \left(\theta - \frac{\theta^3}{3!} + \frac{\theta^5}{5!} - \cdots\right) U && \text{（奇次幂系数恰为 } \sin\theta \text{）} \\
&\quad + \left(\frac{\theta^2}{2!} - \frac{\theta^4}{4!} + \frac{\theta^6}{6!} - \cdots\right) U^2 && \text{（偶次幂系数恰为 } 1-\cos\theta \text{）} \\
&= I_3 + \sin\theta\,[\hat u]_\times + (1 - \cos\theta)[\hat u]_\times^2
\end{aligned}
$$

写回 $\delta\theta = \theta \hat u$ 即得 **Rodrigues 旋转公式**：

$$
\boxed{\operatorname{Exp}([\delta\theta]_\times) = I_3 + \frac{\sin\theta}{\theta}[\delta\theta]_\times + \frac{1 - \cos\theta}{\theta^2}[\delta\theta]_\times^2}
$$

反向**对数映射 $\operatorname{Log}(R)^\vee$** 由矩阵迹 $\operatorname{tr}(R) = 1 + 2\cos\theta$ 与反对称差 $R - R^T = 2\sin\theta[\hat u]_\times$ 解出：

$$
\begin{aligned}
\theta &= \arccos\!\left(\frac{\operatorname{tr}(R) - 1}{2}\right), \\
\operatorname{Log}(R)^\vee &= \frac{\theta}{2\sin\theta}(R - R^T)^\vee
\end{aligned}
$$

**为什么不能用一阶截断 $\tilde R = I_3 + [\delta\theta]_\times$ 直接更新姿态**：直接计算正交偏差：

$$
\tilde R^T \tilde R
= \left(I_3 - [\delta\theta]_\times\right)\left(I_3 + [\delta\theta]_\times\right)
= I_3 - [\delta\theta]_\times^2
= I_3 + \theta^2(I_3 - \hat u\hat u^T) \neq I_3
$$

一阶截断会对垂直于转轴的方向带来 $\|\delta\theta\|^2$ 量级的尺度膨胀，矩阵直接穿出 $SO(3)$ 流形。因此 ==一阶近似仅用于推导解析 Jacobian，实际更新姿态必须调用 Rodrigues 指数映射或单位四元数乘法==。小角情形（$\theta < 10^{-6}\,\mathrm{rad}$）应改用泰勒展开 $\frac{\sin\theta}{\theta} \approx 1 - \frac{\theta^2}{6}$、$\frac{1-\cos\theta}{\theta^2} \approx \frac{1}{2} - \frac{\theta^2}{24}$ 避免 `0/0` 奇异，并在 `arccos` 前将 $\frac{\operatorname{tr}(R)-1}{2}$ 截断到 $[-1, 1]$。

下图直观区分了平坦切空间 $\mathfrak{so}(3)$ 与弯曲流形 $SO(3)$ 之间的 $\operatorname{Exp}$ / $\operatorname{Log}$ 双向映射，以及一阶截断偏离流形的几何原因：

![SO(3) 流形、切空间与 Exp / Log 映射](../../assets/figures/so3_exp_log_manifold.svg)

!!! tip "本节重点：求导用一阶，更新必用指数映射"
    一阶截断 $I_3 + [\delta\theta]_\times$ 仅用于推导解析 Jacobian；==实际姿态更新必须调用 Rodrigues $\operatorname{Exp}$ 或单位四元数乘法==，否则正交性会按 $\|\delta\theta\|^2$ 漂移破坏。

### 3.4 左右雅可比、BCH 近似与 SE(3) 点到平面残差 Jacobian

**为什么会走到这里**：现在我们能把切向量卷回流形了，但真正把优化器（如 LIO/VIO 激光视觉 SLAM、ESKF）跑起来时，会遇到两个求导难题：第一，三维旋转不满足交换律，大旋转 $\phi$ 叠加上微扰 $\delta\phi$ 时不能简单写成 $\phi + \delta\phi$；第二，给定具体观测残差（如激光点到地图平面的距离），到底怎么算出关于 6 维位姿扰动的解析 Jacobian？本节用 **BCH 近似与左右雅可比** 解决前者，用 **右扰动模型** 解决后者。

#### BCH 近似与 SO(3) 左右雅可比

因为三维旋转不可交换（先绕 $X$ 转 $90^\circ$ 再绕 $Y$ 转 $90^\circ$，与顺序互换结果不同），流形上 $\operatorname{Exp}(\phi)\operatorname{Exp}(\delta\phi) \neq \operatorname{Exp}(\phi + \delta\phi)$。**右雅可比 $J_r(\phi)$** 就是当前旋转 $\phi$ 处的局部弯曲畸变因子，负责把切空间里的向量加法精确折算成群上的矩阵乘法（记 $\theta = \|\phi\|_2$）：

$$
\begin{aligned}
J_l(\phi) &= I_3 + \frac{1 - \cos\theta}{\theta^2}[\phi]_\times + \frac{\theta - \sin\theta}{\theta^3}[\phi]_\times^2 \\
J_r(\phi) &= J_l(-\phi) = \operatorname{Exp}([\phi]_\times)^T J_l(\phi) \\
J_r^{-1}(\phi) &= I_3 + \frac{1}{2}[\phi]_\times + \left(\frac{1}{\theta^2} - \frac{1 + \cos\theta}{2\theta\sin\theta}\right)[\phi]_\times^2
\end{aligned}
$$

对应的 Baker-Campbell-Hausdorff（BCH）一阶近似为：

$$
\begin{aligned}
\operatorname{Log}\!\left(\operatorname{Exp}([\phi]_\times)\operatorname{Exp}([\delta\phi]_\times)\right)^\vee &\approx \phi + J_r^{-1}(\phi)\delta\phi \\[4pt]
\operatorname{Exp}([\phi + \delta\phi]_\times) &\approx \operatorname{Exp}([\phi]_\times)\operatorname{Exp}([J_r(\phi)\delta\phi]_\times)
\end{aligned}
$$

当 $\|\phi\| \to 0$ 时，$J_l(\phi) \approx J_r(\phi) \approx I_3$。这解释了为什么微小扰动求导时可以略去 $J_l, J_r$，而在因子图大旋转边残差求导与 IMU 预积分中必须保留 $J_r^{-1}(\phi)$。

#### 左右扰动约定与激光 SLAM 点到平面解析 Jacobian

对当前旋转施加微小扰动有两种乘积顺序约定：

- **右扰动（机身局部系 $B$）**：$R^+ = R\operatorname{Exp}([\delta\theta^B]_\times) \approx R(I_3 + [\delta\theta^B]_\times)$
- **左扰动（全局世界系 $W$）**：$R^+ = \operatorname{Exp}([\delta\theta^W]_\times)R \approx (I_3 + [\delta\theta^W]_\times)R$

利用搬移恒等式可得精确伴随互换关系 $R\operatorname{Exp}([\delta\theta^B]_\times) = \operatorname{Exp}([R\delta\theta^B]_\times)R$（对应 $\delta\theta^W = R\delta\theta^B$），因此 ==同一求解器内严禁混用左右扰动==。

对 $SE(3)$ 位姿施加六维右扰动 $T^+ = T\operatorname{Exp}(\delta\xi^\wedge)$（$\delta\xi = [\delta\rho^T, \delta\theta^T]^T$）。在有限步长下 $\operatorname{Exp}(\delta\xi^\wedge) = \begin{bmatrix}\operatorname{Exp}([\delta\theta]_\times) & J_l(\delta\theta)\delta\rho \\ 0 & 1\end{bmatrix}$；在一阶求导范围内 $\operatorname{Exp}(\delta\xi^\wedge) = I_4 + \delta\xi^\wedge + o(\|\delta\xi\|)$：

$$
T^+
\approx \begin{bmatrix} R & t \\ 0 & 1 \end{bmatrix}
\begin{bmatrix} I_3 + [\delta\theta]_\times & \delta\rho \\ 0 & 1 \end{bmatrix}
= \begin{bmatrix} R(I_3 + [\delta\theta]_\times) & t + R\delta\rho \\ 0 & 1 \end{bmatrix}
$$

设扫描点 $p_i$ 已转换到机身系 $B$，地图局部平面由参考点 $q_i$ 与单位法向量 $n_i$ 定义，残差为 $r_i(T) = n_i^T(Rp_i + t - q_i)$。代入一阶右扰动并利用叉乘反对称 $[\delta\theta]_\times p_i = -[p_i]_\times \delta\theta$ 把自变量 $\delta\theta$ 移到右侧：

$$
\begin{aligned}
r_i(T^+)
&\approx n_i^T \left(R(I_3 + [\delta\theta]_\times)p_i + (t + R\delta\rho) - q_i\right) && \text{（代入一阶右扰动）} \\
&= r_i(T) + n_i^T R \delta\rho - n_i^T R [p_i]_\times \delta\theta && \text{（利用 } [\delta\theta]_\times p_i = -[p_i]_\times\delta\theta \text{）}
\end{aligned}
$$

即得 $1\times 6$ 解析 Jacobian：

$$
\boxed{J_i = \frac{\partial r_i}{\partial \delta\xi} = n_i^T \begin{bmatrix} R & -R[p_i]_\times \end{bmatrix}}
$$

若改用世界系左扰动 $R^+ \approx (I_3 + [\delta\theta^W]_\times)R$、$t^+ = t + \delta\rho^W$，同理可得 $J_i^W = n_i^T\begin{bmatrix} I_3 & -[Rp_i]_\times \end{bmatrix}$。

下图将点到平面距离残差 $r_i$ 的几何投影与左/右扰动两种解析雅可比公式并列对照，便于排查 SLAM 求导符号：

![点到平面残差几何与左右扰动解析雅可比对比](../../assets/figures/se3_point_to_plane_jacobian.svg)

!!! tip "本节重点：左右扰动与大旋转求导红线"
    1. 大旋转误差求导必须保留右雅可比逆 $J_r^{-1}(\phi)$，不可简化为向量直接相加。
    2. 同一求解器内求导步与更新步必须严格锁定同一种扰动约定（右扰动 $n_i^T[R,\; -R[p_i]_\times]$ vs 左扰动 $n_i^T[I_3,\; -[Rp_i]_\times]$）。

### 3.5 单位四元数、ZYX 欧拉速率与世界系惯量张量旋转

**为什么会走到这里**：旋转矩阵虽然推导最直观，但占 9 个浮点数；实际代码里，状态估计与全身动力学仿真常用更紧凑的**单位四元数**（4 个数、无奇异），而 Convex MPC 为写进线性 QP 常采用 **ZYX 欧拉角**（3 个数、但有万向节奇异）。同时，机身动力学里需要把常量机体系惯量 $I_B$ 转到世界系。本节把这三样工程常用工具统一收口。

#### 单位四元数表示与误差注入

对接 [浮动基座全身动力学](../../02_运动学与动力学/5.浮动基座与接触动力学/浮动基座全身动力学.md) 与 [ESKF](../../04_感知与状态估计/1.滤波式状态估计/误差状态卡尔曼滤波ESKF.md)：绕单位轴 $\hat u$ 旋转角 $\theta$ 的 Hamilton 单位四元数为 $q = [q_w, q_v^T]^T = [\cos(\theta/2),\; \hat u\sin(\theta/2)]^T$（$\|q\|_2 = 1$），乘法规则 $p \otimes q = [p_w q_w - p_v^T q_v,\; p_w q_v + q_w p_v + p_v \times q_v]^T$，对应旋转矩阵 $R(q) = I_3 + 2q_w[q_v]_\times + 2[q_v]_\times^2$。四元数运动学微分方程与右乘流形更新为：

$$
\begin{aligned}
\dot q &= \frac{1}{2} q \otimes \begin{bmatrix} 0 \\ \omega^B \end{bmatrix}, \\
q^+ &= q \otimes \begin{bmatrix} \cos(\|\delta\theta\|/2) \\ \dfrac{\delta\theta}{\|\delta\theta\|}\sin(\|\delta\theta\|/2) \end{bmatrix}
\end{aligned}
$$

四元数无万向节奇异且仅需 $4$ 个标量存储，是浮动基座状态与 IMU 积分的默认姿态参数化；但因满足 $\|q\|_2 = 1$ 约束，滤波协方差与优化步长仍须在 $3$ 维切空间 $\delta\theta \in \mathbb{R}^3$ 上定义。

#### ZYX 欧拉角导数与万向节奇异

足式控制（如 Convex MPC）常以 ZYX 欧拉角 $\Theta = [\phi, \theta, \psi]^T$（横滚、俯仰、偏航）描述姿态 $R = R_z(\psi)R_y(\theta)R_x(\phi)$。三个欧拉角在世界系中的瞬时转轴依次为 $R_z(\psi)R_y(\theta)e_x$、$R_z(\psi)e_y$ 与 $e_z$，由旋转乘积求导得 $\omega^W = E_W(\Theta)\dot\Theta$。两边左乘 $R_z(\psi)^T$ 并代入 $R_y(\theta)e_x = [\cos\theta, 0, -\sin\theta]^T$：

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

==仅当俯仰角 $\theta$ 很小时（$\cos\theta \approx 1,\;\sin\theta \approx 0$）才能退化为 Convex MPC 的简化式 $\dot\Theta \approx R_z(\psi)^T\omega^W$==；当 $\theta \to \pm 90^\circ$ 时 $1/\cos\theta \to \infty$ 出现万向节奇异。

#### 世界系惯量张量旋转

由转动动能标量不变性 $T_{\mathrm{rot}} = \frac{1}{2}(\omega^B)^T I_B \omega^B = \frac{1}{2}(\omega^W)^T (R I_B R^T) \omega^W$，机体系常量惯量张量 $I_B$ 映射至世界系的变换公式为：

$$
\boxed{I_W = R I_B R^T}
$$

下图将 ZYX 欧拉角在 $\theta \to \pm 90^\circ$ 处的 $1/\cos\theta$ 万向节奇异边界，与惯量椭球随姿态 $R$ 同步旋转的几何关系并列展示：

![ZYX 欧拉角速率万向节奇异与世界系惯量张量旋转](../../assets/figures/euler_gimbal_and_inertia.svg)

!!! tip "本节重点：三种姿态工具的工程分工"
    **单位四元数**用于全局状态存储与 IMU 积分（4 维无奇异，误差在 3 维切空间更新）；**ZYX 欧拉角**仅限小俯仰角下的线性化预测（如 Convex MPC）；**世界系惯量**随姿态按 $I_W = R I_B R^T$ 旋转，切勿直接代常量 $I_B$。

## 4. 数值手算验证

以下四组算例均与 `code/math_foundations/test_math_foundations.py`（`test_so3_se3_and_point_to_plane_jacobian`）同步，定量验证全章核心公式。

### 4.1 算例 A：叉乘矩阵与偏航 90° 惯量张量变换

**步骤 1（反对称矩阵与叉乘）**：取 $a = [1, 0, 0]^T$、$b = [0, 0, 2]^T$，计算 $[a]_\times b = [0, -2, 0]^T = a \times b$。

**步骤 2（偏航 $90^\circ$ 惯量旋转）**：设机体系主轴惯量 $I_B = \operatorname{diag}(1, 2, 3)$，绕世界 $Z$ 轴逆时针转 $\psi = 90^\circ$（$R_z(90^\circ) = \begin{bmatrix} 0 & -1 & 0 \\ 1 & 0 & 0 \\ 0 & 0 & 1 \end{bmatrix}$）：

$$
I_W = R_z(90^\circ) I_B R_z(90^\circ)^T = \begin{bmatrix} 2 & 0 & 0 \\ 0 & 1 & 0 \\ 0 & 0 & 3 \end{bmatrix}
$$

机体前向惯量（$1$）转到了世界 $Y$ 轴，横向惯量（$2$）转到了世界 $X$ 轴。

### 4.2 算例 B：Rodrigues 正交保距与点面右扰动 Jacobian 检验

取扰动矢量 $\delta\theta = [0.08, -0.05, 0.12]^T$（$\|\delta\theta\|_2 \approx 0.1526\,\mathrm{rad}$）：

**步骤 1（正交误差对比）**：完整 Rodrigues 映射 $\operatorname{Exp}([\delta\theta]_\times)$ 满足 $\|R^TR - I_3\|_F = 1.12 \times 10^{-16}$、$\det(R) = 1.0000000000$；一阶截断矩阵 $\tilde R = I_3 + [\delta\theta]_\times$ 的正交误差高达 $\|\tilde R^T\tilde R - I_3\|_F = 0.03295$、行列式膨胀至 $\det(\tilde R) = 1.0233$。

**步骤 2（点面右扰动 Jacobian 对比）**：取姿态 $R = \operatorname{Exp}([\delta\theta]_\times)$、机身点 $p_i = [0.7, -0.3, 0.5]^T$ 与单位法向 $n_i = [1, -2, 2]^T/3$，解析公式 $J_i = n_i^T[R,\; -R[p_i]_\times]$ 给出：

$$
J_i \approx \begin{bmatrix} 0.288561 & -0.649127 & 0.703823 & 0.113416 & -0.348396 & -0.367820 \end{bmatrix}
$$

沿右扰动取步长 $10^{-7}$ 做中心有限差分，与解析解的最大分量误差仅 $9.45 \times 10^{-10}$。

### 4.3 算例 C：大俯仰角下 ZYX 欧拉速率与小角近似偏差

设偏航角 $\psi = 0$、俯仰角 $\theta = 60^\circ$（$\cos\theta = 0.5$，$\sin\theta = \frac{\sqrt{3}}{2}$），世界系角速度仅为绕 $X$ 轴的 $\omega^W = [1, 0, 0]^T\,\mathrm{rad/s}$。精确解给出 $\dot\phi = 1/0.5 = 2.0$、$\dot\theta = 0$、$\dot\psi = \frac{\sqrt{3}}{2}\times 2.0 \approx 1.732\,\mathrm{rad/s}$；而小角近似 $R_z^T\omega^W = [1.0, 0, 0]^T$ 不仅把横滚速率低估了一半，还完全丢失了由俯仰耦合引起的偏航速率。

### 4.4 算例 D：BCH 一阶近似、左右雅可比与伴随矩阵校验

取大转角向量 $\phi = [0.3, -0.4, 0.5]^T$（$\approx 40.5^\circ$）、小扰动 $\delta\phi = [10^{-4}, -2\times 10^{-4}, 1.5\times 10^{-4}]^T$ 及平移 $t = [1.0, -0.5, 2.0]^T$：

**步骤 1（左右雅可比恒等式）**：$\|J_r(\phi) - R_\phi^T J_l(\phi)\|_F = 1.55 \times 10^{-16}$。

**步骤 2（BCH 一阶近似）**：精确复合 $\operatorname{Log}(\operatorname{Exp}([\phi]_\times)\operatorname{Exp}([\delta\phi]_\times))^\vee = [0.3001205, -0.4001953, 0.5001415]^T$，近似式 $\phi + J_r^{-1}(\phi)\delta\phi$ 与其欧氏误差仅 $1.04 \times 10^{-9}$。

**步骤 3（伴随矩阵恒等式）**：任意 6D 旋量 $\xi = [0.2, -0.1, 0.4, 0.1, 0.3, -0.2]^T$ 均满足 $\|\operatorname{Ad}_T \xi - (T\xi^\wedge T^{-1})^\vee\|_2 = 3.22 \times 10^{-17}$。

## 5. 工程落地：场景映射与数值保护

### 5.1 下游机器人模块映射

| 领域模块 | 具体应用场景 | 对应本章工具 |
|---|---|---|
| 激光 / 视觉 SLAM（LIO / VIO） | 组装点到平面残差的高斯牛顿正规方程 | 右扰动 Jacobian $J_i = n_i^T[R,\; -R[p_i]_\times]$ |
| ESKF 误差状态滤波器 | 用 3 维局部姿态误差 $\delta\theta$ 替代 4 维四元数传播协方差 | 切空间扰动与四元数 $\otimes \operatorname{Exp}$ 注入 |
| 因子图 / IMU 预积分 | 对大旋转误差残差求导 | $SO(3)$ 右雅可比逆 $J_r^{-1}(\phi)$ 与 BCH 近似 |
| 刚体多体递归动力学 | 6D 空间速度与力旋量在相邻连杆间变换 | 伴随矩阵 $\operatorname{Ad}_T$（即 Featherstone ${}^B X_A$） |
| 单刚体动力学 / Convex MPC | 世界系角动量方程与简化姿态预测 | $I_W = R I_B R^T$ 与小角近似 $\dot\Theta \approx R_z^T\omega^W$ |

### 5.2 工程李群实现与数值保护速查表

| 实现环节 | 推荐阈值 / 保护策略 | 失效风险与工程说明 |
|---|---|---|
| `Exp` / `J_l` 小角保护 | $\theta < 10^{-6}\,\mathrm{rad}$ 时用泰勒展开（如 $1 - \theta^2/6$、$\frac{1}{2} - \theta^2/24$） | 防止直接计算 $\sin\theta/\theta$ 等出现 `0/0` 奇异 |
| `Log` 边界保护 | 先将 $\frac{\operatorname{tr}(R)-1}{2}$ 截断到 $[-1,1]$；$\theta < 10^{-6}$ 用 $\frac{1}{2}(R-R^T)^\vee$ | 消除浮点微越界引发的 `NaN`；$\theta \to \pi$ 时需从 $R+I_3$ 最大模列提取转轴 |
| 长期积分漂移修正 | 定期对 $R$ 做 SVD 投影 $UV^T$（保 $\det=+1$）或底层改用单位四元数归一化 | 高频 IMU 积分累积浮点舍入误差会缓慢破坏 $R^TR = I_3$ |
| 扰动约定选型 | 机载 IMU / ESKF / LIO 优先右扰动；全局位姿图可统一左扰动 | 严禁在同一求解器内混用左右扰动，切换约定须同步乘以伴随矩阵 $R$ |

## 6. 易混概念与工程红线

!!! warning "三类高频参考系与扰动误区"
    1. **世界系角速度不等于欧拉角导数**：只有当俯仰角很小时才有 $\dot\Theta \approx R_z^T\omega^W$，大角度机动时必须用精确映射 $\dot\Theta = E_W(\Theta)^{-1}\omega^W$（注意 $\cos\theta = 0$ 万向节锁），或直接改用四元数/旋转矩阵。
    2. **点在机身系与雷达系下的 Jacobian 不可直接套用**：公式 $J_i = n_i^T[R_{WB}, -R_{WB}[p_i^B]_\times]$ 的前提是点 $p_i^B$ 已变换到被右扰动的机身系下；若直接使用原始雷达点 $p_i^L$，必须先通过外参 $p_i^B = R_{BL}p_i^L + t_{BL}$ 转换。
    3. **左扰动与右扰动符号不可混用**：右扰动对应 $J_i = n_i^T[R,\; -R[p_i]_\times]$，左扰动则变为 $n_i^T[I_3,\; -[Rp_i]_\times]$；更新步与求导步必须使用同一种约定。

## 7. 自测题

1. 如何利用 $[\hat u]_\times^3 = -[\hat u]_\times$ 与幂级数奇偶次幂拆分，从 $\exp(\theta[\hat u]_\times)$ 推导出 Rodrigues 公式？
2. 为什么一阶近似 $\tilde R = I_3 + [\delta\theta]_\times$ 在步长稍大时会失去保距正交性质？
3. 为什么世界系惯量张量 $I_W$ 不能直接写成常量机体系惯量 $I_B$？
4. 如果把激光雷达扫描点 $p_i^L$ 直接代入右扰动公式 $J_i = n_i^T[R_{WB}, -R_{WB}[p_i]_\times]$，会引入什么错误？
5. 在大旋转误差残差求导中，为什么不能把 $\operatorname{Log}(\operatorname{Exp}(\phi)\operatorname{Exp}(\delta\phi))^\vee$ 简单写成 $\phi + \delta\phi$？
6. $SE(3)$ 伴随矩阵 $\operatorname{Ad}_T$ 与刚体动力学中的 6D 空间力旋量变换是什么关系？

??? info "自测参考解析（点击展开核对）"
    - **第 1 题**：记单位反对称阵 $U = [\hat u]_\times$，由三重叉乘得 $U^2 = \hat u\hat u^T - I_3$ 与 $U^3 = -U$，幂次呈 4 阶循环。将 $e^{\theta U}$ 按奇次幂（提取 $\sin\theta$）与偶次幂（提取 $1-\cos\theta$）分组，即得 $I_3 + \sin\theta\,U + (1-\cos\theta)U^2$。
    - **第 2 题**：计算 $\tilde R^T\tilde R = (I_3 - [\delta\theta]_\times)(I_3 + [\delta\theta]_\times) = I_3 + \theta^2(I_3 - \hat u\hat u^T) \neq I_3$，垂直于转轴的分量会出现 $\|\delta\theta\|^2$ 量级的尺度膨胀，破坏正交保距性。
    - **第 3 题**：由转动动能标量不变性 $T_{\mathrm{rot}} = \frac{1}{2}(\omega^B)^T I_B \omega^B = \frac{1}{2}(\omega^W)^T (R I_B R^T)\omega^W$，随姿态旋转 $I_W = R I_B R^T$ 会交换或耦合主轴惯量（如偏航 $90^\circ$ 互换 $X/Y$ 轴惯量）。
    - **第 4 题**：$R_{WB}$ 右扰动作用在机身系 $B$ 上，力臂必须是机身坐标系下的坐标 $p_i^B = R_{BL}p_i^L + t_{BL}$；直接代入雷达系坐标 $p_i^L$ 会丢失外参旋转与平移力臂，导致旋转 Jacobian 系统性偏错。
    - **第 5 题**：旋转乘法不可交换，BCH 一阶展开给出 $\operatorname{Log}(\operatorname{Exp}(\phi)\operatorname{Exp}(\delta\phi))^\vee \approx \phi + J_r^{-1}(\phi)\delta\phi$；只有 $\|\phi\| \to 0$ 时 $J_r^{-1}(\phi) \approx I_3$ 才能退化为普通相加。
    - **第 6 题**：伴随矩阵 $\operatorname{Ad}_T$ 负责在两坐标系之间变换 6D 运动旋量（Twist）；由虚功标量不变性 $f_B^T v_B = f_A^T v_A$，6D 力旋量（Wrench）的变换矩阵为运动旋量变换矩阵的逆转置 $\operatorname{Ad}_T^{-T}$。
