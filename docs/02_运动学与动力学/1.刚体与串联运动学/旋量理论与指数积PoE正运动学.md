# 旋量理论与指数积 PoE 正运动学

!!! abstract "本章定位"
    - **核心问题与动机**：用几何直觉与李群指数映射替代脆弱的逐连杆 DH 建系——只靠零位位姿 $M$ 与各关节在全局坐标系下的旋量轴 $\mathcal{S}_i$，直接写出正运动学 $T(\theta)$ 与空间/体雅可比 $J_s(\theta), J_b(\theta)$，彻底消除近平行关节轴引起的参数跳变奇异。
    - **前置依赖**：[SO(3)、SE(3) 与李代数局部扰动](../../01_数学基础/3.空间数学与李群李代数/SO3与SE3李代数扰动.md)（Rodrigues 指数映射与伴随矩阵 $\operatorname{Ad}_T$）、[正运动学与 DH 参数](正运动学与DH参数.md)。
    - **下游衔接**：导出的 $J_s(\theta), J_b(\theta)$ 与 `LOCAL_WORLD_ALIGNED` 转换直接对接 [雅可比矩阵 Jacobian](../2.微分运动学与静力学/雅可比矩阵Jacobian.md) 与 [逆运动学与奇异性](逆运动学与奇异性.md)，并对应 Pinocchio / *Modern Robotics* 的现代运动学架构。
    - **配套验证**：`code/kinematics/test_poe.py`（2R 与 UR5e 6-DOF 的 PoE 正运动学与 DH 对齐精度 $<10^{-12}$，Space/Body 雅可比与中心有限差分误差 $<10^{-8}$）。

## 1. 工程困境：为什么工业标定与现代算法库青睐旋量指数积

在上一篇 [正运动学与 DH 参数](正运动学与DH参数.md) 中，我们看到 DH 参数只需 4 个数字就能描述相邻连杆的变换，看似已经足够紧凑。但在机械臂出厂运动学标定（Kinematic Calibration）与现代刚体算法库（如 Pinocchio、KDL、*Modern Robotics*）中，工程师一旦尝试把实测激光跟踪仪数据拟合回 DH 表，往往会撞上一堵几何墙：

> **当两根名义平行的关节轴（例如 UR5e 的肩部与肘部轴 $z_1, z_2$）因加工公差产生哪怕 $0.5^\circ$ 的倾斜时，它们的公法线交点会瞬间沿着轴线飞出数米乃至无穷远，导致偏距参数 $d_i$ 发生剧烈跳变！**

这种并非机构本身奇异、纯粹由局部建系规则制造的**参数表示奇异**，会让标定迭代的雅可比病态甚至发散。此外，DH 约定要求沿着连杆树逐级建立严苛的随体坐标系，改动中间某根连杆的轴线方向，下游所有 DH 表的偏角与扭角都要联动重算；面对带分支的树形拓扑（如四足或人形机器人）时，DH 建系更是寸步难行（见图 1）。

![DH 近平行轴奇异跳变与 PoE 全局旋量参数化对比](../../assets/figures/poe_screw_vs_dh_singularity.svg)

*图 1　DH 近平行轴公法线跳变奇异（左）与 PoE 全局旋量连续参数化（右）的几何对比*

正如我们在 [SO(3)、SE(3) 与李代数局部扰动](../../01_数学基础/3.空间数学与李群李代数/SO3与SE3李代数扰动.md) 中所见，三维刚体位移天然生活在李群 $SE(3)$ 上，而无穷小刚体运动生活在李代数 $\mathfrak{se}(3)$ 上。==**旋量理论与指数积（Product of Exponentials, PoE）**== 的核心洞见极其优雅：**彻底放弃给每根连杆硬凑局部坐标系，转而把机器人固定在某个参考“零位” $M \in SE(3)$，再在唯一的全局基座系 $\{s\}$（或末端体坐标系 $\{b\}$）中记下每个关节的旋转/移动轴线**。哪怕两根轴有微小加工偏斜，它的方向向量与轴上定点坐标也只做毫米级、微弧度级的连续微调，绝不产生公法线跳变。

## 2. 符号与 6D 旋量顺序约定

在展开矩阵指数与伴随推导前，必须先锁死全库跨章节的 6D 旋量上下排列顺序。本章严格沿用第一章李代数篇与下一节 [雅可比矩阵 Jacobian](../2.微分运动学与静力学/雅可比矩阵Jacobian.md) 的**线量在前、角量在后**约定（与 Pinocchio / WBC 一致）：

| 符号 | 维度 / 空间 | 物理意义与约定 | 单位 |
|---|---|---|---|
| $\theta = [\theta_1,\dots,\theta_n]^T$ | $\mathbb{R}^n$ | 关节位移向量（相对零位 $\theta=0$ 的增量） | $\mathrm{rad}$ 或 $\mathrm{m}$ |
| $M = T(0)$ | $SE(3) \subset \mathbb{R}^{4\times 4}$ | 机器人处于零位 $\theta=0$ 时末端系 $\{b\}$ 相对基座系 $\{s\}$ 的位姿 | 混合 |
| $\mathcal{S}_i = [v_i^T,\ \omega_i^T]^T$ | $\mathbb{R}^6$ | 第 $i$ 关节在零位时于**空间系 $\{s\}$** 表达的单位旋量（先线量后角量） | $\mathrm{m}$ 与 $1$ 混合 |
| $\mathcal{B}_i = [v_{b,i}^T,\ \omega_{b,i}^T]^T$ | $\mathbb{R}^6$ | 第 $i$ 关节在零位时于**末端体坐标系 $\{b\}$** 表达的单位旋量 | 混合 |
| $[\mathcal{S}] \in \mathfrak{se}(3)$ | $\mathbb{R}^{4\times 4}$ | 旋量帽算子 $\begin{bmatrix}[\omega]_\times & v \\ 0_{1\times 3} & 0\end{bmatrix}$ | 混合 |
| $\operatorname{Ad}_T$ | $\mathbb{R}^{6\times 6}$ | 线量在前的 $SE(3)$ 伴随矩阵 $\begin{bmatrix}R & [p]_\times R \\ 0 & R\end{bmatrix}$ | 混合 |
| $J_s(\theta),\ J_b(\theta)$ | $\mathbb{R}^{6\times n}$ | 空间雅可比与体雅可比（列向量均为 $[v;\ \omega]$） | 混合 |

!!! tip "与 Modern Robotics 原著及 Featherstone 记号的顺序对照"
    Lynch & Park 的 *Modern Robotics* 与 Featherstone《*Rigid Body Dynamics Algorithms*》采用**角量在前** $\mathcal{S}=[\omega^T,\ v^T]^T$；而本知识库第一章、Pinocchio 与 OCS2 均采用**线量在前** $\mathcal{S}=[v^T,\ \omega^T]^T$。两套约定在物理与代数上完全等价，只需把上下三维分块对调，伴随矩阵的非对角块 $[p]_\times R$ 也随之从右上角移至左下角。阅读外部教材时先确认上下分块顺序，即可零障碍互译。

## 3. 核心推导：Chasles 定理、矩阵指数与 PoE 公式

### 3.1 从单关节物理运动到单位旋量 $\mathcal{S}$

刚体运动学的基本定理——<span class="ekf-key">Chasles 定理</span>指出：**任意三维刚体有限位移，都可以实现为绕空间中某条固定螺旋轴旋转一个角度、并沿该轴平移一段距离的螺旋运动**。对于机器人最常见的单自由度低副（转动副 R 与移动副 P），其无穷小运动退化为两种纯旋量：

- **转动关节（Revolute, $\|\omega\|_2=1$，螺距 $h=0$）**：设在零位 $\theta=0$ 时，第 $i$ 关节转轴的单位方向向量为 $\omega \in \mathbb{R}^3$，轴上任意一点的坐标为 $q_0 \in \mathbb{R}^3$（两者均在当前参考系下表达）。假设关节以单位角速度 $\dot\theta = 1\ \mathrm{rad/s}$ 旋转，刚体上**此刻与坐标系原点 $O$ 重合的物质点**随刚体转动的瞬时线速度为

$$
v = \omega \times (0 - q_0) = -\omega \times q_0 = q_0 \times \omega . \tag{1}
$$

于是转动关节的单位旋量向量为 $\mathcal{S} = [-\omega \times q_0;\ \omega] \in \mathbb{R}^6$。注意 $q_0$ 可以取转轴直线上的**任意一点**：若把 $q_0$ 换为同一直线上的 $q_0 + \alpha \omega$，则 $-\omega \times (q_0 + \alpha\omega) = -\omega \times q_0$，$\mathcal{S}$ 保持严格不变。

- **移动关节（Prismatic, $\omega = 0$，$\|v\|_2=1$）**：纯平动不产生角速度，沿单位方向 $v \in \mathbb{R}^3$ 移动时，单位旋量为 $\mathcal{S} = [v;\ 0_{3\times 1}]$，对应关节变量 $\theta$ 的单位为米（$\mathrm{m}$）。

检验刚体上任意位置点 $p \in \mathbb{R}^3$ 在旋量 $[\mathcal{S}]\dot\theta$ 驱动下的瞬时速度，将其写成齐次坐标 $\tilde p = [p^T, 1]^T$ 并左乘李代数矩阵 $[\mathcal{S}]\dot\theta$：

$$
\begin{aligned}
[\mathcal{S}]\dot\theta\,\tilde p
&= \begin{bmatrix}[\omega]_\times & v \\ 0_{1\times 3} & 0\end{bmatrix}
\begin{bmatrix}p \\ 1\end{bmatrix}\dot\theta \\
&= \begin{bmatrix}(\omega \times p + v)\dot\theta \\ 0\end{bmatrix}.
\end{aligned}
$$

对于转动关节代入 $v = -\omega \times q_0$，上式正是 $\omega\dot\theta \times (p - q_0)$——刚体绕过 $q_0$ 点、方向为 $\omega$ 的轴转动的真实速度场！由此得到常系数线性齐次微分方程 $\dot{\tilde p}(t) = [\mathcal{S}]\dot\theta\,\tilde p(t)$；若关节从 $0$ 匀速转过有限位移 $\theta$，其精确解就是齐次变换矩阵 $T(\theta) = e^{[\mathcal{S}]\theta} T(0)$。

### 3.2 $SE(3)$ 指数映射的闭式推导

直接按泰勒级数展开 $e^{[\mathcal{S}]\theta} = \sum_{k=0}^{\infty} \frac{1}{k!}([\mathcal{S}]\theta)^k$，分两种关节类型逐块写出闭式解：

**情形一：移动关节（$\omega = 0$）**。此时 $[\mathcal{S}] = \begin{bmatrix}0 & v \\ 0 & 0\end{bmatrix}$，显然 $[\mathcal{S}]^2 = 0_{4\times 4}$ 幂零，级数在一次项精确终止：

$$
e^{[\mathcal{S}]\theta}
= I_4 + [\mathcal{S}]\theta
= \begin{bmatrix} I_3 & v\theta \\ 0_{1\times 3} & 1 \end{bmatrix}.
$$

**情形二：转动/螺旋关节（$\|\omega\|_2 = 1$）**。计算 $[\mathcal{S}]^k$ 的左上 $3\times 3$ 块与右上 $3\times 1$ 块：

$$
\begin{aligned}
[\mathcal{S}]^k
&= \begin{bmatrix} [\omega]_\times & v \\ 0 & 0 \end{bmatrix}^k \\
&= \begin{bmatrix} [\omega]_\times^k & [\omega]_\times^{k-1} v \\ 0_{1\times 3} & 0 \end{bmatrix}\ (k \ge 1).
\end{aligned}
$$

左上角级数 $\sum_{k=0}^{\infty}\frac{\theta^k}{k!}[\omega]_\times^k$ 利用第一章已证的 $[\omega]_\times^3 = -[\omega]_\times$（单位轴性质），直接收拢为 **Rodrigues 旋转公式** $R(\theta) = e^{[\omega]_\times \theta} = I_3 + \sin\theta\,[\omega]_\times + (1-\cos\theta)[\omega]_\times^2$。右上角的平移系数矩阵记为 $G(\theta) \in \mathbb{R}^{3\times 3}$，逐项代入幂次化简：

$$
\begin{aligned}
G(\theta)
&= \sum_{k=1}^{\infty} \frac{\theta^k}{k!}[\omega]_\times^{k-1} \\
&= I_3\theta + \frac{\theta^2}{2!}[\omega]_\times + \frac{\theta^3}{3!}[\omega]_\times^2 - \frac{\theta^4}{4!}[\omega]_\times - \frac{\theta^5}{5!}[\omega]_\times^2 + \cdots \\
&= I_3\theta + \left(\frac{\theta^2}{2!} - \frac{\theta^4}{4!} + \cdots\right)[\omega]_\times \\
&\quad + \left(\frac{\theta^3}{3!} - \frac{\theta^5}{5!} + \cdots\right)[\omega]_\times^2 \\
&= I_3\theta + (1 - \cos\theta)[\omega]_\times + (\theta - \sin\theta)[\omega]_\times^2 .
\end{aligned}\tag{2}
$$

对比 [SO(3)、SE(3) 与李代数局部扰动](../../01_数学基础/3.空间数学与李群李代数/SO3与SE3李代数扰动.md) §3.4 可见，$G(\theta)$ 恰好等于 $\theta J_l(\theta\omega)$，即旋转向量 $\phi = \theta\omega$ 对应的 $SO(3)$ 左雅可比乘以 $\theta$！合拼两块即得完整的 <span class="ekf-key">$SE(3)$ 矩阵指数闭式</span>：

$$
\boxed{
\begin{aligned}
e^{[\mathcal{S}]\theta}
&= \begin{bmatrix}
e^{[\omega]_\times \theta} & G(\theta)v \\
0_{1\times 3} & 1
\end{bmatrix}, \\
G(\theta) &= I_3\theta + (1-\cos\theta)[\omega]_\times + (\theta-\sin\theta)[\omega]_\times^2
\end{aligned}
}\tag{3}
$$

### 3.3 空间系与体坐标系指数积正运动学（PoE FK）

现在把 $n$ 个关节串联起来。想象机器人先处于零位 $\theta = 0$，此时末端位姿为 $M = T(0)$。注意不要先动关节 1 再动关节 2——如果先动关节 1，关节 2 的旋量轴本身也会被关节 1 带着转动，空间表达式会随 $\theta_1$ 改变！正确的物理操作顺序是**从末端向基座倒序致动**：

1. 先让末端处于零位 $M$，此时关节 $n$ 仍在零位，其空间旋量轴正是常数 $\mathcal{S}_n$；转动关节 $n$ 角度 $\theta_n$，末端位姿变为 $e^{[\mathcal{S}_n]\theta_n} M$。
2. 此时关节 $n-1$ 仍未被前面任何运动带偏，其空间轴仍是零位时记下的常数 $\mathcal{S}_{n-1}$；转动关节 $n-1$ 角度 $\theta_{n-1}$，相当于对整段下游刚体左乘刚体运动 $e^{[\mathcal{S}_{n-1}]\theta_{n-1}}$。
3. 依此类推直到基座关节 1，由于每次变换均在固定空间系 $\{s\}$ 中施加以左乘，最终末端位姿 $T(\theta) \in SE(3)$ 严格等于

$$
\boxed{
T(\theta) = e^{[\mathcal{S}_1]\theta_1} e^{[\mathcal{S}_2]\theta_2} \cdots e^{[\mathcal{S}_n]\theta_n} M
}\tag{4}
$$

这就是==**空间系指数积正运动学公式（Space-Form PoE）**==。

如果我们不把零位矩阵 $M$ 放在最右侧，而是把每一个指数项通过共轭变换 $M^{-1}(\cdot)M$ 挪到 $M$ 的右侧呢？利用第一章伴随恒等式 $M^{-1}e^{[\mathcal{S}_i]\theta_i}M = e^{[\operatorname{Ad}_{M^{-1}}\mathcal{S}_i]\theta_i}$，并定义零位下在**末端体坐标系 $\{b\}$** 表达的旋量 $\mathcal{B}_i = \operatorname{Ad}_{M^{-1}}\mathcal{S}_i$：

$$
\begin{aligned}
T(\theta)
&= e^{[\mathcal{S}_1]\theta_1} \cdots e^{[\mathcal{S}_n]\theta_n} M \\
&= M \left(M^{-1}e^{[\mathcal{S}_1]\theta_1}M\right) \left(M^{-1}e^{[\mathcal{S}_2]\theta_2}M\right) \cdots \left(M^{-1}e^{[\mathcal{S}_n]\theta_n}M\right) \\
&= M e^{[\mathcal{B}_1]\theta_1} e^{[\mathcal{B}_2]\theta_2} \cdots e^{[\mathcal{B}_n]\theta_n} .
\end{aligned}\tag{5}
$$

式 (5) 称为**体坐标系指数积公式（Body-Form PoE）**。它的物理含义对应于“从基座向末端正序致动”：每一步旋转都在当前随动的末端体坐标系下右乘完成，两种表达在数学上完全等价。

### 3.4 Space Jacobian 与 Body Jacobian 推导

有了式 (4) 和式 (5)，对时间求导就能一气呵成地导出空间雅可比 $J_s(\theta)$ 与体雅可比 $J_b(\theta)$，不必像 DH 法那样先把每级位姿转回中心点再手工写叉乘。

**步骤 1｜推导空间雅可比 $J_s(\theta)$**：空间速度旋量 $V_s = [v_s^T,\ \omega_s^T]^T$ 定义为 $( \dot T T^{-1} )^\vee$。对式 (4) 按乘积法则求导，利用 $\frac{d}{dt}e^{[\mathcal{S}_i]\theta_i} = [\mathcal{S}_i]\dot\theta_i e^{[\mathcal{S}_i]\theta_i} = e^{[\mathcal{S}_i]\theta_i}[\mathcal{S}_i]\dot\theta_i$，记前缀连乘 $E_{1:i-1} = e^{[\mathcal{S}_1]\theta_1}\cdots e^{[\mathcal{S}_{i-1}]\theta_{i-1}}$（约定 $E_{1:0}=I_4$），右乘 $T^{-1} = M^{-1}e^{-[\mathcal{S}_n]\theta_n}\cdots e^{-[\mathcal{S}_1]\theta_1}$ 后，第 $i$ 项右侧的所有因子正好两两消成 $I_4$：

$$
\begin{aligned}
\dot T T^{-1}
&= \sum_{i=1}^{n} E_{1:i-1}\, [\mathcal{S}_i]\dot\theta_i \, e^{[\mathcal{S}_i]\theta_i}\cdots e^{[\mathcal{S}_n]\theta_n} M \cdot M^{-1} e^{-[\mathcal{S}_n]\theta_n}\cdots e^{-[\mathcal{S}_1]\theta_1} \\
&= \sum_{i=1}^{n} \left( E_{1:i-1}\, [\mathcal{S}_i]\, E_{1:i-1}^{-1} \right) \dot\theta_i .
\end{aligned}
$$

由共轭恒等式 $(T[\mathcal{S}]T^{-1})^\vee = \operatorname{Ad}_T \mathcal{S}$，立刻读出 $J_s(\theta)$ 的第 $i$ 列：

$$
\begin{aligned}
J_{s,1}(\theta) &= \mathcal{S}_1, \\
J_{s,i}(\theta) &= \operatorname{Ad}_{E_{1:i-1}}\bigl(\mathcal{S}_i\bigr), \\
E_{1:i-1} &= e^{[\mathcal{S}_1]\theta_1}\cdots e^{[\mathcal{S}_{i-1}]\theta_{i-1}}\ (i = 2,\dots,n).
\end{aligned}\tag{6}
$$

式 (6) 的几何意义极其直观：**第 $i$ 列就是当前构型下第 $i$ 个关节的真实瞬时旋量 $\mathcal{S}_i'(\theta)$**——因为前面 $1,\dots,i-1$ 个关节运动后，把零位轴 $\mathcal{S}_i$ 刚性地搬到了新位置，搬运工具正是伴随矩阵 $\operatorname{Ad}_{E_{1:i-1}}$。

**步骤 2｜推导体雅可比 $J_b(\theta)$ 与双系互换**：体坐标系速度旋量 $V_b = [v_b^T,\ \omega_b^T]^T$ 定义为 $(T^{-1}\dot T)^\vee$。对式 (5) 求导并左乘 $T^{-1}$，记后缀连乘 $F_{i+1:n} = e^{[\mathcal{B}_{i+1}]\theta_{i+1}}\cdots e^{[\mathcal{B}_n]\theta_n}$（约定 $F_{n+1:n}=I_4$），同理中间因子消去，得到

$$
\begin{aligned}
J_{b,n}(\theta) &= \mathcal{B}_n, \\
J_{b,i}(\theta) &= \operatorname{Ad}_{F_{i+1:n}^{-1}}\bigl(\mathcal{B}_i\bigr), \\
F_{i+1:n} &= e^{[\mathcal{B}_{i+1}]\theta_{i+1}}\cdots e^{[\mathcal{B}_n]\theta_n}\ (i = 1,\dots,n-1).
\end{aligned}\tag{7}
$$

由于 $\dot T T^{-1} = T (T^{-1}\dot T) T^{-1}$，两边取 Vee 算子即得两种雅可比之间的精确桥梁（与 [雅可比矩阵 Jacobian](../2.微分运动学与静力学/雅可比矩阵Jacobian.md) 式 (3) 完全一致）：

$$
\begin{aligned}
J_s(\theta) &= \operatorname{Ad}_{T(\theta)}\,J_b(\theta), \\
J_b(\theta) &= \operatorname{Ad}_{T(\theta)^{-1}}\,J_s(\theta) .
\end{aligned}\tag{8}
$$

**步骤 3｜换算到 `LOCAL_WORLD_ALIGNED`（末端点速度雅可比）**：工程控制器（如 WBC 与笛卡尔阻抗）通常需要末端原点 $p_e(\theta)$ 在基座世界方向下的真实线速度 $\dot p_e$ 与角速度 $\omega_s$，即 Pinocchio 的 `LOCAL_WORLD_ALIGNED` 约定。因为 $v_s$ 是**假想与末端刚性固连、此刻经过基座原点 $O_s$ 的点**的速度，所以末端点真实速度满足 $\dot p_e = v_s + \omega_s \times p_e = v_s - [p_e]_\times \omega_s = R(\theta) v_b$，从而

$$
\begin{aligned}
J_{\mathrm{LWA}}(\theta)
&= \begin{bmatrix} I_3 & -[p_e(\theta)]_\times \\ 0 & I_3 \end{bmatrix} J_s(\theta) \\
&= \begin{bmatrix} R(\theta) & 0 \\ 0 & R(\theta) \end{bmatrix} J_b(\theta) .
\end{aligned}\tag{9}
$$

## 4. DH 与 PoE 的工程对比

在实际研发中，DH 与 PoE 并非谁取代谁的零和关系，而是分别服务于不同的工程阶段：

| 对比维度 | 标准 / 改进 DH | 旋量指数积 PoE | URDF / Pinocchio 树模型 |
|---|---|---|---|
| **参考系要求** | 须严格按公法线逐连杆建随体系 | 只需唯一全局基座系 $\{s\}$ 与末端零位 $M$ | 每个关节显式给出相对父连杆的 6-DOF `origin` |
| **每关节参数量** | $4$ 个（$\theta, d, a, \alpha$） | $6$ 个（归一化旋量 $\mathcal{S}_i$ 受 $\|\omega\|=1,\omega\cdot v=0$ 2 约束，实质仍为 4 自由度） | $6$ 个（`xyz + rpy`）+ 关节轴 |
| **近平行轴微偏鲁棒性** | **极脆弱**：公法线交点跳变导致 $d_i$ 不连续 | **完全平滑**：轴方向与定点均连续变化 | **平滑**：直接改 `rpy` 即可 |
| **树形分支支持** | 不自然，需另设偏置 | 支持每条末端链路独立写一条 PoE 连乘 | 原生支持任意多分支运动学树 |
| **经典适用场景** | 工业机械臂手册参数对照、球腕解析 IK | 运动学标定（Calibration）、李群优化、现代控制教材 | 全身动力学（RNEA / CRBA / ABA）、MuJoCo 仿真对齐 |

## 5. 数值算例与有限差分验证

以下两组算例的所有数值均由 `code/kinematics/test_poe.py` 双精度验证，并与前一篇 [正运动学与 DH 参数](正运动学与DH参数.md) 的 2R / UR5e 结果逐位对齐。

### 5.1 算例 A：平面 2R 的 PoE 正运动学与三种雅可比对齐

考虑连杆长 $L_1 = 0.5\ \mathrm{m}$、$L_2 = 0.4\ \mathrm{m}$ 的平面 2R 机械臂。令零位 $\theta = [0, 0]^T$ 为两杆沿 $+X$ 轴完全水平伸直，则末端零位位姿与各转轴点坐标为：

$$
\begin{aligned}
M &= \begin{bmatrix} 1 & 0 & 0 & 0.9 \\ 0 & 1 & 0 & 0 \\ 0 & 0 & 1 & 0 \\ 0 & 0 & 0 & 1 \end{bmatrix}, \\
\omega_1 &= \omega_2 = [0, 0, 1]^T, \\
q_{0,1} &= [0, 0, 0]^T, \quad q_{0,2} = [0.5, 0, 0]^T.
\end{aligned}
$$

由式 (1) 计算零位空间旋量 $v_i = -\omega_i \times q_{0,i}$，并用 $\mathcal{B}_i = \operatorname{Ad}_{M^{-1}}\mathcal{S}_i$ 换算体旋量（注意到 $M^{-1}$ 只把原点沿 $-X$ 平移 $0.9\ \mathrm{m}$）：

$$
\begin{aligned}
\mathcal{S}_1 &= [0,\ 0,\ 0,\ 0,\ 0,\ 1]^T, &
\mathcal{S}_2 &= [0,\ -0.5,\ 0,\ 0,\ 0,\ 1]^T, \\
\mathcal{B}_1 &= [0,\ 0.9,\ 0,\ 0,\ 0,\ 1]^T, &
\mathcal{B}_2 &= [0,\ 0.4,\ 0,\ 0,\ 0,\ 1]^T.
\end{aligned}
$$

现求 $\theta = [90^\circ,\ -90^\circ]^T = [\pi/2,\ -\pi/2]^T$ 时的末端位姿。先按式 (3) 分别算两项矩阵指数（此处 $G(\pm\pi/2)$ 作用在 $v_1=0$ 与 $v_2=[0,-0.5,0]^T$ 上）：

$$
\begin{aligned}
e^{[\mathcal{S}_1]\frac{\pi}{2}} &= \begin{bmatrix} 0 & -1 & 0 & 0 \\ 1 & 0 & 0 & 0 \\ 0 & 0 & 1 & 0 \\ 0 & 0 & 0 & 1 \end{bmatrix}, \\
e^{[\mathcal{S}_2]\left(-\frac{\pi}{2}\right)} &= \begin{bmatrix} 0 & 1 & 0 & 0.5 \\ -1 & 0 & 0 & 0.5 \\ 0 & 0 & 1 & 0 \\ 0 & 0 & 0 & 1 \end{bmatrix}.
\end{aligned}
$$

由式 (4) 连乘：

$$
T(\theta) = e^{[\mathcal{S}_1]\frac{\pi}{2}} e^{[\mathcal{S}_2]\left(-\frac{\pi}{2}\right)} M
= \begin{bmatrix} 1 & 0 & 0 & 0.4 \\ 0 & 1 & 0 & 0.5 \\ 0 & 0 & 1 & 0 \\ 0 & 0 & 0 & 1 \end{bmatrix}.
$$

结果 $p_e = [0.4, 0.5, 0]^T\ \mathrm{m}$、$R_e = I_3$ 与 DH 递推完全一致！

![2R 算例零位 M 与变形构型下的 Space 与 Body 旋量几何](../../assets/figures/poe_2r_space_vs_body_twist.svg)

*图 2　2R 算例在零位（左）与构型 $q=[90^\circ,-90^\circ]$（右）下，空间旋量与末端真实速度的几何对照*

接着按式 (6)–式 (9) 算三种雅可比并直观看清 $v_s$ 与 $\dot p_e$ 的差别：

- **空间雅可比 $J_s(\theta)$**：第 1 列仍为 $\mathcal{S}_1$；第 2 列用 $e^{[\mathcal{S}_1]\frac{\pi}{2}}$ 伴随搬运 $\mathcal{S}_2$（把旋转轴位置搬到 $[0, 0.5, 0]^T$），得 $J_{s,2} = [0.5, 0, 0, 0, 0, 1]^T$。其线量 $0.5\ \mathrm{m/s}$ 沿 $+X$ 方向，正是图 2 右侧基座原点处紫箭头的速度。
- **体雅可比 $J_b(\theta)$**：第 2 列为 $\mathcal{B}_2$；第 1 列用 $e^{-[\mathcal{B}_2]\left(-\frac{\pi}{2}\right)} = e^{[\mathcal{B}_2]\frac{\pi}{2}}$ 伴随搬运 $\mathcal{B}_1$，得 $J_{b,1} = [-0.5, 0.4, 0, 0, 0, 1]^T$。
- **末端点速度雅可比 $J_{\mathrm{LWA}}$**：由于本构型恰好 $R(\theta) = I_3$，由式 (9) 直接给出 $J_{\mathrm{LWA},v} = R(\theta) J_{b,v} = \begin{bmatrix}-0.5 & 0 \\ 0.4 & 0.4 \\ 0 & 0\end{bmatrix}$，其前两行与直接对 $x, y$ 求偏导的平面位置雅可比 $J_p$ 逐项相等；验证式 (8) $J_s = \operatorname{Ad}_{T} J_b$ 残差 $< 10^{-12}$。

### 5.2 算例 B：UR5e 六自由度 PoE 建模与随机校验

在 [正运动学与 DH 参数](正运动学与DH参数.md) §4.2 中，我们已知 UR5e 名义零位 $q=0$ 时法兰位姿为 $p_6 = [-0.8172,\ -0.2329,\ 0.0628]^T\ \mathrm{m}$、$R_6 = R_x(90^\circ)$。用 PoE 建模时，无需推导任何中间连杆的 DH 矩阵，只需从零位几何读出各轴方向 $\omega_i$ 与轴上原点 $q_{0,i}$（其中 $d_1=0.1625$、$a_2=-0.425$、$a_3=-0.3922$、$d_4=0.1333$、$d_5=0.0997$、$d_6=0.0996$，单位 $\mathrm{m}$）：

| 关节 $i$ | 转轴方向 $\omega_i$ | 轴上一点 $q_{0,i}$ ($\mathrm{m}$) | 单位空间旋量 $\mathcal{S}_i^T = [(-\omega_i\times q_{0,i})^T,\ \omega_i^T]$ |
|---|---|---|---|
| 1 | $[0, 0, 1]^T$ | $[0,\ 0,\ 0]^T$ | $[0,\ 0,\ 0,\ 0,\ 0,\ 1]$ |
| 2 | $[0, -1, 0]^T$ | $[0,\ 0,\ 0.1625]^T$ | $[0.1625,\ 0,\ 0,\ 0,\ -1,\ 0]$ |
| 3 | $[0, -1, 0]^T$ | $[-0.425,\ 0,\ 0.1625]^T$ | $[0.1625,\ 0,\ 0.425,\ 0,\ -1,\ 0]$ |
| 4 | $[0, -1, 0]^T$ | $[-0.8172,\ 0,\ 0.1625]^T$ | $[0.1625,\ 0,\ 0.8172,\ 0,\ -1,\ 0]$ |
| 5 | $[0, 0, -1]^T$ | $[-0.8172,\ -0.1333,\ 0.1625]^T$ | $[0.1333,\ -0.8172,\ 0,\ 0,\ 0,\ -1]$ |
| 6 | $[0, -1, 0]^T$ | $[-0.8172,\ -0.1333,\ 0.0628]^T$ | $[0.0628,\ 0,\ 0.8172,\ 0,\ -1,\ 0]$ |

在 `code/kinematics/test_poe.py` 中对 20 组随机关节角 $q \in [-\pi, \pi]^6$ 执行交叉验证：
1. Space PoE 与 Body PoE 计算的 $T(q)$ 与标准 DH 连乘结果的 Frobenius 范数误差均 $< 10^{-12}$；
2. 利用 $SE(3)$ 对数映射的中心有限差分 $\frac{1}{2\varepsilon}\operatorname{Log}\bigl(T(q+\varepsilon e_i)T(q-\varepsilon e_i)^{-1}\bigr)^\vee$ 与 $\frac{1}{2\varepsilon}\operatorname{Log}\bigl(T(q-\varepsilon e_i)^{-1}T(q+\varepsilon e_i)\bigr)^\vee$（$\varepsilon = 10^{-6}$）逐列核验 $J_s(q)$ 与 $J_b(q)$，最大元素误差 $< 10^{-8}$。

## 6. 易混概念与工程红线

!!! warning "旋量与 PoE 实现中的四条常见误区"
    1. **左右乘顺序颠倒**：空间旋量 $\mathcal{S}_i$ 必须从右向左叠乘（$e^{[\mathcal{S}_1]\theta_1}\cdots e^{[\mathcal{S}_n]\theta_n} M$）；体旋量 $\mathcal{B}_i$ 必须跟在 $M$ 右侧从左向右叠乘（$M e^{[\mathcal{B}_1]\theta_1}\cdots e^{[\mathcal{B}_n]\theta_n}$）。把 $\mathcal{S}_i$ 当作随体系去右乘会导致除第 1 轴外全部错位。
    2. **混用线量在前与角量在前**：在 $J_s = \operatorname{Ad}_{T} J_b$ 中，若旋量按 $[v;\ \omega]$ 排列则右上块为 $[p]_\times R$；若参考 *Modern Robotics* 按 $[\omega;\ v]$ 排列则非对角块 $[p]_\times R$ 必须移到左下角。
    3. **把 $v_s$ 直接当成末端线速度 $\dot p_e$**：$v_s$ 度量的是刚体上经过基座原点的虚拟点速度；实际末端点线速度必须通过式 (9) 换算为 $\dot p_e = v_s - [p_e]_\times \omega_s = R v_b$。
    4. **标定优化时未保证旋量单位规范性**：若在参数标定中直接把 $\mathcal{S}_i \in \mathbb{R}^6$ 当作无约束 6 维向量拟合，可能会违背 $\|\omega_i\|_2 = 1$ 与 $\omega_i^T v_i = 0$（纯转动副条件），导致标定出虚拟螺距；应在 $SE(3)$ 伴随扰动或轴-点约束流形上更新旋量。

## 7. 自测题

1. 为什么转动关节单位旋量中取轴上任意一点 $q_0$ 计算 $v = -\omega \times q_0$ 结果完全唯一？若改为计算空间速度在末端点处的值会怎样？
2. 证明体雅可比第 $i$ 列的伴随公式（式 (7)）为什么出现负号指数 $e^{-[\mathcal{B}_n]\theta_n}\cdots e^{-[\mathcal{B}_{i+1}]\theta_{i+1}}$，而空间雅可比第 $i$ 列（式 (6)）没有负号？
3. 在算例 A 中，$q=[90^\circ, -90^\circ]^T$ 时空间雅可比第 2 列的线速度为什么是 $[0.5, 0, 0]^T$，而实际末端点的 $x$ 方向速度却是 $0$？
4. 如果某台 6 轴机械臂的关节 2 与关节 3 在加工时出现了 $0.3^\circ$ 的不平行度，为什么用 PoE 标定比用标准 DH 标定更稳定？

??? example "参考解析"
    - **第 1 题**：设轴上另一点为 $q_0' = q_0 + \alpha\omega$，则 $-\omega\times q_0' = -\omega\times q_0 - \alpha(\omega\times\omega) = -\omega\times q_0$，与 $\alpha$ 无关。若改用末端点，则得到体坐标系或 `LOCAL_WORLD_ALIGNED` 表示，随末端移动而不再是固定空间表达。
    - **第 2 题**：在 $T^{-1}\dot T$ 中，第 $i$ 项左乘 $T^{-1} = F_{i+1:n}^{-1} e^{-[\mathcal{B}_i]\theta_i} \cdots M^{-1}$，其左侧保留的是下游逆变换 $F_{i+1:n}^{-1} = e^{-[\mathcal{B}_n]\theta_n}\cdots e^{-[\mathcal{B}_{i+1}]\theta_{i+1}}$，故伴随变换中自然带有负号，代表把下游关节 $i$ 的轴向逆推回末端当前随体系。
    - **第 3 题**：空间雅可比 $v_s$ 衡量的是**假想固连在末端上且此刻经过基座原点 $(0,0,0)$ 的点**的速度：关节 2 位于 $(0,0.5,0)$ 绕 $+z$ 正转时，原点被向右（$+x$）扫过，速度 $+0.5\ \mathrm{m/s}$；而实际末端在 $(0.4, 0.5, 0)$，位于关节 2 正右方，绕 $+z$ 转动时瞬时速度纯向上 $[0, 0.4, 0]^T$，由 $\dot p_e = v_s - [p_e]_\times \omega_s = [0.5,0,0]^T - [0.5,-0.4,0]^T = [0, 0.4, 0]^T$ 精确给出。
    - **第 4 题**：标准 DH 强行在 $z_1, z_2$ 之间找公法线交点，$0.3^\circ$ 的倾斜会让交点沿轴向跳出数十米，导致 $d_i$ 剧烈突变、优化 Jacobian 病态；PoE 直接在全局坐标系中表征转轴方向 $\omega_i$ 与轴上参考点 $q_{0,i}$，微偏只引起旋量参数的微扰，映射光滑可微。

## 8. 参考资料

- Lynch, K. M., Park, F. C. *Modern Robotics: Mechanics, Planning, and Control*. Cambridge University Press, 2017.（Ch. 3–5 旋量理论、指数积正运动学与空间/体雅可比；注意原著采用 $[\omega;\ v]$ 排列）
- Murray, R. M., Li, Z., Sastry, S. S. *A Mathematical Introduction to Robotic Manipulation*. CRC Press, 1994.（PoE 公式与李群微分几何基础）
- Park, F. C., Okamura, K. "Kinematic calibration and the product of exponentials formula." *Advances in Robot Kinematics*, 1994.（PoE 消除 DH 参数奇异用于运动学标定的经典论文）
