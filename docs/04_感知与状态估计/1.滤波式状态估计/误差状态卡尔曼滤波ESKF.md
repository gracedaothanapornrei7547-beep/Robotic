# 误差状态卡尔曼滤波（ESKF）：名义轨迹与局部切空间误差估计

!!! abstract "本章定位"
    - **核心问题**：三维单位四元数用 4 个参数编码 3 个旋转自由度，直接做欧氏加法更新既会把状态拉离单位球面、又会令 $4\times 4$ 协方差矩阵奇异——如何把大角度非线性积分与局部误差统计彻底解耦？
    - **输入 / 输出**：高频 IMU 比力/角速度与外部低频测量（GNSS / 视觉 / 激光） $\to$ 16 分量流形名义状态、15 维局部切空间误差协方差 $P$ 及注入重置后的精确位姿。
    - **前置依赖**：[扩展卡尔曼滤波（EKF）](扩展卡尔曼滤波EKF.md)、[SO(3)/SE(3) 与李代数扰动](../../01_数学基础/3.空间数学与李群李代数/SO3与SE3李代数扰动.md)。
    - **后续与验证**：下游支撑 [FAST-LIO2、LIO-SAM 与 VINS-Mono 架构](../4.传感器与LIO_VIO工程/FAST_LIO2与LIO_SAM与VINS_Mono架构.md) 中的迭代 ESKF（IEKF）；数值验算见 `code/estimation/test_state_estimation.py`（`test_eskf_error_dynamics_and_injection` 与 `test_eskf_chain_rule_quaternion_jacobian`）。

上一篇 `DM_IMU_EKF` 的源码诊断把“直接对四元数跑标准 EKF”的几何矛盾暴露无遗：单位四元数 $q \in S^3 \subset \mathbb{R}^4$ 死死锁在三维单位球面上，4 个分量里藏着 1 个冗余自由度。只要执行标准 EKF 的加法更新 $\hat q = \hat q^- + K y$，状态立刻被拉出球面破坏单位模长；而强行把 $q$ 归一化后，原有的 $4\times 4$ 协方差矩阵要么因模长约束而奇异退化，要么与归一化后的真实方向误差彻底失配。

误差状态卡尔曼滤波（Error-State Kalman Filter, ESKF）的破解之道是一场漂亮的分工：**让大角度、高动态的非线性刚体运动留在 16 分量名义状态轨上执行严格保模长的 $SO(3)$ 乘法积分，而把所有的线性化、协方差传播和卡尔曼更新搬进永远紧贴原点的 15 维平坦切空间里**。

---

## 1. 16/15 维双轨解耦架构与右乘真值分解

ESKF 将真实物理状态拆分为两条分工明确、并行推进的轨道（图 1）：

1. **名义状态轨（16 分量）**：$\bar x = [\bar p,\; \bar v,\; \bar q,\; \bar b_a,\; \bar b_g]$（世界系位置 3 + 速度 3 + 单位四元数 4 + 加速度计零偏 3 + 陀螺零偏 3），专职承担高频 IMU 非线性积分与群乘法推进，**不维护协方差**。
2. **误差状态轨（15 维）**：$\delta x = [\delta p,\; \delta v,\; \delta\theta,\; \delta b_a,\; \delta b_g]^T \in \mathbb{R}^{15}$，用最小维的 3 维局部旋转微扰 $\delta\theta \in \mathbb{R}^3$ 替代 4 分量四元数差值，专职承载满秩 $15\times 15$ 协方差 $P$、线性误差传播与外部量测更新。

![ESKF 16/15 维双轨解耦架构图](../../assets/figures/eskf_16_15_dual_track.svg)

*图 1　ESKF 双轨解耦架构：上轨 16 分量名义状态负责精确 $SO(3)$ 积分，下轨 15 维切空间误差承载满秩协方差；外部观测到达时经由估误差、流形注入与切空间重置三步耦合闭合。*

全篇严格绑定**右乘误差约定**（$\boxplus$ 流形复合）：真实姿态由名义姿态右乘局部切空间微扰生成（等价于 $R_{\mathrm{true}} = R(\bar q)\operatorname{Exp}(\delta\theta) \approx R(\bar q)(I + [\delta\theta]_\times)$）：

$$
\begin{aligned}
p_{\mathrm{true}} &= \bar p + \delta p, &
v_{\mathrm{true}} &= \bar v + \delta v,\\
q_{\mathrm{true}} &= \bar q \otimes \delta q(\delta\theta), &
b_{a,\mathrm{true}} &= \bar b_a + \delta b_a, &
b_{g,\mathrm{true}} &= \bar b_g + \delta b_g
\end{aligned} \tag{1}
$$

式 (1) 是贯穿整套算法的接口契约：下文误差矩阵 $A$ 的正负号、链式映射 $Q_{\delta\theta}$ 以及重置雅可比 $\Gamma$ 全部由右乘约定唯一决定，切忌与左乘公式混抄。注意这里的误差方向是“真值减名义”（$\delta p = p_{\mathrm{true}} - \bar p$）。

在采样周期 $\Delta t$ 内，名义状态直接扣除当前名义零偏（$\hat a = a_m - \bar b_a,\; \hat\omega = \omega_m - \bar b_g$）按刚体运动学积分推进：

$$
\begin{aligned}
\bar p^- &= \bar p + \bar v\Delta t + \tfrac{1}{2}\big(R(\bar q)\hat a + g^w\big)\Delta t^2 \\
\bar v^- &= \bar v + \big(R(\bar q)\hat a + g^w\big)\Delta t \\
\bar q^- &= \bar q \otimes \operatorname{Exp}_q(\hat\omega\Delta t) \\
\bar b_a^- &= \bar b_a, \qquad \bar b_g^- = \bar b_g
\end{aligned} \tag{2}
$$

---

## 2. 15 维连续与离散误差动力学推导 {: .derivation-heading }

随着名义轨向前积分，IMU 白噪声 $(n_a, n_\omega)$ 与零偏随机游走 $(n_{b_a}, n_{b_g})$ 会驱使名义状态逐渐偏离真值。记真实动力满足 $\dot p_{\mathrm{true}} = v_{\mathrm{true}}$、$\dot v_{\mathrm{true}} = R_{\mathrm{true}}(a_m - b_{a,\mathrm{true}} - n_a) + g^w$、$\dot R_{\mathrm{true}} = R_{\mathrm{true}}[\omega_m - b_{g,\mathrm{true}} - n_\omega]_\times$。在一阶小扰动与舍去二阶微小乘积的前提下，各状态块呈现清晰的物理耦合机理：

- **位置误差**：速度误差直接积分生成位置误差，$\dot{\delta p} = \delta v$。
- **速度误差**：将 $R_{\mathrm{true}} \approx R(\bar q)(I + [\delta\theta]_\times)$ 与名义加速度作差时，重力向量 $g^w$ 精确抵消；姿态微扰把比力 $\hat a$ 通过叉乘反对称项耦合进来，给出 $\dot{\delta v} = -R(\bar q)[\hat a]_\times\delta\theta - R(\bar q)\delta b_a - R(\bar q)n_a$。
- **姿态误差**：名义系与真实系共同高速旋转时，局部切空间微扰随旋转框架做共轭演进，经 $SO(3)$ 李括号化简得 $\dot{\delta\theta} = -[\hat\omega]_\times\delta\theta - \delta b_g - n_\omega$。
- **零偏误差**：加计与陀螺零偏均由高斯白噪声随机游走驱动，$\dot{\delta b}_a = n_{b_a}$、$\dot{\delta b}_g = n_{b_g}$。

将五块导数组装为连续误差状态方程 $\dot{\delta x} = A\delta x + L w$（$w = [n_a, n_\omega, n_{b_a}, n_{b_g}]^T \in \mathbb{R}^{12}$，图 2）：

$$
\begin{aligned}
A &= \begin{bmatrix}
0 & I & 0 & 0 & 0 \\
0 & 0 & -R(\bar q)[\hat a]_\times & -R(\bar q) & 0 \\
0 & 0 & -[\hat\omega]_\times & 0 & -I \\
0 & 0 & 0 & 0 & 0 \\
0 & 0 & 0 & 0 & 0
\end{bmatrix}, \\
L &= \begin{bmatrix}
0 & 0 & 0 & 0 \\
-R(\bar q) & 0 & 0 & 0 \\
0 & -I & 0 & 0 \\
0 & 0 & I & 0 \\
0 & 0 & 0 & I
\end{bmatrix}
\end{aligned}
\tag{3}
$$

??? derivation "完整推导：15 维连续误差动力学矩阵 (A, L) 逐块一阶线性化"
    **步骤 1｜位置误差导数**：

    由式 (1) 两端对时间求导，直接代入真值与名义位置运动学即得：

    $$
    \dot{\delta p} = \dot p_{\mathrm{true}} - \dot{\bar p} = v_{\mathrm{true}} - \bar v = \delta v
    $$

    **步骤 2｜速度误差导数（重力精确消去与比力叉乘耦合）**：

    将 $R_{\mathrm{true}} = R(\bar q)\operatorname{Exp}(\delta\theta) \approx R(\bar q)(I_3 + [\delta\theta]_\times)$ 与 $a_m - b_{a,\mathrm{true}} - n_a = \hat a - \delta b_a - n_a$ 代入真实速度导数并展开乘积：

    $$
    \begin{aligned}
    \dot v_{\mathrm{true}}
    &\approx R(\bar q)\big(I_3 + [\delta\theta]_\times\big)(\hat a - \delta b_a - n_a) + g^w \\
    &= R(\bar q)\hat a + g^w + R(\bar q)[\delta\theta]_\times \hat a - R(\bar q)\delta b_a \\
    &\quad - R(\bar q)n_a - R(\bar q)[\delta\theta]_\times(\delta b_a + n_a)
    \end{aligned}
    $$

    舍去二阶微小乘积 $R(\bar q)[\delta\theta]_\times(\delta b_a + n_a)$，利用叉乘反交换律 $[\delta\theta]_\times \hat a = -[\hat a]_\times\delta\theta$，并减去名义速度导数 $\dot{\bar v} = R(\bar q)\hat a + g^w$（世界系重力向量精确抵消）：

    $$
    \dot{\delta v} = \dot v_{\mathrm{true}} - \dot{\bar v} = -R(\bar q)[\hat a]_\times\delta\theta - R(\bar q)\delta b_a - R(\bar q)n_a
    $$

    **步骤 3｜姿态误差导数与李括号恒等式**：

    对一阶旋转分解 $R_{\mathrm{true}} = R(\bar q)(I_3 + [\delta\theta]_\times)$ 两端求时间导数，左侧用乘积法则，右侧代入刚体角速度运动学 $\dot R_{\mathrm{true}} = R_{\mathrm{true}}[\hat\omega - \delta b_g - n_\omega]_\times$：

    $$
    \begin{aligned}
    \dot R(\bar q)(I_3 + [\delta\theta]_\times) + R(\bar q)[\dot{\delta\theta}]_\times
    &= R(\bar q)(I_3 + [\delta\theta]_\times)[\hat\omega - \delta b_g - n_\omega]_\times
    \end{aligned}
    $$

    两端左乘 $R(\bar q)^T$ 并代入名义旋转导数 $R(\bar q)^T\dot R(\bar q) = [\hat\omega]_\times$，展开右端后舍去二阶小量 $[\delta\theta]_\times[\delta b_g + n_\omega]_\times$：

    $$
    \begin{aligned}
    [\hat\omega]_\times + [\hat\omega]_\times[\delta\theta]_\times + [\dot{\delta\theta}]_\times
    &\approx [\hat\omega]_\times + [\delta\theta]_\times[\hat\omega]_\times - [\delta b_g + n_\omega]_\times \\
    \Longrightarrow\ [\dot{\delta\theta}]_\times
    &= \big([\delta\theta]_\times[\hat\omega]_\times - [\hat\omega]_\times[\delta\theta]_\times\big) - [\delta b_g + n_\omega]_\times
    \end{aligned}
    $$

    利用三重向量积公式 $[a]_\times [b]_\times = b a^T - (a^T b) I_3$ 校验 $SO(3)$ 李括号：

    $$
    \begin{aligned}
    [a]_\times[b]_\times - [b]_\times[a]_\times
    &= (b a^T - a b^T) = [a\times b]_\times
    \end{aligned}
    $$

    令 $a = \delta\theta, b = \hat\omega$，前两项严格合并为 $[\delta\theta\times\hat\omega]_\times = [-[\hat\omega]_\times\delta\theta]_\times$。由 $[\cdot]_\times$ 算子的双射线性性去掉反对称括号，即得：

    $$
    \dot{\delta\theta} = -[\hat\omega]_\times\delta\theta - \delta b_g - n_\omega
    $$

    **步骤 4｜零偏随机游走导数**：

    名义零偏在预测阶段保持常值（$\dot{\bar b}_a = 0, \dot{\bar b}_g = 0$），真实零偏由维纳随机游走 $\dot b_{a,\mathrm{true}} = n_{b_a},\; \dot b_{g,\mathrm{true}} = n_{b_g}$ 驱动，作差直接得 $\dot{\delta b}_a = n_{b_a}$、$\dot{\delta b}_g = n_{b_g}$。

    **步骤 5｜组装 15×15 矩阵 A 与 15×12 矩阵 L**：

    按 $\delta x = [\delta p^T, \delta v^T, \delta\theta^T, \delta b_a^T, \delta b_g^T]^T$ 与 $w = [n_a^T, n_\omega^T, n_{b_a}^T, n_{b_g}^T]^T$ 的列序将步骤 1–4 系数矩阵逐块填入，即得式 (3)（该一阶线性化导数已在 `test_eskf_error_dynamics_and_injection` 中通过极短步长 $\Delta t = 10^{-7}\,\mathrm{s}$ 非线性演化验证）。

![15 维误差动力学矩阵耦合结构图](../../assets/figures/eskf_error_coupling.svg)

*图 2　误差动力学分块耦合结构：比力旋至世界系后把姿态误差 $\delta\theta$ 与加计零偏 $\delta b_a$ 耦合进速度误差导数，而陀螺零偏 $\delta b_g$ 直接污染姿态误差导数。*

由于 $R(\bar q), \hat a, \hat\omega$ 随每拍 IMU 实时变化，矩阵 $A$ 必须每拍在线重算并离散化推进协方差（$N_c$ 为连续白噪声功率谱密度阵）：

$$
\begin{aligned}
F &= e^{A\Delta t} = I_{15} + A\Delta t + \frac{1}{2}A^2\Delta t^2 + \cdots, \\
Q_d &= \int_0^{\Delta t} e^{A\tau} L N_c L^T e^{A^T\tau}\,d\tau \approx L N_c L^T\Delta t, \\
P^- &= F P F^T + Q_d
\end{aligned} \tag{4}
$$

以 $\Delta t = 0.01\,\mathrm{s}, |\hat a| = 9.81\,\mathrm{m/s^2}$ 定量衡量耦合强度：$0.01\,\mathrm{rad}$ 姿态误差在一拍内产生的速度误差耦合为 $|\hat a|\Delta t \cdot 0.01 \approx 9.81\times 10^{-4}\,\mathrm{m/s}$，位置二阶耦合仅为 $4.9\times 10^{-6}\,\mathrm{m}$——这定量解释了为什么 $200\text{--}1000\,\mathrm{Hz}$ 高频实现常用一阶截断 $F \approx I_{15} + A\Delta t$。

---

## 3. 量测更新、链式雅可比与指数流形注入 {: .derivation-heading }

### 3.1 零均值先验化简与 16 $\to$ 15 链式雅可比

在量测更新阶段，因为名义轨 $\bar x^-$ 已经吸纳了全部均值演进，所以先验误差期望严格为零（$\widehat{\delta x}^- = 0$）。一旦外部观测 $z = h(\bar x^- \boxplus \delta x) + n$ 抵达，创新 $y = z - h(\bar x^-)$ 的更新直接化简为：

$$
\begin{aligned}
S &= H_\delta P^- H_\delta^T + R, \\
K &= P^- H_\delta^T S^{-1}, \\
\widehat{\delta x} &= K y
\end{aligned} \tag{5}
$$

许多传感器的观测模型天然对 16 分量名义状态求偏导（记作 $H_x \in \mathbb{R}^{m\times 16}$）。利用复合函数链式法则（图 3），只需右乘一块流形扰动映射矩阵 $X_{\delta x} \in \mathbb{R}^{16\times 15}$ 即可无缝转换至 15 维切空间雅可比：

$$
H_\delta = \left.\frac{\partial h(\bar x\boxplus \delta x)}{\partial \delta x}\right|_{\delta x=0}
= \underbrace{\left.\frac{\partial h(x)}{\partial x}\right|_{x=\bar x^-}}_{H_x \in \mathbb{R}^{m\times 16}}
\cdot
\underbrace{\left.\frac{\partial (\bar x\boxplus \delta x)}{\partial \delta x}\right|_{\delta x=0}}_{X_{\delta x} \in \mathbb{R}^{16\times 15}} \tag{6}
$$

![16 分量到 15 维切空间链式雅可比维度关系](../../assets/figures/eskf_chain_jacobian.svg)

*图 3　链式雅可比映射关系：传感器模型对 16 分量状态求导（$H_x$）后，右乘流形扰动映射阵 $X_{\delta x}$ 将四元数 4 列压缩为 3 维姿态切空间列。*

其中 $X_{\delta x} = \operatorname{diag}(I_3, I_3, Q_{\delta\theta}, I_3, I_3)$。按式 (1) 右乘一阶展开 $\bar q \otimes [1,\; \delta\theta^T/2]^T$（记 $\bar q = [w, x, y, z]^T$），对 $\delta\theta$ 求偏导即得 `test_eskf_chain_rule_quaternion_jacobian` 有限差分验证过的 $4\times 3$ 姿态转换块（左乘矩阵分块与 BCH 重置导出见 §4 折叠推导）：

$$
Q_{\delta\theta} = \frac{1}{2}\begin{bmatrix}
-x & -y & -z \\
w & -z & y \\
z & w & -x \\
-y & x & w
\end{bmatrix}
$$

以 GNSS 位置更新为例验证交叉协方差修正：设 $P_{pp}^- = 0.04 I_3\,\mathrm{m^2}$、$P_{vp}^- = 0.02 I_3\,\mathrm{m^2/s}$、$R = 0.01 I_3\,\mathrm{m^2}$，创新 $y = [0.10, -0.05, 0]^T\,\mathrm{m}$。算出 $S = 0.05 I_3$、$K_p = 0.8 I_3$、$K_v = 0.4 I_3$，因而位置修正 $\widehat{\delta p} = [0.08, -0.04, 0]^T\,\mathrm{m}$，速度也借由交叉块同步修正 $\widehat{\delta v} = [0.04, -0.02, 0]^T\,\mathrm{m/s}$；位置后验方差按 Joseph 形式算得 $(1-0.8)^2\times 0.04 + 0.8^2\times 0.01 = 0.008\,\mathrm{m^2}$。

### 3.2 精确指数注入：拒绝小角近似漂移

拿到修正量 $\widehat{\delta x}$ 后，欧氏分量直接相加（$\bar p^+ = \bar p^- + \widehat{\delta p}$），而姿态增量 $\widehat{\delta\theta}$ 必须经由精确指数映射转化为严格单位模长四元数再右乘注入 $\bar q^+ = \bar q^- \otimes \delta q(\widehat{\delta\theta})$：

$$
\delta q(\delta\theta) = \begin{bmatrix}
\cos(\|\delta\theta\| / 2) \\
\dfrac{\sin(\|\delta\theta\| / 2)}{\|\delta\theta\|}\,\delta\theta
\end{bmatrix} \tag{7}
$$

绝对不能用一阶小角近似 $[1, \delta\theta^T/2]^T$ 替代式 (7) 去执行注入：如图 4 所示，在仅 $0.1\,\mathrm{rad}$（$5.7^\circ$）的注入角下，小角近似就会使四元数模长漂移至 $1.001249$，$1.0\,\mathrm{rad}$ 时更会飙升至 $1.118034$，而精确三角闭式恒保持 $1.000000$。

![精确指数映射与小角近似的四元数模长随转角变化对比](../../assets/figures/eskf_exp_norm.svg)

*图 4　指数注入模长对比：精确指数映射式 (7) 对任意转角严格保单位模长 $1.0$（绿线），而小角线性近似 $[1, \delta\theta^T/2]^T$ 的模长随修正角二次增长（红线）。*

---

## 4. 切空间重置与旋转对齐矩阵 $\Gamma$

误差注入完成后，切空间原点已经从 $\bar x^-$ 迁移到 $\bar x^+$（图 5）。此时局部误差均值必须记账归零（$\widehat{\delta x} \leftarrow 0$），但==绝不可清零或重置物理协方差 $P$==——原点移动并不代表物理不确定度消失！相反，必须先按 Joseph 形式完成更新，再用新旧切空间夹角对应的雅可比 $\Gamma$ 将协方差矩阵旋转对齐到新切空间坐标基：

$$
\begin{aligned}
P_{\mathrm{upd}} &= (I - K H_\delta)P^-(I - K H_\delta)^T + K R K^T, \\
P_{\mathrm{reset}} &= \Gamma P_{\mathrm{upd}} \Gamma^T, \\
\Gamma &= \operatorname{diag}\Big(I_3,\; I_3,\; I_3 - \tfrac{1}{2}[\widehat{\delta\theta}]_\times,\; I_3,\; I_3\Big)
\end{aligned} \tag{8}
$$

![误差指数注入与切空间协方差旋转对齐矩阵示意图](../../assets/figures/eskf_manifold_reset_gamma.svg)

*图 5　流形注入与切空间重置：指数注入将名义姿态旋至新原点后，必须按新旧切空间夹角用 $\Gamma P_{\mathrm{upd}}\Gamma^T$ 旋转对齐协方差椭球主轴。*

验证大注入数值效应（`test_eskf_error_dynamics_and_injection`）：当单步回环重定位注入 $\widehat{\delta\theta} = [0, 0, 0.1]^T\,\mathrm{rad}$（$5.7^\circ$）、更新后姿态块 $P_{\mathrm{upd}, \theta} = \operatorname{diag}(0.04, 0.01, 0.01)$ 时，式 (8) 的旋转对齐矩阵给出：

$$
\Gamma_\theta P_{\mathrm{upd}, \theta} \Gamma_\theta^T
= \begin{bmatrix}
0.040025 & -0.001500 & 0 \\
-0.001500 & 0.010100 & 0 \\
0 & 0 & 0.010000
\end{bmatrix}
$$

注意矩阵不仅正定，而且原本零散的非对角位置长出了 $-0.0015$——这正是协方差椭球随切空间一同转动的方向信息。高频紧耦合小步修正（$< 0.5^\circ$）可省去 $\Gamma$ 乘法，但大角度重定位注入绝不可省略（精确右雅可比 $J_r(\widehat{\delta\theta})$ 在 $0.1\,\mathrm{rad}$ 时对角元为 $0.998334$，与一阶近似仅差 $0.001666$）。

??? derivation "完整推导：四元数链式块 Q_δθ 与重置对齐阵 Γ_θ 中 -½[δθ̂]× 的 BCH 来源"
    **步骤 1｜四元数右乘矩阵与链式块 $Q_{\delta\theta}$ 导出（§3.1）**：

    记名义单位四元数 $\bar q = [w, x, y, z]^T$（标量在前 Hamilton 约定），小扰动四元数在零点附近展开：

    $$
    \delta q(\delta\theta) = [1,\; \tfrac{1}{2}\delta\theta^T]^T + O(\|\delta\theta\|^2)
    $$

    由 Hamilton 乘法 $\bar q \otimes \delta q$ 的左乘矩阵形式：

    $$
    \bar q \otimes \begin{bmatrix} 1 \\ \frac{1}{2}\delta\theta \end{bmatrix}
    = \begin{bmatrix}
    w & -x & -y & -z \\
    x & w & -z & y \\
    y & z & w & -x \\
    z & -y & x & w
    \end{bmatrix}
    \begin{bmatrix} 1 \\ \frac{1}{2}\delta\theta \end{bmatrix}
    = \bar q + Q_{\delta\theta}\,\delta\theta
    $$

    抽取左乘矩阵右侧三列并乘 $\frac{1}{2}$，即得偏导矩阵 $Q_{\delta\theta} = \left.\partial(\bar q\otimes\delta q)/\partial\delta\theta\right|_0$：

    $$
    Q_{\delta\theta} = \frac{1}{2}\begin{bmatrix}
    -x & -y & -z \\
    w & -z & y \\
    z & w & -x \\
    -y & x & w
    \end{bmatrix}
    $$

    **步骤 2｜重置后真实流形误差的群乘法恒等式**：

    设量测更新得到姿态后验误差估计 $\widehat{\delta\theta}$，注入后新名义姿态为 $\bar R^+ = \bar R^- \operatorname{Exp}(\widehat{\delta\theta})$。记真值在新旧切空间下的旋转微扰分别为 $\delta\theta^+$ 与 $\delta\theta$，则同一真实物理姿态 $R_{\mathrm{true}}$ 满足：

    $$
    \bar R^- \operatorname{Exp}(\delta\theta) = R_{\mathrm{true}} = \bar R^+ \operatorname{Exp}(\delta\theta^+) = \bar R^- \operatorname{Exp}(\widehat{\delta\theta})\operatorname{Exp}(\delta\theta^+)
    $$

    两端左乘 $(\bar R^- \operatorname{Exp}(\widehat{\delta\theta}))^{-1}$，得到重置后的精确切空间误差映射：

    $$
    \delta\theta^+ = \operatorname{Log}\!\big(\operatorname{Exp}(-\widehat{\delta\theta})\operatorname{Exp}(\delta\theta)\big)^\vee
    $$

    **步骤 3｜BCH 一阶展开导出 $-\frac{1}{2}[\widehat{\delta\theta}]_\times$ 与协方差旋转变换**：

    记后验残余误差为 $\tilde\theta := \delta\theta - \widehat{\delta\theta}$（均值为零，协方差为 $P_{\mathrm{upd},\theta}$）。按 $SO(3)$ 右雅可比 BCH 恒等式在 $\widehat{\delta\theta}$ 处展开：

    $$
    \operatorname{Exp}(\widehat{\delta\theta} + \tilde\theta)
    = \operatorname{Exp}(\widehat{\delta\theta})
    \operatorname{Exp}\!\big(J_r(\widehat{\delta\theta})\tilde\theta + O(\|\tilde\theta\|^2)\big)
    $$

    左乘 $\operatorname{Exp}(-\widehat{\delta\theta})$ 即得精确重置雅可比：

    $$
    \delta\theta^+ = J_r(\widehat{\delta\theta})(\delta\theta - \widehat{\delta\theta}) + O(\|\delta\theta - \widehat{\delta\theta}\|^2)
    $$

    等价地，直接对 $\operatorname{Log}(\operatorname{Exp}(A)\operatorname{Exp}(B))^\vee$ 套用 BCH 级数（取 $A = -\widehat{\delta\theta},\; B = \delta\theta$，且 $[-\widehat{\delta\theta}]_\times \widehat{\delta\theta} = 0$）：

    $$
    \begin{aligned}
    \delta\theta^+
    &\approx -\widehat{\delta\theta} + \delta\theta + \frac{1}{2}[-\widehat{\delta\theta}]_\times\delta\theta \\
    &= \Big(I_3 - \frac{1}{2}[\widehat{\delta\theta}]_\times\Big)(\delta\theta - \widehat{\delta\theta})
    = \Gamma_\theta(\delta\theta - \widehat{\delta\theta})
    \end{aligned}
    $$

    这同时揭示了两个等价视角：$\Gamma_\theta$ 既是精确右雅可比展开

    $$
    J_r(\widehat{\delta\theta})
    = I_3 - \frac{1}{2}[\widehat{\delta\theta}]_\times
    + \frac{1}{6}[\widehat{\delta\theta}]_\times^2 - \cdots
    $$

    的一阶截断，也是 BCH 李括号 $\frac{1}{2}[-\widehat{\delta\theta}]_\times$ 的直接产物（误差仅 $O(\|\widehat{\delta\theta}\|^2\|\tilde\theta\|)$）。对其取协方差即得重置矩阵：

    $$
    \operatorname{Cov}(\delta\theta^+) = \Gamma_\theta\,\operatorname{Cov}(\delta\theta - \widehat{\delta\theta})\,\Gamma_\theta^T = \Gamma_\theta P_{\mathrm{upd},\theta}\Gamma_\theta^T
    $$

---

## 5. 与直接 EKF 对照及向迭代 ESKF（IEKF）延伸

| 对比维度 | 直接四元数 EKF | 误差状态卡尔曼滤波（ESKF） |
|---|---|---|
| **姿态积分轨** | 4 维欧氏线性化加更新，手动归一化 | 16 分量名义轨严格执行 $SO(3)$ 群乘法 |
| **协方差 $P$ 维度** | 4 维过参数空间（隐含奇异风险） | 最小 15 维平坦切空间（天然满秩正定） |
| **更新与一致性** | 强行归一化不旋转协方差 | 精确指数注入 + $\Gamma P_{\mathrm{upd}}\Gamma^T$ 对齐 |

面对激光雷达每帧上千个点面残差时，先验姿态哪怕只有 $2^\circ$ 误差，单次观测线性化也会留下残差。**迭代 ESKF（IEKF）** 在观测抵达时锁定本次先验 $(\bar x^-, P^-)$，围绕当前迭代点 $\bar x^{(\kappa)}$ 反复重线性化观测模型（图 6）。记当前点与先验的流形偏差 $\delta x_{\mathrm{prior}}^{(\kappa)} = \bar x^{(\kappa)} \boxminus \bar x^-$，每轮迭代求解带先验正则化的流形 Gauss-Newton 正规方程：

$$
\begin{aligned}
\Big(P^{-1} + H_\delta^{(\kappa)T} R^{-1} H_\delta^{(\kappa)}\Big)\widehat{\delta x}^{(\kappa)}
&= H_\delta^{(\kappa)T} R^{-1} r^{(\kappa)} - P^{-1}\delta x_{\mathrm{prior}}^{(\kappa)}, \\
\bar x^{(\kappa+1)} &= \bar x^{(\kappa)} \boxplus \widehat{\delta x}^{(\kappa)}
\end{aligned} \tag{9}
$$

右端的先验惩罚项 $-P^{-1}\delta x_{\mathrm{prior}}^{(\kappa)}$ 确保多轮迭代**不会重复消费同一份观测信息**；直到增量收敛后，仅在最终点计算一次后验协方差与式 (8) 重置——这正是 `FAST-LIO2` 实现纯滤波毫秒延迟却逼近优化法精度的数学心脏。若模型极度弯曲且根本无法写出解析雅可比，则应进入下一篇 [无迹卡尔曼滤波（UKF）](无迹卡尔曼滤波UKF.md)。

![迭代 ESKF（IEKF）锁定先验的多轮重线性化闭环](../../assets/figures/eskf_iekf_loop.svg)

*图 6　迭代 ESKF 闭环：在锁定的先验分布（$P^-$ 与 $\bar x^-$ 不变）约束下于切空间反复重线性化并流形迭代，仅在收敛出口处执行一次协方差更新与重置。*

??? derivation "完整推导：迭代 ESKF（IEKF）式 (9) 先验锁定与高斯-牛顿正规方程"
    **步骤 1｜锁定先验的 MAP 联合代价函数**：

    在单帧量测 $z$ 到达时刻，将预测步产出的先验 $(\bar x^-, P^-)$ 视为独立高斯先验，等价最大后验（MAP）估计极小化如下流形目标（注意先验参考点 $\bar x^-$ 与协方差 $P^-$ 在全部 $\kappa$ 轮迭代中保持锁定不变，其中 $P$ 简记 $P^-$）：

    $$
    J_{\mathrm{MAP}}(\bar x)
    = \frac{1}{2}\big\|\bar x \boxminus \bar x^-\big\|_{P^{-1}}^2
    + \frac{1}{2}\big\|z - h(\bar x)\big\|_{R^{-1}}^2
    $$

    **步骤 2｜当前迭代点切空间增量线性化**：

    设第 $\kappa$ 轮工作点为 $\bar x^{(\kappa)}$，令流形微扰 $\bar x = \bar x^{(\kappa)} \boxplus \delta x$，并定义当前工作点相对于锁定先验的偏差 $\delta x_{\mathrm{prior}}^{(\kappa)} := \bar x^{(\kappa)} \boxminus \bar x^-$、观测残差 $r^{(\kappa)} := z - h(\bar x^{(\kappa)})$。在小步长邻域内（忽略 $SO(3)$ 盒子差分逆右雅可比 $J_r^{-1}(\delta\theta_{\mathrm{prior}}^{(\kappa)}) \approx I_3$ 的高阶曲率项），两项残差分别一阶线性化为：

    $$
    \begin{aligned}
    (\bar x^{(\kappa)} \boxplus \delta x) \boxminus \bar x^-
    &\approx \delta x_{\mathrm{prior}}^{(\kappa)} + \delta x \\
    z - h(\bar x^{(\kappa)} \boxplus \delta x)
    &\approx r^{(\kappa)} - H_\delta^{(\kappa)}\delta x
    \end{aligned}
    $$

    **步骤 3｜求导置零导出式 (9) 与等价卡尔曼增益形式**：

    将线性化残差代入 $J_{\mathrm{MAP}}$ 构造二次代理函数，对 $\delta x$ 求梯度并令其为零：

    $$
    \begin{aligned}
    \nabla_{\delta x} \tilde J_{\mathrm{MAP}}
    &= P^{-1}\big(\delta x_{\mathrm{prior}}^{(\kappa)} + \delta x\big)
    - H_\delta^{(\kappa)T} R^{-1}\big(r^{(\kappa)} - H_\delta^{(\kappa)}\delta x\big) = 0
    \end{aligned}
    $$

    把含 $\delta x$ 项移至左端、常数项移至右端，即得式 (9) 正规方程：

    $$
    \big(P^{-1} + H_\delta^{(\kappa)T} R^{-1} H_\delta^{(\kappa)}\big)\widehat{\delta x}^{(\kappa)}
    = H_\delta^{(\kappa)T} R^{-1} r^{(\kappa)} - P^{-1}\delta x_{\mathrm{prior}}^{(\kappa)}
    $$

    利用矩阵求逆引理可将其改写为卡尔曼增益等价形式（记 $S_\kappa := H_\delta^{(\kappa)} P^- H_\delta^{(\kappa)T} + R$，$K^{(\kappa)} := P^- H_\delta^{(\kappa)T} S_\kappa^{-1}$）：

    $$
    \widehat{\delta x}^{(\kappa)} = K^{(\kappa)}\big(r^{(\kappa)} + H_\delta^{(\kappa)}\delta x_{\mathrm{prior}}^{(\kappa)}\big) - \delta x_{\mathrm{prior}}^{(\kappa)}
    $$

    **步骤 4｜为何不在迭代中途更新协方差 P**：

    若在第 $\kappa$ 轮中途把先验协方差替换为后验 $P_{\mathrm{upd}}$，等价于下一轮目标中的信息矩阵变成 $P^{-1} + H_\delta^T R^{-1} H_\delta$，再叠加一次似然项 $H_\delta^T R^{-1} H_\delta$——同一份观测 $z$ 被重复消费，导致先验权重虚增、后验协方差虚假坍缩。锁定 $(\bar x^-, P^-)$ 使每轮迭代始终求解同一个 $J_{\mathrm{MAP}}(\bar x)$（当姿态先验偏移较大时，精确 Gauss-Newton 须在先验块补入 $J_r^{-1}(\delta\theta_{\mathrm{prior}}^{(\kappa)})$，与 `test_eskf_error_dynamics_and_injection` 校验一致），仅在收敛后执行一次协方差更新与式 (8) 重置。

---

## 6. 常见工程红线与自测题

!!! warning "ESKF 高频工程红线"
    - **混抄左乘与右乘公式**：式 (1)、式 (3) 中的符号与矩阵 $Q_{\delta\theta}, \Gamma$ 严格绑定右乘约定，混用必在旋转机动时发散。
    - **均值归零时一并清零 $P$**：重置仅将切空间误差均值归零，清零或重设 $P$ 会销毁全部历史统计信息。
    - **误以为 ESKF 能解决六轴 Yaw 漂移**：ESKF 消除的是过参数化几何奇异性，无法突破重力对绝对航向不可观的物理限制。
    - **IEKF 每轮都更新 $P$**：等价于把同一观测重复融合 $N$ 遍，导致协方差虚假坍缩，必须按式 (9) 锁定先验直到收敛再单次更新 $P$。

### 自测题

1. 为什么 ESKF 的名义状态有 16 个分量，而误差状态和协方差矩阵却只有 15 维？
2. 为什么式 (5) 中误差状态更新直接写作 $\widehat{\delta x} = K y$，而不像标准 KF 那样带有先验均值项？若代码调试发现先验误差均值非零，问题出在哪里？
3. 式 (6) 为何要把切空间观测雅可比拆为 $H_\delta = H_x X_{\delta x}$？若将误差定义从右乘切换为左乘，哪些模块必须同步修改？
4. 姿态误差注入后，为什么单步注入 $5.7^\circ$ 时忽略 $\Gamma P_{\mathrm{upd}}\Gamma^T$ 会丢失信息？丢失的是什么信息？
5. 迭代 ESKF（IEKF）与简单地把标准 ESKF 量测更新连续调用三遍有何本质差异？

??? example "参考解析"
    1. 单位四元数用 4 个实数表达 $SO(3)$ 的 3 个旋转自由度。ESKF 在局部切空间使用最小维度的 3 维旋转微扰 $\delta\theta$ 替代 4 分量差值（$3+3+3+3+3=15$），从而保证协方差矩阵满秩且无冗余约束。
    2. 因为双轨设计将全部预测均值演进交给了名义轨 $\bar x^-$，先验误差均值严格为零。若先验误差非零，说明上一拍注入后忘记执行均值归零重置。
    3. 按复合函数链式法则解耦“物理观测对 16 分量求导（$H_x$）”与“流形局部切空间变换（$X_{\delta x}$）”。改用左乘约定须同步修改式 (1) 注入乘序、$Q_{\delta\theta}$ 符号块、式 (3) 误差矩阵 $A$ 及重置阵 $\Gamma_\theta$。
    4. 忽略 $\Gamma$ 对齐时，$\Gamma_\theta P_{\mathrm{upd},\theta}\Gamma_\theta^T$ 中非对角交叉项 $-0.0015$ 消失，相当于强行让协方差椭球主轴留在旧切空间基下，丢掉了椭球随名义姿态旋转的方向信息。
    5. IEKF 在式 (9) 中锁定先验 $(\bar x^-, P^-)$ 并显式加入先验正则项 $-P^{-1}\delta x_{\mathrm{prior}}^{(\kappa)}$，协方差仅在收敛后更新一次；连跑三遍标准更新会把同一份观测重复吞吐三次，使后验协方差虚假压缩。

---

## 参考资料

- Solà, J. Quaternion Kinematics for the Error-State Kalman Filter. *arXiv:1711.02508*, 2017.
- Solà, J., Deray, J., & Atchuthan, D. A Micro Lie Theory for State Estimation in Robotics. *arXiv:1812.01537*, 2018.
- Mourikis, A. I., & Roumeliotis, S. I. A Multi-State Constraint Kalman Filter for Vision-Aided Inertial Navigation. *IEEE ICRA*, 2007.
- Xu, W., et al. FAST-LIO2: Fast Direct LiDAR-Inertial Odometry. *IEEE RA-L / T-RO*, 2022.
