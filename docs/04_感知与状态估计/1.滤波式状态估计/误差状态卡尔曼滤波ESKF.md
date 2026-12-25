# 误差状态卡尔曼滤波（ESKF）：名义轨迹与局部切空间误差估计

!!! abstract "本章定位"
    - **主线任务**：承接上一章 `DM_IMU_EKF` 直接更新四维四元数暴露的模长破坏与协方差奇异痛点，围绕**三维刚体惯性导航（IMU + 外部位置/姿态观测）**构建 16/15 维双轨解耦的 ESKF 完整闭环，并延伸至 FAST-LIO2 核心底座——迭代 ESKF（IEKF）。
    - **关键对象**：16 分量名义状态 $\bar x$、15 维最小误差状态 $\delta x$、连续误差矩阵 $(A, L)$ 与离散化 $(F, Q_d)$、链式观测雅可比 $H_\delta = H_x X_{\delta x}$、四元数指数映射 $\operatorname{Exp}_q(\delta\theta)$ 与切空间重置矩阵 $\Gamma$。
    - **前置与下游**：前置 [扩展卡尔曼滤波（EKF）](扩展卡尔曼滤波EKF.md)、[SO(3)/SE(3) 与李代数扰动](../../01_数学基础/3.空间数学与李群李代数/SO3与SE3李代数扰动.md)；下游承接 [无迹卡尔曼滤波（UKF）](无迹卡尔曼滤波UKF.md)、[滤波式状态估计算法对比与工程选型](滤波式状态估计算法对比与工程选型.md) 与 [FAST-LIO2、LIO-SAM 与 VINS-Mono 架构](../4.传感器与LIO_VIO工程/FAST_LIO2与LIO_SAM与VINS_Mono架构.md)。

上一章结尾剖析 `DM_IMU_EKF` 时我们看到：三维单位四元数 $q \in \mathbb{R}^4$ 被锁在单位球面上、实际只有 3 个旋转自由度，直接对它做普通 EKF 的欧氏加法 $q + K y$ 会把状态拉离单位球面，并让 $4\times 4$ 协方差矩阵因模长冗余而奇异。**误差状态卡尔曼滤波（Error-State Kalman Filter, ESKF）的破解思路极其干脆：把大角度旋转的高频非线性积分交给“名义状态”，只把围绕当前姿态的微小 3 维偏差留在平坦切空间里做线性卡尔曼滤波。**

全章围绕“**构建一套三维刚体 IMU 紧耦合导航 ESKF**”的主线，按五个里程碑推进：

| 章节里程碑 | 要解决的核心问题 | 学完拿到的关键成果 |
|---|---|---|
| **1. 双轨解耦与名义预测** | 为何拆成 16 维名义 + 15 维误差？高频 IMU 怎么积分？ | 16/15 维双轨蓝图、三维刚体非线性名义积分方程 |
| **2. 15 维误差动力学** | 切空间里的误差协方差 $P$ 如何随 IMU 同步演化？ | 零跳步微扰推导出 $A, L$ 与二阶离散化 $F, Q_d$ |
| **3. 切空间更新与注入** | 传感器对 16 维求导，如何对接 15 维切空间并注入四元数？ | 链式雅可比 $H_\delta = H_x X_{\delta x}$ 与精确指数映射 $\operatorname{Exp}_q(\delta\theta)$ |
| **4. 切空间重置与算例** | 误差注入后，为什么均值要归零而 $P$ 严禁清零？ | $SO(3)$ 右雅可比重置阵 $\Gamma = I - \tfrac12[\widehat{\delta\theta}]_\times$ 与双精度验算 |
| **5. 对比与 IEKF 延伸** | ESKF 相对直接 EKF 赢在哪？如何升级为 FAST-LIO2 底座？ | 直接 EKF vs ESKF 横评表、迭代 ESKF（IEKF）多轮重线性化 |

## 1. 为什么拆成双轨：16 分量名义状态与 15 维误差状态

直接对四元数跑标准 EKF 会陷入“4 个变量表达 3 个自由度”的几何死结。本节先搭好 ESKF 的双轨总架构，再写出高频 IMU 驱动下的三维名义状态积分方程。

### 1.1 双轨解耦架构与四阶段闭环

ESKF 将真实状态分解为**名义状态（Nominal State）**与**误差状态（Error State）**两条并行链路：

1. **名义状态（16 分量）**：$\bar x = [\bar p,\; \bar v,\; \bar q,\; \bar b_a,\; \bar b_g]$（位置 3 + 速度 3 + 单位四元数 4 + 加速度计零偏 3 + 陀螺零偏 3），专职承担高频非线性运动学积分与精确 $SO(3)$ 乘法，**不维护协方差**。
2. **误差状态（15 维）**：$\delta x = [\delta p,\; \delta v,\; \delta\theta,\; \delta b_a,\; \delta b_g]^T \in \mathbb{R}^{15}$，用 3 维局部切空间旋转微扰 $\delta\theta \in \mathbb{R}^3$ 替代 4 分量四元数差值，专职承载 **$15\times 15$ 满秩协方差 $P$**、线性误差传播与量测更新。
3. **误差注入**：外部观测到达时，在 15 维切空间算出误差修正量 $\widehat{\delta x}$，再按流形规则（位置加法、姿态四元数乘法）注入名义状态。
4. **切空间重置**：注入后把局部误差均值归零，并按新旧切空间夹角用矩阵 $\Gamma$ 旋转对齐协方差 $P$。

```mermaid
flowchart TD
    A["高频 IMU 数据 a_m, w_m"] --> B["名义状态非线性积分：p, v, q, b_a, b_g"]
    A --> C["15 维切空间误差动力学 F, Q_d 传播协方差 P"]
    B --> D["预测观测与残差 y = z - h(x_bar^-)"]
    E["GNSS / 视觉 / 激光外部观测"] --> D
    C --> F["切空间算增益 K 与误差估计 dx_hat = K y"]
    D --> F
    F --> G["流形注入名义状态：欧氏加法 + 四元数指数乘法"]
    G --> H["误差均值归零 dx_hat <- 0；P 用 Gamma 旋转对齐"]
    H --> I["进入下一周期"]
    I -.-> B
```

![ESKF 16 维名义状态与 15 维误差状态双轨解耦架构](../../assets/figures/eskf_16_15_dual_track.svg)

### 1.2 三维非线性名义运动预测

约定旋转矩阵 $R(\bar q) \in SO(3)$ 将机体系向量旋至世界系，$g^w$ 为世界系重力向量。先扣除当前估计零偏得名义比力与角速度 $\hat a = a_m - \bar b_a$、$\hat\omega = \omega_m - \bar b_g$。在采样间隔 $\Delta t$ 内近似恒定条件下，名义状态按三维刚体运动学推进：

$$
\begin{aligned}
\bar p^- &= \bar p + \bar v\Delta t + \tfrac{1}{2}\big(R(\bar q)\hat a + g^w\big)\Delta t^2 && \text{（世界系位置积分）} \\
\bar v^- &= \bar v + \big(R(\bar q)\hat a + g^w\big)\Delta t && \text{（比力旋至世界系并叠加重力）} \\
\bar q^- &= \bar q \otimes \operatorname{Exp}_q(\hat\omega\Delta t) && \text{（四元数右乘保持单位模长）} \\
\bar b_a^- &= \bar b_a, \qquad \bar b_g^- = \bar b_g && \text{（随机游走均值一步不变）}
\end{aligned}
$$

**关键区分**：零偏一步均值预测不变，绝不代表真实零偏恒定——零偏随时间的缓慢随机漂移由下一节误差过程噪声 $n_{b_a}, n_{b_g}$ 注入协方差 $P$。

## 2. 误差怎么随时间演化：15 维连续与离散误差动力学

名义轨迹向前积分后，IMU 噪声与零偏误差会让名义轨迹逐渐偏离真值。本节解决核心数学问题：**如何在 15 维局部切空间里写出误差的线性微分方程 $\dot{\delta x} = A\delta x + L w$，并离散化出协方差传播矩阵 $F$ 与 $Q_d$。**

### 2.1 右乘误差约定与全分量零跳步微扰推导

全章严格绑定**右乘姿态误差约定**：真值姿态由名义姿态右乘微小误差旋转构成，即 $q_{\mathrm{true}} = \bar q \otimes \delta q(\delta\theta)$，等价于旋转矩阵 $R_{\mathrm{true}} = R(\bar q)\operatorname{Exp}(\delta\theta) \approx R(\bar q)(I + [\delta\theta]_\times)$（其中 $[a]_\times b = a\times b$ 为反对称叉乘阵）。同时定义欧氏加法误差 $\delta p = p_{\mathrm{true}} - \bar p$、$\delta v = v_{\mathrm{true}} - \bar v$、$\delta b_a = b_{a,\mathrm{true}} - \bar b_a$、$\delta b_g = b_{g,\mathrm{true}} - \bar b_g$。

逐一推导五个 3 维子块的连续时间导数（舍去二阶微小误差乘积）：

**步骤 1（位置误差导数）**：直接求导作差得 $\dot{\delta p} = v_{\mathrm{true}} - \bar v = \delta v$。

**步骤 2（速度误差导数）**：将 $R_{\mathrm{true}} \approx R(\bar q)(I + [\delta\theta]_\times)$ 代入真实加速度方程，利用叉乘反对称恒等式 $[\delta\theta]_\times \hat a = -[\hat a]_\times \delta\theta$：

$$
\begin{aligned}
\dot v_{\mathrm{true}} &= R_{\mathrm{true}}(a_m - b_{a,\mathrm{true}} - n_a) + g^w \\
&\approx R(\bar q)(I + [\delta\theta]_\times)(\hat a - \delta b_a - n_a) + g^w \\
&\approx \big(R(\bar q)\hat a + g^w\big) - R(\bar q)[\hat a]_\times\delta\theta - R(\bar q)\delta b_a - R(\bar q)n_a
\end{aligned}
$$

减去名义速度导数 $\dot{\bar v} = R(\bar q)\hat a + g^w$，**世界系重力矢量 $g^w$ 精确抵消**，得：

$$
\dot{\delta v} = -R(\bar q)[\hat a]_\times\delta\theta - R(\bar q)\delta b_a - R(\bar q)n_a
$$

**步骤 3（姿态误差导数）**：对 $R_{\mathrm{true}} = R(\bar q)(I + [\delta\theta]_\times)$ 两端求导，联立 $\dot R_{\mathrm{true}} = R_{\mathrm{true}}[\omega_m - b_{g,\mathrm{true}} - n_\omega]_\times$ 与 $\dot R(\bar q) = R(\bar q)[\hat\omega]_\times$，左侧同乘 $R(\bar q)^T$ 并舍去二阶项：

$$
\begin{aligned}
[\dot{\delta\theta}]_\times &\approx [\delta\theta]_\times[\hat\omega]_\times - [\hat\omega]_\times[\delta\theta]_\times - [\delta b_g + n_\omega]_\times && \text{（利用李括号 }[a]_\times[b]_\times - [b]_\times[a]_\times = [a\times b]_\times\text{）} \\
&= \big[-[\hat\omega]_\times\delta\theta - \delta b_g - n_\omega\big]_\times \implies \dot{\delta\theta} = -[\hat\omega]_\times\delta\theta - \delta b_g - n_\omega
\end{aligned}
$$

**步骤 4（零偏误差导数）**：由维纳随机游走模型直接得 $\dot{\delta b_a} = n_{b_a}$、$\dot{\delta b_g} = n_{b_g}$。

### 2.2 分块误差矩阵与二阶离散化

将上述五块导数拼装成连续线性误差系统 $\dot{\delta x} = A\delta x + L w$（噪声向量 $w = [n_a,\; n_\omega,\; n_{b_a},\; n_{b_g}]^T \in \mathbb{R}^{12}$）：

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
$$

在采样间隔 $\Delta t$ 内按矩阵指数展开至二阶（$N_c$ 为连续白噪声功率谱密度阵）：

$$
\begin{aligned}
F &= e^{A\Delta t} = I_{15} + A\Delta t + \frac{1}{2}A^2\Delta t^2 + \mathcal O(\Delta t^3), \\
Q_d &\approx L N_c L^T \Delta t, \\
P^- &= F P F^T + Q_d
\end{aligned}
$$

高频 IMU（如 $200\text{--}1000\,\mathrm{Hz}$）常用一阶截断 $F \approx I_{15} + A\Delta t$；低频预报或强机动区间保留二阶项 $\tfrac12 A^2\Delta t^2$ 可自动补上姿态误差向位置误差传递的 $\tfrac12(-R(\bar q)[\hat a]_\times)\Delta t^2$ 耦合项。

!!! tip "误差动力学核心要点"
    - **全系统约定绑定**：$A$ 中的 $-[\hat\omega]_\times$ 与 $-R(\bar q)[\hat a]_\times$ 严格绑定**右乘误差约定**；若代码改用左乘，全套符号与注入顺序必须同步切换。
    - **重力自动消去**：因为世界系重力 $g^w$ 为已知常数，在速度误差微分中严格抵消，不引入额外状态耦合。
    - **不可省略传播**：ESKF 名义轨虽走了高频非线性积分，误差轨仍必须逐拍严格递推 $P^- = F P F^T + Q_d$。

## 3. 观测来了怎么修：切空间更新、链式雅可比与指数注入

外部观测（GNSS、视觉特征或激光点面）到达时，会遇到两个维度落差：**第一，传感器公式通常对 16 分量完整状态求偏导（$H_x$），但误差更新需要的是对 15 维切空间的偏导（$H_\delta$）；第二，切空间算出的 3 维旋转修正 $\widehat{\delta\theta}$，怎么无损变成 4 维单位四元数注入名义状态？** 本节依次打通这两个接口。

### 3.1 先验误差为零化简与链式观测雅可比

按流形复合写观测方程 $z = h(\bar x \boxplus \delta x) + n$（$\operatorname{Cov}(n) = R$）。在先验名义轨迹 $\bar x^-$ 处线性化得创新 $y = z - h(\bar x^-) \approx H_\delta \delta x + n$，算出创新协方差与增益：

$$
S = H_\delta P^- H_\delta^T + R, \qquad K = P^- H_\delta^T S^{-1}
$$

**为什么误差更新公式比标准 KF 更简洁？** 因为预测步中名义状态 $\bar x^-$ 已经吸收了全部均值推进，**先验误差状态的期望严格为零（$\widehat{\delta x}^- = 0$）**，代入标准更新通式立即化简为：

$$
\widehat{\delta x} = \widehat{\delta x}^- + K\bigl(y - H_\delta \widehat{\delta x}^-\bigr) = K y
$$

接着解决“16 维传感器求导如何自动对接 15 维切空间”的问题——依据多元复合函数**链式法则**，把“传感器几何求导 $H_x \in \mathbb{R}^{m\times 16}$”与“流形扰动映射 $X_{\delta x} \in \mathbb{R}^{16\times 15}$”彻底解耦：

$$
H_\delta = \left.\frac{\partial h(\bar x \boxplus \delta x)}{\partial \delta x}\right|_{\delta x=0} = \underbrace{\left.\frac{\partial h(x)}{\partial x}\right|_{x=\bar x^-}}_{H_x} \cdot \underbrace{\left.\frac{\partial(\bar x \boxplus \delta x)}{\partial \delta x}\right|_{\delta x=0}}_{X_{\delta x}}
$$

其中 $X_{\delta x} = \operatorname{diag}(I_3,\; I_3,\; Q_{\delta\theta},\; I_3,\; I_3)$。在**标量在前**四元数 $\bar q = [w, x, y, z]^T$ 与**右乘误差** $\bar q \otimes [1,\, \frac{1}{2}\delta\theta^T]^T$ 下，对 $\delta\theta$ 求偏导即得 $4\times 3$ 姿态流形导数块 $Q_{\delta\theta}$：

$$
Q_{\delta\theta} = \left.\frac{\partial(\bar q \otimes \delta q(\delta\theta))}{\partial\delta\theta}\right|_{\delta\theta=0} = \frac{1}{2}\begin{bmatrix}
-x & -y & -z \\
w & -z & y \\
z & w & -x \\
-y & x & w
\end{bmatrix}
$$

### 3.2 三维旋转矢量如何变成单位四元数（精确指数映射与注入）

算出 15 维修正量 $\widehat{\delta x} = K y$ 后，位置、速度与零偏直接做欧氏加法注入（$\bar p^+ = \bar p^- + \widehat{\delta p}$ 等）；唯独 3 维旋转误差 $\widehat{\delta\theta}$ 必须先映射为**严格单位模长的四元数**再右乘注入 $\bar q^+ = \bar q^- \otimes \delta q(\widehat{\delta\theta})$。

记旋转角模长 $\phi = \|\delta\theta\|$、单位转轴 $n = \delta\theta / \phi$ 及纯虚单位四元数 $\mathbf n = [0,\, n^T]^T$（满足 $\mathbf n^2 = -1$）。将 $\frac{\phi}{2}\mathbf n$ 代入指数幂级数并按实部（偶次幂）与虚部（奇次幂）分组，即得精确闭式表达：

$$
\operatorname{Exp}_q(\delta\theta) = \exp\!\left(\frac{\phi}{2}\mathbf n\right) = \cos\!\left(\frac{\phi}{2}\right) + \mathbf n\sin\!\left(\frac{\phi}{2}\right) \implies \delta q(\delta\theta) = \begin{bmatrix}
\cos(\phi/2) \\
\frac{\sin(\phi/2)}{\phi}\delta\theta_x \\
\frac{\sin(\phi/2)}{\phi}\delta\theta_y \\
\frac{\sin(\phi/2)}{\phi}\delta\theta_z
\end{bmatrix}
$$

当 $\phi \to 0$ 时用极限 $\lim_{\phi\to 0}\frac{\sin(\phi/2)}{\phi} = \frac{1}{2}$ 防零除，一阶小角近似为 $[1,\, \delta\theta^T/2]^T$。工程上优先采用精确三角闭式，确保任意步长注入后**严格满足 $\|\delta q\| = 1$**。

## 4. 注入后为什么必须重置：均值归零与旋转对齐矩阵 Gamma

误差注入名义状态 $\bar x^+$ 后，参考坐标原点已经从旧名义 $\bar x^-$ 迁移到了新名义 $\bar x^+$。此时立刻面临一个初学者最容易写错的环节：**均值和协方差该怎么重置？**

- **局部误差均值必须归零（$\widehat{\delta x} \leftarrow 0$）**：因为均值偏差已经被名义状态完整吸收，相对新原点的残余期望自然为零。
- **协方差 $P$ 严禁清零或回退 $P_0$**：原点平移不代表真实物理误差消失！必须先按 Joseph 形式完成量测更新 $P_{\mathrm{upd}} = (I - K H_\delta)P^-(I - K H_\delta)^T + K R K^T$，再把旧切空间下的协方差通过雅可比 $\Gamma$ 旋转投影到新切空间坐标基：

$$
\begin{aligned}
P_{\mathrm{reset}} &= \Gamma P_{\mathrm{upd}} \Gamma^T, \\
\Gamma &= \left.\frac{\partial \delta x_{\mathrm{new}}}{\partial \delta x_{\mathrm{old}}}\right|_{\delta x_{\mathrm{old}} = \widehat{\delta x}}
\end{aligned}
$$

**显式推导姿态重置块 $\Gamma_\theta$**：欧氏分量（位置、速度、零偏）注入前后切空间未旋转，偏导恒为 $I_3$。对姿态块，联立 $R_{\mathrm{true}} = \bar R^- \operatorname{Exp}(\delta\theta_{\mathrm{old}}) = \bar R^+ \operatorname{Exp}(\delta\theta_{\mathrm{new}})$ 与 $\bar R^+ = \bar R^- \operatorname{Exp}(\widehat{\delta\theta})$，消去 $\bar R^-$ 后令 $\delta\theta_{\mathrm{old}} = \widehat{\delta\theta} + \epsilon$ 并代入 $SO(3)$ 右雅可比恒等式 $\operatorname{Exp}(\phi + \epsilon) \approx \operatorname{Exp}(\phi)\operatorname{Exp}(J_r(\phi)\epsilon)$：

$$
\operatorname{Exp}(\delta\theta_{\mathrm{new}}) = \operatorname{Exp}(-\widehat{\delta\theta})\operatorname{Exp}(\widehat{\delta\theta} + \epsilon) \approx \operatorname{Exp}\bigl(J_r(\widehat{\delta\theta})\epsilon\bigr) \implies \Gamma_\theta = J_r(\widehat{\delta\theta}) \approx I_3 - \frac{1}{2}[\widehat{\delta\theta}]_\times
$$

组装为 $15\times 15$ 重置雅可比矩阵：

$$
\Gamma = \operatorname{diag}\Big(I_3,\; I_3,\; I_3 - \tfrac{1}{2}[\widehat{\delta\theta}]_\times,\; I_3,\; I_3\Big)
$$

**工程取舍与双精度数值核验**（见 `test_eskf_error_dynamics_and_injection`）：
- **何时可近似 $\Gamma \approx I_{15}$**：高频紧耦合里程计中单步姿态注入小于 $0.5^\circ$（$<0.01\,\mathrm{rad}$）时，$\tfrac12\|[\widehat{\delta\theta}]_\times\|_2 < 0.005$，轻量实现常省去此次乘法。
- **何时必须显式算 $\Gamma P_{\mathrm{upd}} \Gamma^T$**：长时纯惯导后突然接入回环/重定位，单步注入达数度以上时必须执行旋转对齐。例如取 $\widehat{\delta\theta} = [0, 0, 0.1]^T\,\mathrm{rad}$（约 $5.7^\circ$）：精确指数映射 $\operatorname{Exp}_q = [0.998750, 0, 0, 0.049979]^T$ 模长严格为 **$1.000000$**（小角近似 $[1,0,0,0.05]^T$ 模长漂移至 $1.001249$）；若 $P_{\mathrm{upd},\theta} = \operatorname{diag}(0.04, 0.01, 0.01)$，经 $\Gamma_\theta P_{\mathrm{upd},\theta}\Gamma_\theta^T$ 对齐后得 **$P_{11}=0.040025,\, P_{22}=0.010100,\, P_{12}=-0.001500$**，特征值 $[0.010000, 0.010025, 0.040100]$ 严格正定。

![SO(3) 指数注入与切空间重置矩阵 Gamma 旋转对齐几何图](../../assets/figures/eskf_manifold_reset_gamma.svg)

!!! tip "更新与重置核心要点"
    - **解耦求导**：通过 $H_\delta = H_x X_{\delta x}$ 复用 16 分量传感器求导模块，自动对齐 15 维切空间。
    - **群闭注入**：用精确 $\operatorname{Exp}_q(\widehat{\delta\theta})$ 乘法注入姿态，彻底告别事后强行归一化。
    - **重置红线**：均值归零仅是切空间原点平移，**严禁清零 $P$**；大角度注入必须执行 $P_{\mathrm{reset}} = \Gamma P_{\mathrm{upd}} \Gamma^T$。

## 5. 与直接 EKF 对照及向迭代 ESKF（IEKF / FAST-LIO2）延伸

完整闭环打通后，本节从横向对比和纵向升级两个维度明确 ESKF 的工程位置。

### 5.1 直接四元数 EKF vs ESKF 横向对照

| 对比维度 | 直接状态四元数 EKF | 误差状态卡尔曼滤波（ESKF） | 工程决定性差异 |
|---|---|---|---|
| **姿态积分方式** | 4 维四元数线性化传播与欧氏加法更新 | 16 分量名义轨直接执行精确 $SO(3)$ 乘法积分 | 大角速度翻滚下不丢几何曲率 |
| **协方差 $P$ 空间** | 定义在过参数 4 维四元数空间（易奇异） | 定义在最小维 **15 维局部切空间** | **$P$ 天然满秩无冗余**，零点附近线性化最干净 |
| **模长与一致性** | 事后手动归一化，未同步映射协方差 | 指数映射群闭注入 + $\Gamma P \Gamma^T$ 切空间对齐 | 长期三维机动姿态一致性显著更优 |

**能力边界**：ESKF 仍属一阶局部线性化滤波，且无法突破传感器物理可观测性限制（无外部航向约束时 Yaw 照样漂移）。

### 5.2 从 ESKF 升级到迭代 ESKF（IEKF / FAST-LIO2 底座）

标准 ESKF 在每次观测到来时，只在先验点 $\bar x^-$ 处线性化**一次**观测模型并注入一步。但在激光雷达（每帧数千个点到平面残差）或双目视觉中，若旋转预测有 $1^\circ\text{--}3^\circ$ 初值误差，单步线性化会留下明显残差。

**迭代误差状态卡尔曼滤波（Iterated ESKF, IEKF）** 的做法极其巧妙：锁定本次预测先验 $(\bar x^-, P^-)$，在局部切空间里反复重线性化观测模型（数学上等价于带先验高斯正则的流形 Gauss-Newton 优化）：

1. 从 $\bar x^{(0)} = \bar x^-$ 出发，每轮计算当前迭代点与先验的流形偏差 $\delta x_{\mathrm{prior}}^{(\kappa)} = \bar x^{(\kappa)} \boxminus \bar x^-$；
2. 在 $\bar x^{(\kappa)}$ 处重新近邻匹配、重算残差 $z - h(\bar x^{(\kappa)})$ 与新雅可比 $H_\delta^{(\kappa)}$；
3. 求解增量 $\widehat{\delta x}^{(\kappa)}$ 并流形更新 $\bar x^{(\kappa+1)} = \bar x^{(\kappa)} \boxplus \widehat{\delta x}^{(\kappa)}$；
4. 收敛后仅在最终迭代点执行一次后验协方差更新与重置。

这正是 [FAST-LIO2、LIO-SAM 与 VINS-Mono 架构](../4.传感器与LIO_VIO工程/FAST_LIO2与LIO_SAM与VINS_Mono架构.md) 中 `FAST-LIO2` 既保持纯滤波低延迟、又能逼近优化法精度的底层秘密。

**向下一篇过渡**：ESKF 与 IEKF 彻底攻克了三维旋转群 $SO(3)$ 的流形奇异难题，但它们的底层依然依赖一阶解析雅可比。如果遇到模型极度复杂（写不出解析导数）或观测函数弯曲极强（一阶切线丢掉二阶海森曲率）的场景，下一篇 [无迹卡尔曼滤波（UKF）](无迹卡尔曼滤波UKF.md) 将展示如何改用确定性 Sigma 点采样实现免求导的高阶估计。

!!! tip "对照与延伸核心要点"
    - **ESKF 核心优势**：名义轨做精确 $SO(3)$ 乘法积分，误差轨在最小 15 维平坦切空间线性传播，彻底消除 4 维四元数协方差奇异。
    - **IEKF 升级机制**：锁定先验并在切空间多轮重线性化观测与近邻匹配，以纯滤波延迟逼近局部 Gauss-Newton 精度。

## 6. 易混概念与工程红线

| 常见误区 | 准确认识与工程红线 |
|---|---|
| ESKF 只更新协方差 $P$，不更新真实轨迹 | 误差修正量会立即通过流形加法/乘法**注入名义状态**，同步修正轨迹 |
| 误差均值重置为 $0$ 说明真实误差消失，可以顺手清零 $P$ | 均值归零仅代表切空间原点迁至 $\bar x^+$，**严禁清零或重置 $P$** |
| 左乘和右乘姿态误差公式可以混着抄 | $A$ 阵符号、$Q_{\delta\theta}$ 与注入顺序**严格绑定同一乘序**，混用必发散 |
| 只要用了 ESKF，六轴 IMU 的 Yaw 就不会漂移 | ESKF 解决的是流形几何奇异性，**不能凭空制造绝对 Yaw 可观测性** |
| 高频运行下完全不需要关心 $\Gamma$ 矩阵 | 小修正（$<0.5^\circ$）可近似 $\Gamma \approx I$；**回环/重定位大注入必算 $\Gamma P \Gamma^T$** |
| 零偏一步预测不变意味着零偏是常数 | 均值预测不变但方差靠随机游走过程噪声 $n_{b_a}, n_{b_g}$ 持续增长 |

## 7. 自测题

1. ESKF 的名义状态有 16 个分量，为什么误差状态是 15 维？
2. 误差估计 $\widehat{\delta\theta}$ 注入名义四元数后，误差均值 $\widehat{\delta x}$ 与协方差 $P$ 分别应如何处理？
3. 观测雅可比为什么可以拆成 $H_\delta = H_x X_{\delta x}$？如果从右乘误差约定改成左乘误差约定，哪些地方必须同步修改？

??? info "自测参考解析（点击展开核对）"
    1. 单位四元数虽用 4 个分量表示，但三维旋转群 $SO(3)$ 只有 3 个独立自由度；误差状态在局部切空间用 3 维旋转微扰 $\delta\theta \in \mathbb{R}^3$ 替代 4 分量差值，故总维数为 $3(p)+3(v)+3(\theta)+3(b_a)+3(b_g)=15$。
    2. 因参考原点已迁至新名义状态 $\bar x^+$，误差均值须归零（$\widehat{\delta x} \leftarrow 0$）；协方差须先按 Joseph 形式更新，再经切空间旋转矩阵变换 $P_{\mathrm{reset}} = \Gamma P_{\mathrm{upd}} \Gamma^T$，**严禁清零或回退 $P_0$**。
    3. 依据复合函数链式法则，$H_x$ 仅负责传感器物理几何对 16 分量状态的求导，$X_{\delta x}$ 仅负责将 3 维旋转切向量映至四元数空间，二者完全解耦。若改用全局左乘约定 $\bar q^+ = \delta q(\widehat{\delta\theta}) \otimes \bar q^-$，则注入次序、$Q_{\delta\theta}$ 符号块及连续误差动力学矩阵 $A$ 中的比力/角速度耦合项均须同步切换，严禁混用。
