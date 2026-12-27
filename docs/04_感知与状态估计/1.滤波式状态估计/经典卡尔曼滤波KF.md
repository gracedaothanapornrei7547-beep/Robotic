# 经典卡尔曼滤波（KF）：线性最优递推估计与传感器融合

!!! abstract "本章定位"
    - **核心问题**：当高速积分的惯性推算与低频抖动的外部测量发生分歧时，如何依据物理噪声模型实时算出统计最优的融合权重，并保证长时递推数值不崩溃？
    - **输入 / 输出**：线性状态转移输入 $u_k$、异步量测 $z_k$ 与噪声协方差 $(Q_k, R_k)$ $\to$ 最小均方误差估计 $\hat x_k$ 及后验协方差 $P_k$。
    - **前置依赖**：[最小二乘与估计同源性](../../01_数学基础/5.概率统计与随机过程/最小二乘与估计同源性.md)、[协方差传播与卡方分布](../../01_数学基础/5.概率统计与随机过程/协方差传播与卡方分布.md)。
    - **后续与验证**：下游依次延拓至 [扩展卡尔曼滤波（EKF）](扩展卡尔曼滤波EKF.md) 与 [离散 LQR 与 DARE](../../05_控制理论与算法/6.最优控制理论/离散LQR与DARE.md)；数值验证见 `code/estimation/test_state_estimation.py`（`test_kf_gps_imu_five_steps` 与 `test_kf_supplements_qd_information_dare_sequential`）。

只靠 IMU 加速度积分，微小的零偏与白噪声就会在几秒内积累成米级位置漂移；只靠 GPS 读取位置，绝对误差虽不随时间发散，但 $10\,\mathrm{Hz}$ 的低采样率与数十厘米随机跳变会让控制环高频震荡。卡尔曼滤波（Kalman Filter, KF）的精妙之处，不在于简单地对两者做“八二开”加权平均，而在于**同步维护状态估计与误差协方差矩阵**：每当一步运动预测让位置和速度的不确定度椭圆拉斜耦合，下一帧即使只测到一维位置，滤波器也能顺着协方差斜轴一并把未直接测量的速度拉准。

---

## 1. 线性高斯状态空间与五步递推蓝图

哪怕工程任务只关心一维智能车的位置 $p_k$，状态向量也必须同时包含速度 $v_k$——因为下一刻的位置演化取决于当前速度：

$$
\begin{aligned}
x_k &= \begin{bmatrix} p_k \\ v_k \end{bmatrix}, \\
\hat x_k &= \begin{bmatrix} \hat p_k \\ \hat v_k \end{bmatrix}
\end{aligned}
$$

一般离散线性随机系统由状态转移方程与传感器观测方程描述：

$$
\begin{aligned}
x_k &= F_k x_{k-1} + B_k u_k + w_k && \text{（真实状态演化，过程噪声 }\operatorname{Cov}(w_k) = Q_k\text{）} \\
z_k &= H_k x_k + \nu_k && \text{（传感器量测模型，测量噪声 }\operatorname{Cov}(\nu_k) = R_k\text{）}
\end{aligned} \tag{1}
$$

| 符号 | 维度 | 物理含义 | 一维智能车实例 |
|---|---|---|---|
| $F_k$ | $n\times n$ | 状态转移矩阵 | 位置与速度随步长 $\Delta t$ 的线性耦合演化 |
| $B_k$ | $n\times r$ | 输入映射矩阵 | 已知加速度对位移与速度的共同驱动 |
| $u_k$ | $r\times 1$ | 已知控制/惯性输入 | 已扣除重力与零偏并转至世界系的 IMU 加速度 |
| $P_k$ | $n\times n$ | 误差协方差 $E[e_k e_k^T]$ | 对角元为方差（开方才是标准差），非对角元刻画误差联动 |
| $Q_k, R_k$ | $n\times n,\, m\times m$ | 过程噪声与测量噪声协方差 | 刻画动力学扰动与传感器自身抖动，而非当前读数本身 |

式 (1) 保证最小均方误差（MMSE）与最大后验（MAP）最优性的前提是：$w_k$ 与 $\nu_k$ 为零均值、协方差已知、跨时刻互不相关的高斯白噪声。一旦出现有偏常值零偏或重尾多路径野值，最优性失效，必须增广零偏状态或加设卡方野值门控，不能指望盲目调大 $Q_k$ 掩盖偏差。

围绕上述模型，KF 的完整单周期工作流可概括为五步闭环（图 1）：先用运动学推进先验均值与先验协方差，再在观测抵达时计算卡尔曼增益、更新状态并按 Joseph 形式锁死协方差正定性。

![卡尔曼滤波五步闭环](../../assets/figures/kfclassic_five_step.svg)

*图 1　KF 单周期五步闭环：状态估计链（1→3→4）与误差协方差链（2→3→5）并行推进，卡尔曼增益 $K_k$ 负责按不确定度比例把观测创新反馈进状态。*

---

## 2. 预测阶段：运动推进、协方差剪切与满秩过程噪声 {: .derivation-heading }

### 2.1 一维匀加速运动学预测

假设采样周期 $\Delta t$ 内加速度输入 $u_k = a_k$ 近似恒定，由运动学积分 $p_k = p_{k-1} + v_{k-1}\Delta t + \tfrac{1}{2}a_k\Delta t^2$ 与 $v_k = v_{k-1} + a_k\Delta t$，写出状态先验预测：

$$
\begin{aligned}
\hat x_k^- &= F_k \hat x_{k-1} + B_k u_k, \\
F_k &= \begin{bmatrix} 1 & \Delta t \\ 0 & 1 \end{bmatrix}, \\
B_k &= \begin{bmatrix} \tfrac{1}{2}\Delta t^2 \\ \Delta t \end{bmatrix}
\end{aligned} \tag{2}
$$

### 2.2 协方差传播：交叉协方差 $P_{12}^-$ 的自发生成

定义估计误差 $e = x - \hat x$。真实演化式 (1) 减去预测式 (2)，确定性输入 $B_k u_k$ 严格消去，得到先验误差递推 $e_k^- = F_k e_{k-1} + w_k$。利用 $w_k$ 与过去误差 $e_{k-1}$ 互不相关（交叉期望为零），直接展开先验协方差：

$$
\begin{aligned}
P_k^- &= E\big[(F_k e_{k-1} + w_k)(F_k e_{k-1} + w_k)^T\big] \\
&= F_k E[e_{k-1} e_{k-1}^T] F_k^T + F_k E[e_{k-1} w_k^T] + E[w_k e_{k-1}^T] F_k^T + E[w_k w_k^T] \\
&= F_k P_{k-1} F_k^T + Q_k
\end{aligned} \tag{3}
$$

将对角先验 $P_{k-1} = \begin{bmatrix}\sigma_p^2 & c \\ c & \sigma_v^2\end{bmatrix}$ 代入 $F P_{k-1} F^T$ 显式乘开：

$$
F P_{k-1} F^T = \begin{bmatrix}
\sigma_p^2 + 2\Delta t\,c + \Delta t^2\sigma_v^2 & c + \Delta t\,\sigma_v^2 \\
c + \Delta t\,\sigma_v^2 & \sigma_v^2
\end{bmatrix}
$$

即便上一拍两者完全独立（$c = 0$），仅经过一步预测，非对角元就会自动长出 $\Delta t\,\sigma_v^2 > 0$，把原本轴对齐的不确定度椭圆剪切拉斜（图 2）——速度估高了必然导致下一拍位置偏大。==正是这个自发生成的交叉协方差 $P_{12}^-$，赋予了位置传感器在更新步中连带修正速度的能力==。

![一步预测引起的协方差椭圆剪切倾斜](../../assets/figures/kfclassic_shear.svg)

*图 2　协方差剪切效应：原本轴对齐的误差椭圆经状态转移阵 $F_k$ 映射后发生倾斜，自动生成非零的位置-速度互协方差 $P_{12}^-$。*

### 2.3 过程噪声离散化：秩一模型与连续白噪声积分 $Q_d$

许多工程代码习惯随手写 $Q_k = B_k \sigma_a^2 B_k^T = \sigma_a^2 \begin{bmatrix}\tfrac{1}{4}\Delta t^4 & \tfrac{1}{2}\Delta t^3 \\ \tfrac{1}{2}\Delta t^3 & \Delta t^2\end{bmatrix}$，假定整步长内加速度扰动是个常值。但这个矩阵的秩仅为 $1$（$\det Q_k = 0$），硬把二维扰动压成一条线段，锁死了位置误差与速度误差必须成固定比例 $\Delta t / 2$（图 3）。

真实 IMU 在 $[0, \Delta t]$ 区间内每一瞬间都在独立随机抖动。从连续白噪声随机微分方程 $\dot x = A_c x + B_c u + G_c w_c$（谱密度 $E[w_c(t)w_c(\tau)^T] = q_c\delta(t-\tau)$，单位 $\mathrm{m^2/s^3}$）出发，取 $A_c = \begin{bmatrix}0 & 1 \\ 0 & 0\end{bmatrix},\; G_c = \begin{bmatrix}0 \\ 1\end{bmatrix}$，状态转移矩阵为 $F(\tau) = e^{A_c \tau} = \begin{bmatrix}1 & \tau \\ 0 & 1\end{bmatrix}$，积分叠加区间内每一微元的扰动即得严格满秩的离散过程噪声阵：

$$
\begin{aligned}
Q_d &= \int_0^{\Delta t} F(\tau) G_c q_c G_c^T F(\tau)^T\,d\tau \\
&= q_c \int_0^{\Delta t} \begin{bmatrix}\tau^2 & \tau \\ \tau & 1\end{bmatrix} d\tau
= q_c \begin{bmatrix} \tfrac{1}{3}\Delta t^3 & \tfrac{1}{2}\Delta t^2 \\ \tfrac{1}{2}\Delta t^2 & \Delta t \end{bmatrix}
\end{aligned} \tag{4}
$$

其行列式 $\det Q_d = q_c^2 \Delta t^4 / 12 > 0$，对任意 $\Delta t > 0$ 严格正定。例如 $\Delta t = 0.1\,\mathrm{s}, q_c = 1.0\,\mathrm{m^2/s^3}$ 时，$Q_d = \begin{bmatrix}0.000333 & 0.005 \\ 0.005 & 0.1\end{bmatrix}$。对于更高维的强耦合系统（$A_c^2 \ne 0$，如惯导误差动力学），则通过 **Van Loan 分块矩阵指数法**一步同时读出离散状态转移阵 $F_d$ 与 $Q_d$：

$$
\begin{aligned}
\mathcal{M} &= \begin{bmatrix} -A_c & G_c Q_c G_c^T \\ 0 & A_c^T \end{bmatrix}\Delta t, \\
e^{\mathcal{M}} &= \begin{bmatrix} \mathcal{E}_{11} & \mathcal{E}_{12} \\ 0 & \mathcal{E}_{22} \end{bmatrix} \implies F_d = \mathcal{E}_{22}^T,\;\; Q_d = F_d \mathcal{E}_{12}
\end{aligned}
$$

![秩一分段常值过程噪声与满秩连续白噪声积分几何对比](../../assets/figures/kfclassic_qd.svg)

*图 3　过程噪声几何对比：分段常值假设退化为秩一线段（左），而连续白噪声积分生成的 $Q_d$ 在二维平面张开成满秩正定椭圆（右）。*

---

## 3. 更新阶段：交叉修正、MMSE 增益与信息形式等价 {: .derivation-heading }

### 3.1 创新残差与跨维速度修正

外部 GPS 仅测量位置（$H_{\mathrm{GPS}} = [1, 0]$），无法直接读出速度。用 $H_k$ 将先验预测映射到观测空间，构造创新 $y_k = z_k - H_k \hat x_k^-$，状态更新为：

$$
\hat x_k = \hat x_k^- + K_k y_k, \qquad y_k = z_k - H_k \hat x_k^- \tag{5}
$$

注意创新 $y_k$ 混杂了测量噪声 $\nu_k$，不等同于真实状态误差。展开增益的分子项 $P_k^- H_{\mathrm{GPS}}^T = [P_{11}^-,\; P_{12}^-]^T$：只要 $P_{12}^- \neq 0$，速度通道增益 $K_v = P_{12}^- / S_k$ 就非零。几何上，GPS 位置观测带竖直切过倾斜的先验误差椭圆时，交集中心不仅横向移向 GPS，还顺着斜轴把速度一并拉高（图 4）。

![单通道位置观测经交叉协方差连带修正速度](../../assets/figures/kfclassic_cross_cov.svg)

*图 4　交叉协方差跨维修正机制：GPS 位置带横切倾斜的先验分布后，后验均值沿椭圆长轴方向同步修正了速度估计。*

### 3.2 MMSE 最优增益与 Joseph 数值护栏

融合权重 $K_k$ 的最优性准则，是使更新后总均方误差 $\operatorname{tr}(P_k) = E[\|x_k - \hat x_k\|_2^2]$ 极小化。先看一维直接观测（$H = 1$）的抛物线直觉：$\hat x = (1-K)\hat x^- + K z$ 的后验方差为 $P(K) = (1-K)^2 P^- + K^2 R$，求导置零得唯一极小点（图 5）：

$$
K^* = \frac{P^-}{P^- + R}, \qquad P_{\min} = (1 - K^*) P^- \tag{6}
$$

当 $P^- = 0.04,\; R = 0.01$ 时，$K^* = 0.80$、$P_{\min} = 0.008$（严格小于两端任一传感器单独的方差）。

![一维 MMSE 最优增益与后验方差抛物线](../../assets/figures/kfclassic_mmse.svg)

*图 5　一维最优增益极小化曲线（$P^- = 0.04,\; R = 0.01$）：极小点 $K^* = 0.80$ 自动偏向方差更小的一方，且融合后方差 $0.008$ 优于任一单传感器。*

推广至多维矩阵情形：将 $z_k = H_k x_k + \nu_k$ 代入 $\hat x_k = \hat x_k^- + K_k y_k$，得后验误差 $e_k = (I - K_k H_k)e_k^- - K_k \nu_k$。不依赖任何关于 $K_k$ 最优性的假设，直接求二阶矩 $P_k = E[e_k e_k^T]$（利用 $\nu_k$ 与 $e_k^-$ 不相关），即先导出 **Joseph 协方差更新形式**：

$$
P_k(K_k) = (I - K_k H_k) P_k^- (I - K_k H_k)^T + K_k R_k K_k^T \tag{7}
$$

记创新协方差 $S_k = H_k P_k^- H_k^T + R_k$，展开式 (7) 并对 $\operatorname{tr}(P_k)$ 求矩阵偏导置零：

$$
\begin{aligned}
P_k(K_k) &= P_k^- - K_k H_k P_k^- - P_k^- H_k^T K_k^T + K_k S_k K_k^T \\
\frac{\partial \operatorname{tr}(P_k)}{\partial K_k} &= -2 P_k^- H_k^T + 2 K_k S_k = 0 \\
K_k &= P_k^- H_k^T S_k^{-1} = P_k^- H_k^T (H_k P_k^- H_k^T + R_k)^{-1}
\end{aligned}
$$

教科书常见的简式 $P_k = (I - K_k H_k)P_k^-$ 仅在 $K_k$ 严格最优且无浮点舍入误差时成立；在嵌入式单精度计算或增益被人为限幅/门控下，矩阵相减极易破坏对称性甚至产生负方差。式 (7) 由两个对称半正定二次型相加构成，从结构上锁死了正定性（工程实现应通过 Cholesky 解线性方程 $S_k K_k^T = H_k P_k^-$ 求增益，并在 Joseph 更新后做 $\frac{1}{2}(P_k + P_k^T)$ 对称化）。

### 3.3 信息滤波等价形式：把矩阵求逆化为纯加法

在激光或视觉 SLAM 中，观测维数 $m$ 动辄成百上千，直接对 $m\times m$ 的 $S_k$ 求逆代价高昂。切换至信息矩阵 $Y = P^{-1}$ 与信息向量 $\eta = P^{-1}\hat x$ 空间，由贝叶斯最大后验导出的量测更新退化为纯加法叠加（图 6）：

$$
\begin{aligned}
Y_k &= Y_k^- + H_k^T R_k^{-1} H_k, \\
\eta_k &= \eta_k^- + H_k^T R_k^{-1} z_k
\end{aligned}
\tag{8}
$$

无论接入多少路传感器，只需累加各自的信息块，最后仅对低维 $n\times n$ 矩阵做一次求解即可还原状态。由 Woodbury 矩阵恒等式易证 $Y_k^{-1} = (I - K_k H_k)P_k^-$，这正是后文预积分因子图与 FAST-LIO2 逆形式降维的共同代数底座。

![信息滤波纯加法叠加多传感器观测](../../assets/figures/kfclassic_information.svg)

*图 6　信息滤波等价结构：各传感器的精度信息块在信息空间按式 (8) 直接相加，使多传感器融合与观测维数解耦。*

---

## 4. GPS + IMU 单周期完整数值验算

以 `test_kf_gps_imu_five_steps` 对齐的一组双精度数值走完五步（注：本例为手算清晰直接给定对角 $Q = \operatorname{diag}(0.0004, 0.01)$）。初值 $\hat x_{k-1} = [10.0,\; 2.0]^T$、$P_{k-1} = \operatorname{diag}(0.04, 0.09)$、$\Delta t = 0.1\,\mathrm{s}$、$u_k = 1.0\,\mathrm{m/s^2}$、$z_k = 10.35\,\mathrm{m}$、$R = 0.09$：

1. **状态预测**：$\hat x_k^- = [10.0 + 0.2 + 0.005,\; 2.0 + 0.1]^T = [10.205,\; 2.100]^T$。
2. **协方差预测**：$F P_{k-1} F^T = \begin{bmatrix}0.0409 & 0.009 \\ 0.009 & 0.090\end{bmatrix} \implies P_k^- = \begin{bmatrix}0.0413 & 0.009 \\ 0.009 & 0.1000\end{bmatrix}$（交叉项从 $0$ 长出 $0.009$）。
3. **计算增益**：$S_k = 0.0413 + 0.09 = 0.1313$，$K_k = \frac{1}{0.1313}[0.0413, 0.009]^T \approx [0.31455,\; 0.06855]^T$。
4. **状态更新**：创新 $y_k = 10.35 - 10.205 = 0.145\,\mathrm{m}$，更新后 $\hat x_k \approx [10.25061,\; 2.10994]^T$（速度同步拉高约 $0.010\,\mathrm{m/s}$，图 7）。
5. **Joseph 更新**：$P_k \approx \begin{bmatrix}0.02831 & 0.00617 \\ 0.00617 & 0.09938\end{bmatrix}$，位置标准差由 $0.203\,\mathrm{m}$ 收缩至 $0.168\,\mathrm{m}$。

交叉验算：转入信息空间 $Y_k^- = (P_k^-)^{-1} \approx \begin{bmatrix}24.697456 & -2.222771 \\ -2.222771 & 10.200049\end{bmatrix}$，叠加 $H^T R^{-1} H = \operatorname{diag}(1/0.09, 0)$ 后反解 $\hat x_k = Y_k^{-1}\eta_k$，与标准五步结果在 $10^{-12}$ 精度下完全一致。

![GPS 与 IMU 单周期数值算例位置更新图](../../assets/figures/kfclassic_example.svg)

*图 7　单周期数值算例：后验位置 $10.251\,\mathrm{m}$ 落于先验 $10.205\,\mathrm{m}$ 与 GPS $10.350\,\mathrm{m}$ 之间（更靠近方差更小的先验），且交叉协方差同步拉正速度。*

---

## 5. 上实机落地：异步、可观测性、调参与 LQG 闭环

把五步公式搬进嵌入式实时控制器，还必须依次跨过四道工程关卡：

**关卡 1｜多速率异步与延迟回滚**：IMU 跑在 $200\text{--}1000\,\mathrm{Hz}$，轮速 $100\,\mathrm{Hz}$，GPS 仅 $10\,\mathrm{Hz}$ 且进隧道会断流（图 8）。系统须采用事件驱动异步融合：谁到就按谁的 $H$ 更新，GPS 断流时照常纯惯性预测，**严禁把同一条旧 GPS 重复喂入更新**（否则伪造独立观测导致协方差虚假塌缩）。对于 GNSS/视觉解算引入的 $20\text{--}100\,\mathrm{ms}$ 延迟观测，须通过环形缓冲区回滚到观测原始时间戳插入更新后前向重演（图 9），或在状态中克隆历史位姿副本。

![多速率异步传感器融合时间线](../../assets/figures/kfclassic_async.svg)

*图 8　多速率异步事件驱动时间线：不同传感器按各自到达时刻独立触发预测或更新，GPS 遮挡期跳过更新且严禁重复喂入旧值。*

![延迟观测环形缓冲区回滚重演机制](../../assets/figures/kfclassic_rollback.svg)

*图 9　延迟观测回滚重演四步：缓存历史先验与控制输入，迟到观测抵达时退回原始时刻插入更新并前向重演至当前时刻。*

**关卡 2｜可观测性与稳态 DARE**：上线前先检验可观测性矩阵 $\mathcal{O} = [H^T, (HF)^T, \dots, (HF^{n-1})^T]^T$ 是否满秩（图 10）。本例中 $\mathcal{O} = \begin{bmatrix}1 & 0 \\ 1 & \Delta t\end{bmatrix}$，$\det\mathcal{O} = \Delta t \ne 0$，证明位置序列可唯一重构速度。若 $(F, H, Q, R)$ 时不变且可检测可稳定，协方差收敛至唯一稳态不动点 $P_\infty^-$，可通过离线求解离散代数 Riccati 方程（DARE）直接用常增益 $K_\infty$ 部署在资源受限的 MCU 上：

$$
\begin{aligned}
P_\infty^- &= F\big(P_\infty^- - P_\infty^- H^T (H P_\infty^- H^T + R)^{-1} H P_\infty^-\big)F^T + Q, \\
K_\infty &= P_\infty^- H^T (H P_\infty^- H^T + R)^{-1}
\end{aligned} \tag{9}
$$

![可观测性检验与稳态 DARE 增益离线求解](../../assets/figures/kfclassic_observability_dare.svg)

*图 10　上线前双检：可观测性满秩决定系统结构上能否收敛，LTI 系统可通过离线 DARE 求解稳态常增益减轻 MCU 算力开销。*

**关卡 3｜$Q/R$ 比值律与标量顺序更新**：将 $(P_0, Q, R)$ 同乘任意 $\alpha > 0$，卡尔曼增益轨迹严格不变——真正控制滤波器带宽与响应快慢的是比值 $Q/R$。若多通道观测噪声互不相关（$R_k = \operatorname{diag}(r_1, \dots, r_m)$），可将矩阵求逆拆为 $m$ 次标量除法顺序更新（图 11），不仅省去求逆运算，还能对单通道独立执行卡方野值剔除：

$$
\begin{aligned}
s_i &= h_i P^{(i-1)} h_i^T + r_i, \qquad k_i = \frac{P^{(i-1)} h_i^T}{s_i}, \\
\hat x^{(i)} &= \hat x^{(i-1)} + k_i\big(z_i - h_i \hat x^{(i-1)}\big), \\
P^{(i)} &= (I - k_i h_i)P^{(i-1)}(I - k_i h_i)^T + k_i r_i k_i^T
\end{aligned} \tag{10}
$$

![噪声比值带宽调节与对角阵标量顺序更新](../../assets/figures/kfclassic_qr_scalar.svg)

*图 11　左：比值 $Q/R$ 决定滤波平滑度与动态跟踪带宽；右：对角观测噪声矩阵下拆分为逐通道标量更新，将矩阵求逆降为标量除法。*

**关卡 4｜与 LQR 对接及非线性边界**：将 KF 与 [离散 LQR 与 DARE](../../05_控制理论与算法/6.最优控制理论/离散LQR与DARE.md) 串联即构成经典的 LQG 闭环（图 12）。两者的 Riccati 方程互为转置对偶，但必须谨记：<span class="ekf-key">分离原理仅保证极点独立配置，Doyle 反例证明 LQR 单独的 $60^\circ$ 相位裕度并不自动遗传给 LQG 闭环</span>，联调时须单独验证闭环稳定裕度。一旦系统进入含 $\cos\psi, \sin\psi$ 的平面运动或三维旋转，常系数线性假设瓦解，须转向下一篇 [扩展卡尔曼滤波（EKF）](扩展卡尔曼滤波EKF.md)。

![KF 与 LQR 串联构成的 LQG 估计控制闭环](../../assets/figures/kfclassic_lqg_loop.svg)

*图 12　LQG 闭环系统架构：期望轨迹仅入调节器、传感器读数仅入估计器，分离原理允许分开设计极点，但闭环鲁棒裕度须联合校核。*

---

## 6. 常见工程红线与自测题

!!! warning "经典 KF 高频误区"
    - **混淆方差与标准差**：$P$ 的对角元是方差（单位 $\mathrm{m^2}$），开方后才是标准差。
    - **以为 $K$ 元素必在 $[0,1]$ 且创新等于真值误差**：仅一维直接观测如此；创新 $y_k$ 含测量噪声 $\nu_k$，且跨维增益可超出 $[0,1]$。
    - **GPS 断流期重复送入最后一帧旧值**：造成协方差虚假坍缩，滤波器彻底失明。
    - **混用 KF 与 LQR 的 $(Q, R)$ 物理意义**：估计中为噪声协方差，控制中为代价惩罚权重。

### 自测题

1. 若当前先验协方差完全对角 $P^- = \operatorname{diag}(0.04, 0.09)$、观测矩阵 $H = [1, 0]$，本次 GPS 位置更新能否顺便修正速度？为什么？
2. 一维直接观测（$H = 1$）中 $P^- = 0.04$、$R = 0.01$，计算最优增益 $K^*$ 与更新后方差 $P$。
3. 已知 $\hat x^- = [5.0, 1.5]^T$、$z = 5.4$、$H = [1, 0]$、$K = [0.5, 0.1]^T$，求创新与后验状态估计。
4. 为什么一般情形下先验协方差预测满足 $P_k^- \neq P_{k-1} + Q_k$？

??? example "参考解析"
    1. 本次更新无法修正速度，因为 $P^- H^T = [0.04, 0]^T$ 给出速度增益 $K_v = 0$；但经过下一步状态转移 $F P F^T$ 后，非对角元 $\Delta t\,\sigma_v^2$ 重新生成，下一拍即可连带修正。
    2. 由式 (6) 得 $K^* = 0.04 / (0.04 + 0.01) = 0.80$，$P = (1 - 0.80)\times 0.04 = 0.008$（标准差从 $0.20\,\mathrm{m}$ 降至约 $0.0894\,\mathrm{m}$）。
    3. 创新 $y = 5.4 - 5.0 = 0.4$，修正量 $K y = [0.20, 0.04]^T$，后验状态 $\hat x = [5.20, 1.54]^T$。
    4. 因为过去的速度误差会通过状态转移矩阵 $F_k$ 乘以 $\Delta t$ 传播并耦合进位置误差，必须计算二次型 $F_k P_{k-1} F_k^T$ 再累加 $Q_k$（式 (3)）。

---

## 参考资料

- Kalman, R. E. A New Approach to Linear Filtering and Prediction Problems. *Journal of Basic Engineering*, 1960.
- Simon, D. *Optimal State Estimation: Kalman, H Infinity, and Nonlinear Approaches*. Wiley, 2006.
- Van Loan, C. F. Computing Integrals Involving the Matrix Exponential. *IEEE TAC*, 1978.
- Doyle, J. C. Guaranteed Margins for LQG Regulators. *IEEE TAC*, 1978.
