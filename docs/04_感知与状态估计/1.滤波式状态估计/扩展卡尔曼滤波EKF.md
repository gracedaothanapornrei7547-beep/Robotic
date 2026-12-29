# 扩展卡尔曼滤波（EKF）：非线性推导、二维定位与一致性诊断

!!! abstract "本章定位"
    - **核心问题**：离开一维直线轨道后，运动与观测方程充斥三角函数和极坐标非线性耦合——如何在保留高速递推骨架的同时传播均值与协方差，并在线诊断滤波器是否“过度自信”或结构不可观？
    - **输入 / 输出**：非线性转移 $f(x,u,w)$ 与观测 $h(x,\nu)$、工作点雅可比 $F_k, G_k, H_k$ $\to$ 一阶切平面递推状态 $(\hat x_k, P_k)$ 及 $\mathrm{NIS}/\mathrm{NEES}$ 健康诊断指标。
    - **前置依赖**：[经典卡尔曼滤波（KF）](经典卡尔曼滤波KF.md)、[SO(3)/SE(3) 与李代数扰动](../../01_数学基础/3.空间数学与李群李代数/SO3与SE3李代数扰动.md)、[协方差传播与卡方分布](../../01_数学基础/5.概率统计与随机过程/协方差传播与卡方分布.md)。
    - **后续与验证**：下游针对旋转流形升级至 [误差状态卡尔曼滤波（ESKF）](误差状态卡尔曼滤波ESKF.md)，针对强曲率升级至 [无迹卡尔曼滤波（UKF）](无迹卡尔曼滤波UKF.md)；数值校验见 `code/estimation/test_state_estimation.py`（`test_ekf_5state_prediction_and_jacobians`、`test_ekf_5state_full_numeric_update`、`test_observability_matrices` 与 `test_joseph_vs_simplified_and_nees_nis`）。

一旦机器人在二维平面上转弯，定位方程立刻出现 $\cos\psi$ 与 $\sin\psi$ 的乘积耦合；即便在最简单的二维小车上，工程实测也常出现三类令人抓狂的失效：一是小车明明偏离真值整整 $2\,\mathrm{m}$，滤波器自己报出的标准差却只有 $0.1\,\mathrm{m}$（$\mathrm{NEES} = 400$），彻底拒听新来的 GNSS 观测；二是航向角刚刚跨过 $\pm 180^\circ$ 分界线（$+179^\circ \to -179^\circ$），直接相减算出 $-358^\circ$，车体瞬间疯狂原地掉头；三是某些开源飞控源码对增益 $K$ 做了限幅缩放，却偷懒沿用简化方差更新 $(I - KH)P^-$，导致协方差失去正定性甚至出现负方差。

扩展卡尔曼滤波（Extended Kalman Filter, EKF）用“均值沿真实非线性函数推进、误差沿当前工作点切平面线性传播”解决非线性递推，同时借助可观测性分析与卡方统计体检把上述隐患逐个拦截。

---

## 1. 非线性 EKF 七步推导与 Joseph 数值护栏 {: .derivation-heading }

### 1.1 “均值走真方程、误差走切平面”的七步递推

对于一般离散非线性系统 $x_k = f(x_{k-1}, u_k, w_k)$、$z_k = h(x_k, \nu_k)$（零均值独立白噪声，过程噪声方差 $N_k$、测量噪声方差 $R_k$），高斯分布经过非线性映射后不再保持高斯形状，无法求得解析闭式后验。EKF 的工程妥协是：**均值预测保留真实非线性函数 $f, h$，而协方差传播与增益计算则在每一拍最新估计工作点处用一阶雅可比矩阵局部切线性化**（图 1）。

![EKF 单周期七步闭环流程图](../../assets/figures/ekf_seven_step_loop.svg)

*图 1　EKF 单周期七步闭环：均值走真实非线性 $f$ 与 $h$，协方差与增益则在每拍更新的工作点雅可比 $F_k, G_k, H_k$ 处切线性化传播。*

| 阶段 | 步骤 | 核心方程 | 关键说明 |
|---|---|---|---|
| **预测** | 1. 状态预测 | $\hat x_k^- = f(\hat x_{k-1}, u_k, 0)$ | 保留真实非线性运动轨迹 |
| **预测** | 2. 协方差预测 | $P_k^- = F_k P_{k-1} F_k^T + G_k N_k G_k^T$ | 在 $(\hat x_{k-1}, u_k, 0)$ 处重算 $F_k, G_k$ |
| **更新** | 3. 计算创新 | $y_k = z_k - h(\hat x_k^-, 0)$ | 保留真实非线性观测模型（角度须包裹） |
| **更新** | 4. 创新协方差 | $S_k = H_k P_k^- H_k^T + R_k$ | 在 $\hat x_k^-$ 处重算 $H_k$（加性噪声） |
| **更新** | 5. 最优增益 | $K_k = P_k^- H_k^T S_k^{-1}$ | 局部切平面下的 MMSE 权重 |
| **更新** | 6. 状态更新 | $\hat x_k = \hat x_k^- + K_k y_k$ | 叠加修正量并执行角度包裹 |
| **更新** | 7. Joseph 更新 | $P_k = (I - K_k H_k)P_k^-(I - K_k H_k)^T + K_k R_k K_k^T$ | 对任意增益锁死对称半正定性 |

### 1.2 泰勒二阶截断：EKF 精度边界的根源

将 $f_i(x_{k-1}, u_k, w_k)$ 在工作点 $* = (\hat x_{k-1}, u_k, 0)$ 处展开至二阶（记后验误差 $e_{k-1} = x_{k-1} - \hat x_{k-1}$）：

$$
\begin{aligned}
f_i(x_{k-1}, u_k, w_k)
&= f_i(*) + \left.\frac{\partial f_i}{\partial x}\right|_{*} e_{k-1} + \left.\frac{\partial f_i}{\partial w}\right|_{*} w_k \\
&\quad + \frac{1}{2} e_{k-1}^T \nabla_{xx}^2 f_i\, e_{k-1} + \frac{1}{2} w_k^T \nabla_{ww}^2 f_i\, w_k + \mathcal{O}(\|e_{k-1}\|^3)
\end{aligned}
$$

两边取条件期望，一阶偏导项因 $E[e_{k-1}]=0$ 消失，但二阶海森迹项却是非零的：

$$
E[x_{k,i} \mid z_{1:k-1}] \approx f_i(\hat x_{k-1}, u_k, 0) + \frac{1}{2}\operatorname{tr}\!\left(\nabla_{xx}^2 f_i\, P_{k-1}\right) + \frac{1}{2}\operatorname{tr}\!\left(\nabla_{ww}^2 f_i\, N_k\right)
$$

标准一阶 EKF 舍弃了这些二阶曲率迹项（图 2），直接取 $\hat x_k^- = f(*)$。当协方差 $P_{k-1}$ 很大或函数强烈弯曲时，这种截断会产生显著的均值偏置与方差低估——这也正是后文 [无迹卡尔曼滤波（UKF）](无迹卡尔曼滤波UKF.md) 改用 Sigma 点采样的物理动因。取一阶传递 $e_k^- \approx F_k e_{k-1} + G_k w_k$ 求二阶矩即得：

$$
P_k^- = F_k P_{k-1} F_k^T + G_k N_k G_k^T \tag{1}
$$

![EKF 一阶泰勒线性化截断误差几何示意图](../../assets/figures/ekf_taylor_cut.svg)

*图 2　一阶切平面线性化截断：误差分布越宽或非线性曲率越大，切线传播与真实非线性曲线之间的红色二阶截断误差就越显著。*

### 1.3 Joseph 更新为何在 EKF 中不可妥协

对于任意增益 $K_k$，将 $y_k \approx H_k e_k^- + \nu_k$ 代入 $e_k = e_k^- - K_k y_k$ 并求协方差，导出 Joseph 更新式：

$$
P_k(K_k) = (I - K_k H_k)P_k^-(I - K_k H_k)^T + K_k R_k K_k^T \tag{2}
$$

再对 $\operatorname{tr}(P_k)$ 求导置零得 $K_k = P_k^- H_k^T S_k^{-1}$。与线性 KF 不同，EKF 中经常对增益做限幅、降权或门控，且存在线性化截断误差。看一维定量反例（`test_joseph_vs_simplified_and_nees_nis`，图 3）：取 $P^- = 0.25,\; R = 0.09,\; H = 1$（理论最优增益 $K^* = 0.25/0.34 \approx 0.7353$）。若工程上将增益人为限幅为 $K = 0.40$：

$$
\begin{aligned}
P_{\mathrm{simplified}} &= (1 - 0.4)\times 0.25 = 0.1500, \\
P_{\mathrm{Joseph}} &= (1 - 0.4)^2\times 0.25 + 0.4^2\times 0.09 = 0.1044
\end{aligned}
$$

简式 $(I - KH)P^-$ 报告了完全错误的方差 $0.1500$（高估 $43.7\%$），而 Joseph 形式在任意增益下始终精准且保证正定。

![Joseph 形式与简化式在非最优增益下的后验方差分叉](../../assets/figures/ekf_joseph_curve.svg)

*图 3　一维方差对比（$P^- = 0.25,\; R = 0.09$）：简化式仅在最优增益 $0.735$ 处与真实抛物线相切；人为限幅至 $0.40$ 时简化式错报 $0.1500$，而 Joseph 式如实给出 $0.1044$。*

---

## 2. 实战建模：2D 平面无人车五维定位 EKF

面对一台搭载 AHRS（输出航向角 $\psi_{\mathrm{AHRS}}$）、轮式编码器（输出前向车速 $v_{\mathrm{enc}}$）与 GNSS 的二维轮式无人车，工程界第一条铁律是**严禁同源旋转重复积分**（图 4）：既然预测步已经使用了 $\Delta \psi_{\mathrm{AHRS}}$，绝不可在同一拍里再把原始陀螺 $\omega_z \Delta t$ 当作独立观测塞进滤波器。

![二维定位 EKF 传感器分层与同源重复积分禁区](../../assets/figures/ekf_sensor_layers.svg)

*图 4　传感器分层架构：原始惯性先经上游 AHRS 转为航向增量进入 EKF 预测，绝不可把原始陀螺作为独立通道重复注入。*

定义五维状态向量与二维增量输入：

$$
\begin{aligned}
x &= \begin{bmatrix} p_x & p_y & \psi & v & b_d \end{bmatrix}^T, \\
u &= \begin{bmatrix} \Delta v_{\mathrm{enc}} \\ \Delta\psi_{\mathrm{AHRS}} \end{bmatrix} = \begin{bmatrix} v_{\mathrm{enc},k} - v_{\mathrm{enc},k-1} \\ \operatorname{wrap}(\psi_{\mathrm{AHRS},k} - \psi_{\mathrm{AHRS},k-1}) \end{bmatrix}
\end{aligned}
$$

其中 $b_d$（$\mathrm{rad/s}$）表示上游 AHRS 航向增量的等效残余漂移率，**切勿与原始陀螺零偏 $b_g$ 混淆**。

为把离散积分误差从前向欧拉的一阶压低到二阶，采用区间中点积分（图 5）：记净航向增量 $\delta = \Delta\psi_{\mathrm{AHRS}} - b_d\Delta t$、中点速度 $\bar v = v + \tfrac{1}{2}\Delta v_{\mathrm{enc}}$、中点航向 $\bar\psi = \psi + \tfrac{1}{2}\delta$（记 $s = \sin\bar\psi,\; c = \cos\bar\psi$），写出五维状态转移与工作点雅可比 $F, G$：

$$
f(x, u) = \begin{bmatrix}
p_x + \bar v c\,\Delta t \\
p_y + \bar v s\,\Delta t \\
\operatorname{wrap}(\psi + \delta) \\
v + \Delta v_{\mathrm{enc}} \\
b_d
\end{bmatrix} \tag{3}
$$

$$
\begin{aligned}
F &= \frac{\partial f}{\partial x} = \begin{bmatrix}
1 & 0 & -\bar v s\Delta t & c\Delta t & \tfrac{1}{2}\bar v s\Delta t^2 \\
0 & 1 & \bar v c\Delta t & s\Delta t & -\tfrac{1}{2}\bar v c\Delta t^2 \\
0 & 0 & 1 & 0 & -\Delta t \\
0 & 0 & 0 & 1 & 0 \\
0 & 0 & 0 & 0 & 1
\end{bmatrix}, \\
G &= \frac{\partial f}{\partial u} = \begin{bmatrix}
\tfrac{1}{2} c\Delta t & -\tfrac{1}{2}\bar v s\Delta t \\
\tfrac{1}{2} s\Delta t & \tfrac{1}{2}\bar v c\Delta t \\
0 & 1 \\
1 & 0 \\
0 & 0
\end{bmatrix}
\end{aligned}
$$

过程噪声则按输入不确定度 $N = \operatorname{diag}(\sigma_{\Delta v}^2, \sigma_{\Delta\psi}^2)$ 经 $G$ 映射至状态空间并叠加漂移随机游走 $Q_{\mathrm{drift}} = \operatorname{diag}(0,0,0,0, q_b\Delta t)$：

$$
Q = G N G^T + Q_{\mathrm{drift}} + Q_{\mathrm{model}} \tag{4}
$$

注意增量输入的方差境界：若原始传感器读数逐拍独立方差为 $\sigma^2$，相邻两拍作差构造出的增量方差是 $2\sigma^2$ 且跨拍带负相关，实际标定 $N$ 后须依靠 §4 一致性诊断核查真实统计特性。对于仅测位置的 GNSS，观测矩阵取 $H_p = \begin{bmatrix}I_2 & 0_{2\times 3}\end{bmatrix}$；切记单天线 GNSS 的航迹角（COG）在静止或倒车时**不等于**车头航向 $\psi$。

![中点积分与航向误差垂直投影雅可比几何](../../assets/figures/ekf_midpoint_jacobian.svg)

*图 5　中点积分与航向雅可比几何：航向误差经 $F$ 的第 3 列垂直于前进方向投影至平面位置，当车速为零时该投影通道完全消失。*

---

## 3. 五维 EKF 单步双精度数值验算

用 `test_ekf_5state_full_numeric_update` 的完整双精度数据，亲眼见证 GNSS 仅测 $(p_x, p_y)$ 如何拉正 $\psi$ 与 $v$（步长 $\Delta t = 0.10\,\mathrm{s}$）：初值 $\hat x_{k-1} = [1.0, 2.0, 0.10, 1.0, 0.01]^T$、$u_k = [0.20, 0.030]^T$、$P_{k-1} = \operatorname{diag}(0.04, 0.04, 0.01, 0.04, 0.0004)$、$N_k = \operatorname{diag}(0.01, 0.0004)$、$Q_{\mathrm{drift}} = \operatorname{diag}(0,0,0,0,10^{-5})$、观测 $z_p = [1.18, 2.06]^T$、$R_p = \operatorname{diag}(0.09, 0.09)$。

**步骤 1｜预测均值与雅可比**：先算中点量 $\delta = 0.029$、$\bar v = 1.10$、$\bar\psi = 0.1145$，代入式 (3) 得预测均值：

$$
\hat x_k^- = [1.109280,\; 2.012567,\; 0.129000,\; 1.200000,\; 0.010000]^T .
$$

**步骤 2｜协方差预测**：尽管 $P_{k-1}$ 完全对角，经 $F_k P_{k-1} F_k^T + G_k N_k G_k^T + Q_{\mathrm{drift}}$ 后，非对角交叉项自动涌现：$P_{p_x, v}^- = 0.004471$、$P_{p_y, \psi}^- = 0.001115$。

**步骤 3｜创新与增益**：$y_k = [0.070720,\; 0.047433]^T$，$S_k = \begin{bmatrix}0.130421 & 0.000034 \\ 0.000034 & 0.130126\end{bmatrix}$，解得增益与后验状态（图 6）：

$$
\begin{aligned}
K_k &= \begin{bmatrix}
0.309927 & 0.000182 \\
0.000182 & 0.308364 \\
-0.000985 & \mathbf{0.008568} \\
\mathbf{0.034277} & 0.003942 \\
0.000002 & -0.000017
\end{bmatrix}, \\
\hat x_k &= \begin{bmatrix} 1.131207 \\ 2.027207 \\ \mathbf{0.129337} \\ \mathbf{1.202611} \\ 0.009999 \end{bmatrix}
\end{aligned}
$$

**步骤 4｜Joseph 后验方差与卡方校验**：位置方差由 $(0.0404, 0.0401)$ 降至 $(0.0279, 0.0278)$，航向与速度均因非零交叉增益获得了正向微调，单步 $\mathrm{NIS}_k = y_k^T S_k^{-1} y_k = 0.0556 < 5.99\;(\chi^2_{0.95}(2))$。

![五维算例位置更新与跨维交叉协方差修正](../../assets/figures/ekf_example_crosscorr.svg)

*图 6　五维算例更新结果：GNSS 平面位置观测把先验 $(1.109, 2.013)$ 拉向实测 $(1.180, 2.060)$ 约 $31\%$，同时借由非对角交叉协方差跨维修正了航向与车速。*

---

## 4. 滤波器体检：可观测性与 NIS/NEES 一致性诊断

### 4.1 局部可观测性：为什么车不动时调参也修不住 Yaw

取简化的三状态直行子系统 $x = [p_y, \psi, b_d]^T$（沿 X 轴直行 $\bar\psi \approx 0$，仅测横向位置 $H = [1, 0, 0]$），构造离散可观测性矩阵 $\mathcal{O} = [H^T, (HF)^T, (HF^2)^T]^T$：

$$
\begin{aligned}
F &= \begin{bmatrix} 1 & v\Delta t & -\tfrac{1}{2}v\Delta t^2 \\ 0 & 1 & -\Delta t \\ 0 & 0 & 1 \end{bmatrix}, \\
\mathcal{O} &= \begin{bmatrix} 1 & 0 & 0 \\ 1 & v\Delta t & -\tfrac{1}{2}v\Delta t^2 \\ 1 & 2v\Delta t & -2v\Delta t^2 \end{bmatrix}, \\
\det\mathcal{O} &= -v^2 \Delta t^3
\end{aligned}
\tag{5}
$$

式 (5) 的行列式用一句话说透了所有轮式导航现象（图 7）：只要车在动（$v \ne 0$），$\det\mathcal{O} \ne 0$，连续 GPS 序列理论上就能辨识航向与漂移率；一旦车辆静止（$v = 0$），$\det\mathcal{O} \equiv 0$ 矩阵缺秩，**无论怎么调 $Q$ 和 $R$ 都不可能凭空造出可观测性**——只有增配双天线航向等独立观测改变 $H$ 的结构（此时 $\det\mathcal{O} = -\Delta t \ne 0$），静止才可观。

![局部可观测性矩阵在运动、静止与双天线航向三种工况下的秩变化](../../assets/figures/ekf_observability_cases.svg)

*图 7　可观测性三工况对比：车辆行进时行列式非零满秩；原地静止时 $\det\mathcal{O}=0$ 严格不可观（调参无效）；增加独立航向观测可恢复静止满秩。*

### 4.2 卡方统计诊断：NIS（在线）与 NEES（离线）

为了揪出“真实误差很大、协方差 $P$ 却缩得极小”的过度自信故障，监测一对卡方统计量（图 8）：

$$
\begin{aligned}
\mathrm{NIS} &= y^T S^{-1} y \sim \chi^2(m), \\
\mathrm{NEES} &= e^T P^{-1} e \sim \chi^2(n)
\end{aligned}
\tag{6}
$$

| 指标 | 计算输入 | 适用场景 | 健康期望与常见 95% 门限 |
|---|---|---|---|
| **NIS** | 创新 $y$ 与创新协方差 $S$ | **实机在线监控**（无需真值） | $E[\mathrm{NIS}] = m$（$m=1: 3.84$，$m=2: 5.99$，$m=3: 7.81$） |
| **NEES** | 真值误差 $e$ 与后验协方差 $P$ | **仿真/动捕离线标定** | $E[\mathrm{NEES}] = n$（过小代表保守，过大代表过度自信） |

例如一维创新 $y = -0.9\,\mathrm{m}$、$S = 0.13\,\mathrm{m^2}$ 算出 $\mathrm{NIS} = 6.23 > 3.84$。切记两项统计红线：健康滤波器也有 $5\%$ 概率单次越过 $95\%$ 门限，判读须看多步滑动均值；且 NIS 爆表只证明“预测与观测统计打架”，绝不等于直接判决“观测传感器坏了”。

![二维自由度卡方分布密度与 NIS 95% 门限图](../../assets/figures/ekf_chi2_gate.svg)

*图 8　自由度 $m = 2$ 卡方密度曲线：期望值为 $2.0$，$95\%$ 门限 $5.99$ 右侧仍保留 $5\%$ 的正常波动尾部，故异常诊断必须看多步窗口均值。*

---

## 5. 实机排障、角度包裹与 `DM_IMU_EKF` 源码解剖

### 5.1 NIS 异常处置顺序与打滑残差

遇到 NIS 飙升时，严禁直接把 $R$ 调大十倍强行压过门限（那样等于关掉外部纠偏）。正确顺流处置是（图 9）：先核查多步均值确认非偶发抖动，再借助独立证据区分预测端打滑与观测端跳变（例如构造编码器与扣重力 IMU 前向加速度的滑移残差 $r_{\mathrm{slip}} = \Delta v_{\mathrm{enc}} - a_{\mathrm{imu}}\Delta t$），确认异常通道后才调整 $Q$ 或 $R$——且==所有自适应 $Q/R$ 修改必须在重新计算 $P^-$ 或 $S, K$ 之前生效==。

![NIS 异常顺流诊断与自适应调参顺序图](../../assets/figures/ekf_nis_flow.svg)

*图 9　NIS 异常排查流：先验独立质量指标与滑移残差定位责任端，再决定切源、拒测或更新噪声方差并重算增益。*

### 5.2 $\pm 180^\circ$ 角度包裹与四元数流形死结

平面航向角在 $\pm\pi$ 处存在枝切跳变：预测 $+179^\circ$ 与观测 $-179^\circ$ 的真实最短角差仅有 $+2^\circ$，直接相减却算出 $-358^\circ$ 把车头反向猛拉（图 10）。因此所有角度差分与更新必须强制经过 `atan2(sin, cos)` 包裹至 $(-\pi, \pi]$。

![航向角跨正负 180 度枝切点包裹与四元数约束示意图](../../assets/figures/ekf_angle_wrap_arc.svg)

*图 10　角度跨界陷阱：直接欧氏相减会沿着 $-358^\circ$ 绕远路猛拉车头，必须使用 `atan2(sin, cos)` 取 $+2^\circ$ 最短弧；同理三维单位四元数也受制于球面流形约束。*

### 5.3 解剖 `DM_IMU_EKF` 六状态姿态开源源码

以嵌入式电控领域广泛使用的 `DM_IMU_EKF`（基于 BMI088，6 维状态 $x = [q_0, q_1, q_2, q_3, b_x, b_y]^T$，用归一化比力 $z = a_m / \|a_m\|$ 更新姿态）为例，用本篇建立的理论工具即可直接诊断出其源码中的三处典型隐患：

1. **缩放增益 $K$ 却沿用简式 $P = P^- - K H P^-$**：源码对增益做了自适应衰减与零偏行门控，却未改用式 (2) 的 Joseph 更新，恰恰踩中 §1.3 反例的方差失真陷阱。
2. **仅清零 `corr[3]` 不等同于解除 Yaw 耦合**：六轴重力观测本身对绝对航向不可观，而四元数分量 $q_3$ 并不是欧拉偏航角，强行清零 $q_3$ 修正量在倾斜姿态下仍会扰动真实姿态几何。
3. **单位重力向量不可套用 $\chi^2(3) = 7.81$**：归一化加速度向量被锁在二维单位球面上，局部仅具 **2 个独立自由度**，不可直接当作满秩 3 维独立测量套用三自由度卡方门限。

这三处隐患正暴露出“直接用四元数跑标准 EKF”的结构性矛盾：用 4 个变量表达 3 个旋转自由度，欧氏加法必定破坏模长约束且诱发协方差奇异。要从根源彻底化解这一几何死结，请进入下一篇 [误差状态卡尔曼滤波（ESKF）](误差状态卡尔曼滤波ESKF.md)。

---

## 6. 总结与自测题

EKF 以“均值走真实非线性、误差走工作点切平面”保留了卡尔曼滤波的高效递归骨架，代价比线性 KF 多出一项被舍弃的二阶海森曲率误差，也因此更依赖三大防线：Joseph 形式护住非最优增益下的正定性，可观测性矩阵 $\mathcal{O}$ 划清结构边界，NIS/NEES 在线与离线监控一致性。

### 自测题

1. EKF 七步递推中，哪几步保留了真实非线性映射，哪几步是在当前工作点做一阶泰勒切线性化？
2. 二维五维定位 EKF 中，GNSS 仅观测 $(p_x, p_y)$ 却能同时修正 $\psi$ 和 $v$。这是否说明只要跑起来这套 EKF，原地静止时也能靠 GPS 收敛航向角与漂移率？
3. 已知一维创新 $y = -0.9\,\mathrm{m}$、$P^- = 0.04\,\mathrm{m^2}$、$R = 0.09\,\mathrm{m^2}$，求 $\mathrm{NIS}$ 并对比 $95\%$ 门限 $3.84$ 说明能否直接判定传感器损坏。
4. 已知真值 $5.0\,\mathrm{m}$、估计 $5.4\,\mathrm{m}$、后验方差 $P = 0.04\,\mathrm{m^2}$，求 $\mathrm{NEES}$；真机户外奔跑时能在线计算它吗？
5. 取 $P^- = 0.25$、$R = 0.09$、$H = 1$，人为将增益限幅至 $K = 0.4$，分别计算简式 $(1-K)P^-$ 与 Joseph 形式给出的后验方差。

??? example "参考解析"
    1. 状态预测 $\hat x_k^- = f(\hat x_{k-1}, u_k)$ 与观测预测 $h(\hat x_k^-)$ 保留真实非线性；协方差预测 $F_k P_{k-1} F_k^T + G_k N_k G_k^T$、创新协方差 $S_k$ 与增益 $K_k$ 则围绕每拍最新工作点做一阶雅可比线性化。
    2. 不能。单步修正非零仅来源于运动学预测产生的非对角交叉协方差；由式 (5) 知 $\det\mathcal{O} = -v^2\Delta t^3$，一旦车辆静止（$v=0$），矩阵缺秩，单天线 GPS 无法观测航向与漂移率。
    3. $S = 0.13$，$\mathrm{NIS} = (-0.9)^2 / 0.13 \approx 6.23 > 3.84$。只能说明预测与观测在统计上显著不一致，不可直接断定观测器损坏，须结合多步均值与滑移残差进一步定责。
    4. $e = -0.4\,\mathrm{m}$，$\mathrm{NEES} = (-0.4)^2 / 0.04 = 4.0$。不能在线计算，因为 NEES 必须依赖真实状态 $x_{\mathrm{true}}$，无动捕真值时实机只能在线监测 NIS。
    5. 简化式给出 $(1 - 0.4)\times 0.25 = 0.1500$；Joseph 形式给出 $(1 - 0.4)^2\times 0.25 + 0.4^2\times 0.09 = 0.1044$，如实刻画了次优增益下的真实方差并保证半正定。

---

## 参考资料

- Jazwinski, A. H. *Stochastic Processes and Filtering Theory*. Academic Press, 1970.
- Bar-Shalom, Y., Li, X. R., & Kirubarajan, T. *Estimation with Applications to Tracking and Navigation*. Wiley, 2001.
- Simon, D. *Optimal State Estimation*. Wiley, 2006.
- Thrun, S., Burgard, W., & Fox, D. *Probabilistic Robotics*. MIT Press, 2005.
- `DM_IMU_EKF` 开源仓库：`qekf.h` / `qekf.c` / `imu.c`。
