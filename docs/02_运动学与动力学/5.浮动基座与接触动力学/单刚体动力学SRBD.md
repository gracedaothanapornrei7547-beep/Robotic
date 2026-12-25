# 单刚体动力学 SRBD

!!! abstract "本章定位"
    - **解决什么问题**：面向四足机器人 50–500 Hz 实时 Convex MPC，忽略轻腿相对动量，沿着“**世界系惯量旋转与非线性 SRBD → ZYX 欧拉角逆映射 → 三步线性化与 13 维齐次状态空间 → Van Loan ZOH 精确离散与多步凸 QP**”构建可直接送入 OSQP/qpOASES 求解的线性预测模型。
    - **范围与前置**：前置 [SO3 与 SE3 李代数扰动](../../01_数学基础/3.空间数学与李群李代数/SO3与SE3李代数扰动.md) 与 [状态空间与 ZOH 离散化](../../01_数学基础/4.微分方程与动态系统/状态空间与ZOH离散化.md)；正文聚焦单刚体近似模型（完整 18 维与 6 维动量模型见 [浮动基座全身动力学](浮动基座全身动力学.md) 与 [质心动力学与 CMM](质心动力学与CMM.md)），算例均在 `code/dynamics/test_rigid_body_dynamics.py` 通过双精度核验。
    - **下游衔接**：本章 Convex MPC 实时解出的最优足力 $F_c^{\mathrm{MPC}}$ 直接送入 [浮动基座全身动力学](浮动基座全身动力学.md) 的 1 kHz WBC-QP 反解 12 路电机力矩。

## 1. 全章主线与符号约定

在 50–500 Hz 下规划足端反力时，直接携带 18 自由度全身质量阵 $M(q)$ 会变成高度非凸规划。鉴于轻腿四足绝大部分质量集中在机身，**单刚体动力学（SRBD）**忽略腿部相对动量（等价于在 [质心动力学与 CMM](质心动力学与CMM.md) 中令 $A_j\dot q_j \to 0$），将 18 维问题压缩为可实时求全局最优的 13 维凸 QP。全章围绕这一目标分四步推进：

- **§2.1 世界系惯量旋转与非线性 SRBD**：导出 $I_W = R I_B R^T$、$\dot I_W$ 与完整的单刚体平动/转动方程。
- **§2.2 ZYX 欧拉角导数与角速度逆映射**：建立 $\dot\Theta$ 与 $\omega^W$ 的精确换算 $E_W^{-1}(\Theta)$，看清大俯仰角下 $1/\cos\theta$ 放大与万向节锁边界。
- **§2.3 三步线性化与 13 维齐次状态空间**：通过小角度近似、舍去陀螺项、沿名义轨冻结系数并增广重力 $g_z$，得到无常数偏移的齐次 LTV 系统 $\dot x = A_c x + B_c u$。
- **§2.4 Van Loan ZOH 离散化与多步 QP**：利用 $A_c^3 \equiv 0$ 零截断误差离散并展开多步凸 QP，最后在 **§3** 用 12 kg 四足参数量化验证 ZOH 与前向欧拉的精度差异。

| 符号 | 维度 | 物理意义 | 单位 |
|---|---|---|---|
| $m$ | 标量 | 整机总质量 | $\mathrm{kg}$ |
| $p, v$ | $3\times 1$ | 世界系下质心位置与线速度 | $\mathrm{m},\;\mathrm{m/s}$ |
| $\Theta = [\phi, \theta, \psi]^T$ | $3\times 1$ | ZYX 欧拉角（roll, pitch, yaw） | $\mathrm{rad}$ |
| $\omega^W$ | $3\times 1$ | 世界系下机身角速度 | $\mathrm{rad/s}$ |
| $I_B, I_W$ | $3\times 3$ | 机体系（常量）与世界系下的质心惯量张量 | $\mathrm{kg\cdot m^2}$ |
| $F_i$ | $3\times 1$ | 世界系下地面对第 $i$ 支撑足的作用反力 | $\mathrm{N}$ |
| $r_i = p_{f_i} - p$ | $3\times 1$ | 质心指向第 $i$ 足端的力臂向量 | $\mathrm{m}$ |
| $\mu$ | 标量 | 足地静摩擦系数 | 无量纲 |

## 2. 核心数学推导

全节各小节之间的输入输出与推导依赖如下：

![SRBD 到 Convex MPC 凸 QP 建模流水线](../../assets/figures/srbd_convex_mpc_pipeline.svg)

### 2.1 世界系惯量变换与非线性 SRBD 方程

对于轻腿四足机器人，若忽略腿部相对运动带来的附加动量并将整机近似为一块**单刚体（SRBD）**，就能彻底摆脱全身关节角度耦合，换取实时 Convex MPC 所需的极简预测模型（后文 [质心动力学与 CMM](质心动力学与CMM.md) 会从完整 6 维质心动量视角严格给出这一近似的退化边界）。构建 SRBD 的第一步，是把机体系常惯量 $I_B$ 旋转到世界系并求其时间导数，从而导出完整的非线性平动与转动方程。设旋转矩阵 $R = {}^W R_B \in SO(3)$，则机体系角速度为 $\omega^B = R^T\omega^W$。转动动能标量与坐标系无关：

$$
K_{\mathrm{rot}} = \frac{1}{2}(R^T\omega^W)^T I_B (R^T\omega^W) = \frac{1}{2}(\omega^W)^T(R I_B R^T)\omega^W
\implies I_W = R I_B R^T
$$

机体系惯量 $I_B$ 为常量（$\dot I_B = 0$），但<span class="ekf-key">世界系惯量 $I_W = R I_B R^T$ 随姿态实时变化</span>。由空间角速度泊松方程 $\dot R = [\omega^W]_\times R$，对其转置并利用反对称性质 $[\omega^W]_\times^T = -[\omega^W]_\times$ 得 $\dot R^T = R^T[\omega^W]_\times^T = -R^T[\omega^W]_\times$。据此逐项对 $I_W = R I_B R^T$ 求时间导数：

$$
\begin{aligned}
\dot I_W
&= \dot R I_B R^T + R \underbrace{\dot I_B}_{=0} R^T + R I_B \dot R^T \\
&= [\omega^W]_\times (R I_B R^T) - (R I_B R^T)[\omega^W]_\times \\
&= [\omega^W]_\times I_W - I_W [\omega^W]_\times
\end{aligned}
$$

再对世界系总角动量 $L = I_W\omega^W$ 求时间导数，并代入上式展开：

$$
\begin{aligned}
\dot L
&= I_W\dot\omega^W + \dot I_W \omega^W \\
&= I_W\dot\omega^W + \bigl([\omega^W]_\times I_W - I_W[\omega^W]_\times\bigr)\omega^W \\
&= I_W\dot\omega^W + [\omega^W]_\times(I_W\omega^W) - I_W\underbrace{(\omega^W \times \omega^W)}_{=0} \\
&= I_W\dot\omega^W + \omega^W \times (I_W\omega^W)
\end{aligned}
$$

结合线动量定理与绕质心角动量定理（点接触无纯力偶、均匀重力过总质心），得完整非线性 SRBD 方程：

$$
\begin{aligned}
m\dot v &= \sum_{i=1}^4 F_i + m g \\
I_W \dot\omega^W + \omega^W \times (I_W \omega^W) &= \sum_{i=1}^4 r_i \times F_i
\end{aligned}
$$

即使总竖直合力 $\sum F_{iz} = mg$（质心高度不变），<span class="ekf-key">微调前后足力分配差值即可在不改变总合力的情况下独立产生俯仰/横滚力矩修正姿态</span>。

![浮动基座 SRBD 力矩平衡示意](../../assets/figures/srbd_torque_balance.svg)

### 2.2 ZYX 欧拉角导数与世界角速度映射

上一节的非线性 SRBD 给出了世界系角加速度 $\dot\omega^W$，但 Convex MPC 还需要把机身姿态角 $\Theta = [\phi, \theta, \psi]^T$ 纳入状态向量。由于三维角速度并不是欧拉角的直接时间导数（$\omega^W \neq \dot\Theta$），必须先推导两者的精确映射矩阵 $E_W(\Theta)$ 及其逆映射，才能把姿态运动学写进状态空间方程。对 $R = R_z(\psi)R_y(\theta)R_x(\phi)$ 用乘积法则求导，并利用单轴旋转导数 $\dot R_z = \dot\psi[e_z]_\times R_z$、$\dot R_y = \dot\theta[e_y]_\times R_y$、$\dot R_x = \dot\phi[e_x]_\times R_x$（其中 $e_x, e_y, e_z$ 为标准基向量）：

$$
\dot R = \dot\psi[e_z]_\times R + \dot\theta R_z[e_y]_\times R_y R_x + \dot\phi R_z R_y[e_x]_\times R_x
$$

右乘 $R^T = R_x^T R_y^T R_z^T$ 消去右侧因子，并对中间两项反复应用正交相似恒等式 $Q[a]_\times Q^T = [Qa]_\times$：

$$
[\omega^W]_\times = \dot R R^T = \bigl[\dot\psi\, e_z + \dot\theta\, (R_z e_y) + \dot\phi\, (R_z R_y e_x)\bigr]_\times
$$

依次算出三个投影轴列向量：$e_z = [0, 0, 1]^T$、$R_z(\psi)e_y = [-\sin\psi,\; \cos\psi,\; 0]^T$、$R_z(\psi)R_y(\theta)e_x = [\cos\psi\cos\theta,\; \sin\psi\cos\theta,\; -\sin\theta]^T$，按 $[\dot\phi, \dot\theta, \dot\psi]^T$ 顺序写成矩阵即得：

$$
\omega^W = E_W(\Theta)\dot\Theta =
\begin{bmatrix}
\cos\psi\cos\theta & -\sin\psi & 0 \\
\sin\psi\cos\theta & \cos\psi & 0 \\
-\sin\theta & 0 & 1
\end{bmatrix}
\begin{bmatrix} \dot\phi \\ \dot\theta \\ \dot\psi \end{bmatrix}
$$

两边左乘 $R_z(\psi)^T$ 消去偏航耦合（因为 $\cos^2\psi + \sin^2\psi = 1$）：

$$
R_z(\psi)^T \omega^W =
\begin{bmatrix}
\cos\theta & 0 & 0 \\
0 & 1 & 0 \\
-\sin\theta & 0 & 1
\end{bmatrix}
\begin{bmatrix} \dot\phi \\ \dot\theta \\ \dot\psi \end{bmatrix}
$$

第一行直接除以 $\cos\theta$、第二行直接读出 $\dot\theta$、第三行移项回代，得非万向节锁区域（$\cos\theta \neq 0$，即 $\theta \neq \pm 90^\circ$）的精确逆映射：

$$
\begin{aligned}
\dot\phi &= \frac{(R_z^T\omega^W)_x}{\cos\theta}, \\
\dot\theta &= (R_z^T\omega^W)_y, \\
\dot\psi &= (R_z^T\omega^W)_z + \sin\theta\,\dot\phi
\end{aligned}
$$

当 $\theta = \pm 90^\circ$ 时，矩阵行列式 $\det(E_W) = \cos\theta = 0$，横滚轴与偏航轴重合发生万向节锁，此时须<span class="ekf-key">切换为四元数或 $SO(3)$ 李代数误差状态</span>（见 [浮动基座全身动力学](浮动基座全身动力学.md) 第 1.1 节）。

### 2.3 Convex MPC 三步线性化与显式 13 维状态空间

动力学与姿态运动学虽已齐备，但包含姿态依赖的 $I_W$、二次陀螺项 $\omega^W\times(I_W\omega^W)$ 以及重力常数偏移，直接优化属于非凸 NLP，难以在 50–100 Hz 下实时求全局最优。为了将其化简为标准线性时变（LTV）齐次系统并送入凸 QP 求解器（如 MIT Cheetah 3 Convex MPC），<span class="ekf-key">在每个预测步实施“小角度近似 + 舍去陀螺项 + 沿名义轨冻结系数”三项线性化</span>：

1. **小俯仰/横滚近似**：取 $\dot\Theta \approx R_z(\psi)^T\omega^W$ 与 $I_W \approx R_z(\psi) I_B R_z(\psi)^T$。
2. **忽略陀螺耦合项**：低角速度下舍去 $\omega^W \times (I_W\omega^W)$，令 $\dot\omega^W \approx I_W^{-1}\sum_i [r_i]_\times F_i$。
3. **预设参考轨道冻结系数**：沿名义轨提前冻结每个预测步的 $(\psi_k, I_{W,k}, r_{i,k})$，使 $(A_k, B_k)$ 与决策变量 $F_i$ 解耦。

<span class="ekf-key">将重力 $g_z = -9.81\;\mathrm{m/s^2}$ 增广为第 13 维状态</span>（$\dot g_z = 0$），取 $x = [\Theta^T,\; p^T,\; (\omega^W)^T,\; v^T,\; g_z]^T \in \mathbb{R}^{13}$、$u = [F_1^T, F_2^T, F_3^T, F_4^T]^T \in \mathbb{R}^{12}$，得到无常数偏移项的齐次 LTV 系统 $\dot x = A_c(\psi)x + B_c(\psi, r_{1..4})u$，其中系统矩阵与输入矩阵分别为：

$$
\begin{aligned}
A_c(\psi) &= \begin{bmatrix}
0_3 & 0_3 & R_z(\psi)^T & 0_3 & 0_{3\times 1} \\
0_3 & 0_3 & 0_3 & I_3 & 0_{3\times 1} \\
0_3 & 0_3 & 0_3 & 0_3 & 0_{3\times 1} \\
0_3 & 0_3 & 0_3 & 0_3 & e_z \\
0_{1\times 3} & 0_{1\times 3} & 0_{1\times 3} & 0_{1\times 3} & 0
\end{bmatrix} \in \mathbb{R}^{13\times 13} \\[8pt]
B_c(\psi, r_{1..4}) &= \begin{bmatrix}
0_3 & \cdots & 0_3 \\
0_3 & \cdots & 0_3 \\
I_W^{-1}[r_1]_\times & \cdots & I_W^{-1}[r_4]_\times \\
\frac{1}{m}I_3 & \cdots & \frac{1}{m}I_3 \\
0_{1\times 3} & \cdots & 0_{1\times 3}
\end{bmatrix} \in \mathbb{R}^{13\times 12}
\end{aligned}
$$

其中 $e_z = [0, 0, 1]^T$（对应状态行 11，即 $v_z$ 的导数 $\dot v_z = g_z$）。

![Convex MPC 13 维齐次状态空间结构](../../assets/figures/srbd_13state_ltv_structure.svg)

### 2.4 ZOH 精确离散化与多步 QP 预测展开

连续时间 13 维齐次状态方程 $\dot x = A_c x + B_c u$ 已经成型，但数字 MPC 只能在固定步长 $\Delta t$ 的离散采样点上优化足力序列 $[u_0, \dots, u_{N-1}]$。本节的任务是将连续模型无截断误差地离散化为 $x_{k+1} = A_d x_k + B_d u_k$，并沿预测时域展开为可直接送入 OSQP/qpOASES 的稠密凸 QP。衔接模块 01 第 4 章 [状态空间与 ZOH 离散化](../../01_数学基础/4.微分方程与动态系统/状态空间与ZOH离散化.md)，对增广矩阵做 Van Loan 矩阵指数运算即可同时得到零阶保持（ZOH）精确离散矩阵 $(A_d, B_d)$：

$$
\begin{aligned}
\exp\!\left(\begin{bmatrix} A_c & B_c \\ 0 & 0 \end{bmatrix}\Delta t\right) &= \begin{bmatrix} A_d & B_d \\ 0 & I_{12} \end{bmatrix}, \\
x_{k+1} &= A_{d,k} x_k + B_{d,k} u_k
\end{aligned}
$$

由于该 13 维双积分链矩阵满足<span class="ekf-key">三阶幂零性 $A_c^3 \equiv 0$</span>，Van Loan 泰勒级数在二次项后**精确终止，零截断误差**：

$$
\begin{aligned}
A_d &= I_{13} + A_c\Delta t + \frac{1}{2}A_c^2\Delta t^2 \\
B_d &= B_c\Delta t + \frac{1}{2}A_c B_c\Delta t^2
\end{aligned}
$$

相比之下，一阶前向欧拉 $A_e = I_{13} + A_c\Delta t,\; B_e = B_c\Delta t$ 恰好丢失了这两个二次积分项；在典型 $\Delta t = 0.025\;\mathrm{s}$ 预测步长下，前向欧拉仅需 10 步就会在俯仰角预测上产生约 $10\%$ 的滞后误差。

在预测时域 $N$ 内从 $x_0$ 逐级递推：

$$
\begin{aligned}
x_1 &= A_d x_0 + B_d u_0 \\
x_2 &= A_d x_1 + B_d u_1 = A_d^2 x_0 + A_d B_d u_0 + B_d u_1 \\
&\;\;\vdots \\
x_N &= A_d^N x_0 + \sum_{j=0}^{N-1} A_d^{N-1-j} B_d u_j
\end{aligned}
$$

堆叠未来状态 $X = [x_1^T, \dots, x_N^T]^T \in \mathbb{R}^{13N}$ 与控制序列 $U = [u_0^T, \dots, u_{N-1}^T]^T \in \mathbb{R}^{12N}$，得到下三角块稠密预测方程（时变 LTV 情形将 $A_d^k$ 替换为连乘 $\prod A_{d,i}$）：

$$
X =
\underbrace{\begin{bmatrix} A_d \\ A_d^2 \\ \vdots \\ A_d^N \end{bmatrix}}_{A_{\mathrm{qp}}} x_0
+
\underbrace{\begin{bmatrix}
B_d & 0 & \cdots & 0 \\
A_d B_d & B_d & \cdots & 0 \\
\vdots & \vdots & \ddots & \vdots \\
A_d^{N-1} B_d & A_d^{N-2} B_d & \cdots & B_d
\end{bmatrix}}_{B_{\mathrm{qp}}} U
$$

结合状态跟踪权重 $L \succeq 0$ 与足力正则权重 $K \succ 0$，即化为模块 03 讨论的标准凸 QP：

$$
\begin{aligned}
& \min_{U} \\
& \frac{1}{2}(X - X_{\mathrm{ref}})^T L (X - X_{\mathrm{ref}}) + \frac{1}{2} U^T K U \\
&\quad \text{s.t.} \\
& |F_{i,x}^{(k)}| \le \mu_{\mathrm{in}} F_{i,z}^{(k)}, \\
|F_{i,y}^{(k)}| &\le \mu_{\mathrm{in}} F_{i,z}^{(k)} \\
& F_{\min} \le F_{i,z}^{(k)} \le F_{\max} \\
& F_i^{(k)} = 0 \quad (\text{若足 } i \text{ 在第 } k \text{ 步处于摆动相})
\end{aligned}
$$

其中三组约束依次为内接摩擦金字塔（$\mu_{\mathrm{in}}=\mu/\sqrt{2}$）、单边接触法向力边界与步态调度硬约束。

!!! derivation "核心推导结论 · 13 维 SRBD Convex MPC 闭环骨架"
    1. **三步线性化 + 重力增广**：小俯仰/横滚近似、舍去陀螺项、沿参考轨冻结系数并增广 $g_z$，得到无仿射偏置的 13 维齐次 LTV 系统 $\dot x = A_c x + B_c u$。
    2. **精确离散与凸约束**：由 $A_c^3 \equiv 0$ 导出精确二次 ZOH 离散 $(A_d, B_d)$，结合内接摩擦金字塔 $|F_{i,x}|, |F_{i,y}| \le (\mu/\sqrt{2})F_{i,z}$ 与摆动足 $F_i=0$ 即可送入标准凸 QP 求解器。

## 3. 完整数值算例

**步骤 1：惯量变换（$\psi = 90^\circ$）**。设 $I_B = \operatorname{diag}(1, 2, 3)\;\mathrm{kg\cdot m^2}$，代入 $R_z(90^\circ)$：

$$
\begin{aligned}
I_W &= R_z(90^\circ) I_B R_z(90^\circ)^T \\[4pt]
&= \begin{bmatrix} 0 & -1 & 0 \\ 1 & 0 & 0 \\ 0 & 0 & 1 \end{bmatrix}
\begin{bmatrix} 1 & 0 & 0 \\ 0 & 2 & 0 \\ 0 & 0 & 3 \end{bmatrix}
\begin{bmatrix} 0 & 1 & 0 \\ -1 & 0 & 0 \\ 0 & 0 & 1 \end{bmatrix} \\[4pt]
&= \operatorname{diag}(2, 1, 3)\;\mathrm{kg\cdot m^2}
\end{aligned}
$$

世界系 $X/Y$ 轴等效惯量直接互换，不可沿用 $I_B$。

**步骤 2：双足俯仰力矩**。取 $m=10\;\mathrm{kg}$、$I_{W,yy}=0.5\;\mathrm{kg\cdot m^2}$、$g=10\;\mathrm{m/s^2}$，前后足 $r_1=[0.2,0,-0.3]^T,\; F_1=[0,0,55]^T$ 与 $r_2=[-0.2,0,-0.3]^T,\; F_2=[0,0,45]^T$。竖直合力 $\sum F + mg = 0$（高度保持）；俯仰力矩 $r_1\times F_1 + r_2\times F_2 = [0, -11, 0]^T + [0, 9, 0]^T = [0, -2, 0]^T\;\mathrm{N\cdot m}$，故 $\dot\omega_y = -2/0.5 = -4\;\mathrm{rad/s^2}$。

**步骤 3：大姿态与陀螺项误差量级**。俯仰 $\theta = 30^\circ$（$\cos 30^\circ = 0.8660$）时忽略 $1/\cos\theta$ 会令横滚速率预测值仅为真值的 $86.6\%$（偏低 $13.4\%$，即真值比近似值高出 $15.47\%$）；在 $I_W = \operatorname{diag}(2,1,3)$、$\omega^W=[1,2,0]^T$ 下，陀螺项 $\omega^W \times (I_W\omega^W) = [0,0,-2]^T\;\mathrm{N\cdot m}$，高速工况下已与普通足端调节力矩同量级。

**步骤 4：12 kg 四足（Go2 量级）ZOH vs 前向欧拉对比**。取 $I_B = \operatorname{diag}(0.07, 0.26, 0.24)\;\mathrm{kg\cdot m^2}$、足端力臂 $[\pm 0.19, \pm 0.14, -0.30]^T\;\mathrm{m}$、步长 $\Delta t = 0.025\;\mathrm{s}$。悬停平衡时 $|x_1 - x_0| = 2.78\times 10^{-17}$；前双足各 $+5\;\mathrm{N}$、后双足各 $-5\;\mathrm{N}$ 持续 10 步（$0.25\;\mathrm{s}$）后，角速度均为 $\omega_y = -3.6538\;\mathrm{rad/s}$，但 ZOH 俯仰角为 $-26.17^\circ$、前向欧拉仅 $-23.55^\circ$（滞后误差 $2.62^\circ$）。下图定量对比了两种离散化方法在 10 步预测内的俯仰角响应曲线：

![12 kg 四足（dt = 0.025 s，10 步）：ZOH 精确离散化 vs 一阶前向欧拉俯仰角](../../assets/figures/srbd_zoh_vs_euler_pitch.svg)

## 4. 验证覆盖与适用边界

仓库脚本 `code/dynamics/test_rigid_body_dynamics.py` 已核验 $90^\circ$ 偏航惯量旋转、双足俯仰算例以及 13 维 Van Loan ZOH 离散化悬停平衡与俯仰步进精度。不同工况下的 SRBD 适用边界与升级路线如下：

| 工况条件 | SRBD 线性化表现 | 误差主因 | 模型升级路线 |
|---|---|---|---|
| **平地小跑/慢走（$|\phi|,|\theta|<15^\circ$）** | 精度高，500 Hz 稳定 | 腿部惯量可忽略 | 标准 13 维 Convex MPC |
| **中大坡度爬坡（$|\theta|\ge 25^\circ$）** | 姿态预测偏慢 | $1/\cos\theta$ 偏离 $1$ | 用完整 $R(\Theta)$ 更新 $I_W$ 与 $E_W^{-1}$ |
| **急转/高速空翻（$\|\omega^W\|>2\;\mathrm{rad/s}$）** | 偏航/横滚串扰 | 忽略陀螺耦合项 | 非线性 MPC（SQP/DDP） |
| **重腿/轮腿/腾空甩腿** | 姿态反冲预测失真 | 忽略内部动量交换 | 升级至 [质心动力学与 CMM](质心动力学与CMM.md) |

## 5. 易混概念与工程红线

!!! warning "高频错误排查清单"
    1. **力臂定义方向弄反**：<span class="ekf-key">$r_i = p_{f_i} - p_{\mathrm{com}}$ 必须从质心指向足端</span>；反写成 $p_{\mathrm{com}} - p_{f_i}$ 会令全部力矩符号反转。
    2. **混用参考坐标系**：$r_i, F_i, \omega^W, I_W$ 必须统一在世界系（或水平航向对齐系），错把机体系足端坐标叉乘世界系足力会产生致命偏差。
    3. **直接把 $\omega^W$ 当欧拉角导数 $\dot\Theta$**：即便水平小角度也需左乘 $R_z(\psi)^T$ 旋转偏航角；大俯仰爬坡必须用完整 $E_W^{-1}(\Theta)$。
    4. **摩擦锥写成二次锥导致 QP 失效**：二阶锥 $\sqrt{F_x^2 + F_y^2} \le \mu F_z$ 是 SOCP 约束而非线性约束；在 Convex MPC 中需采用内接摩擦金字塔 $|F_x| \le \mu_{\mathrm{in}} F_z,\; |F_y| \le \mu_{\mathrm{in}} F_z$（取 $\mu_{\mathrm{in}} = \mu/\sqrt{2}$ 保守内接）。

## 6. 自测题

1. 为什么在 $90^\circ$ 偏航后不能直接拿机体系惯量 $I_B$ 对世界角加速度做除法？
2. Convex MPC 为了将非线性 SRBD 写成线性 QP，做了哪三项关键近似？
3. 为什么 Convex MPC 常把重力 $g_z$ 增广为第 13 维状态，而不是写成仿射项 $x_{k+1} = Ax_k + Bu_k + d$？
4. 在 $\Delta t = 0.025\;\mathrm{s}$ 时，为什么建议用 Van Loan 矩阵指数 ZOH 离散化而不是一阶前向欧拉？

??? info "自测参考解析（点击展开核对）"
    - **第 1 题**：惯量按 $I_W = R I_B R^T$ 变换。偏航 $90^\circ$ 时 $I_{W,xx}$ 与 $I_{W,yy}$ 互换，直接用 $I_B$ 会使横滚/俯仰角加速度预测严重失真。
    - **第 2 题**：① 小俯仰/横滚角近似（$\dot\Theta \approx R_z^T\omega^W$、$I_W \approx R_z I_B R_z^T$）；② 忽略陀螺项 $\omega^W\times(I_W\omega^W)$；③ 沿参考轨冻结 $(\psi_k, I_{W,k}, r_{i,k})$。
    - **第 3 题**：增广 $g_z$（$\dot g_z = 0$）后系统变为纯粹齐次线性形式 $\dot x = A_c x + B_c u$，可以直接套用标准 Van Loan 矩阵指数与 $X = A_{\mathrm{qp}} x_0 + B_{\mathrm{qp}} U$ 展开公式，省去每步追踪常数偏置向量 $d_k$ 的麻烦。
    - **第 4 题**：前向欧拉忽略了 $\frac{1}{2}A_c B_c\Delta t^2$ 二阶位置/姿态积分项，10 步内就会产生约 $10\%$ 的角度滞后；ZOH 对分段常值足力输入是精确解。
