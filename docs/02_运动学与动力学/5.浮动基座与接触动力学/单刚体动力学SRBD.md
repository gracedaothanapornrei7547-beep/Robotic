# 单刚体动力学 SRBD

!!! abstract "本章定位"
    - **核心问题与动机**：为什么不能把 18 自由度全身质量阵直接塞进 50–500 Hz 实时优化？如何把轻腿四足机器人压缩成一块刚体（SRBD），并在清晰量化每步近似代价的前提下，经由幂零矩阵指数精确离散与摩擦金字塔线性化得到全局唯一解的凸 QP？
    - **前置依赖**：[CRBA 与 ABA 正动力学](../4.刚体动力学与递归算法/CRBA与ABA正动力学.md)（根节点复合刚体惯量）、[SO(3)、SE(3) 与李代数局部扰动](../../01_数学基础/3.空间数学与李群李代数/SO3与SE3李代数扰动.md)、[状态空间与 ZOH 离散化](../../01_数学基础/4.微分方程与动态系统/状态空间与ZOH离散化.md)。
    - **下游衔接**：SRBD Convex MPC 解出的最优足端反力 $F_i$ 将直接作为 [浮动基座全身动力学](浮动基座全身动力学.md) 1 kHz WBC-QP 的期望接触力输入；当遇到重腿或高空剧烈摆腿工况时，则需升级至 [质心动力学与 CMM](质心动力学与CMM.md)。
    - **配套验证**：`code/dynamics/test_rigid_body_dynamics.py`（$90^\circ$ 偏航惯量旋转与双足俯仰力矩分配数值测试）。

## 1. 为什么在实时 MPC 中要主动丢弃腿部动力学

上一章的 CRBA 和 ABA 可以将 18 自由度浮动基座机器人的瞬时动力学算到双精度零误差，但如果直接把高度耦合的非线性质量阵 $M(q)$ 放进未来 0.3–0.5 秒的多步预测时域里，优化问题立刻沦为**非凸非线性规划（NLP）**——不仅容易陷入局部极小，更无法保证在 50–500 Hz 控制周期内稳定收敛。

对于电机集中布置在髋部、大小腿惯量占总质量比例极小的轻腿四足机器人而言，整机动态特性几乎完全由躯干这一块刚体主宰。**单刚体动力学（Single Rigid Body Dynamics, SRBD）** 做了一次极其果断的工程降维：忽略腿部相对躯干的惯量与动量变化，将整机压缩为一整块固定惯量的刚体，使足端地面反力 $F_1,\dots,F_4$ 成为唯一的控制输入。

但这绝非毫无代价的免费午餐。全篇构建 Convex MPC 所依赖的核心物理假设与对应失效边界必须先行锚定：

| 物理假设 | 所在推导环节 | 失效场景与表现 |
|---|---|---|
| 腿部质量与相对动量可忽略 | §2 单刚体近似 | 重腿机器人、轮腿或腾空大幅甩腿时机身姿态预测严重失真 |
| 足端为理想点接触（无纯力偶） | §2 力矩项仅为 $\sum r_i\times F_i$ | 大平足人形脚掌踩地或机械爪抓握时须补入足底力矩 |
| 机身横滚/俯仰角较小 | §4.1 线性化第一步 | 大坡度爬坡时姿态角速率预测偏慢（见 §3 放大曲线） |
| 机身角速度较低 | §4.1 舍去陀螺力矩 | 高速急转、空中翻腾时横滚/俯仰/偏航出现强烈耦合串扰 |
| 名义轨迹与步态相位预先给定 | §4.1 冻结系数与支撑约束 | 实际状态偏离参考轨较远时预测模型失配，依赖滚动重规划纠偏 |

全篇符号统一如下（重力向量明确写为 $\mathbf{g} = [0, 0, g_z]^T,\ g_z = -9.81\ \mathrm{m/s^2}$，避免与标量混用）：

| 符号 | 维度 | 物理意义 | 单位 |
|---|---|---|---|
| $m$ | 标量 | 整机总质量 | $\mathrm{kg}$ |
| $p,\ v$ | $3\times 1$ | 世界系下质心位置与线速度 | $\mathrm{m},\ \mathrm{m/s}$ |
| $\Theta = [\phi, \theta, \psi]^T$ | $3\times 1$ | ZYX 欧拉角（横滚、俯仰、偏航） | $\mathrm{rad}$ |
| $\omega^W,\ \omega^B$ | $3\times 1$ | 世界系与机体系下的机身角速度 | $\mathrm{rad/s}$ |
| $R = {}^W R_B$ | $3\times 3$ | 机体系到世界系的旋转矩阵 | 无量纲 |
| $I_B,\ I_W$ | $3\times 3$ | 机体系（常阵）与世界系（随姿变化）绕质心惯量张量 | $\mathrm{kg\cdot m^2}$ |
| $F_i,\ r_i = p_{f_i} - p$ | $3\times 1$ | 地面对第 $i$ 足反作用力、质心指向第 $i$ 足端的力臂 | $\mathrm{N},\ \mathrm{m}$ |
| $\mu$ | 标量 | 足地静摩擦系数 | 无量纲 |

## 2. 写对物理：世界系旋转惯量与非线性 SRBD

在谈任何线性化近似之前，必须先把单刚体在世界系中的精确牛顿–欧拉方程写对。难点在于：从 CAD 读取的惯量张量 $I_B$ 只有在机体系 $\{B\}$ 下才是常数；一旦搬到世界系，随着机身转向 $R(t)$，惯量矩阵的表达也随之实时旋转。

利用转动动能标量不变性 $K_{\mathrm{rot}} = \frac{1}{2}(\omega^B)^T I_B \omega^B = \frac{1}{2}(\omega^W)^T (R I_B R^T)\omega^W$，读出世界系惯量 $I_W = R I_B R^T$。对之求时间导数，利用泊松公式 $\dot R = [\omega^W]_\times R$ 与 $\dot R^T = -R^T [\omega^W]_\times$（注意到 $\dot I_B = 0$）：

$$
\dot I_W = \dot R I_B R^T + R I_B \dot R^T = [\omega^W]_\times I_W - I_W [\omega^W]_\times .
$$

再对世界系总角动量 $L = I_W \omega^W$ 求导并代入上式（利用 $\omega^W \times \omega^W = 0$）：

$$
\dot L = I_W \dot\omega^W + \dot I_W \omega^W = I_W \dot\omega^W + [\omega^W]_\times (I_W \omega^W) = I_W \dot\omega^W + \omega^W \times (I_W \omega^W).
$$

多出来的 $\omega^W \times (I_W \omega^W)$ 正是**陀螺力矩**——它不是凭空加上的修正，而是刚体在世界系中转动惯量椭球随动旋转产生的必然导数项。联立质心平动牛顿定律与绕质心转动欧拉定律，得到精确的**非线性 SRBD 方程**：

$$
\boxed{
\begin{aligned}
m\dot v &= \sum_{i=1}^{4} F_i + m\mathbf{g}, \\
I_W \dot\omega^W + \omega^W \times (I_W \omega^W) &= \sum_{i=1}^{4} r_i \times F_i .
\end{aligned}
}\tag{1}
$$

式 (1) 为四足平衡控制提供了一种优雅的解耦手段：==总竖直推力与绕质心力矩可以独立调节==。即便四足合力恰好等于体重 $mg$ 使质心悬浮不动，只要把前后足的竖直反力按一增一减做微调，就能在不扰动质心高度的前提下独立制造俯仰或横滚力矩（如图 1 所示）。

![侧视图：合力不变而力分配差产生俯仰力矩](../../assets/figures/srbd_torque_balance.svg)

*图 1　质心合力与俯仰力矩的独立调节（数值对应 §5 步骤 2）：前足 $55\ \mathrm{N}$ 与后足 $45\ \mathrm{N}$ 合力恰好平衡 $100\ \mathrm{N}$ 重力，力分配差制造 $-2\ \mathrm{N\cdot m}$ 低头力矩*

## 3. 姿态运动学：欧拉角速率逆映射与放大边界

式 (1) 给出了角加速度，但 MPC 预测状态中必须追踪机身姿态角 $\Theta$。切记不可把世界系角速度 $\omega^W$ 直接当成欧拉角时间导数 $\dot\Theta$，因为三根欧拉角转轴并不正交在同一固定系下！

在 ZYX 约定 $R = R_z(\psi)R_y(\theta)R_x(\phi)$ 下，对 $R(t)$ 按乘积法则求导并右乘 $R^T$，借助相似恒等式 $Q[a]_\times Q^T = [Qa]_\times$，可将三轴各自贡献的瞬时旋转轴叠加到世界系：

$$
\omega^W = \dot\psi\,e_z + \dot\theta\,(R_z(\psi)e_y) + \dot\phi\,(R_z(\psi)R_y(\theta)e_x) = E_W(\Theta)\dot\Theta,
$$

其中变换矩阵为：

$$
E_W(\Theta) = \begin{bmatrix}
\cos\psi\cos\theta & -\sin\psi & 0 \\
\sin\psi\cos\theta & \cos\psi & 0 \\
-\sin\theta & 0 & 1
\end{bmatrix}.
$$

左乘 $R_z(\psi)^T$ 消去偏航角 $\psi$ 耦合，立即呈下三角矩阵可直接求逆（要求 $\cos\theta \ne 0$），得到状态方程所需的精确<span class="ekf-key">欧拉角逆映射</span>：

$$
\boxed{
\begin{aligned}
\dot\Theta &= E_W^{-1}(\Theta)\,\omega^W, \\
E_W^{-1}(\Theta) &= \begin{bmatrix}
\dfrac{\cos\psi}{\cos\theta} & \dfrac{\sin\psi}{\cos\theta} & 0 \\[6pt]
-\sin\psi & \cos\psi & 0 \\[4pt]
\cos\psi\tan\theta & \sin\psi\tan\theta & 1
\end{bmatrix}
\end{aligned}
}\tag{2}
$$

式 (2) 直接暴露了欧拉角参数化的几何隐患：$\det E_W = \cos\theta$。当俯仰角 $\theta \to \pm 90^\circ$ 时，横滚轴与偏航轴重合引发**万向节锁**，$1/\cos\theta \to \infty$；即便远未达到 $90^\circ$，$1/\cos\theta$ 也会随着坡度增大迅速放大横滚角速率耦合，为后续小角度线性化划定了明确的舒适区边界（图 2）。

![俯仰角与横滚速率逆映射放大倍数](../../assets/figures/srbd_euler_inverse_amplification.svg)

*图 2　逆映射放大系数 $1/\cos\theta$ 随俯仰角增长的非线性畸变：$15^\circ$ 内仅放大 $3.5\%$（舒适区），$30^\circ$ 时放大至 $1.155$ 倍，$60^\circ$ 翻倍并向 $90^\circ$ 发散*

## 4. 从非线性 SRBD 到实时凸 QP 的五步演化 {: .derivation-heading }

精确物理方程式 (1) 与式 (2) 合在一起仍是非线性的：惯量 $I_W$ 依赖姿态、陀螺项是角速度二次项、重力是常数偏置项。图 3 概括了 Convex MPC 如何从精确模型出发，仅在第三步一次性付出可控的线性化代价，随后零截断误差地离散并组装成严格凸 QP。

![全文中心链：从非线性单刚体到凸 QP](../../assets/figures/srbd_convex_mpc_pipeline.svg)

*图 3　Convex MPC 推导路径：前两步精确建立物理方程，第三步完成三项线性化与重力增广，后两步实现幂零精确离散与凸 QP 组装*

### 4.1 三步线性化与 13 维齐次增广状态

为了让预测模型对足力序列呈纯线性关系，我们执行以下三步近似：

| 线性化步骤 | 数学简化操作 | 放弃的物理项 | 适用边界与警惕条件 |
|---|---|---|---|
| **① 小横滚/俯仰近似** | $E_W^{-1}(\Theta) \approx R_z(\psi)^T$，$I_W \approx R_z(\psi)I_B R_z(\psi)^T$ | $1/\cos\theta$ 与 $\tan\theta$ 耦合、横滚/俯仰对惯量旋转 | **仅要求横滚/俯仰小，偏航角 $\psi$ 可任意大**；大坡度爬坡时失真 |
| **② 舍去陀螺项** | $\dot\omega^W \approx I_W^{-1}\sum_i [r_i]_\times F_i$ | $\omega^W \times (I_W \omega^W)$ | 高速急转、空中翻腾（$\|\omega^W\|\ge 2\ \mathrm{rad/s}$）时不可忽略 |
| **③ 沿名义轨冻结** | 每步提前给定参考 $(\psi_k, I_{W,k}, r_{i,k})$ | 系统矩阵对决策足力 $F_i$ 的隐式依赖 | 实际轨迹大幅偏离参考轨时需靠高频 MPC 滚动重规划纠偏 |

同时，为了消去重力加速度矢量 $\mathbf{g} = [0, 0, g_z]^T$ 带来的仿射常数偏置，巧妙地把标量 $g_z$ 增广为第 13 维状态（满足 $\dot g_z = 0$）。选取状态向量 $x = [\Theta^T,\ p^T,\ (\omega^W)^T,\ v^T,\ g_z]^T \in \mathbb{R}^{13}$ 与控制输入 $u = [F_1^T, F_2^T, F_3^T, F_4^T]^T \in \mathbb{R}^{12}$，将线性化动力学写成齐次线性时变（LTV）系统：

$$
\boxed{\dot x = A_c(\psi)\, x + B_c(\psi, r_{1..4})\, u .} \tag{3}
$$

其中两个系统矩阵具有极其工整的分块稀疏积分链结构（图 4）：

$$
\begin{aligned}
A_c(\psi) &= \begin{bmatrix}
0_3 & 0_3 & R_z(\psi)^T & 0_3 & 0_{3\times 1} \\
0_3 & 0_3 & 0_3 & I_3 & 0_{3\times 1} \\
0_3 & 0_3 & 0_3 & 0_3 & 0_{3\times 1} \\
0_3 & 0_3 & 0_3 & 0_3 & e_z \\
0_{1\times 3} & 0_{1\times 3} & 0_{1\times 3} & 0_{1\times 3} & 0
\end{bmatrix} \in \mathbb{R}^{13\times 13}, \\
B_c(\psi, r_{1..4}) &= \begin{bmatrix}
0_3 & \cdots & 0_3 \\
0_3 & \cdots & 0_3 \\
I_W^{-1}[r_1]_\times & \cdots & I_W^{-1}[r_4]_\times \\
\frac{1}{m} I_3 & \cdots & \frac{1}{m} I_3 \\
0_{1\times 3} & \cdots & 0_{1\times 3}
\end{bmatrix} \in \mathbb{R}^{13\times 12}.
\end{aligned}
$$

![13 维状态的耦合结构](../../assets/figures/srbd_13state_ltv_structure.svg)

*图 4　13 维 LTV 系统的双链积分结构：足力仅直接作用于速度层，经一次积分方才改变位置与姿态*

### 4.2 幂零结构与零阶保持（ZOH）精确离散化

在时间步长 $\Delta t$ 内保持足力常值（ZOH），连续模型式 (3) 精确离散为 $x_{k+1} = A_{d,k} x_k + B_{d,k} u_k$，其中 $A_d = e^{A_c \Delta t}$、$B_d = \bigl(\int_0^{\Delta t} e^{A_c s}ds\bigr)B_c$。令人欣喜的是，观察图 4 的两级积分链：每左乘一次 $A_c$ 仅能将信息从速度向上推进一层；因此 $A_c^2$ 仅剩 $g_z \to v_z \to p_z$ 这一条存活链路，而乘第三次时必彻底断链——==**系统矩阵满足双幂零特性：$A_c^3 \equiv 0$ 且 $A_c^2 B_c \equiv 0$**==！（注意这是两个相互独立的矩阵零化事实，前者截断 $A_d$，后者截断 $B_d$。）

于是无穷矩阵指数级数在二阶项处**精确终止**，完全等价于 Van Loan 增广指数而计算量近乎为零：

$$
\boxed{
\begin{aligned}
A_d &= I_{13} + A_c \Delta t + \frac{1}{2}A_c^2 \Delta t^2, \\
B_d &= B_c \Delta t + \frac{1}{2}A_c B_c \Delta t^2 .
\end{aligned}
}\tag{4}
$$

相比之下，若图省事采用一阶前向欧拉 $A_e = I_{13} + A_c\Delta t,\ B_e = B_c\Delta t$，恰好丢掉了二次项 $\frac{1}{2}A_c^2\Delta t^2$ 与 $\frac{1}{2}A_c B_c\Delta t^2$（步长内匀加速积分出的位姿增量），§5 步骤 5 将演示这一省事在 10 步内如何造成 $10\%$ 的俯仰角预测滞后。同时需明确：式 (4) 的“精确”是针对冻结线性系统式 (3) 而言的，并不消除 §4.1 的非线性线性化偏差。

### 4.3 多步预测展开与内接摩擦金字塔凸 QP

沿预测时域 $N$ 步递推，定义状态转移连乘 $\Phi(k, j) = A_{d,k-1}\cdots A_{d,j}\ (\Phi(k,k)=I)$，将未来状态 $X = [x_1^T,\dots,x_N^T]^T \in \mathbb{R}^{13N}$ 与控制序列 $U = [u_0^T,\dots,u_{N-1}^T]^T \in \mathbb{R}^{12N}$ 组装成稠密预测式 $X = A_{\mathrm{qp}}x_0 + B_{\mathrm{qp}}U$。代入半正定状态跟踪权阵 $L \succeq 0$ 与正定控制正则阵 $K \succ 0$，得严格凸二次代价（Hessian $H = B_{\mathrm{qp}}^T L B_{\mathrm{qp}} + K \succ 0$）：

$$
\begin{aligned}
J &= \frac{1}{2} U^T H U + c^T U + \text{常数}, \\
c^T &= (A_{\mathrm{qp}}x_0 - X_{\mathrm{ref}})^T L B_{\mathrm{qp}}.
\end{aligned}
$$

最后处理足地接触约束。真实的库仑摩擦锥 $\sqrt{F_{i,x}^2 + F_{i,y}^2} \le \mu F_{i,z}$ 为二阶锥（SOCP 约束），无法直接塞入高速 QP 求解器；Convex MPC 将其内接线性化为**四棱摩擦金字塔**：

$$
\begin{aligned}
|F_{i,x}| &\le \mu_{\mathrm{in}} F_{i,z}, \\
|F_{i,y}| &\le \mu_{\mathrm{in}} F_{i,z}, \\
\mu_{\mathrm{in}} &= \frac{\mu}{\sqrt{2}} .
\end{aligned}
$$

当 $F_{i,z} \ge 0$ 时，金字塔角点合力恰好满足 $\sqrt{F_{i,x}^2 + F_{i,y}^2} = \sqrt{2}\,\mu_{\mathrm{in}} F_{i,z} = \mu F_{i,z}$——正方形严格内接于摩擦圆内部（图 5），以牺牲四块月牙形切向余量（沿坐标轴保守约 $29\%$）为代价换取绝不打滑的线性不等式约束。汇总为完整的 Convex MPC 标准凸 QP：

$$
\boxed{
\begin{aligned}
\min_{U}\ &\frac{1}{2}U^T H U + c^T U \\
\text{s.t.}\ &|F_{i,x}^{(k)}| \le \mu_{\mathrm{in}} F_{i,z}^{(k)}, \\
&|F_{i,y}^{(k)}| \le \mu_{\mathrm{in}} F_{i,z}^{(k)}, \\
&F_{\min} \le F_{i,z}^{(k)} \le F_{\max}, \\
&F_i^{(k)} = 0 \ (\text{足 } i \text{ 于第 } k \text{ 步处于摆动相}).
\end{aligned}
}\tag{5}
$$

![摩擦金字塔俯视图：正方形内接于摩擦圆](../../assets/figures/srbd_friction_pyramid.svg)

*图 5　摩擦金字塔截面的保守内接几何（$\mu=0.8, F_z=100\ \mathrm{N}$）：正方形角点合力 $80\ \mathrm{N}$ 刚好贴紧真实摩擦圆边界，单轴上限缩水至 $56.6\ \mathrm{N}$*

## 5. 五步全量数值算例

以下步骤对应 `code/dynamics/test_rigid_body_dynamics.py` 与前文各配图数值，可逐行手算复核：

1. **偏航 $90^\circ$ 世界系惯量旋转**：设机体系惯量 $I_B = \operatorname{diag}(1, 2, 3)\ \mathrm{kg\cdot m^2}$，机身偏航 $\psi = 90^\circ$，则 $I_W = R_z(90^\circ)I_B R_z(90^\circ)^T = \operatorname{diag}(2, 1, 3)\ \mathrm{kg\cdot m^2}$——世界系 $X/Y$ 轴惯量互换，若直接拿 $I_B$ 除世界力矩，角加速度预测立刻错一倍。
2. **双足独立调节俯仰力矩（图 1）**：设 $m=10\ \mathrm{kg},\ I_{W,yy}=0.5\ \mathrm{kg\cdot m^2},\ g_z=-10\ \mathrm{m/s^2}$，前后足力臂 $r_1=[0.2, 0, -0.3]^T,\ r_2=[-0.2, 0, -0.3]^T\ \mathrm{m}$。若 $F_1=[0,0,55]^T\ \mathrm{N},\ F_2=[0,0,45]^T\ \mathrm{N}$，则总竖直合力平衡重力；绕质心净力矩为 $r_1\times F_1 + r_2\times F_2 = [0,-11,0]^T + [0,9,0]^T = [0,-2,0]^T\ \mathrm{N\cdot m}$，产生 $\dot\omega_y = -2/0.5 = -4\ \mathrm{rad/s^2}$ 的低头角加速度。
3. **小角度近似与舍陀螺项的误差量级**：俯仰 $\theta=30^\circ$ 时 $1/\cos 30^\circ = 1.1547$，小角度近似给出的横滚速率比真值低 $13.4\%$（等价于真值比近似高 $15.47\%$）。取步骤 1 的 $I_W=\operatorname{diag}(2,1,3)$ 与 $\omega^W=[1,2,0]^T\ \mathrm{rad/s}$，陀螺力矩 $\omega^W\times(I_W\omega^W) = [0,0,-2]^T\ \mathrm{N\cdot m}$，量级已与控制调节力矩相当。
4. **摩擦金字塔数值余量（图 5）**：$\mu = 0.8$ 时 $\mu_{\mathrm{in}} = 0.8/\sqrt{2} \approx 0.5657$。当 $F_{i,z}=100\ \mathrm{N}$ 时单轴上限 $56.6\ \mathrm{N}$，角点合力 $\sqrt{56.6^2+56.6^2}=80.0\ \mathrm{N}=\mu F_{i,z}$。沿坐标轴方向比圆边界保守约 $29\%$。
5. **10 步 ZOH 精确离散 vs 前向欧拉对比（图 6）**：取 $12\ \mathrm{kg}$ 四足（Go2 量级，$I_{W,yy}=0.26\ \mathrm{kg\cdot m^2}$，足端前后力臂 $\pm 0.19\ \mathrm{m}$，步长 $\Delta t=0.025\ \mathrm{s}$）。在悬停平衡基础上前双足各 $+5\ \mathrm{N}$、后双足各 $-5\ \mathrm{N}$ 持续 10 步，产生俯仰力矩增量 $\Delta\tau_y = -3.8\ \mathrm{N\cdot m}$、角加速度 $\alpha = -14.62\ \mathrm{rad/s^2}$。$t = 0.25\ \mathrm{s}$ 时两者角速度同为 $-3.65\ \mathrm{rad/s}$，但精确 ZOH 离散（式 (4)）给出的俯仰角变化量为 $\frac{1}{2}\alpha t^2 = -26.17^\circ$，而前向欧拉滞后为 $\alpha\Delta t^2(0+1+\cdots+9) = -23.55^\circ$——整整丢掉 $2.62^\circ$（$10\%$ 面积）。（注：此处 $-26^\circ$ 旨在对比冻结线性系统内的离散截断误差，真实大俯仰已超出小角度近似舒适区。）

![俯仰角预测：ZOH 精确离散与前向欧拉对比](../../assets/figures/srbd_zoh_vs_euler_pitch.svg)

*图 6　10 步连续预测下 ZOH 精确离散（绿）与一阶前向欧拉（红）的俯仰角轨迹对比：丢掉二次项造成 $10\%$ 的系统性积分滞后*

## 6. 工况边界、升级路线与工程红线

| 实际运行工况 | SRBD 线性化表现 | 核心瓶颈 | 推荐升级路线 |
|---|---|---|---|
| 平地小跑/行走（$\|\phi\|,\|\theta\| < 15^\circ$） | 极佳，可跑 500 Hz | 轻腿惯量可忽略 | 标准 13 维 Convex MPC |
| 中大坡度爬坡（$\|\theta\| \ge 25^\circ$） | 姿态响应预测偏慢 | $1/\cos\theta$ 放大与惯量偏转 | 用实时 $R(\Theta)$ 更新 $I_W$ 与 $E_W^{-1}$ |
| 急转/空中特技（$\|\omega^W\| > 2\ \mathrm{rad/s}$） | 横滚/偏航严重耦合串扰 | 陀螺力矩 $\omega\times(I_W\omega)$ 不可舍 | 升级至迭代 SQP/DDP 非线性 MPC |
| 重腿/轮腿/腾空大力摆腿 | 机身姿态反冲预测失真 | 忽略腿部相对角动量交换 | 升级至 [质心动力学与 CMM](质心动力学与CMM.md) |

!!! warning "SRBD 工程落地六条红线"
    1. **力臂方向写反**：$r_i = p_{f_i} - p$ 必须从质心指向足端；写反会使全部力矩负号翻转，MPC 正反馈瞬间翻车。
    2. **混用机体系与世界系量**：$r_i, F_i, \omega^W, I_W$ 必须统一在世界系（或水平偏航对齐系），禁止拿机体系足端坐标叉乘世界系足力。
    3. **直接把 $\omega^W$ 当欧拉角导数**：必须左乘 $R_z(\psi)^T$ 或完整的 $E_W^{-1}(\Theta)$（式 (2)）。
    4. **混淆“精确离散”与“精确物理模型”**：式 (4) 仅对冻结系数的线性 LTV 系统无离散截断误差，并不消除小角度与舍陀螺的物理线性化误差。
    5. **摩擦金字塔系数叠乘双倍保险**：$\mu_{\mathrm{in}} = \mu/\sqrt{2}$ 已将单轴摩擦保守缩减 $29\%$，切勿再额外盲目打折把可用摩擦切空。
    6. **百分比分母混淆**：步骤 3 中近似偏低 $13.4\%$ 与真值偏高 $15.47\%$ 是同一比例互换分母的表述，报告误差务必写明基准。

### 自测题

1. 偏航角旋转 $90^\circ$ 后，为何不能直接用机体系惯量 $I_B$ 计算世界系角加速度？
2. Convex MPC 将非线性 SRBD 化为线性凸 QP 时付出了哪三项近似代价？各自何时崩溃？
3. 为何要把重力 $g_z$ 增广为第 13 维状态，而不是保留仿射常数项 $x_{k+1}=A_dx_k+B_du_k+d$？
4. 式 (4) 的 $B_d$ 级数为何在二阶项终止？仅凭 $A_c^3 \equiv 0$ 能推出它吗？
5. 当 $\mu=0.8,\ F_{i,z}=100\ \mathrm{N}$ 时，金字塔约束允许的最大斜向切向合力与沿 $x$ 轴最大分力各是多少？

??? example "参考解析"
    - **第 1 题**：世界系惯量张量遵循相似旋转律 $I_W = R I_B R^T$。偏航 $90^\circ$ 时 $I_{W,xx}$ 与 $I_{W,yy}$ 互换，直接用 $I_B$ 会使横滚和俯仰角加速度预测错差一倍（步骤 1）。
    - **第 2 题**：① 小横滚/俯仰近似（大坡度崩溃）；② 舍陀螺项（高角速度急转/翻腾崩溃）；③ 沿名义轨迹冻结系数（实机大幅偏离参考轨时失配，靠滚动重规划纠偏）。
    - **第 3 题**：增广后状态方程化为纯齐次线性形式 $\dot x = A_c x + B_c u$，可直接复用幂零矩阵指数闭式解与标准稠密预测展开，免去额外追踪逐拍偏置项 $d_k$。
    - **第 4 题**：$B_d = B_c\Delta t + \frac{1}{2}A_c B_c\Delta t^2 + \frac{1}{6}A_c^2 B_c\Delta t^3 + \cdots$ 的截断依赖独立条件 $A_c^2 B_c \equiv 0$（因为 $B_c$ 只进速度行，$A_c B_c$ 落在位置/姿态行，再乘 $A_c$ 归零），仅靠 $A_c^3 \equiv 0$ 无法保证 $B_d$ 在二阶终止。
    - **第 5 题**：沿 $45^\circ$ 角点合力最大，恰好等于摩擦圆半径 $\sqrt{56.6^2+56.6^2}=80.0\ \mathrm{N}$；沿 $x$ 轴或 $y$ 轴单向仅允许 $\mu_{\mathrm{in}} F_z = 56.6\ \mathrm{N}$，比真实摩擦圆保守约 $29\%$。

## 7. 参考资料

- Di Carlo, J., et al. "Dynamic Locomotion in the MIT Cheetah 3 Through Convex Model-Predictive Control." *IEEE/RSJ IROS*, 2018.
- Winkler, A. W., et al. "Gait and Trajectory Optimization for Legged Systems Through Phase-Based End-Effector Parameterization." *IEEE RA-L*, 2018.
- Featherstone, R. *Rigid Body Dynamics Algorithms*. Springer, 2008.
- Murray, R. M., Li, Z., Sastry, S. S. *A Mathematical Introduction to Robotic Manipulation*. CRC Press, 1994.
