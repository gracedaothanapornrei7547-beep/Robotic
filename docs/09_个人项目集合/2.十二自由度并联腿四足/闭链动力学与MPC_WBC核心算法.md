# 十二自由度并联腿四足：闭链动力学与 MPC + WBC 核心算法

!!! abstract "本章定位"
    - **核心问题**：将五连杆闭链的 8 个被动关节精确消元并累加 17 个刚体与 12 个转子反射惯量，推导出 18-DoF 分块动力学方程，并让 41.7 Hz 13 态 SRBD-MPC 与 500 Hz $30\times 38$ `WeightedWbc` 共用同一个零堆分配定长 `AdmmQpSolver<N,M>`。
    - **前置依赖**：[第 1 篇：整机架构与系统总览](整机架构与系统总览.md) ｜ [第 2 篇：硬件驱动与实时感知规划](硬件驱动与实时感知规划.md) ｜ **双精度核验**：`code/kinematics/test_five_bar.py` 与 `code/projects/test_projects_and_eng.py`。
    - **口径声明**：MPC 调度 41.7 Hz（更新周期 24 ms），预测步长 $\Delta t=0.03\ \mathrm{s}$（时域离散参数，并非同量）；ADMM 步数仅为离线收敛证据，目标硬件最坏耗时仍须实机实测封顶。

面对并联五杆闭链，如果直接套用串联机械臂的齐次变换连乘，不仅会漏算 8 个被动相对角的速度与向心偏置 $b_p$，更会在 `FR`/`BL` 左手镜像腿上因为漏乘 $\det(S_i)=-1$ 而让关节前馈反向；而在全身优化端，把 $\tau_a\in\mathbb{R}^{12}$ 直接留在 QP 变量里会让 LDLT 分解耗时膨胀近三倍。

本篇沿“闭链隐函数映射 → Jourdain 虚功约化 → 13 态 SRBD-MPC → 30×38 WeightedWbc → 定长 ADMM 求解器”逐阶展开零跳步数学推导，彻底打通从双圆几何交点到 12 轴电机前馈力矩的算法链路。

---

## 1. 五连杆闭链运动学、一二阶隐函数映射与镜像法则

将 8 个被动关节精确消元并映射到机身系，需要从平面五杆双圆求交与斜轴升维出发，依次导出多支路解析逆解、一二阶约束雅可比及镜像腿伪向量法则。

### 1.1 双圆求交 FK 与 60° 斜轴 Rodrigues 升维

在单腿局部 $x-z$ 平面内（主动杆 $l_1=0.130\ \mathrm{m}$，从动杆 $l_2=0.160\ \mathrm{m}$，延长段 $l_3=0.055\ \mathrm{m}$，杠杆比 $k=(l_2+l_3)/l_2=1.34375$），主动杆末端为 $A=l_1[\cos\theta_1,\sin\theta_1]^T$、$C=l_1[\cos\theta_2,\sin\theta_2]^T$（图 1 左）。被动铰链 $B$ 为 $\odot(A,l_2)\cap\odot(C,l_2)$ 的交点：记 $d=\operatorname{clip}(\|C-A\|, 10^{-4}, 2l_2-10^{-4})$、中点 $m=(A+C)/2$、方向角 $\phi=\operatorname{atan2}(z_C-z_A, x_C-x_A)$、单位法向 $n=[-\sin\phi,\cos\phi]^T$、半弦高 $h=\sqrt{\max(0, l_2^2-(d/2)^2)}$。锁定装配支路 $\mathrm{branch}=-1$ 得平面足端坐标 $L_{\mathrm{2D}}=[x_L, z_L]^T$：

$$
\begin{aligned}
B &= m + \mathrm{branch}\cdot h\,n \\
L_{\mathrm{2D}} &= \begin{bmatrix} x_L \\ z_L \end{bmatrix} = (1 - k)A + k B
\end{aligned}
$$

随后令 $p_{\mathrm{2D}}=[x_L, 0, z_L]^T$，由侧摆电机 $\theta_3$ 驱动五杆平面绕固定 $60^\circ$ 斜轴单位向量 $u=[\sin\gamma, 0, \cos\gamma]^T=[k_x,0,k_z]^T$（$\gamma=60^\circ$）作 Rodrigues 旋转 $p^L = R_u(\theta_3)p_{\mathrm{2D}}$ 完成三维升维（图 1 右）。

![五杆闭链双圆交点与斜轴升维](../../assets/figures/closed_mpc_wbc_2_fivebar.svg)

*图 1　平面五杆双圆交点 FK（左）与 $60^\circ$ 斜轴升维及镜像反射流程（右）。*

展开旋转矩阵 $R_u(\theta_3)$ 与斜轴列偏导（$c=\cos\theta_3,\; s=\sin\theta_3,\; v=1-c$）：

$$
\begin{aligned}
R_u(\theta_3) &= \begin{bmatrix}
c + k_x^2 v & -k_z s & k_x k_z v \\
k_z s & c & -k_x s \\
k_x k_z v & k_x s & c + k_z^2 v
\end{bmatrix} \\
\frac{\partial p^L}{\partial\theta_3} &= u \times p^L = \begin{bmatrix} -k_z p_y^L \\ k_z p_x^L - k_x p_z^L \\ k_x p_y^L \end{bmatrix}
\end{aligned}
$$

由于 $p_{\mathrm{2D}}=[x_L,0,z_L]^T$ 第二分量为零，FK 仅需计算第 1、3 列共 6 个有效矩阵元。

### 1.2 多支路解析 IK 与 `th2` 软监督保护

给定裁剪后的局部目标 $p_d = [x_d, y_d, z_d]^T$（$|y_d|\le 0.20,\; z_d\ge 0.16,\; r_{xz}\in[0.10,0.33]\ \mathrm{m}$），由 $q=R_u(-\theta_3)p_d$ 的第二分量 $q_y=0$ 得两组互补配对候选（对应同向与反向斜轴装配，与 `code/kinematics/test_five_bar.py` 一致）：

$$
\begin{aligned}
\theta_3^{(1)} &= \operatorname{atan2}(y_d,\; k_z x_d - k_x z_d) \\
\theta_3^{(2)} &= \operatorname{atan2}(-y_d,\; -(k_z x_d - k_x z_d))
\end{aligned}
$$

再经两次双圆求交（$\odot(O,l_1)\cap\odot(L,l_2+l_3)$ 得至多 2 个 $A$、内插 $B=A+\frac{l_2}{l_2+l_3}(L-A)$、$\odot(O,l_1)\cap\odot(B,l_2)$ 得至多 2 个 $C$），在至多 $2\times2\times2=8$ 条候选支路中按工程加权代价择优（权重 10 与 1000 确保越界候选落选）：

$$
C = e_{\mathrm{FK}} + 10|q_y| + 1000\big(\mathrm{oob}(\theta_1) + \mathrm{oob}(\theta_2) + \mathrm{oob}(\theta_3)\big)
$$

外包 `solve_th2_supervised`：一旦 $\theta_2 > 152.0^\circ$，沿 $+x_{\mathrm{local}}$ 每次前移 $4\ \mathrm{mm}$、最多 8 次重解远离 $154.49^\circ$ 硬止挡。

### 1.3 一、二阶闭链约束求导与漂移加速度

设主动杆绝对角 $\theta_1,\theta_2$，从动杆绝对角 $\alpha_1,\alpha_2$，相对被动角 $q_p = [\operatorname{wrap}(\alpha_1-\theta_1),\; \operatorname{wrap}(\alpha_2-\theta_2)]^T$。利用 $v^\perp = [-v_z, v_x]^T$（$\dot r = r^\perp \dot\theta$）对闭链环路 $r_{OA}+r_{AB}=r_{OC}+r_{CB}$ 求一阶时间导数：

$$
r_{AB}^\perp \dot\alpha_1 - r_{CB}^\perp \dot\alpha_2 = -r_{OA}^\perp\omega_1 + r_{OC}^\perp\omega_2
$$

记闭链平行四边形有向面积 $\det M = r_{AB,x}r_{CB,z} - r_{AB,z}r_{CB,x}$（代码保护 $|\det M|\ge 10^{-6}\ \mathrm{m^2}$）。分别左点乘 $r_{CB}^T$ 与 $r_{AB}^T$（利用 $r_{CB}\cdot r_{CB}^\perp=0,\; r_{CB}\cdot r_{AB}^\perp=\det M,\; r_{AB}\cdot r_{CB}^\perp=-\det M$），精确消去另一被动角速率：

$$
\begin{aligned}
J_\alpha &= \frac{1}{\det M}\begin{bmatrix}
-r_{CB}\cdot r_{OA}^\perp & r_{CB}\cdot r_{OC}^\perp \\
-r_{AB}\cdot r_{OA}^\perp & r_{AB}\cdot r_{OC}^\perp
\end{bmatrix} \\
J_{pa} &= J_\alpha - I_2 \\
\dot q_p &= J_{pa}\begin{bmatrix}\omega_1 \\ \omega_2\end{bmatrix}
\end{aligned} \tag{1}
$$

再求二阶时间导数（$\frac{d}{dt}(r^\perp) = -r\dot\theta$），移项得向心残差 $c_{\mathrm{loop}} = r_{OA}\omega_1^2 + r_{AB}\dot\alpha_1^2 - r_{OC}\omega_2^2 - r_{CB}\dot\alpha_2^2$。同构点乘 $r_{CB}^T, r_{AB}^T$ 即得二阶偏置项 $b_p$ 与被动加速度：

$$
\begin{aligned}
b_p &= \frac{1}{\det M}\begin{bmatrix} r_{CB}\cdot c_{\mathrm{loop}} \\ r_{AB}\cdot c_{\mathrm{loop}} \end{bmatrix} \\
\ddot\alpha &= J_\alpha\begin{bmatrix}\ddot\theta_1 \\ \ddot\theta_2\end{bmatrix} + b_p \\
\ddot q_p &= J_{pa}\begin{bmatrix}\ddot\theta_1 \\ \ddot\theta_2\end{bmatrix} + b_p
\end{aligned}
$$

将其代入 $L = r_{OA}+k r_{AB}$ 求导并沿 $[\theta_3,\theta_1,\theta_2]$ 列序升维至 3D：

$$
\begin{aligned}
v_{L,\mathrm{2D}} &= \omega_1 r_{OA}^\perp + k\dot\alpha_1 r_{AB}^\perp \\
a_{L,\mathrm{2D}} &= -\omega_1^2 r_{OA} + k\big(b_{p,1}r_{AB}^\perp - \dot\alpha_1^2 r_{AB}\big) \\
J_{\mathrm{foot}}^{\mathrm{loc}} &= \begin{bmatrix} u \times p^L & R_u(\theta_3) J_{L,\mathrm{2D}}^{\mathrm{col1}} & R_u(\theta_3) J_{L,\mathrm{2D}}^{\mathrm{col2}} \end{bmatrix} \\
a_{\mathrm{drift}}^{\mathrm{loc}} &= \omega_3 \times (\omega_3 \times p^L) + 2\omega_3 \times (R_u v_{L,\mathrm{3D}}) + R_u a_{L,\mathrm{3D}}
\end{aligned}
$$

### 1.4 左手镜像腿伪向量法则与站立算例

对任意对角反射阵 $S_i=\operatorname{diag}(s_x,s_y,s_z)$（$s_{(\cdot)}\in\{\pm1\}$），逐分量展开叉乘即得 $(S_i a)\times(S_i b) = (\det S_i) S_i(a\times b)$。故对于 $\det(S_i)=-1$ 的 `FR (+1,+1,-1)` 与 `BL (-1,-1,-1)` 腿，角速度、转轴与平面法向必须左乘 $\det(S_i)S_i$：

$$
\begin{aligned}
u_{\theta_3}^B &= \begin{bmatrix} s_y s_z \sin\gamma \\ 0 \\ s_x s_y \cos\gamma \end{bmatrix} \\
a_{\mathrm{plane}}^B &= \begin{bmatrix} 0 \\ -s_x s_z \\ 0 \end{bmatrix}
\end{aligned}
$$

FL 腿默认站立目标 $(0, +0.05, -0.23)\ \mathrm{m}$ 为**相对髋部的机身 FLU 坐标**（即相对髋心 $(+0.201, +0.102, 0)\ \mathrm{m}$ 横向外扩 $+0.05\ \mathrm{m}$、下探 $-0.23\ \mathrm{m}$），经 $S_{\mathrm{FL}}=\operatorname{diag}(+1,-1,-1)$ 映射至局部腿系 $p_d = (0, -0.05, +0.23)\ \mathrm{m}$ 后代入 §1.2 IK，双精度验算得（与 `wbc_verify` 3/9 一致）：$(\theta_3,\theta_1,\theta_2)=(14.091^\circ, 25.972^\circ, 137.474^\circ)$、$\det M=-0.025477$、$J_{pa}=[[-0.8086, +0.8086],[+0.8086, -0.8086]]$；在 $(\omega_3,\omega_1,\omega_2)=(0.5, 1.5, -1.0)\ \mathrm{rad/s}$ 下 $b_p = (-0.876883, +0.876883)\ \mathrm{rad/s^2}$，证明高速摆腿时闭链二阶偏置不可忽略。

---

## 2. 18-DoF 闭链约化动力学（`ReducedDynamics`）

为了在不求解 8 个未知闭链内约束反力 $\lambda$ 的前提下建立精确动力学，取 26 维树状坐标 $q_{26}=[p_b,\theta_b,q_a,q_p]^T$ 并构造切空间投影阵 $T\in\mathbb{R}^{26\times 18}$ 与二阶偏置 $b_t\in\mathbb{R}^{26}$（图 2）：

$$
\begin{aligned}
v_{26} &= T v_{18}, \qquad \dot v_{26} = T \dot v_{18} + b_t \\
T &= \begin{bmatrix} I_{18} \\ 0_{8\times 6} & \operatorname{blkdiag}_i\big([0_{2\times 1},\; J_{pa,i}]\big) \end{bmatrix} \\
b_t &= \begin{bmatrix} 0_{18} \\ b_{p,0} \\ \vdots \\ b_{p,3} \end{bmatrix}
\end{aligned}
$$

因一切满足闭链约束的允许虚速度必落在 $T$ 的列空间内（$J_{\mathrm{loop}} T \equiv 0$），由 Jourdain 虚功原理知内约束力虚功恒为零（$\delta v_{26}^T J_{\mathrm{loop}}^T\lambda \equiv 0$）。对未约化方程左乘 $T^T$ 精确消去 $\lambda$：

$$
\underbrace{(T^T M_{26} T)}_{\bar M}\,\dot v_{18} + \underbrace{T^T(M_{26} b_t + h_{26})}_{\bar h} = \begin{bmatrix} 0_{6\times 12} \\ I_{12} \end{bmatrix}\tau_a + J_c^T f_c^W
$$

只要 $T$ 列满秩且 $M_{26}\succ 0$，约化质量阵 $\bar M$ 严格对称正定（站立位实算 $\lambda_{\min}(\bar M) = 0.008992 > 0$）。

![虚功投影：26 维坐标约化至 18 维](../../assets/figures/closed_mpc_wbc_3_projection.svg)

*图 2　Jourdain 虚功投影（$26\to 18$）：内约束力在投影中精确消去，输出分块动力学供全身控制使用。*

在代码 `reduced_dynamics.cpp` 中，对 17 个刚体（机身 $9.60\ \mathrm{kg}$ + 4 腿 $\times$ `{OA, ABL, OC, CB}`）按 **2D 平面 → 局部 3D（$R_{\mathrm{link}}^{\mathrm{loc}} = R_{\theta_3} R_y(-\phi)$）→ 机身 FLU（正交相似变换 $S_i R_{\mathrm{link}}^{\mathrm{loc}} S_i$ 严格保持右手性）→ 世界 ENU** 四级解析累加，并在主动关节索引 6–17 对角元直接叠加 RS02 转子反射惯量 $I_r N^2 = 0.0060\ \mathrm{kg\cdot m^2}$ 与对称化 $\bar M \leftarrow \frac{1}{2}(\bar M + \bar M^T)$。

| 连杆刚体 | 起点 | 倾角 | 质心距 | 单件质量 (kg) | 主惯量 $[I_{xx}, I_{yy}, I_{zz}]$ ($\mathrm{kg\cdot m^2}$) |
|---|---|---|---|---|---|
| 主动杆 OA | $O$ | $\theta_1$ | 0.065 m | 0.095 | [1.0e-5, 2.09e-4, 2.18e-4] |
| 从动延长杆 ABL | $A$ | $\alpha_1$ | 0.1075 m | 0.175 | [2.0e-5, 6.80e-4, 6.95e-4] |
| 主动杆 OC | $O$ | $\theta_2$ | 0.065 m | 0.095 | [1.0e-5, 2.09e-4, 2.18e-4] |
| 从动杆 CB | $C$ | $\alpha_2$ | 0.080 m | 0.115 | [1.3e-5, 3.94e-4, 4.06e-4] |

最终输出分块动力学方程及世界系足端坐标/雅可比：

$$
\boxed{\begin{aligned}
M_f \dot v_{18} + h_f &= J_{cf}^T f_c^W && \text{(6 行浮动基等式)} \\
M_a \dot v_{18} + h_a &= \tau_a + J_{ca}^T f_c^W && \text{(12 行力矩限幅与反解)}
\end{aligned}} \tag{2}
$$

---

## 3. 13 态 SRBD 凸 MPC 与前向欧拉滞后机理（41.7 Hz）

采用整机等效单刚体（$m=11.52\ \mathrm{kg},\; I_B=\operatorname{diag}(0.145, 0.373, 0.450)\ \mathrm{kg\cdot m^2}$），在小角与低角速度假设下，引入常值重力增广态 $x_{12}=-g$ 构造 13 维状态 $x = [\phi,\theta,\psi, p_3, \omega_3, v_3, -g]^T$，按前向欧拉（预测步长 $\Delta t = 0.03\ \mathrm{s}$）离散（力臂 $r_i = p_{f,i}^W - p_b^W$ 取自 `ReducedDynamics`）：

$$
\begin{aligned}
A_d &= I_{13} + \Delta t\begin{bmatrix}
0 & 0 & R_z^T & 0 & 0 \\
0 & 0 & 0 & I_3 & 0 \\
0 & 0 & 0 & 0 & 0 \\
0 & 0 & 0 & 0 & e_z \\
0 & 0 & 0 & 0 & 0
\end{bmatrix} \\
B_d &= \Delta t\begin{bmatrix}
0 & 0 & 0 & 0 \\
0 & 0 & 0 & 0 \\
I_W^{-1}[r_0]_\times & I_W^{-1}[r_1]_\times & I_W^{-1}[r_2]_\times & I_W^{-1}[r_3]_\times \\
\frac{1}{m}I_3 & \frac{1}{m}I_3 & \frac{1}{m}I_3 & \frac{1}{m}I_3 \\
0 & 0 & 0 & 0
\end{bmatrix}
\end{aligned}
$$

沿时域 $H=8$（前瞻 0.24 s）凝聚为 $X = A_{\mathrm{qp}}x_0 + B_{\mathrm{qp}}U$（$U\in\mathbb{R}^{96}$，参考偏航先解卷绕防跨 $\pm\pi$ 跳变），得到标准稠密 QP：

$$
\begin{aligned}
P &= B_{\mathrm{qp}}^T Q_{\mathrm{big}} B_{\mathrm{qp}} + R_{\mathrm{big}} \in \mathbb{R}^{96\times 96} \\
q &= B_{\mathrm{qp}}^T Q_{\mathrm{big}}(A_{\mathrm{qp}} x_0 - X_{\mathrm{ref}}) \in \mathbb{R}^{96}
\end{aligned}
$$

权重取 $Q=\operatorname{diag}(65,65,25,\; 0,0,500,\; 3,3,3,\; 20,20,20,\; 0)$、$r_{f,xy}=10^{-5}$、$r_{f,z}=2\times10^{-6}$（水平绝对位置置零防无全局定位漂移）。160 行约束按支撑态（$f_z\in[0,200]\ \mathrm{N}$ 与 $\mu=0.70$ 四棱摩擦锥 $|f_x|,|f_y|\le\mu f_z$）与摆动态（前 3 行锁零 + 后 2 行 $[-1,1]$ 永真占位）分块装配。

![SRBD-MPC 凝聚 QP 与前向欧拉一步滞后](../../assets/figures/closed_mpc_wbc_4_mpc.svg)

*图 3　13 态 SRBD-MPC 凝聚结构（上）与静站算例下前向欧拉一步位置滞后引发的 120.09 N 首步偏置（下）。*

==四腿静站测试中 MPC 输出首步总垂向反力 $120.09\ \mathrm{N}$（高于真实重力 $113.01\ \mathrm{N}$），并非代码 bug，而是前向欧拉的一步位置滞后使然==（图 3）：

$$
\begin{aligned}
p_{z,1} &= p_{z,0} + \Delta t\, v_{z,0} \quad (\text{不含 } F_{z,0}) \\
p_{z,2} &= p_{z,0} + 2\Delta t\, v_{z,0} + \Delta t^2\left(\frac{F_{z,0}}{m} - g\right)
\end{aligned}
$$

在 $Q_{p_z}=500 \gg R_{f_z}=2\times 10^{-6}$ 的权重比与 $10^{-2}$ 容差下，优化器把垂向修正前移导致 $+7.08\ \mathrm{N}$ 偏置；该参考力送入下层 500 Hz `WeightedWbc` 后，由精确浮动基硬等式与软力跟踪权重（$w_z=1$）自动消化收敛至 $113.01\ \mathrm{N}$。

---

## 4. 30×38 `WeightedWbc` 推导（500 Hz）

利用式 (2) 驱动行等式解析消去 $\tau_a\in\mathbb{R}^{12}$，将决策变量由 42 维压缩至 $x=[\dot v_{18};\; f_c^W]^T\in\mathbb{R}^{30}$，使稠密 LDLT 分解计算量降至 $(30/42)^3 \approx 0.364$ 倍。

为防止机身大偏航角下世界 $X/Y$ 轴与机身 Roll/Pitch 轴错位（导致 `ch6` 置零 Pitch 权重时误关 Roll 控制），必须将世界系 $SO(3)$ 角加速度误差左乘 $R_{BW}=R_{WB}^T$ 旋回机身 FLU 系再加权：

$$
\left\|W_{\mathrm{ori}}^{1/2} R_{BW}(\dot\omega_b^W - \alpha_{b,\mathrm{des}}^W)\right\|_2^2 = \left\|W_{\mathrm{ori}}^{1/2}(\dot\omega_b^B - \alpha_{b,\mathrm{des}}^B)\right\|_2^2
$$

五项软任务（图 4 左栏）与 38 行硬约束（图 4 右栏）共同构成 $30\times 38$ QP：

| 优先级 | 任务名称 | 线性残差块 $J_k x - b_k$ | 权重 $W_k$（平地） |
|---|---|---|---|
| 1 | 支撑零滑移（$w_i > 0.05$） | $J_{c,i}\dot v_{18} - (-\dot J_{c,i} v_{18} - 20 v_{f,i}^W)$ | $10^4 w_i I_3$ |
| 2 | 机身姿态 $SO(3)$ | $R_{BW}\dot\omega_b^W - R_{BW}\alpha_{b,\mathrm{des}}^W$ | $2000\operatorname{diag}(s_{\mathrm{ori}})$ |
| 3 | 质心线加速度 | $\dot v_b^W - a_{b,\mathrm{des}}^W$ | $800\operatorname{diag}(0.7, 0.7, 1.0)$ |
| 4 | 摆动足加速度（$w_i \le 0.05$） | $J_{c,i}\dot v_{18} - (a_{\mathrm{sw,des},i}^W - \dot J_{c,i} v_{18})$ | $500 I_3$ |
| 5 | MPC 力跟踪与正则 | $f_c^W - f_{\mathrm{ref}}^W$、$\dot v_{18}$ | $w_{xy}=4,\; w_z=1,\; w_{\ddot q}=0.01$ |

38 行硬约束依次为：行 0–5 浮动基动力学等式（$\rho_{\mathrm{eq}}=200$）；行 6–25 摩擦锥（$f_z\in[0,300]\ \mathrm{N}$）与摆动锁零（$\rho_{\mathrm{ineq}}=10$）；行 26–37 $\pm 17\ \mathrm{N\cdot m}$ 电机力矩硬限幅：

$$
-17\mathbf{1}_{12} - h_a \le M_a \dot v_{18} - J_{ca}^T f_c^W \le 17\mathbf{1}_{12} - h_a
$$

求解放行后，直接由逆动力学反解前馈力矩并输出期望角 `q_math_next`（$k_p=0,\; k_d\in[0.15,0.30]$；异常时切回闭链重力前馈 + 安全 PD `20/1.5`）：

$$
\boxed{\begin{aligned}
\tau_a &= M_a \dot v_{18}^* + h_a - J_{ca}^T f_c^{W*} \\
\tau_{\mathrm{motor}} &= \operatorname{clip}(D_{\mathrm{cal}}\tau_a,\; -17,\; 17)\ \mathrm{N\cdot m}
\end{aligned}} \tag{3}
$$

![WeightedWbc 软任务权重阶梯与 38 行硬约束](../../assets/figures/closed_mpc_wbc_5_wbc.svg)

*图 4　`WeightedWbc` 五项软任务对数权重阶梯（左）与 38 行物理硬约束及前馈反解（右）。*

---

## 5. 定长零堆分配 ADMM QP 求解器（`AdmmQpSolver<N,M>`）

两层 QP 共用同一个编译期定长 ADMM 求解器（图 5）。引入分裂变量 $z=Ax$ 与指示函数 $\mathcal{I}_{[l,u]}(z)$，在近端主变量子问题中添加 $\frac{\sigma}{2}\|x-x^k\|_2^2$（$\sigma>0$）：

$$
\underbrace{\big(P + \sigma I_N + A^T \operatorname{diag}(\rho) A\big)}_{H}\,\tilde x = \sigma x^k - q + A^T(\rho\odot z^k - y^k)
$$

由于 $P\succeq 0$ 且 $\sigma>0$，$v^T H v \ge \sigma \|v\|_2^2 > 0$ **严格对称正定**；单次求解内 $H$ 保持恒定，只需在进入循环前执行**一次 $O(N^3)$ LDLT 分解**，后续每步迭代仅需 $O(N^2)$ 三角回代。结合过松弛 $\alpha=1.6$（$\tilde z^{k+1} = \alpha A\tilde x^{k+1} + (1-\alpha)z^k$），$z$-子问题退化为 $O(M)$ 闭式盒式投影，对偶变量同步上升：

$$
\begin{aligned}
z^{k+1} &= \operatorname{clip}\!\big(\tilde z^{k+1} + y^k \oslash \rho,\; l,\; u\big) \\
y^{k+1} &= y^k + \rho\odot(\tilde z^{k+1} - z^{k+1})
\end{aligned}
$$

求解器每 10 步检查真实 KKT 残差 $r_p = \|Ax-z\|_\infty$ 与 $r_d = \|Px+q+A^T y\|_\infty$：

| 实例 | 规模 (N, M) | max_iter | sigma | rho_ineq / rho_eq | eps_abs / eps_rel | 容忍放行门限 |
|---|---|---|---|---|---|---|
| `SrbdMpc`（41.7 Hz） | (96, 160) | 200 | 1e-6 | 1e-2 / 0.5 | 1e-2 / 1e-2 | $r_p < 0.2,\; r_d < 5.0$ |
| `WeightedWbc`（500 Hz） | (30, 38) | 250 | 1e-5 | 10.0 / 200.0 | 1e-3 / 1e-3 | $r_p < 0.05,\; r_d < 1.0$ |

Python 实算站立工况下，`WeightedWbc` 冷启动 30 步收敛（热启动降至 20 步），`SrbdMpc` 10 步达标。

![ADMM 定长求解器循环与收敛特性](../../assets/figures/closed_mpc_wbc_6_admm.svg)

*图 5　`AdmmQpSolver<N,M>` 单次 LDLT 分解、过松弛盒式投影与双 QP 站立算例收敛曲线。*

---

## 6. 易混概念、工程红线与自测

| 常见误区 | 数学与数值事实纠偏 |
|---|---|
| 认为 FL/BR 才是 $\det(S_i)=-1$ 的镜像腿 | 标定表实测 FR `(+1,+1,-1)` 与 BL `(-1,-1,-1)` 满足 $\det(S_i)=-1$，伪向量必须乘 $\det(S_i) S_i$ |
| 闭链动力学忽略速度平方偏置 $b_p$ | 被动加速度 $\ddot q_p = J_{pa}\ddot\theta_a + b_p$，漏掉 $b_p$ 将导致高速摆腿前馈失真 |
| 直接把 SRBD-MPC 参考力当关节最终力矩 | SRBD 降频且未计腿惯量与饱和，须由 500 Hz `WeightedWbc` 结合 $\bar M, \bar h$ 与 $\pm 17\ \mathrm{N\cdot m}$ 协调 |
| 在世界系直接乘 `ori_weight_scale` | 偏航后世界 $x/y$ 不再对齐机身 Roll/Pitch；须先左乘 $R_{BW}$ 旋回机身系加权 |
| 认为腾空全摆动帧 WBC Hessian 仍可逆 | 失去支撑任务后须依靠广义加速度正则 $w_{\ddot q} = 0.01$ 保 $P$ 严格正定 |
| WBC 运行期间仍开启高固件 $k_p$ | 双重刚度会与前馈力矩对抗抖振；正常 WBC 须保持 $k_p = 0$，仅留 $0.15$–$0.30$ 轻阻尼 |

### 自测题

1. 证明为何 $\det(S_i)=-1$ 时角速度与旋转轴需乘 $\det(S_i) S_i$，并核验 FR 腿斜轴 $u_{\theta_3}^B$ 在机身 FLU 系的符号。
2. 结合 Jourdain 虚功公式，说明为何 18-DoF 约化动力学不需要显式求解 8 个被动拉格朗日乘子 $\lambda$。
3. 代数推演前向欧拉 1 拍位置滞后如何导致 SRBD-MPC 静站输出 120.09 N 而 `WeightedWbc` 仍输出 113.01 N。
4. 在 `AdmmQpSolver` 中，为何 $H = P + \sigma I + A^T \operatorname{diag}(\rho) A$ 在单次求解迭代中恒定且严格正定？$\rho_{\mathrm{eq}}$ 过大或过小分别会导致什么后果？

??? example "参考解析（点击展开核对）"
    1. 对角反射阵满足 $S_i^T=S_i^{-1}=S_i$，展开叉乘得 $(S_i a)\times(S_i b) = (\det S_i) S_i(a\times b)$；对 FR 取 $(+1,+1,-1)$ 得 $\det S=-1$，$u_{\theta_3}^B = (-\sin 60^\circ, 0, +\cos 60^\circ)^T$。
    2. 合法虚速度满足 $\delta v_{26} = T\delta v_{18}$ 且 $J_{\mathrm{loop}}T\equiv 0$，故约束力虚功 $\delta v_{18}^T(J_{\mathrm{loop}}T)^T\lambda \equiv 0$ 投影后恒消去。
    3. $p_{z,1}=p_{z,0}+\Delta t v_{z,0}$ 不含 $F_{z,0}$，仅 $p_{z,2}$ 开始受其影响，高位置权重迫使首步推力偏高约 7 N；下层 WBC 以精确浮动基等式为硬约束且力权重仅 $w_z=1$，故仍收敛至 $mg=113.01\ \mathrm{N}$。
    4. 单次求解内 $P,A,\rho$ 冻结且 $\sigma>0$，故 $v^THv\ge\sigma\|v\|_2^2>0$，仅需一次 LDLT。$\rho_{\mathrm{eq}}$ 过小会使浮动基等式松弛，过大则急剧恶化 $H$ 条件数、拖慢收敛。

---

## 7. 参考资料

- 本项目回链：[本章总览](index.md) ｜ [第 1 篇：整机架构与系统总览](整机架构与系统总览.md) ｜ [第 2 篇：硬件驱动与实时感知规划](硬件驱动与实时感知规划.md) ｜ [个人研究问题集（RQ-001 ~ RQ-003）](../研究问题集.md) ｜ [研究前沿与跨范式融合专题](../研究前沿与跨范式融合专题.md)
- 基础理论：[单刚体动力学 SRBD](../../02_运动学与动力学/5.浮动基座与接触动力学/单刚体动力学SRBD.md)、[足式本体里程计与触地状态估计](../../04_感知与状态估计/5.本体与足式状态估计/足式本体里程计与触地状态估计.md)、[虚拟模型控制 VMC 与足力分配](../../05_控制理论与算法/5.足式虚拟模型与足力分配/虚拟模型控制VMC与足力分配.md)、[Convex MPC](../../05_控制理论与算法/7.模型预测控制/Convex_MPC.md)、[全身控制 WBC 与 HQP](../../05_控制理论与算法/8.全身控制WBC/全身控制WBC与HQP.md)、[步态时序与 Raibert 落足点规划](../../06_运动规划与轨迹生成/3.足式步态与落足点规划/步态时序与Raibert落足点规划.md)、[ADMM 与 OSQP 原理](../../03_数值优化与求解器/4.数值求解器原理与选型/ADMM与OSQP原理.md)
- 文献：Di Carlo et al. (2018) *MIT Cheetah 3 Convex MPC* (IROS); Stellato et al. (2020) *OSQP*; Featherstone (2008) *Rigid Body Dynamics Algorithms*.
