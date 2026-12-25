# 十二自由度并联腿四足：闭链约化动力学与 MPC + WBC 核心算法

!!! abstract "本章定位"
    - **核心工程目标**：承接第 2 篇就绪的标定参数、无漂移 18D KF 状态、连续支撑权重 $w_i$ 与 Trot/Raibert 解析参考，**零跳步推导整套核心控制算法链**：五杆闭链运动学与 $26\to 18$ 一/二阶投影 → 18-DoF 闭链约化动力学 → 13 态 SRBD-MPC（41.7 Hz） → $30\times 38$ `WeightedWbc`（500 Hz） → 编译期定长零堆分配 `AdmmQpSolver<N,M>`。
    - **学习收获**：打通从闭链几何消元到 12 轴电机前馈力矩反解的完整数学链路，能够逐行对应 `legged/src/` 中的 C++17 核心实现与数值验算。
    - **专题路线**：[本章总览](index.md) ｜ [第 1 篇：整机架构与系统总览](整机架构与系统总览.md) ｜ [第 2 篇：硬件驱动与实时感知规划](硬件驱动与实时感知规划.md) ｜ **第 3 篇：闭链动力学与 MPC+WBC 核心算法（本篇）**。

> **本篇核心主线**：五杆闭链 FK/IK 与一二阶切空间映射（§1） → 18-DoF 虚功约化动力学（§2） → 13 态 SRBD 凸 MPC 前瞻规划（§3） → $30\times 38$ `WeightedWbc` 全身优化与力矩反解（§4） → 定长单次 LDLT ADMM 求解器与综合自测（§5–§6）。

## 1. 五连杆并联腿运动学、逆解与一二阶闭链切空间映射

串联机械臂的齐次变换连乘无法表达并联五杆的几何闭环约束，而且 8 个被动关节的角速度与向心偏置 $b_p$ 直接决定高速摆腿时的前馈精度。本节先从单腿平面双圆交点与 $60^\circ$ 斜轴三维提升出发（见下图），逐阶推导 FK、IK、一/二阶闭链映射 $(J_\alpha, J_{pa}, b_p)$ 与镜像腿伪向量法则：

![平面五杆闭链双圆交点与 60° 斜轴三维提升几何](../../assets/figures/five_bar_closed_chain.svg)

### 1.1 平面五连杆双圆求交 FK 与 60° 斜轴 Rodrigues 升维

如上图左栏所示，在单腿局部 `local` 的 $x-z$ 平面内（建模代码沿用 `(x, y)` 存放 `(x_local, z_local)`），主动杆长度 $l_1 = 0.130\ \mathrm{m}$，从动杆 $l_2 = 0.160\ \mathrm{m}$，延长段 $l_3 = 0.055\ \mathrm{m}$。主动杆末端坐标为：

$$
\begin{aligned}
A &= \begin{bmatrix} l_1\cos\theta_1 \\ l_1\sin\theta_1 \end{bmatrix} \\
C &= \begin{bmatrix} l_1\cos\theta_2 \\ l_1\sin\theta_2 \end{bmatrix}
\end{aligned}
$$

被动铰链 $B$ 同时位于圆 $\odot(A, l_2)$ 与圆 $\odot(C, l_2)$ 上。记圆心矢量 $d_{\mathrm{vec}} = C - A$、距离 $d = \|C - A\|$（实时钳位至 $[10^{-4},\; 2l_2 - 10^{-4}]\ \mathrm{m}$ 防共点退化或根号负数）。因两圆半径相等，中垂线必过中点 $m = (A + C)/2$，方向角 $\phi = \operatorname{atan2}(z_C - z_A, x_C - x_A)$，逆时针单位法向 $n = [-\sin\phi,\; \cos\phi]^T$，半弦高 $h = \sqrt{\max(0, l_2^2 - (d/2)^2)}$。锁死装配支路 $\mathrm{branch} = -1$ 后，得 $B$ 与杠杆外推足端 $L_{\mathrm{2D}}$：

$$
\begin{aligned}
B &= m + \mathrm{branch}\cdot h\,n \\
L_{\mathrm{2D}} &= A + k(B - A) = (1 - k)A + k B \\
k &= \frac{l_2 + l_3}{l_2} = \frac{0.215}{0.160} = 1.34375
\end{aligned}
$$

如上图右栏所示，侧摆电机 $\theta_3$ 驱动五杆平面绕固定斜轴单位向量 $u = [\sin\gamma,\; 0,\; \cos\gamma]^T = [k_x,\; 0,\; k_z]^T$（$\gamma = 60^\circ$）旋转。展开 Rodrigues 旋转公式：

$$
\begin{aligned}
R_u(\theta_3) &= I_3 + \sin\theta_3 [u]_\times + (1 - \cos\theta_3)[u]_\times^2 \\
&= \begin{bmatrix}
c + k_x^2 v & -k_z s & k_x k_z v \\
k_z s & c & -k_x s \\
k_x k_z v & k_x s & c + k_z^2 v
\end{bmatrix}
\end{aligned}
$$

其中 $c = \cos\theta_3,\; s = \sin\theta_3,\; v = 1 - c$。因输入向量 $p_{\mathrm{2D}} = [x_L,\; 0,\; z_L]^T$ 的第 2 分量恒为 0，FK 只需缓存第 1、3 列共 **6 个有效矩阵元**即可得出三维足端 $p^L = R_u(\theta_3) p_{\mathrm{2D}}$。对 $\theta_3$ 求偏导并利用旋转矩阵导数 $\frac{\partial R_u}{\partial\theta_3} = [u]_\times R_u$：

$$
\frac{\partial p^L}{\partial\theta_3} = [u]_\times R_u(\theta_3) p_{\mathrm{2D}} = u \times p^L = \begin{bmatrix} -k_z p_y^L \\ k_z p_x^L - k_x p_z^L \\ k_x p_y^L \end{bmatrix}
$$

### 1.2 多支路解析逆解（IK）与 `th2` 软监督保护

给定目标 $p_d = [x_d, y_d, z_d]^T$（先经 `clamp_workspace` 限制 $|y| \le 0.20,\; z \ge 0.16,\; r_{xz} \in [0.10, 0.33]\ \mathrm{m}$），将其逆旋回五杆平面 $q = R_u(-\theta_3) p_d$ 后必须满足 $q_y = 0$。取 $R_u(-\theta_3)$ 第 2 行 $[-k_z s,\; c,\; k_x s]$：

$$
\begin{aligned}
-k_z x_d \sin\theta_3 + y_d \cos\theta_3 + k_x z_d \sin\theta_3 &= 0 \\
\tan\theta_3 &= \frac{y_d}{k_z x_d - k_x z_d}
\end{aligned}
$$

在 $\tan$ 周期内取两组互补候选 $\theta_3^{(1)} = \operatorname{atan2}(y_d, k_z x_d - k_x z_d)$ 与 $\theta_3^{(2)} = \operatorname{atan2}(-y_d, -(k_z x_d - k_x z_d))$。对每个候选解将 $p_d$ 逆旋至平面点 $(x_L, z_L)$，依次执行两次双圆求交：
- **步骤 1**：$\odot(O, l_1) \cap \odot(L, l_2 + l_3)$ 求出最多 2 个候选铰链 $A$；
- **步骤 2**：沿线段 $AL$ 按 $\lambda = l_2/(l_2+l_3)$ 内插得到 $B = A + \lambda(L - A)$；
- **步骤 3**：$\odot(O, l_1) \cap \odot(B, l_2)$ 求出最多 2 个候选铰链 $C$，计算 $\theta_1 = \operatorname{atan2}(z_A, x_A),\; \theta_2 = \operatorname{atan2}(z_C, x_C)$。

共计至多 $2 \times 2 \times 2 = 8$ 条候选支路，逐一回代 FK 计算位置误差 $e_{\mathrm{FK}}$ 与三关节越界量 $\mathrm{oob}(\theta_j)$，按总代价择优：

$$
C = e_{\mathrm{FK}} + 10|q_y| + 1000\big(\mathrm{oob}(\theta_1) + \mathrm{oob}(\theta_2) + \mathrm{oob}(\theta_3)\big)
$$

因 $\theta_2$ 实测死区与硬上限重合（$154.49^\circ$），`kinematic_chain.cpp` 外包 `solve_th2_supervised`：若 $\theta_2 > 152.0^\circ$ 则将局部目标沿 $+x_{\mathrm{local}}$ 每次前移 $4\ \mathrm{mm}$、最多迭代 8 次重解，确保四腿远离硬止挡。

### 1.3 一阶闭链约束求导与切空间雅可比

设主动杆 $OA, OC$ 绝对倾角为 $\theta_1, \theta_2$，从动杆 $AB, CB$ 绝对倾角为 $\alpha_1, \alpha_2$，相对被动关节角 $q_p = [\operatorname{wrap}(\alpha_1-\theta_1),\; \operatorname{wrap}(\alpha_2-\theta_2)]^T$。定义平面逆时针 $90^\circ$ 算子 $v^\perp = [-v_z,\; v_x]^T$，任意定长平面杆 $r = \ell[\cos\theta, \sin\theta]^T$ 的一阶时间导数为 $\dot r = r^\perp \dot\theta$。对闭链几何环路 $r_{OA} + r_{AB} = r_{OC} + r_{CB}$ 求导：

$$
r_{OA}^\perp \omega_1 + r_{AB}^\perp \dot\alpha_1 = r_{OC}^\perp \omega_2 + r_{CB}^\perp \dot\alpha_2
$$

记闭链约束矩阵行列式 $\det M = r_{AB,x} r_{CB,z} - r_{AB,z} r_{CB,x}$。利用正交消元恒等式：
- $r_{CB} \cdot r_{CB}^\perp = 0$，$r_{CB} \cdot r_{AB}^\perp = r_{CB,x}(-r_{AB,z}) + r_{CB,z} r_{AB,x} = \det M$；
- $r_{AB} \cdot r_{AB}^\perp = 0$，$r_{AB} \cdot r_{CB}^\perp = -\det M$。

分别以 $r_{CB}^T$ 与 $r_{AB}^T$ 左乘一阶速度环路方程（代码中作奇异保护 $|\det M| \ge 10^{-6}$）：

$$
\begin{aligned}
(\det M)\,\dot\alpha_1 &= -(r_{CB}\cdot r_{OA}^\perp)\omega_1 + (r_{CB}\cdot r_{OC}^\perp)\omega_2 \\
(\det M)\,\dot\alpha_2 &= -(r_{AB}\cdot r_{OA}^\perp)\omega_1 + (r_{AB}\cdot r_{OC}^\perp)\omega_2
\end{aligned}
$$

整理即得绝对倾角雅可比 $J_\alpha$ 与相对被动角雅可比 $J_{pa}$：

$$
\begin{aligned}
J_\alpha &= \frac{1}{\det M}\begin{bmatrix}
-r_{CB}\cdot r_{OA}^\perp & r_{CB}\cdot r_{OC}^\perp \\
-r_{AB}\cdot r_{OA}^\perp & r_{AB}\cdot r_{OC}^\perp
\end{bmatrix} \\
J_{pa} &= J_\alpha - I_2 \\
\dot q_p &= J_{pa}\begin{bmatrix}\omega_1 \\ \omega_2\end{bmatrix}
\end{aligned}
$$

### 1.4 二阶闭链求导、漂移项与三维足端雅可比

对一阶速度环路再求时间导数，并代入 $\frac{d}{dt}(r^\perp) = -r\,\dot\theta$：

$$
r_{OA}^\perp \ddot\theta_1 - r_{OA}\omega_1^2 + r_{AB}^\perp \ddot\alpha_1 - r_{AB}\dot\alpha_1^2 = r_{OC}^\perp \ddot\theta_2 - r_{OC}\omega_2^2 + r_{CB}^\perp \ddot\alpha_2 - r_{CB}\dot\alpha_2^2
$$

将含角加速度项留在左端、向心项全部移至右端，记闭链向心残差为：

$$
c_{\mathrm{loop}} = r_{OA}\omega_1^2 + r_{AB}\dot\alpha_1^2 - r_{OC}\omega_2^2 - r_{CB}\dot\alpha_2^2
$$

置主动角加速度 $\ddot\theta_1 = \ddot\theta_2 = 0$，再次分别与 $r_{CB}, r_{AB}$ 点乘消元（注意 $r_{AB}\cdot r_{CB}^\perp = -\det M$ 与右端符号抵消）：

$$
\begin{aligned}
b_p &= \frac{1}{\det M}\begin{bmatrix} r_{CB}\cdot c_{\mathrm{loop}} \\ r_{AB}\cdot c_{\mathrm{loop}} \end{bmatrix} \\
\ddot\alpha &= J_\alpha \begin{bmatrix}\ddot\theta_1 \\ \ddot\theta_2\end{bmatrix} + b_p \\
\ddot q_p &= J_{pa}\begin{bmatrix}\ddot\theta_1 \\ \ddot\theta_2\end{bmatrix} + b_p
\end{aligned}
$$

对平面足端 $L = r_{OA} + k r_{AB}$ 连续求一/二阶导数，即得 2D 速度、雅可比与纯向心漂移加速度：

$$
\begin{aligned}
v_{L,\mathrm{2D}} &= \omega_1 r_{OA}^\perp + k\dot\alpha_1 r_{AB}^\perp \\
J_{L,\mathrm{2D}} &= \begin{bmatrix} r_{OA}^\perp + k J_{\alpha,11} r_{AB}^\perp & k J_{\alpha,12} r_{AB}^\perp \end{bmatrix} \\
a_{L,\mathrm{2D}} &= -\omega_1^2 r_{OA} + k\big(b_{p,1} r_{AB}^\perp - \dot\alpha_1^2 r_{AB}\big)
\end{aligned}
$$

将 $v_{L,\mathrm{2D}}, a_{L,\mathrm{2D}}$ 补零 $y$ 分量升维为 $v_{L,\mathrm{3D}}, a_{L,\mathrm{3D}}$，并对 $p^L = R_u(\theta_3) p_{\mathrm{3D}}$ 求导（$\omega_3 = w_3 u$），得局部 3D 足端雅可比与固定机身且 $\ddot q_a = 0$ 时的漂移加速度：

$$
\begin{aligned}
J_{\mathrm{foot}}^{\mathrm{loc}} &= \begin{bmatrix} u \times p^L & R_u(\theta_3) J_{L,\mathrm{2D}}^{\mathrm{col1}} & R_u(\theta_3) J_{L,\mathrm{2D}}^{\mathrm{col2}} \end{bmatrix} \\
a_{\mathrm{drift}}^{\mathrm{loc}} &= \omega_3 \times (\omega_3 \times p^L) + 2\omega_3 \times (R_u v_{L,\mathrm{3D}}) + R_u a_{L,\mathrm{3D}}
\end{aligned}
$$

### 1.5 镜像腿正交反射与伪向量严格证明

设第 $i$ 腿局部系至机身 FLU 系的对角反射阵 $S_i = \operatorname{diag}(s_x, s_y, s_z)$（满足 $s_x, s_y, s_z \in \{\pm 1\}$，$S_i^T = S_i^{-1} = S_i$）。对任意三维向量 $a, b$，逐分量核验叉乘的第 1 分量：

$$
\begin{aligned}
\big[(S_i a) \times (S_i b)\big]_x &= (s_y a_y)(s_z b_z) - (s_z a_z)(s_y b_y) \\
&= (s_y s_z)(a \times b)_x = (s_x s_y s_z) s_x (a \times b)_x \\
&= (\det S_i)\big[S_i(a \times b)\big]_x
\end{aligned}
$$

同理对 $y, z$ 分量亦成立，故对任意正交矩阵成立恒等式 $(S_i a)\times(S_i b) = (\det S_i) S_i(a \times b)$。结合第 2 篇标定表，**FR (+1,+1,-1) 与 BL (-1,-1,-1) 满足 $\det(S_i) = -1$**（FL 与 BR 为 $+1$）：极向量（位置、线速度、线加速度）按 $S_i$ 变换，而**伪向量（角速度、转轴、角加速度）必须按 $\det(S_i) S_i$ 变换**。直接代入即得 `closed_chain_map.cpp` 的 `leg_urdf_axes_body` 解析公式：

$$
\begin{aligned}
u_{\theta_3}^B &= (\det S_i) S_i \begin{bmatrix}\sin\gamma \\ 0 \\ \cos\gamma\end{bmatrix} = \begin{bmatrix} s_y s_z \sin\gamma \\ 0 \\ s_x s_y \cos\gamma \end{bmatrix} \\
a_{\mathrm{plane}}^B &= (\det S_i) S_i \begin{bmatrix} 0 \\ -1 \\ 0 \end{bmatrix} = \begin{bmatrix} 0 \\ -s_x s_z \\ 0 \end{bmatrix}
\end{aligned}
$$

### 1.6 站立位数值算例验算

以 FL 腿默认站立目标（机身相对髋 (0, +0.05, -0.23) m，经 $S_{\mathrm{FL}} = \operatorname{diag}(+1, -1, -1)$ 映射为局部 (0, -0.05, +0.23) m）为例，Python 双精度实算结果与 `wbc_verify` 口径完全一致：

| 计算量 | 精确数值 | 物理检查 |
|---|---|---|
| 逆解角度 $(\theta_3, \theta_1, \theta_2)$ | $(14.091^\circ,\; 25.972^\circ,\; 137.474^\circ)$ | 全落在硬限位与 $152^\circ$ 软边界之内 |
| 弦距 $d$ / 半弦高 $h$ / $\det M$ | 0.214917 m / 0.118544 m / -0.025477 | $|\det M| \gg 10^{-6}$，远离奇异 |
| 铰链 $B$ / 足端 $L_{\mathrm{2D}}$ | (0.027598, 0.189709) m / (-0.003090, 0.235352) m | 旋回 3D 后误差 $<10^{-15}\ \mathrm{m}$ |
| 相对被动雅可比 $J_{pa}$ | [[-0.8086, +0.8086], [+0.8086, -0.8086]] | 对称构型下两主动角反向等幅耦合 |
| 偏置 $b_p$（$\omega_3=0.5, \omega_1=1.5, \omega_2=-1.0$） | $(-0.876883, +0.876883)\ \mathrm{rad/s^2}$ | 高速摆腿时不可忽略的闭链二阶项 |

> **核心结论**：五杆闭链通过双圆交点与一/二阶隐函数求导得到 $(J_\alpha, J_{pa}, b_p)$，消除了被动角速度和向心漂移误差；同时 `FR / BL` 左手镜像腿的伪向量必须左乘 $\det(S_i) S_i$，否则转轴与角速度方向反转。

完成单腿闭链几何与一/二阶映射后，下一个核心问题是：如何在不引入 8 个被动关节拉格朗日乘子的前提下，把机身、16 根闭链连杆与 12 个电机转子惯量精确投影至 18 维独立广义坐标？

## 2. 18-DoF 闭链约化动力学推导（`ReducedDynamics`）

本节借助 Jourdain / d'Alembert 虚功原理将 26 维树状动力学投影至 18 维切空间，再按 4 级解析链累加 17 个刚体与 12 个转子反射惯量，整体投影与分块结构如下图所示：

![26→18 切空间投影与 17 刚体/转子约化动力学分块](../../assets/figures/quadruped_closed_chain_18dof_dyn.svg)

### 2.1 Jourdain / d'Alembert 虚功原理投影与约束力消去

如上图左栏所示，取包含浮动基、12 个主动角与 8 个被动相对角的 26 维树状坐标 $q_{26} = [p_b, \theta_b, q_a, q_p]^T$。其未约化刚体动力学含闭链内约束反力 $J_{\mathrm{loop}}^T \lambda$：

$$
M_{26}\dot v_{26} + h_{26} = S_a^T \tau_a + J_{c,26}^T f_c^W + J_{\mathrm{loop}}^T \lambda
$$

由第 1 节整机切空间投影矩阵 $T \in \mathbb{R}^{26\times 18}$ 与二阶偏置 $b_t \in \mathbb{R}^{26}$（$\theta_3$ 列为 0，`[th1, th2]` 块填入 $J_{pa,i}$）：

$$
\begin{aligned}
v_{26} &= T v_{18}, \qquad \dot v_{26} = T \dot v_{18} + b_t \\
T &= \begin{bmatrix} I_{18} \\ \operatorname{blkdiag}_i\big([0_{2\times 1},\; J_{pa,i}]\big) \end{bmatrix} \\
b_t &= \begin{bmatrix} 0_{18} \\ b_{p,0} \\ \vdots \\ b_{p,3} \end{bmatrix}
\end{aligned}
$$

任何满足闭链几何约束的允许虚速度必落在 $T$ 的列空间内，即 $\delta v_{26} = T \delta v_{18}$ 且 $J_{\mathrm{loop}} T \equiv 0$。故内约束力的虚功恒为零：

$$
\delta v_{26}^T J_{\mathrm{loop}}^T \lambda = \delta v_{18}^T (J_{\mathrm{loop}} T)^T \lambda \equiv 0
$$

左乘 $T^T$ 并代入 $\dot v_{26} = T\dot v_{18} + b_t$，即精确消去全部 8 个未知乘子 $\lambda$：

$$
\begin{aligned}
\underbrace{(T^T M_{26} T)}_{\bar M}\,\dot v_{18} + \underbrace{T^T(M_{26} b_t + h_{26})}_{\bar h} &= \begin{bmatrix} 0_{6\times 12} \\ I_{12} \end{bmatrix}\tau_a + J_c^T f_c^W
\end{aligned}
$$

当 $M_{26} \succ 0$ 且 $T$ 列满秩时，约化质量阵 $\bar M = T^T M_{26} T$ 天然保持**严格对称正定（SPD）**（站立算例最小特征值 $\lambda_{\min}(\bar M) = 0.008992 > 0$）。

### 2.2 17 刚体 2D → 3D → Body → World 四级解析累加

`reduced_dynamics.cpp` 并不显式构造庞大的 $26\times 26$ 矩阵，而是对 17 个刚体（1 机身 + 4 腿 $\times$ {OA, ABL, OC, CB}）直接按 4 级链式法则将平动/转动贡献累加到 $(\bar M, \bar h)$：

**步骤 1（平面 2D）**：给定连杆起点 $(p_0, J_{p0}, v_{p0}, a_{p0,\mathrm{drift}})$、绝对倾角 $\phi$（含导数 $\dot\phi, j_\phi, b_\phi$）与质心距 $\ell_c$，质心在 $(x, z)$ 平面内有 $d = [\cos\phi, \sin\phi]^T,\; d^\perp = [-\sin\phi, \cos\phi]^T$：

$$
\begin{aligned}
r_{c,\mathrm{2D}} &= p_0 + \ell_c d \\
J_{c,\mathrm{2D}} &= J_{p0} + \ell_c d^\perp j_\phi \\
a_{c,\mathrm{drift,2D}} &= a_{p0,\mathrm{drift}} + \ell_c(b_\phi d^\perp - \dot\phi^2 d)
\end{aligned}
$$

**步骤 2（局部 3D）**：经 $R_{\theta_3}$ 升维；因 2D $(x, z)$ 平面正角 $+\phi$ 按右手定则绕局部 **$-Y$ 轴**旋转，局部角转轴为 $e_{\mathrm{plane}}^{\mathrm{loc}} = R_{\theta_3}[0, -1, 0]^T$，连杆姿态阵为 $R_{\mathrm{link}}^{\mathrm{loc}} = R_{\theta_3} R_y(-\phi)$，并叠加绕斜轴的向心项与科氏项 $2\omega_3 \times (R_{\theta_3} v_{c,\mathrm{2D}})$ 及角漂移 $b_\phi e_{\mathrm{plane}}^{\mathrm{loc}} + \omega_3 \times (\dot\phi e_{\mathrm{plane}}^{\mathrm{loc}})$。

**步骤 3（机身 FLU）**：极向量 $(p_c, v_c, a_{\mathrm{drift}}, J_v)$ 左乘 $S_i$；伪向量 $(\omega_c, \alpha_{\mathrm{drift}}, J_\omega)$ 左乘 $\det(S_i) S_i$；连杆世界姿态采用正交相似变换 $R_{W,\mathrm{link}} = R_{WB}(S_i R_{\mathrm{link}}^{\mathrm{loc}} S_i)$——由于 $\det(S_i R_{\mathrm{link}}^{\mathrm{loc}} S_i) = (\det S_i)^2 \det(R_{\mathrm{link}}^{\mathrm{loc}}) = +1$，**即使在 `FR/BL` 镜像腿上也严格保持右手旋转性**。

**步骤 4（世界 ENU 累加）**：记 $r_k^W = R_{WB} p_{c,k}^B$、$I_k^W = R_{W,k} I_{k,\mathrm{diag}} R_{W,k}^T$，构造第 $k$ 刚体 $3\times 18$ 雅可比并累加：

$$
\begin{aligned}
J_{v,k}^W &= \begin{bmatrix} I_3 & -[r_k^W]_\times & R_{WB} J_{v,k}^B \end{bmatrix} \\
J_{\omega,k}^W &= \begin{bmatrix} 0 & I_3 & R_{WB} J_{\omega,k}^B \end{bmatrix} \\
\bar M &\mathrel{+}= m_k (J_{v,k}^W)^T J_{v,k}^W + (J_{\omega,k}^W)^T I_k^W J_{\omega,k}^W \\
\bar h &\mathrel{+}= m_k (J_{v,k}^W)^T(a_{\mathrm{drift},k}^W - g^W) + (J_{\omega,k}^W)^T(I_k^W \alpha_{\mathrm{drift},k}^W + \omega_k^W \times I_k^W \omega_k^W)
\end{aligned}
$$

各连杆实测参数如下（机身 9.60 kg，主惯量 [0.085, 0.266, 0.338] $\mathrm{kg\cdot m^2}$，总重 11.52 kg）：

| 连杆刚体 | 起点 | 倾角 | 质心距 | 单件质量 (kg) | 主惯量 $[I_{xx}, I_{yy}, I_{zz}]$ ($\mathrm{kg\cdot m^2}$) |
|---|---|---|---|---|---|
| 主动杆 OA | $O$ | $\theta_1$ | 0.065 m | 0.095 | [1.0e-5, 2.09e-4, 2.18e-4] |
| 从动延长杆 ABL | $A$ | $\alpha_1$ | 0.1075 m | 0.175 | [2.0e-5, 6.80e-4, 6.95e-4] |
| 主动杆 OC | $O$ | $\theta_2$ | 0.065 m | 0.095 | [1.0e-5, 2.09e-4, 2.18e-4] |
| 从动杆 CB | $C$ | $\alpha_2$ | 0.080 m | 0.115 | [1.3e-5, 3.94e-4, 4.06e-4] |

### 2.3 转子反射惯量与浮动基/驱动行分块

12 颗 RS02 减速器（$N = 7.75$）的电机转子动能为 $T_{\mathrm{rotor}} = \frac{1}{2}\sum_{j=1}^{12} I_r (N \dot q_{a,j})^2$，对主动广义坐标求拉格朗日导数即得对角阵附加项 $I_r N^2 = 0.0060\ \mathrm{kg\cdot m^2}$，直接叠加至 $\bar M$ 索引 6–17 的对角元并执行对称化 $\bar M \leftarrow \frac{1}{2}(\bar M + \bar M^T)$。

最终把 18 行方程精确切分为**未驱动浮动基（行 0–5）**与**驱动关节（行 6–17）**两块（如上图右栏底部所示），同时同步导出 $p_{f,i}^W,\; v_{f,i}^W,\; J_{c,i},\; \dot J_{c,i} v_{18}$：

$$
\boxed{\begin{aligned}
M_f \dot v_{18} + h_f &= J_{cf}^T f_c^W \qquad (6\text{ 行浮动基等式}) \\
M_a \dot v_{18} + h_a &= \tau_a + J_{ca}^T f_c^W \quad (12\text{ 行力矩限幅与反解})
\end{aligned}}
$$

> **核心结论**：虚功投影 $\bar M = T^T M_{26} T$ 严格消除了 8 个被动内约束力且保持对称正定；输出的分块动力学方程直接将 6 行浮动基平衡与 12 行电机力矩限幅解耦，同时为上游 MPC 提供精确足端世界坐标 $p_{f,i}^W$。

有了精确的动力学模型与足端世界坐标后，如果只靠单帧 WBC 做力分配，控制器仍缺乏对未来对角换相的跨步态前瞻视野。为此，系统先在 41.7 Hz 节拍下运行 13 态 SRBD 凸 MPC 规划多步参考地面反力。

## 3. 13 态 SRBD 凸 MPC 推导（41.7 Hz）

本节从非线性单刚体牛顿—欧拉方程出发，经小角线性化与重力增广构造 $96\times 160$ 凝聚凸 QP，并从代数上揭示前向欧拉离散化导致静站首步参考力 120.09 N 偏置的机理，整体建模与约束结构见下图：

![13 态凝聚模型、t=0 精确接触表、四棱摩擦锥与一步滞后特性](../../assets/figures/quadruped_srbd_mpc_pipeline.svg)

### 3.1 非线性牛顿—欧拉方程、小角线性化与重力增广

把四腿质量折算进等效单刚体（总重 $m = 11.52\ \mathrm{kg}$、机身主惯量 $I_B = \operatorname{diag}(0.145, 0.373, 0.450)\ \mathrm{kg\cdot m^2}$），世界系非线性方程为：

$$
\begin{aligned}
m \ddot p &= \sum_{i=0}^{3} f_i^W + m g^W \\
I_W \dot\omega^W + \omega^W \times (I_W \omega^W) &= \sum_{i=0}^{3} r_i \times f_i^W
\end{aligned}
$$

其中力臂 $r_i = p_{f,i}^W - p_b^W$ 直接取自第 2 节 `ReducedDynamics` 输出。在小滚转/俯仰角及低角速度假设下，忽略二阶陀螺项 $\omega\times(I_W\omega)$，以当前偏航角 $\psi_{\mathrm{ref}}$ 近似世界惯量 $I_W \approx R_z(\psi_{\mathrm{ref}}) I_B R_z^T(\psi_{\mathrm{ref}})$ 及欧拉角速率 $\dot\Theta \approx R_z^T(\psi_{\mathrm{ref}})\omega^W$。引入常值重力增广态 $x_{12} = -g$ 消去仿射偏置，构造 13 维状态 $x = [\phi, \theta, \psi,\; p_3,\; \omega_3,\; v_3,\; -g]^T \in \mathbb{R}^{13}$，按前向欧拉（$\Delta t = 0.03\ \mathrm{s}$）离散得：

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

### 3.2 下三角凝聚矩阵与二次代价展开

沿时域 $H = 8$（前瞻 $0.24\ \mathrm{s}$）递推 $x_k = A_d^k x_0 + \sum_{j=0}^{k-1} A_d^{k-1-j} B_d u_j$，堆叠 $X = [x_1^T, \dots, x_8^T]^T \in \mathbb{R}^{104}$ 与 $U = [u_0^T, \dots, u_7^T]^T \in \mathbb{R}^{96}$：

$$
\begin{aligned}
X &= A_{\mathrm{qp}} x_0 + B_{\mathrm{qp}} U \\
A_{\mathrm{qp}} &= \begin{bmatrix} A_d \\ A_d^2 \\ \vdots \\ A_d^8 \end{bmatrix} \\
B_{\mathrm{qp}} &= \begin{bmatrix}
B_d & 0 & \cdots & 0 \\
A_d B_d & B_d & \cdots & 0 \\
\vdots & \vdots & \ddots & \vdots \\
A_d^7 B_d & A_d^6 B_d & \cdots & B_d
\end{bmatrix}
\end{aligned}
$$

目标偏航先经 $\psi_{\mathrm{des},k} = \psi + \operatorname{wrap}(\psi_{\mathrm{des}} - \psi) + \dot\psi_d k\Delta t$ 展开，避免跨 $\pm\pi$ 时跳变 $2\pi$。展开二次追踪代价 $\sum (\|x_k - x_{\mathrm{ref},k}\|_Q^2 + \|u_k\|_R^2)$（略去与 $U$ 无关的常数项及因子 2）得标准稠密 QP $\min \tfrac{1}{2} U^T P U + q^T U$：

$$
\begin{aligned}
P &= B_{\mathrm{qp}}^T Q_{\mathrm{big}} B_{\mathrm{qp}} + R_{\mathrm{big}} \in \mathbb{R}^{96\times 96} \\
q &= B_{\mathrm{qp}}^T Q_{\mathrm{big}}(A_{\mathrm{qp}} x_0 - X_{\mathrm{ref}}) \in \mathbb{R}^{96}
\end{aligned}
$$

其中 $Q = \operatorname{diag}(65, 65, 25,\; 0, 0, 500,\; 3, 3, 3,\; 20, 20, 20,\; 0)$、$r_{f,xy} = 10^{-5}$、$r_{f,z} = 2\times 10^{-6}$。**水平绝对位置 $p_x, p_y$ 权重置零**，防止无全局定位时开环积分漂移拉偏机身姿态。

### 3.3 160 行支撑/摆动分块线性约束

如上图左栏下部所示，依据精确公式 `((t_trot + k·0.03)/0.40 + offset) % 1.0 < 0.60` 生成 $8\times 4$ 接触表（`t=0` 时 `k=0, 1, 7` 为四腿重叠支撑，`k=2..6` 为双腿对角支撑）。每步每腿对应 5 行约束矩阵块 $A_{k,i} \in \mathbb{R}^{5\times 3}$（总计 $NC = 5\times 4\times 8 = 160$ 行）：

- **支撑腿**（单边推力 $f_z \in [0, 200]\ \mathrm{N}$ 与四棱摩擦锥 $|f_x|, |f_y| \le \mu f_z$，上图右栏按真实 $\mu = 0.70$ 绘制）：

$$
l_{\mathrm{st}} = \begin{bmatrix} 0 \\ -\infty \\ -\infty \\ -\infty \\ -\infty \end{bmatrix}
\le
\begin{bmatrix}
0 & 0 & 1 \\
1 & 0 & -\mu \\
-1 & 0 & -\mu \\
0 & 1 & -\mu \\
0 & -1 & -\mu
\end{bmatrix}
\begin{bmatrix} f_x \\ f_y \\ f_z \end{bmatrix}
\le
\begin{bmatrix} 200 \\ 0 \\ 0 \\ 0 \\ 0 \end{bmatrix}
$$

- **摆动腿**（前 3 行锁零反力，后 2 行置永真松弛行 $[-1, 1]$ 占位以防误判为等式行）：

$$
\begin{bmatrix} 0 \\ 0 \\ 0 \\ -1 \\ -1 \end{bmatrix}
\le
\begin{bmatrix}
1 & 0 & 0 \\
0 & 1 & 0 \\
0 & 0 & 1 \\
0 & 0 & 0 \\
0 & 0 & 0
\end{bmatrix}
\begin{bmatrix} f_x \\ f_y \\ f_z \end{bmatrix}
\le
\begin{bmatrix} 0 \\ 0 \\ 0 \\ 1 \\ 1 \end{bmatrix}
$$

### 3.4 前向欧拉一步垂向滞后与静站 120.09 N 代数证明

在四腿静站零速测试中，精确重解该 QP 得到首步总垂向反力 $\sum f_{z,0}^* = 120.09\ \mathrm{N}$（四腿均分 30.02 N），系统性地高于真实重力 $mg = 113.01\ \mathrm{N}$。其原因并非程序 bug，而是**前向欧拉离散化的一步位置滞后**：

$$
\begin{aligned}
v_{z,1} &= v_{z,0} + \Delta t\left(\frac{F_{z,0}}{m} - g\right) \\
p_{z,1} &= p_{z,0} + \Delta t\, v_{z,0} \quad (\text{完全不含 } F_{z,0}) \\
p_{z,2} &= p_{z,1} + \Delta t\, v_{z,1} = p_{z,0} + 2\Delta t\, v_{z,0} + \Delta t^2\left(\frac{F_{z,0}}{m} - g\right)
\end{aligned}
$$

在权重 $Q_{p_z}=500 \gg R_{f_z}=2\times 10^{-6}$ 与 10 步 ADMM 容差 $10^{-2}$ 下，多步有限时域优化器会采用**前段微抬、后段微收**的策略降低目标误差，从而在首步引入 +7.08 N 偏置。该参考力送入下层 500 Hz WeightedWbc 后，由精确闭链动力学等式与较软的垂向力权重（$w_z = 1$）平滑消化，静站 WBC 实际输出严格收敛至 **113.01 N**。

> **核心结论**：13 态 SRBD-MPC 以 41.7 Hz 前瞻 0.24 s、水平位置权重置零防漂移，在 160 行摩擦锥与摆动锁零约束下输出宏观参考力；前向欧拉引入的一步垂向偏置由下层 500 Hz WBC 自动消化。

由于 SRBD-MPC 降频运行且忽略了 16 根连杆惯量与 $\pm 17\ \mathrm{N\cdot m}$ 电机力矩上限，参考力不能直接换算为电机指令，必须交由 500 Hz 的全身控制器结合精确闭链动力学完成最终协调。

## 4. 30×38 全身加权控制 QP 推导（`WeightedWbc`）

本节完整推导 `WeightedWbc` 的 30 维变量消元、机身系 $SO(3)$ 姿态加权、五项软任务权重阶梯、38 行硬约束以及逆动力学前馈反解，整体结构如下图所示：

![消元决策变量、对数权重阶梯、38 行硬约束与逆动力学反解](../../assets/figures/quadruped_weighted_wbc_qp.svg)

### 4.1 决策变量消元（42 维 → 30 维）与操作空间加速度求导

若把 $\tau_a \in \mathbb{R}^{12}$ 直接纳入决策变量，QP 规模为 $42\times 38$。利用第 2 节驱动行等式 $\tau_a = M_a \dot v_{18} + h_a - J_{ca}^T f_c^W$ 将 $\tau_a$ **解析消去**，仅保留 $x = [\dot v_{18};\; f_c^W] \in \mathbb{R}^{30}$。稠密 LDLT 分解复杂度随维数立方下降：

$$
\left(\frac{30}{42}\right)^3 \approx 0.364 \quad (\text{分解计算量降低约 } 64\%)
$$

对支撑/摆动足端速度 $v_{f,i}^W = J_{c,i} v_{18}$ 求时间导数，即得操作空间线加速度关于决策变量的线性表达式 $a_{f,i}^W = J_{c,i}\dot v_{18} + \dot J_{c,i} v_{18}$。

### 4.2 SO(3) 姿态误差与机身系加权严格证明

构造目标旋转阵 $R_{\mathrm{des}} = R_z(\psi_d) R_y(\theta_d) R_x(\phi_d)$，定义世界系右误差旋转阵 $R_e = R_{\mathrm{des}} R_{WB}^T$ 及其轴角向量 $e_R^W = \theta_e \hat k_e = \log(R_e)^\vee$，期望角加速度为：

$$
\alpha_{b,\mathrm{des}}^W = k_{p,\mathrm{ori}} e_R^W + k_{d,\mathrm{ori}}(\omega_{\mathrm{des}}^W - \omega_b^W)
$$

若直接在世界系对 $(\dot\omega_b^W - \alpha_{b,\mathrm{des}}^W)$ 乘对角权重 $W_{\mathrm{ori}} = \operatorname{diag}(w_r, w_p, w_y)$，当机身偏航 $\psi = 90^\circ$ 时世界 $X$ 轴已指向机身左侧，`ch6` 置零俯仰权重将错误地关闭横滚控制。因此先左乘 $R_{BW} = R_{WB}^T$ 将角加速度残差旋回机身 FLU 系再加权：

$$
\left\|W_{\mathrm{ori}}^{1/2} R_{BW}(\dot\omega_b^W - \alpha_{b,\mathrm{des}}^W)\right\|_2^2 = \left\|W_{\mathrm{ori}}^{1/2}(\dot\omega_b^B - \alpha_{b,\mathrm{des}}^B)\right\|_2^2
$$

经过 $R_{BW}$ 正交变换后，权重向量 `ori_weight_scale` 在任意偏航角下都严格对应机身 **Roll / Pitch / Yaw 三轴**，彻底消除偏航串轴。

### 4.3 五项软任务显式残差与权重装配

对每项最小二乘残差 $w_k \|J_k x - b_k\|_2^2$，展开并略去不改变最优解的常数项与全局因子 2，累加 $P \mathrel{+}= J_k^T W_k J_k,\; q \mathrel{-}= J_k^T W_k b_k$（上图左栏按真实 $\log_{10}$ 比例绘出权重阶梯）：

| 优先级 | 任务名称 | 线性残差块 $J_k x - b_k$ | 权重 $W_k$（平地） |
|---|---|---|---|
| 1 | **支撑零滑移**（$w_i > 0.05$） | $J_{c,i}\dot v_{18} - (-\dot J_{c,i} v_{18} - 20 v_{f,i}^W)$ | $10^4 w_i I_3$ |
| 2 | **机身姿态 $SO(3)$** | $R_{BW}\dot\omega_b^W - R_{BW}\alpha_{b,\mathrm{des}}^W$ | $2000\operatorname{diag}(s_{\mathrm{ori}})$ |
| 3 | **质心线加速度** | $\dot v_b^W - a_{b,\mathrm{des}}^W$ | $800\operatorname{diag}(0.7, 0.7, 1.0)$ |
| 4 | **摆动足加速度**（$w_i \le 0.05$） | $J_{c,i}\dot v_{18} - (a_{\mathrm{sw,des},i}^W - \dot J_{c,i} v_{18})$ | $500 I_3$ |
| 5 | **MPC 力跟踪与正则** | $f_c^W - f_{\mathrm{ref}}^W$、$\dot v_{18}$ | $w_{xy}=4,\; w_z=1,\; w_{\ddot q}=0.01$ |

其中 $a_{b,\mathrm{des}}^W = [14(v_{x,d}-v_x),\; 14(v_{y,d}-v_y),\; 120(z_d-z_b)-20 v_z]^T$，$a_{\mathrm{sw,des},i}^W = R_{WB} a_{\mathrm{tgt},i}^B + 350(p_{d,i}^W - p_{f,i}^W) + 28(v_{d,i}^W - v_{f,i}^W)$（纯站立关闭解析前馈 $a_{\mathrm{tgt},i}^B$）。仅有软任务目标还不足以保证物理可行性，下面叠加 38 行硬约束以锁死动力学平衡、不打滑与电机力矩边界。

### 4.4 38 行硬约束、逆动力学反解与异常回退

如上图右栏所示，38 行线性硬约束按三块装配：
- **行 0–5 浮动基动力学等式**（6 行，等式惩罚 $\rho_{\mathrm{eq}} = 200$）：$M_f \dot v_{18} - J_{cf}^T f_c^W = -h_f$；
- **行 6–25 摩擦锥与摆动锁零**（20 行，$\rho_{\mathrm{ineq}} = 10$）：支撑腿 $f_z \in [0, 300]\ \mathrm{N}$ 及 $|f_x|, |f_y| \le \mu f_z$；摆动腿锁零并补 2 行 $[-1, 1]$ 占位；
- **行 26–37 电机力矩硬限幅**（12 行，$\rho_{\mathrm{ineq}} = 10$）：将 $\tau_a = M_a \dot v_{18} + h_a - J_{ca}^T f_c^W$ 代入 $-\tau_{\max} \le \tau_a \le \tau_{\max}$ 移项得：

$$
-17\mathbf{1}_{12} - h_a \le M_a \dot v_{18} - J_{ca}^T f_c^W \le 17\mathbf{1}_{12} - h_a
$$

求解满足收敛或工程容忍放行（`primal_res < 0.05 && dual_res < 1.0`）后，直接反算主动关节前馈力矩并经标定映射限幅输出：

$$
\boxed{\begin{aligned}
\tau_a &= M_a \dot v_{18}^* + h_a - J_{ca}^T f_c^{W*} \\
\tau_{\mathrm{motor}} &= \operatorname{clip}(D_{\mathrm{cal}}\tau_a,\; -17,\; 17)\ \mathrm{N\cdot m}
\end{aligned}}
$$

同时，求解器按一步积分 $q_{\mathrm{next}} = q_{\mathrm{math}} + \dot q_{\mathrm{math}}\Delta t + \tfrac{1}{2}\ddot q_a \Delta t^2$ 输出期望关节角 `q_math_next`。WBC 正常生效时电机固件位置刚度强制置零（**`kp = 0`**），底层阻尼按有效支撑权重平滑插值 $k_d = (1-w_{\mathrm{eff}})\cdot 0.15 + w_{\mathrm{eff}}\cdot 0.30$；若单拍求解失败，则立即切回闭链静力重力前馈加安全 PD（`kp=20, kd=1.5`）。

> **核心结论**：WeightedWbc 借驱动行解析消元将决策变量由 42 维压缩至 30 维（LDLT 计算量降至 0.36×），通过 $R_{BW}$ 左乘杜绝偏航姿态串轴，并将浮动基平衡、摩擦锥与 $\pm 17\ \mathrm{N\cdot m}$ 力矩限幅统一写入 38 行硬约束。

至此，上层 96×160 MPC 与下层 30×38 WBC 均已归结为标准凸二次规划；它们能否在 500 Hz 实时环内零堆分配、毫秒级收敛，取决于共用的定长 ADMM 求解器。

## 5. 编译期定长 ADMM 凸 QP 求解器推导（`AdmmQpSolver`）

本节从增广拉格朗日分裂出发，证明近端 $x$-子问题单次 LDLT 分解的严格正定性，并推导过松弛闭式盒式投影与热启动收敛特性，算法循环与真实收敛曲线见下图：

![AdmmQpSolver 单次 LDLT 循环与站立态真实残差收敛曲线](../../assets/figures/quadruped_admm_qp_solver.svg)

### 5.1 指示函数分裂与增广拉格朗日构造

针对标准凸 QP $\min_x \tfrac{1}{2} x^T P x + q^T x\ \text{s.t.}\ l \le A x \le u$，引入辅助变量 $z = A x \in \mathbb{R}^M$ 与凸指示函数 $\mathcal{I}_{[l,u]}(z)$（在箱内取 0，越界取 $+\infty$），等价改写为可分裂形式：

$$
\begin{aligned}
&\min_{x, z}\; \tfrac{1}{2} x^T P x + q^T x + \mathcal{I}_{[l,u]}(z) \\
&\text{s.t.}\; A x - z = 0
\end{aligned}
$$

构造带逐行惩罚向量 $\rho \in \mathbb{R}_{>0}^M$（自动识别 $|u_i - l_i| < 10^{-9}$ 的等式行赋高惩罚 $\rho_{\mathrm{eq}}$，不等式行赋 $\rho_{\mathrm{ineq}}$）与对偶乘子 $y \in \mathbb{R}^M$ 的增广拉格朗日函数：

$$
L_\rho(x, z, y) = \tfrac{1}{2} x^T P x + q^T x + \mathcal{I}_{[l,u]}(z) + y^T(A x - z) + \tfrac{1}{2}(A x - z)^T \operatorname{diag}(\rho)(A x - z)
$$

### 5.2 近端主变量子问题与单次 LDLT 严格正定性证明

在 $x$-子问题中加入近端正则项 $\tfrac{\sigma}{2}\|x - x^k\|_2^2$（$\sigma > 0$），并对 $\tilde x$ 求梯度置零 $\nabla_x L_\rho = 0$：

$$
\begin{aligned}
P \tilde x + q + \sigma(\tilde x - x^k) + A^T y^k + A^T \operatorname{diag}(\rho)(A\tilde x - z^k) &= 0 \\
\underbrace{\big(P + \sigma I_N + A^T \operatorname{diag}(\rho) A\big)}_{H}\,\tilde x &= \sigma x^k - q + A^T(\rho\odot z^k - y^k)
\end{aligned}
$$

由于 $P \succeq 0$、$A^T \operatorname{diag}(\rho) A \succeq 0$ 且 $\sigma > 0$，对任意非零 $v \in \mathbb{R}^N$ 有：

$$
v^T H v = v^T P v + \sigma \|v\|_2^2 + \|\rho^{1/2}\odot (A v)\|_2^2 \ge \sigma \|v\|_2^2 > 0
$$

**故 $H$ 恒严格对称正定（SPD）且在单次求解迭代中完全不变**：只需在进入循环前执行**一次 $O(N^3)$ LDLT 分解**，后续每步迭代仅需一次 $O(N^2)$ 三角回代即可求得 $\tilde x^{k+1}$。

### 5.3 过松弛、盒式闭式投影、对偶上升与真实收敛曲线

引入过松弛因子 $\alpha = 1.6$ 计算 $\tilde z^{k+1} = \alpha A\tilde x^{k+1} + (1 - \alpha) z^k$，随后求解 $z$-子问题并配方：

$$
\begin{aligned}
z^{k+1} &= \arg\min_{z \in [l,u]}\; y^{k,T}(\tilde z^{k+1} - z) + \tfrac{1}{2}\sum_{i=1}^M \rho_i (\tilde z_i^{k+1} - z_i)^2 \\
&= \arg\min_{z \in [l,u]}\; \tfrac{1}{2}\sum_{i=1}^M \rho_i \left(z_i - \Big(\tilde z_i^{k+1} + \frac{y_i^k}{\rho_i}\Big)\right)^2 \\
&= \operatorname{clip}\!\big(\tilde z^{k+1} + y^k \oslash \rho,\; l,\; u\big)
\end{aligned}
$$

即各分量独立的 $O(M)$ 闭式欧氏投影。最后执行对偶上升并更新主变量：

$$
y^{k+1} = y^k + \rho \odot (\tilde z^{k+1} - z^{k+1}), \qquad x^{k+1} = \tilde x^{k+1}
$$

求解器仅在首步、末步与每 10 步检查 $\ell_\infty$ 原始/对偶残差 $r_p = \|Ax - z\|_\infty$ 与 $r_d = \|Px + q + A^T y\|_\infty$。两实例配置汇总如下：

| 实例 | 规模 (N, M) | max_iter | sigma | rho_ineq / rho_eq | eps_abs / eps_rel | 容忍放行门限 |
|---|---|---|---|---|---|---|
| SrbdMpc（41.7 Hz） | (96, 160) | 200 | 1e-6 | 1e-2 / 0.5 | 1e-2 / 1e-2 | $r_p < 0.2,\; r_d < 5.0$ |
| WeightedWbc（500 Hz） | (30, 38) | 250 | 1e-5 | 10.0 / 200.0 | 1e-3 / 1e-3 | $r_p < 0.05,\; r_d < 1.0$ |

如上图右栏由 Python 真实运行 `AdmmQpSolver` 绘制的收敛曲线所示：站立态 30×38 WeightedWbc 冷启动仅需 **30 步**收敛至 $10^{-3}$ 门限，微扰热启动后进一步降至 **20 步**；96×160 SRBD-MPC 仅需 **10 步**即达标，印证了单次 LDLT 与热启动在 500 Hz 实时闭环中的高效性。

> **核心结论**：`AdmmQpSolver<N,M>` 凭借编译期定长存储、单次 $O(N^3)$ LDLT 分解、$O(M)$ 闭式盒式投影与热启动，在站立态仅需 10–30 步即可收敛，满足 500 Hz / 41.7 Hz 双环确定性预算。

至此，从五杆闭链几何到 12 轴电机前馈力矩的整套数学推导链已完全闭合。最后汇总最易误触的 6 条数值红线与 4 道综合自测题用于复盘核验。

## 6. 核心算法综合自测与边界思考

下表梳理了闭链运动学、约化动力学与 MPC/WBC 联调中最常见的 6 类概念与数值误区：

| 常见误区 | 数学与数值事实纠偏 |
|---|---|
| 认为 FL/BR 才是 $\det(S_i)=-1$ 的镜像腿 | 标定表实测：**FR (+1,+1,-1) 与 BL (-1,-1,-1)** 满足 $\det(S_i)=-1$，伪向量必须乘 $\det(S_i) S_i$ |
| 闭链动力学忽略速度平方偏置 $b_p$ | 被动加速度 $\ddot q_p = J_{pa}\ddot\theta_a + b_p$，漏掉 $b_p$ 将导致高速摆腿前馈失真 |
| 直接把 SRBD-MPC 参考力当关节最终力矩依据 | SRBD 降频且未计腿惯量与电机饱和，必须由 500 Hz WeightedWbc 结合实测 $\bar M, \bar h$ 与 $\pm 17\ \mathrm{N\cdot m}$ 协调 |
| 在世界系直接乘 `ori_weight_scale` | 偏航后世界 $x/y$ 不再对齐机身 roll/pitch；须先左乘 $R_{BW}$ 旋回机身系加权 |
| 认为腾空全摆动帧 WeightedWbc Hessian 仍然可逆 | 失去支撑任务后须依靠广义加速度正则 $w_{\ddot q} = 0.01$ 保 $P$ 严格正定 |
| WeightedWbc 运行期间仍开启高固件 $k_p$ | 双重位置刚度会与前馈力矩对抗抖振；正常 WBC 须保持 $k_p = 0$，仅留 0.15–0.30 轻阻尼 |

1. 证明为何 $\det(S_i)=-1$ 时角速度与旋转轴需乘 $\det(S_i) S_i$，并核验 FR 腿斜轴 $u_{\theta_3}^B$ 在机身 FLU 系的符号。
2. 结合第 2 节 Jourdain 虚功公式，说明为何 18-DoF 约化动力学不需要显式求解 8 个被动拉格朗日乘子 $\lambda$。
3. 代数推演前向欧拉 1 拍位置滞后如何导致 SRBD-MPC 静站输出 120.09 N 而 WeightedWbc 仍输出 113.01 N。
4. 在 `AdmmQpSolver` 中，为何 $H = P + \sigma I + A^T \operatorname{diag}(\rho) A$ 在迭代过程中恒定且严格正定？若 $\rho_{\mathrm{eq}}$ 设置过大或过小会分别产生什么数值现象？

??? info "自测参考解析（点击展开核对）"
    1. 对角反射阵满足 $S_i^T=S_i^{-1}=S_i$，逐分量展开叉乘得 $(S_i a)\times(S_i b) = (\det S_i) S_i(a\times b)$；对 FR 取 $(s_x,s_y,s_z)=(+1,+1,-1)$，$\det S=-1$，代入 $u_{\theta_3}^B = (s_y s_z\sin\gamma, 0, s_x s_y\cos\gamma)^T = (-\sin 60^\circ, 0, +\cos 60^\circ)^T$。
    2. 任意合法虚速度满足 $\delta v_{26} = T \delta v_{18}$，且闭链速度约束满足 $J_{\mathrm{loop}} T \equiv 0$；故约束力虚功 $\delta v_{18}^T (J_{\mathrm{loop}} T)^T \lambda \equiv 0$ 在投影后严格归零。
    3. $p_{z,1} = p_{z,0} + \Delta t v_{z,0}$ 不含首步力 $F_{z,0}$，只有 $p_{z,2}$ 开始受 $F_{z,0}$ 影响；在 $Q_{p_z}=500 \gg R_{f_z}=2\times 10^{-6}$ 的有限时域与 $10^{-2}$ ADMM 容差下使首步推力偏高约 7 N。下层 WBC 以精确浮动基等式 $M_f\dot v_{18} - J_{cf}^T f_c = -h_f$ 为硬约束且力跟踪权重仅 $w_z=1$，故仍严格收敛于 $mg = 113.01\ \mathrm{N}$。
    4. 单次求解内 $P, A, \rho$ 不随迭代步变化且 $\sigma > 0$，故 $v^T H v \ge \sigma\|v\|_2^2 > 0$，只需分解一次。$\rho_{\mathrm{eq}}$ 过小会使浮动基等式松弛、反解力矩偏离物理平衡；过大则会急剧恶化 $H$ 条件数，拖慢收敛甚至引发浮点病态。

### 跨专题导航与参考资料

- **本项目回链**：[本章总览](index.md) ｜ [第 1 篇：整机架构与系统总览](整机架构与系统总览.md) ｜ [第 2 篇：硬件驱动与实时感知规划](硬件驱动与实时感知规划.md)
- **基础理论专题**：[单刚体动力学 SRBD](../../02_运动学与动力学/5.浮动基座与接触动力学/单刚体动力学SRBD.md)、[Convex MPC](../../05_控制理论与算法/7.模型预测控制/Convex_MPC.md)、[全身控制 WBC 与 HQP](../../05_控制理论与算法/8.全身控制WBC/全身控制WBC与HQP.md)、[ADMM 与 OSQP 原理](../../03_数值优化与求解器/4.数值求解器原理与选型/ADMM与OSQP原理.md)
- **参考文献**：Di Carlo et al. (2018) *MIT Cheetah 3 Convex MPC* (IROS); Bledt et al. (2018) *MIT Cheetah 3 Design and Control* (IROS); Stellato et al. (2020) *OSQP* (Math. Prog. Comp.); Featherstone (2008) *Rigid Body Dynamics Algorithms* (Springer)。
