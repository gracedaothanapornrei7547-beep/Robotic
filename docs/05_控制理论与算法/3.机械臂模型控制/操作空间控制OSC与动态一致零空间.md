# 操作空间控制 OSC 与动态一致零空间

!!! abstract "本章定位"
    - **核心问题**：当机械臂任务直接定义在末端笛卡尔空间时，如何将多连杆动力学严格投影为操作空间方程 $\Lambda(q)\dot V + \eta(q,\dot q) = F$ 以消除末端各向异性惯量畸变，并推导出在力矩层对主任务加速度严格零泄漏的**动态一致零空间投影 $N^T$**。
    - **前置基础**：[计算力矩控制 CTC 与反馈线性化](计算力矩控制CTC与反馈线性化.md)、[雅可比矩阵 Jacobian](../../02_运动学与动力学/2.微分运动学与静力学/雅可比矩阵Jacobian.md)。
    - **下游去向**：[阻抗控制与导纳控制](../4.交互与力控制/阻抗控制与导纳控制.md)、[全身控制 WBC 与 HQP](../8.全身控制WBC/全身控制WBC与HQP.md)。
    - **数值验证**：`code/control/test_control_algorithms.py`（`test_2r_osc_dynamic_consistent_nullspace`）。

在实际抓取、插孔或擦拭作业中，工艺指标从来不是“3 号关节转 $30^\circ$”，而是直接给定末端执行器（TCP）在笛卡尔空间里的位置、速度与接触力。面对末端任务，如果图省事只在末端挂一个虚拟弹簧 $\tau = J^T(K_x e_x + D_x e_V) + G(q)$，很快就会发现机械臂像喝醉了一样：沿前后方向轻轻一推就过冲晃荡，沿上下方向使劲推却迟钝无比；更糟糕的是，当一台 7 轴机械臂试图利用多余的 1 个自由度在“零空间”里把肘部往旁边躲一躲避开障碍物时，明明套用了运动学零空间投影矩阵 $(I - J^\dagger J)^T$，末端却依然猛地偏离了预定轨迹！

这两个现象揭示了机械臂笛卡尔控制的本质矛盾：第一，关节空间的耦合惯量 $M(q)$ 映射到末端后会呈现剧烈的方向各向异性；第二，在动力学层面，**速度正交绝不等于加速度/力矩正交**。Oussama Khatib 提出的<span class="ekf-key">操作空间控制（Operational Space Control, OSC）</span>正是计算力矩控制 CTC 在末端任务空间的严格对偶推广。

## 1. 操作空间动力学推导与惯量各向异性 {: .derivation-heading }

设任务雅可比 $J(q) \in \mathbb{R}^{m\times n}$ 满行秩（$m \le n$），任务速度 $V = J\dot q$ 与广义力 $F$ 定义在同一点与同一坐标系下。先考虑无外界接触力，将虚功映射 $\tau = J^T F$ 代入关节动力学 $M(q)\ddot q + h(q,\dot q) = \tau$，解出关节加速度：

$$
\ddot q = M^{-1}\big(J^T F - h\big)
$$

对 $V = J(q)\dot q$ 求时间全导数得到末端加速度 $\dot V = J\ddot q + \dot J \dot q$，将上式代入消去 $\ddot q$：

$$
\dot V = \big(J M^{-1} J^T\big) F - J M^{-1} h + \dot J \dot q
$$

由于 $M^{-1}(q) \succ 0$ 且 $J(q)$ 满行秩，对称矩阵 $A_{\mathrm{task}}(q) = J M^{-1} J^T \in \mathbb{R}^{m\times m}$ 严格正定可逆，称为末端机动度（Mobility）矩阵。定义其逆矩阵为<span class="ekf-key">操作空间惯量矩阵（Operational Space Inertia Matrix）</span>：

$$
\boxed{\Lambda(q) = \big(J M^{-1} J^T\big)^{-1}} \tag{1}
$$

将末端加速度方程两端同时左乘 $\Lambda(q)$ 消去 $J M^{-1} J^T$ 并移项，即得完整的操作空间刚体动力学方程：

$$
\boxed{
\begin{aligned}
\Lambda(q)\dot V + \eta(q, \dot q) &= F \\
\eta(q, \dot q) &= \Lambda\big(J M^{-1} h - \dot J \dot q\big)
\end{aligned}
} \tag{2}
$$

偏置力 $\eta(q,\dot q)$ 统一打包了两部分贡献：关节重力和科氏力经惯性投影到末端的效果 $\Lambda J M^{-1} h$，以及由连杆旋转引起的雅可比几何变化项 $-\Lambda \dot J \dot q$（若存在外部环境接触力 $F_{\mathrm{ext}}$，右端记作 $F + F_{\mathrm{ext}}$）。

为什么非乘这个 $\Lambda(q)$ 不可？从平面 2R 直角构型 $q = [0, \pi/2]^T$ 的惯量椭球（图 1）一眼便知：沿 X 轴方向只需摆动轻巧的小臂，末端等效质量仅 $\Lambda_x = 0.333\ \mathrm{kg}$（机动度 $A_x = 3.0$）；而沿 Y 轴方向力矩线穿过肘关节直顶沉重的大臂，等效质量暴增至 $\Lambda_y = 1.667\ \mathrm{kg}$（机动度 $A_y = 0.6$）——**两个正交方向上的等效质量相差整整 5 倍**！不乘 $\Lambda(q)$ 的普通 Task-Space PD，施加同样的 $1\ \mathrm{N}$ 任务力在 X 轴加速 $3.0\ \mathrm{m/s^2}$，在 Y 轴却只加速 $0.6\ \mathrm{m/s^2}$，必然导致轻轴过冲振荡、重轴迟钝拖尾。

![平面 2R 直角构型操作空间惯量椭圆与等效质量各向异性](../../assets/figures/ctrl_osc_inertia_ellipsoid.svg)

*图 1　平面 2R 直角构型的操作空间惯量椭圆 $\Lambda$ 与机动度椭圆 $A$（X 与 Y 方向等效质量相差 5 倍）*

## 2. OSC 闭环律与三维姿态误差边界

站在操作空间动力学 $\Lambda(q)\dot V + \eta(q,\dot q) = F$ 上，先在末端加速度层指定解耦目标：

$$
a^* = \dot V_d + K_x e_x + D_x (V_d - V)
$$

代入方程迫使 $\dot V = a^*$，经虚功映射回关节力矩：

$$
F = \Lambda a^* + \eta, \qquad \boxed{\tau = J^T\big(\Lambda a^* + \eta\big)}
$$

在模型准确、无外力且非奇异的前提下，平动自由度闭环满足全向一致、彻底解耦的常系数方程 $\ddot e_p + D_p \dot e_p + K_p e_p = 0$。

!!! important "平动欧氏空间与三维旋转 SO(3) 的区分"
    平动坐标属于 $\mathbb R^3$，线性误差方程严格成立；但若任务涵盖三维姿态（$R \in SO(3)$），旋转误差必须采用李群对数映射 $e_R = \mathrm{Log}(R_d R^T)^\vee$ 并与角速度 $\omega$ 统一在同一参考系下。由于 $\dot e_R$ 与角速度误差 $\omega_d - \omega$ 之间隔着非线性 $SO(3)$ 右雅可比逆矩阵，大姿态误差下旋转通道不再严格满足全局欧氏线性化。

## 3. 冗余自由度与动态一致零空间投影推导 {: .derivation-heading }

当机械臂自由度多于主任务维度（$n > m$，例如 7 轴臂跟踪 6 维末端位姿，或 6 轴臂只控 3 维空间位置）时，我们自然希望在冗余自由度内叠加次任务力矩 $\tau_0 = K_0(q_{\mathrm{rest}} - q) - D_0 \dot q$ 来维持舒适构型、避开关节限位或躲避障碍物，同时保证次任务**绝不向主任务末端加速度产生任何干扰**。

### 3.1 为何运动学伪逆投影在力矩层一定会“漏”？

微分运动学里最常用的欧氏伪逆 $J^\dagger = J^T(J J^T)^{-1}$ 对应的投影阵 $N_k = I - J^\dagger J$ 只保证速度约束 $J \dot q_{\mathrm{null}} = 0$。然而附加关节力矩 $\tau_{\mathrm{null}}$ 并不直接变成速度，它必须**先穿过质量逆矩阵 $M^{-1}(q)$ 产生关节加速度** $\Delta\ddot q = M^{-1}\tau_{\mathrm{null}}$，再经雅可比投影到末端变成虚假加速度 $\Delta \dot V = J M^{-1}\tau_{\mathrm{null}}$！只要质量阵 $M(q)$ 不是单位阵的标量倍，$J M^{-1} N_k^T$ 就绝不为零，运动学零空间必然通过惯性耦合把次任务力矩泄露到主任务末端上。

### 3.2 动能度规极小化与动态一致广义逆 $\bar J$

要斩断这道经由 $M^{-1}(q)$ 的加速度泄漏，必须在含质量度规的黎曼空间中求最小动能速度映射：

$$
\min_v \;\frac{1}{2} v^T M v \qquad \text{s.t.}\quad J v = V
$$

构造拉格朗日函数 $\mathcal{L}(v, \ell) = \frac{1}{2} v^T M v + \ell^T(V - J v)$（乘子 $\ell \in \mathbb R^m$），对 $v$ 求梯度并令为零得 $v = M^{-1} J^T \ell$；回代约束 $J M^{-1} J^T \ell = V$ 解出乘子（物理意义恰好为末端广义动量）$\ell = \Lambda V$，从而唯一定义<span class="ekf-key">动态一致广义逆（Dynamically Consistent Generalized Inverse）</span>：

$$
\boxed{\bar J = M^{-1} J^T \Lambda} \tag{3}
$$

显而易见 $J \bar J = (J M^{-1} J^T)\Lambda = I_m$。定义速度层零空间算子 $N = I - \bar J J = I - M^{-1} J^T \Lambda J$（满足 $J N = 0,\; N^2 = N$）；由于广义力位于广义速度的对偶空间，力矩层的零空间投影算子是 $N$ 的转置 **$N^T$**，由此得到含次任务的完整 OSC 控制律：

$$
\boxed{\tau = J^T F + N^T \tau_0} \tag{4}
$$

**主任务加速度零泄漏严格证明**：直接左乘 $J M^{-1}$ 检验次任务力矩 $N^T \tau_0$ 产生的末端加速度：

$$
\begin{aligned}
J M^{-1} N^T &= J M^{-1} \big(I - J^T \Lambda J M^{-1}\big) \\
&= J M^{-1} - \underbrace{\big(J M^{-1} J^T\big)\Lambda}_{I_m} J M^{-1} = 0
\end{aligned}
$$

无论次任务 $\tau_0$ 多么剧烈，经 $N^T$ 投影后在当前瞬时对主任务末端加速度的干扰严格为零！

!!! warning "绝不可漏写力矩投影算子上的转置 Nᵀ"
    欧氏投影阵 $N_k = I - J^\dagger J$ 是对称矩阵（$N_k^T = N_k$），但黎曼度规下的动态一致斜投影 $N = I - \bar J J$ **在欧氏内积下并不对称（$N^T \ne N$）**。速度投影用 $N \dot q_0$，力矩投影必须用 $N^T \tau_0$——代码中一旦漏写转置 `.transpose()`，主任务加速度泄漏立刻爆发甚至翻倍。

## 4. 2R 直角构型全链路手算与泄漏定量对比

继续沿用直角静止 2R 模型（$q = [0, \pi/2]^T,\; \dot q = [0, 0]^T$），这里 $J = \begin{bsmallmatrix} -0.4 & -0.4 \\ 0.5 & 0 \end{bsmallmatrix}$、$M^{-1} = \begin{bsmallmatrix} 2.4 & -2.4 \\ -2.4 & 21.15 \end{bsmallmatrix}$、$h = G = [9.81, 0]^T$。

### 4.1 全维 2D 操作空间 OSC 验算

逐步求出 $J M^{-1} = \begin{bsmallmatrix} 0 & -7.5 \\ 1.2 & -1.2 \end{bsmallmatrix}$、$J M^{-1} J^T = \operatorname{diag}(3,\; 0.6)$，故：

$$
\begin{aligned}
\Lambda &= \operatorname{diag}\left(\frac{1}{3},\; \frac{5}{3}\right), \\
\eta &= \Lambda (J M^{-1} h) = \begin{bmatrix} 0 \\ 19.62 \end{bmatrix}\ \mathrm{N}
\end{aligned}
$$

给定位置误差 $e_p = [0.02, 0.01]^T\ \mathrm{m}$、$K_x = 100 I$（目标加速度 $a^* = [2, 1]^T\ \mathrm{m/s^2}$），算得任务力与关节力矩：

$$
\begin{aligned}
F &= \Lambda a^* + \eta = \begin{bmatrix} 0.666667 \\ 21.286667 \end{bmatrix}\ \mathrm{N}, \\
\tau &= J^T F = \begin{bmatrix} 10.376667 \\ -0.266667 \end{bmatrix}\ \mathrm{N\cdot m}
\end{aligned}
$$

回代动力学 $\ddot q = M^{-1}(\tau - h) = [2, -7]^T\ \mathrm{rad/s^2}$，再映射回末端验证 $J \ddot q = [2, 1]^T = a^*$，与期望末端加速度分毫不差。

### 4.2 1D X-任务下三种零空间投影泄漏对照

将主任务退化为仅控制末端 X 坐标（$J_x = [-0.4, -0.4]$），释放 1 维零空间并施加次任务力矩 $\tau_0 = [1, 0]^T\ \mathrm{N\cdot m}$。从图 2 可以直观看到三种写法的天壤之别：

![1D-X 任务零空间力矩投影的末端加速度泄漏对比](../../assets/figures/ctrl_osc_nullspace_leakage.svg)

*图 2　2R 机械臂 1D-X 主任务下三种零空间投影产生的 X 向加速度泄漏对照*

- **误用运动学伪逆 $N_k^T \tau_0$**：$N_k = \begin{bsmallmatrix} 0.5 & -0.5 \\ -0.5 & 0.5 \end{bsmallmatrix}$，投影力矩 $[0.5, -0.5]^T$ 经 $J_x M^{-1} = [0, -7.5]$ 产生高达 **$+3.75\ \mathrm{m/s^2}$** 的虚假 X 向加速；
- **漏写转置误用 $N_{\mathrm{dyn}} \tau_0$**：由 $\Lambda_x = 1/3$ 得 $\bar J_x = [0, -2.5]^T$、$N_{\mathrm{dyn}} = \begin{bsmallmatrix} 1 & 0 \\ -1 & 0 \end{bsmallmatrix}$；漏写转置算出 $[1, -1]^T$，泄漏竟翻倍至 **$+7.50\ \mathrm{m/s^2}$**；
- **正确动态一致 $N_{\mathrm{dyn}}^T \tau_0$**：$N_{\mathrm{dyn}}^T \tau_0 = [1, 0]^T$，检验 $J_x M^{-1} [1, 0]^T = 0.00\ \mathrm{m/s^2}$——次任务力矩全部落进关节 1（恰好在 $J_x M^{-1}$ 的零空间里），实现了**严格零泄漏**。

## 5. 实时 Cholesky 流水线、奇异边界与向交互控制演进

在 `500–1000 Hz` 控制循环中，显式求逆矩阵 $M^{-1}$ 和 $\Lambda = (J M^{-1} J^T)^{-1}$ 既浪费算力又损失条件数精度。工程标准做法是四步 Cholesky 流水线：先解多右端线性方程 $M Y = J^T$ 得 $Y = M^{-1} J^T$；再组装小矩阵 $A = J Y \in \mathbb R^{m\times m}$ 并做 Cholesky 分解；随后复用同一分解求解 $A F = a^* + J M^{-1}h - \dot J \dot q$ 得到 $F$；最后复用同一分解求解 $A \bar J^T = Y^T$ 并转置得到 $\bar J$，全程免除显式求逆。

临近运动学奇异构型（$A$ 最小特征值趋零）时，虽可引入阻尼正则化 $\Lambda_\epsilon = (A + \epsilon I)^{-1}$ 防止力矩爆炸，但必须清楚代价：**$J \bar J_\epsilon = A(A + \epsilon I)^{-1} \ne I$，零空间严格零泄漏随之退化为近似隔离**。而若要严格限制关节力矩与速度硬界，则需移步第 8 分目录的[全身控制 WBC 与 HQP](../8.全身控制WBC/全身控制WBC与HQP.md)。

此外，纯轨迹型 OSC 在接触刚性桌面承受未知外力 $F_{\mathrm{ext}}$ 时，闭环方程为 $\delta\ddot x + D_x \delta\dot x + K_x \delta x = \Lambda^{-1}(q) F_{\mathrm{ext}}$——末端被动呈现的依然是随构型漂移的自然惯量 $\Lambda(q)$，且硬碰硬极易爆出力矩冲击。如何主动把末端塑造成任意指定的柔顺“虚拟质量—弹簧—阻尼”，正是下一章[阻抗控制与导纳控制](../4.交互与力控制/阻抗控制与导纳控制.md)的主题。

## 6. 易混概念与工程红线

| 易混点 / 红线 | 常见错误理解 | 严格结论与工程处理 |
|---|---|---|
| Task-Space PD+G vs OSC | 认为 $\tau = J^T F_{\mathrm{PD}} + G$ 就能让末端各向同性 | 未乘 $\Lambda(q)$ 也未补 $-\Lambda\dot J\dot q$，轻重轴加速度能差数倍；完整动态解耦须用 OSC |
| 速度投影 $N$ vs 力矩投影 $N^T$ | 仿照对称正交阵在代码里写 `tau += N * tau0` | 动态一致斜投影 $N \ne N^T$，漏写转置会让末端泄漏加速度加倍 |
| OSC vs 主动柔顺阻抗 | 以为 OSC 自带了用户指定的末端等效惯量 | 纯轨迹 OSC 呈现自然惯量 $\Lambda(q)$；主动塑形 $(M_d, D_d, K_d)$ 须接入阻抗/导纳控制 |

## 7. 自测题

1. 在操作空间动力学 $\Lambda\dot V + \eta = F$ 中，偏置力 $\eta = \Lambda(J M^{-1} h - \dot J\dot q)$ 里的 $-\Lambda\dot J\dot q$ 项物理意义是什么？为什么在直角 2R 算例中 $\dot q = 0$ 时这一项为零，而在高速摆动时却不能省？
2. 动能度规极小化推导出的乘子 $\ell = \Lambda V$ 在物理上代表什么量？
3. 为什么运动学伪逆零空间 $N_k^T \tau_0$ 在力矩层一定会干扰主任务末端加速度，而动态一致投影 $N^T \tau_0$ 却能做到严格零泄漏？若加入了奇异阻尼 $\epsilon I$，零泄漏还会严格成立吗？
4. 若 6 轴 UR5e 机械臂仅控制末端 3 维位置（$m=3$）不管姿态，冗余零空间是多少维？若控制全部 6 维位姿（$m=6$），6 轴 UR5e 与 7 轴 Franka Panda 的零空间维度各为多少？

??? example "参考解析"
    1. 末端加速度 $\dot V = J\ddot q + \dot J\dot q$ 包含由关节角速度引起、随构型变化的雅可比向心/几何附加加速度 $\dot J\dot q$；乘以 $-\Lambda$ 后恰为抵消这部分几何附加加速度所需的任务空间力。静止时 $\dot q = 0$ 故该项为零，高速运动时 $\dot J\dot q$ 不可忽略。
    2. $\ell = \Lambda V$ 的平动与转动分量分别具有动量（$\mathrm{N\cdot s}$）和角动量（$\mathrm{N\cdot m\cdot s}$）量纲，代表让末端从静止瞬时跃迁至速度 $V$ 所需的任务空间广义动量（冲量）。
    3. 因为次任务力矩 $\tau_{\mathrm{null}}$ 先经 $M^{-1}$ 转为关节加速度再经 $J$ 映射至末端，即必须满足 $J M^{-1}\tau_{\mathrm{null}} = 0$。$N_k$ 仅使 $J N_k = 0$ 而未包含 $M^{-1}$，故产生串扰；$N^T$ 专门针对对偶加权度规构造，使 $J M^{-1} N^T \equiv 0$。加入奇异阻尼后 $J\bar J_\epsilon = A(A+\epsilon I)^{-1} \ne I$，零泄漏退化为近似隔离。
    4. UR5e 仅控 3D 位置时零空间为 `6 - 3 = 3` 维；满秩控制 6D 位姿时，6 轴 UR5e 无冗余（`0` 维），7 轴 Panda 具有 `1` 维零空间用于肘部避障或中位维持。

## 8. 参考资料

- Oussama Khatib, "A Unified Approach for Motion and Force Control of Robot Manipulators: The Operational Space Formulation", *IEEE Journal on Robotics and Automation*, 1987
- Bruno Siciliano et al., *Robotics: Modelling, Planning and Control*（操作空间控制与冗余投影）
- Kevin M. Lynch, Frank C. Park, *Modern Robotics*（末端动力学与伪逆）
