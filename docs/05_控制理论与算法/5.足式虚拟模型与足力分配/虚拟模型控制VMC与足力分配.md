# 虚拟模型控制 VMC 与足力分配

!!! abstract "本章定位"
    - **核心问题**：如何不经昂贵的全身逆动力学迭代，把机身期望平衡力/力矩与摆动足跟踪通过“虚拟弹簧—阻尼 + Grasp 矩阵足力分配 QP”实时转化为各关节力矩，同时严守“地面只能推不能拉（$f_z \ge 0$）”与库仑摩擦锥红线。
    - **前置基础**：[串级、并联、多变量解耦与控制谱系](../2.经典控制与前馈/串级并联多变量解耦与控制谱系.md)、[操作空间控制 OSC 与动态一致零空间](../3.机械臂模型控制/操作空间控制OSC与动态一致零空间.md)、[标准 QP 与 KKT 条件](../../03_数值优化与求解器/2.凸优化与二次规划/标准QP与KKT条件.md)。
    - **下游去向**：[凸模型预测控制 Convex MPC](../7.模型预测控制/Convex_MPC.md)、[全身控制 WBC 与 HQP](../8.全身控制WBC/全身控制WBC与HQP.md) 及十二并联腿四足实机架构 [闭链动力学与 MPC+WBC 核心算法](../../09_个人项目集合/2.十二自由度并联腿四足/闭链动力学与MPC_WBC核心算法.md)。
    - **数值验证**：`code/control/test_control_algorithms.py`（`test_quadruped_vmc_and_weighted_grasp_qp` 与 `test_vmc_leg_torque_and_constrained_grasp_qp`）。

一台四足机器人在斜坡或对角小跑中站立不稳时，最诱人的直觉做法是“每条腿各自跑一个笛卡尔空间弹簧—阻尼，像四根独立避震器那样把机身托住”。真机一上电，往往立刻暴露两个灾难：第一，若把每条腿独立当成悬挂弹簧，四条腿在俯仰、滚转与平动之间缺乏协同，某条受载轻的腿很容易算成“拉着地面往下拽”的负法向力，实际足底却瞬间离地打滑；第二，即便事后强行把超限足力按 $f_z \ge 0$ 和摩擦圆锥逐腿截断，被截断掉的分力没有由其余支撑腿补上，机身总合力矩立刻坍塌并向一侧翻倒。

<span class="ekf-key">虚拟模型控制（Virtual Model Control, VMC）</span>与<span class="ekf-key">足力分配（Force Distribution / Grasp QP）</span>正是为了解决这一“局部柔顺直觉与全局受力约束相矛盾”的工程难题：它把机身和足端的控制目标转化为直观的物理弹簧—阻尼假想器件，先算出机身所需要的净合外力/力矩（Wrench），再在“非负支撑力 + 摩擦锥”的可行域内通过二次规划统一分摊给所有着地足端，最后借虚功原理一步映射为关节电机力矩。

## 1. 虚拟模型的物理直觉：从单腿虚功到机身六维扳手 {: .derivation-heading }

### 1.1 单腿 VMC 与“踩地力 vs 地面反力”正负号红线

在固定基座机械臂中，末端向环境输出主动推力 $F_{\mathrm{ee}}$ 所需的关节力矩是 $\tau = J^T F_{\mathrm{ee}}$。然而在足式机器人上，几乎所有关于“地面反作用力（Ground Reaction Force, GRF）$f_{\mathrm{grf}}$”与“足端踩地力 $f_{\mathrm{foot}}$”的符号错误都源于把两者混为一谈。

设机体坐标系中第 $i$ 条腿足端相对髋关节的位置为 $p_i(q_i) \in \mathbb{R}^3$，其足端雅可比定义为 $J_i(q_i) = \partial p_i / \partial q_i$（即 $\dot p_i = J_i \dot q_i$）。若我们在机身与足端之间挂接一个虚拟三轴弹簧—阻尼，期望足端相对机身的跟踪误差为 $e_p = p_{i,d} - p_i$、$e_v = \dot p_{i,d} - \dot p_i$，则控制器希望**足端对地面施加的虚拟力**为：

$$
f_{\mathrm{foot}} = K_p (p_{i,d} - p_i) + K_d (\dot p_{i,d} - \dot p_i)
$$

依据虚功原理 $\tau_i^T \delta q_i = f_{\mathrm{foot}}^T \delta p_i = (J_i^T f_{\mathrm{foot}})^T \delta q_i$，电机需要施加的关节力矩为 $\tau_i = J_i^T f_{\mathrm{foot}}$。而在牛顿第三定律下，==地面对足端向上的支撑反作用力恰与足端向下踩地的力大小相等、方向相反==（$f_{\mathrm{grf}} = -f_{\mathrm{foot}}$）。因此，一旦上层足力分配器输出的是**地面作用在足端上的期望反力 $f_{i,\mathrm{grf}}$**，落地到关节力矩必须带负号：

$$
\boxed{\tau_i = J_i^T(q_i)\, f_{\mathrm{foot}} = -J_i^T(q_i)\, f_{i,\mathrm{grf}}} \tag{1}
$$

**平面 2R 单腿符号验算**：取连杆长度 $l_1 = l_2 = 0.25\ \mathrm{m}$，正运动学定义为 $x = l_1\sin q_1 + l_2\sin(q_1+q_2)$、$z = -l_1\cos q_1 - l_2\cos(q_1+q_2)$（$z$ 轴向上，$q_1$ 为大腿绕 $+y$ 轴转角，$q_2$ 为小腿相对大腿转角）。在对称站姿 $q = [-\pi/6,\; \pi/3]^T\ \mathrm{rad}$ 下，足端位于 $p = [0,\; -0.4330]^T\ \mathrm{m}$，雅可比矩阵为：

$$
J(q) = \begin{bmatrix}
0.433013 & 0.216506 \\
0 & 0.125000
\end{bmatrix}
$$

当机身受压略微下沉并前移，使得当前足端相对机身位置误差为 $e_p = p_d - p = [-0.01,\; -0.02]^T\ \mathrm{m}$，取刚度 $K_p = \operatorname{diag}(500,\; 800)\ \mathrm{N/m}$、零速度误差，算得足端对地施力 $f_{\mathrm{foot}} = [-5.0,\; -16.0]^T\ \mathrm{N}$（等价于要求地面向上托举 $f_{\mathrm{grf}} = [+5.0,\; +16.0]^T\ \mathrm{N}$），关节电机必须输出：

$$
\tau = J^T f_{\mathrm{foot}} = -J^T f_{\mathrm{grf}} = \begin{bmatrix} -2.1651 \\ -3.0825 \end{bmatrix}\ \mathrm{N\cdot m}
$$

从物理方向核对：$q_2 = +\pi/3$ 使膝关节向后折弯，负力矩 $\tau_2 = -3.08\ \mathrm{N\cdot m}$ 驱动小腿逆向伸展蹬地，正产生向上的地面支撑反力 $f_{\mathrm{grf},z} = +16\ \mathrm{N}$。

### 1.2 机身六维虚拟弹簧—阻尼与重力前馈扳手

当多条腿同时支撑地面时，VMC 的虚拟器件不再挂在各腿末端，而是直接挂在 **浮动基座质心（或几何中心）** 与期望参考位姿 $(p_d, R_d)$ 之间，用来计算整机为了维持姿态稳定与重力平衡所需要的期望六维广义外力（Wrench）$w_d = [F_d^T,\; M_d^T]^T \in \mathbb{R}^6$：

$$
\boxed{
\begin{aligned}
F_d &= m g e_z + K_{p,p}(p_d - p) + K_{d,p}(v_d - v) \\
M_d &= K_{p,R}\, \mathrm{Log}(R_d R^T)^\vee + K_{d,\omega}(\omega_d - \omega)
\end{aligned}
} \tag{2}
$$

其中 $m g e_z$（世界系 $z$ 轴向上时 $e_z = [0, 0, 1]^T$）是托住整机重量的静态平衡前馈，使机器人在零位姿误差时依然能稳定托起自身重量而无重力垂坠静差；姿态误差采用 $SO(3)$ 李群对数映射 $\mathrm{Log}(R_d R^T)^\vee$，保证小扰动与大偏航角下旋转力矩始终沿着测地线最短方向把机身拉回目标姿态（避免欧拉角万向锁与 $\pm\pi$ 跳变）。

> **物理直觉点拨**：式 (2) 只回答了“机身总共需要地面给出多大的合推力和合力矩”，就像给定了一座桥梁总承重与总抗倾覆力矩，但还没决定“每根桥墩各分担多少力”。只要四条腿中有至少两条着地，把 6 维期望扳手分配给 6 到 12 维足底反力就天然是一个欠定（冗余）分配问题。

## 2. Grasp 矩阵建模与足力分配约束优化 {: .derivation-heading }

### 2.1 从单刚体静力平衡导出 Grasp 矩阵

将四足机器人近似为单刚体，第 $i$ 只支撑足端（$i \in \{1, \dots, n_{\mathrm{st}}\}$）在世界系（或水平对齐机身系）中相对质心的力臂矢量为 $r_i = p_{f_i} - p_{\mathrm{com}} = [r_{i,x},\; r_{i,y},\; r_{i,z}]^T$，地面作用在该足端上的反作用力为 $f_i = [f_{i,x},\; f_{i,y},\; f_{i,z}]^T$。根据刚体牛顿—欧拉方程，所有支撑足反力向机身提供的净合外力与合力矩为：

$$
\begin{aligned}
\sum_{i=1}^{n_{\mathrm{st}}} f_i &= F_d, \\
\sum_{i=1}^{n_{\mathrm{st}}} (r_i \times f_i) &= M_d
\end{aligned}
$$

引入反对称叉乘矩阵 $[r_i]_\times = \begin{bsmallmatrix} 0 & -r_{i,z} & r_{i,y} \\ r_{i,z} & 0 & -r_{i,x} \\ -r_{i,y} & r_{i,x} & 0 \end{bsmallmatrix}$，将各支撑足反力堆叠为 $f = [f_1^T, \dots, f_{n_{\mathrm{st}}}^T]^T \in \mathbb{R}^{3 n_{\mathrm{st}}}$，即得与多指抓握同构的 **Grasp 映射关系**：

$$
\boxed{
\begin{aligned}
A f &= w_d, \\
A &= \begin{bmatrix} I_3 & I_3 & \cdots & I_3 \\ [r_1]_\times & [r_2]_\times & \cdots & [r_{n_{\mathrm{st}}}]_\times \end{bmatrix} \in \mathbb{R}^{6 \times 3 n_{\mathrm{st}}}
\end{aligned}
} \tag{3}
$$

对于四足全支撑，$A$ 为 $6 \times 12$ 胖矩阵，存在 $12 - 6 = 6$ 维零空间——足端之间可以在对机身合力矩零贡献的前提下互相“内挤”或“外撑”。

### 2.2 为什么加权最小二乘 + 事后裁剪会破坏机身平衡？

工程早期常试图用带支撑权重的加权正则最小二乘（WLS）闭式解避开在线 QP：

$$
f_{\mathrm{wls}} = W^{-1} A^T \big(A W^{-1} A^T + D_{\mathrm{reg}}\big)^{-1} w_d
$$

其中权重阵 $W = \operatorname{diag}(w_1^{-1} I_3, \dots, w_4^{-1} I_3)$ 按支撑相置信度分配载荷（完全支撑取 $w_i = 1$，刚离地或过渡相取 $w_i \ll 1$），阻尼项 $D_{\mathrm{reg}} = \operatorname{diag}(\lambda_f I_3,\; \lambda_\tau I_3)$ 避免奇异。这种闭式解在平稳小扰动下确实只需微秒级 $6\times 6$ 求解，但一旦碰到真实物理边界就会露出两处硬伤：

1. **Tikhonov 收缩误差**：在小力臂四足站姿（足端坐标 $(\pm 0.20,\; \pm 0.15,\; -0.25)\ \mathrm{m}$）下，若期望扳手为 $w_d = [0,\; 0,\; 120,\; 6,\; 0,\; 0]^T$ 并取 $D_{\mathrm{reg}} = \operatorname{diag}(10^{-3} I_3,\; 10^{-2} I_3)$，计算表明实际复现的滚转力矩仅有约 $5.4\ \mathrm{N\cdot m}$（相对 $6.0\ \mathrm{N\cdot m}$ 衰减约 $10\%$）；
2. **负法向力与裁剪失真**：当机器人进入对角小跑（Trot 支撑权重 `[1.0, 0.05, 0.05, 1.0]`）或承受较大倾覆力矩时，无约束闭式解往往会在轻载腿上算出 $f_{i,z} < 0$（要求脚掌抓住地面往下拉）。若简单粗暴地对 $f_{\mathrm{wls}}$ 事后裁剪至 $f_{i,z} \ge 0$ 与摩擦锥内而不重新联立求解，其余支撑腿根本不知道这只脚被“剪掉了”，导致 $A f_{\mathrm{clamp}} \ne w_d$，机身瞬间失去平衡。

### 2.3 摩擦棱锥约束 Grasp QP 与物理可行域

要彻底消除裁剪残差，必须将单边法向力、最大电机承重与库仑摩擦约束直接写进约束二次规划（QP）中协同寻优：

$$
\boxed{
\begin{aligned}
\min_f \quad & \frac{1}{2}(A f - w_d)^T S_w (A f - w_d) \\
& + \frac{1}{2}(f - f_{\mathrm{reg}})^T W_f (f - f_{\mathrm{reg}}) \\
\text{s.t.} \quad & 0 \le f_{i,z} \le c_i f_{z,\max}, \\
& |f_{i,x}| \le \mu f_{i,z}, \\
& |f_{i,y}| \le \mu f_{i,z}, \quad i = 1,\dots,4
\end{aligned}
} \tag{4}
$$

其中 $S_w \succ 0$ 平衡力与力矩跟踪量纲（通常力矩误差权重高于平移力误差），$W_f \succ 0$ 惩罚过大的水平内力与力幅值，$c_i \in \{0, 1\}$ 为摆动/支撑掩码（摆动腿 $c_i=0$ 强制零接触力），$\mu$ 为静摩擦系数（若需严格保守防止四面棱锥角点超额 $\sqrt{2}$ 打滑，可将系数收紧为 $\mu / \sqrt{2}$）。在斜坡地形上，只需将局部摩擦不等式通过接触面旋转矩阵 $R_{\mathrm{surf}}^T f_i$ 投影到斜面法向与切向坐标系下即可无缝复用同一套 QP。

最后一步，将 QP 求解出的最优地面反力 $f_i^*$ 通过式 (1) 映射为各支撑腿的关节力矩 $\tau_i = -J_i^T(q_i) f_i^*$（再叠加各自摆动腿的轨迹跟踪控制律，或进入 WBC 统一协调惯量与力矩限幅）。

## 3. 完整数值算例：两腿手算耦合与四足 3D 约束 QP 对比

### 3.1 矢状面两腿手算算例：为什么水平推力不能均分？

考虑一个可在草稿纸上完全验算的矢状面两腿支撑问题：前足相对质心坐标 $r_F = [0.20,\; -0.25]^T\ \mathrm{m}$，后足 $r_R = [-0.20,\; -0.25]^T\ \mathrm{m}$，静摩擦系数 $\mu = 0.5$。期望机身产生向前加速并抬头俯仰的平面广义力 $w_d = [F_x,\; F_z,\; \tau_y]^T = [20\ \mathrm{N},\; 120\ \mathrm{N},\; 12\ \mathrm{N\cdot m}]^T$。

依据二维力矩关系 $\tau_y = (r \times f)_y = r_z f_x - r_x f_z$，列出三条静力平衡方程：

$$
\begin{aligned}
f_{Fx} + f_{Rx} &= 20 \\
f_{Fz} + f_{Rz} &= 120 \\
-0.25(f_{Fx} + f_{Rx}) - 0.20 f_{Fz} + 0.20 f_{Rz} &= 12
\end{aligned}
$$

将第一式代入第三式得 $-5.0 + 0.20(f_{Rz} - f_{Fz}) = 12 \implies f_{Rz} - f_{Fz} = 85\ \mathrm{N}$。联立总垂向载荷 $f_{Fz} + f_{Rz} = 120\ \mathrm{N}$，唯一解出两腿法向反力：

$$
f_{Fz} = 17.5\ \mathrm{N}, \qquad f_{Rz} = 102.5\ \mathrm{N}
$$

由此立即算出前、后足各自允许的最大水平静摩擦力：$|f_{Fx}| \le 0.5 \times 17.5 = 8.75\ \mathrm{N}$，$|f_{Rx}| \le 0.5 \times 102.5 = 51.25\ \mathrm{N}$。如果直觉性地把 $20\ \mathrm{N}$ 向前推力均分给前后脚（各出 $10\ \mathrm{N}$），**前脚立刻突破 $8.75\ \mathrm{N}$ 摩擦上限发生打滑**；而约束 QP 会自动把部分水平推力转移到重压在地的后脚上（例如 $f_{Fx} = 8.75\ \mathrm{N},\; f_{Rx} = 11.25\ \mathrm{N}$），在严格不打滑的同时精准复现目标扳手。

### 3.2 四足 3D 约束 Grasp QP vs 无约束后置裁剪

进一步考察全三维四足站姿算例：足端相对质心位置为 $\mathrm{FL}(0.20, 0.15, -0.25)$、$\mathrm{FR}(0.20, -0.15, -0.25)$、$\mathrm{RL}(-0.20, 0.15, -0.25)$、$\mathrm{RR}(-0.20, -0.15, -0.25)\ \mathrm{m}$，摩擦系数 $\mu = 0.45$，期望扳手 $w_d = [40,\; 0,\; 120,\; 16,\; 0,\; 0]^T$（包含 $40\ \mathrm{N}$ 前进推力与 $16\ \mathrm{N\cdot m}$ 较大滚转修正力矩）。

- **无约束最小二乘解 $f_{\min} = A^T(A A^T)^{-1} w_d$**：算得四足法向反力依次为 $44.17\ \mathrm{N}$、$-9.17\ \mathrm{N}$、$69.17\ \mathrm{N}$、$15.83\ \mathrm{N}$，水平力四腿均分各 $10.00\ \mathrm{N}$。右前腿 FR 出现了物理不可实现的 $-9.17\ \mathrm{N}$ 拉地力！
- **粗暴后置裁剪**：将 FR 法向归零并按 $\mu = 0.45$ 截断其余腿的切向力后，实际作用在机身上的合力矩变为 $[27.12,\; 0,\; 129.17,\; 14.63,\; 1.39,\; -1.93]^T$——前向推力骤降 $-12.88\ \mathrm{N}$，垂向超抬 $+9.17\ \mathrm{N}$，还凭空漏出 $1.39\ \mathrm{N\cdot m}$ 俯仰力矩与 $-1.93\ \mathrm{N\cdot m}$ 偏航力矩，总残差范数高达 $16.04$！
- **可行域内约束 Grasp QP**（$S_w = \operatorname{diag}(1,1,1, 10,10,10),\; W_f = 10^{-6} I_{12}$）：优化器主动卸空右前腿（$f_{\mathrm{FR}} = [0, 0, 0]^T$），并在其余三条腿上重新调整法向与水平摩擦预算，得到 $\mathrm{FL}=[15.75,\; 12.75,\; 35.00]^T$、$\mathrm{RL}=[21.25,\; -9.75,\; 78.33]^T$、$\mathrm{RR}=[3.00,\; -3.00,\; 6.67]^T\ \mathrm{N}$，合力矩残差 $\|A f^* - w_d\|$ 压低至 $1.0\times 10^{-4}$，四条腿全部严守单边支撑与摩擦棱锥红线。

图 1 把四足法向力重分配与两种方案的机身扳手复现精度并排对比，数值与 `test_vmc_leg_torque_and_constrained_grasp_qp` 逐项一致：

![Grasp 足力分配对比：最小二乘裁剪失真 vs 摩擦棱锥约束 QP](../../assets/figures/vmc_torso_grasp_friction_cone.svg)

*图 1　Grasp 足力分配对比：无约束最小二乘后置裁剪失真 vs 摩擦棱锥约束 QP（$w_d=[40,0,120,16,0,0]^T,\; \mu=0.45$）*

从左栏柱状图可以直观看到，约束 QP 主动让右前腿 FR 卸载至零接触力，将原本由 FR 承担的垂直载荷与前进推力平滑转移到左侧 FL、RL 腿上；右栏卡片则定量揭示了事后硬裁剪导致前向欠冲与寄生旋转力矩的根源——缺乏约束协同的单腿裁剪在物理上等同于破坏力矩平衡方程。

## 4. 物理与结构天花板：纯 VMC 为何必须升级到 Convex MPC？

VMC 与 Grasp QP 在低速行走、斜坡站立与小跑抗扰中结构极简、物理直观，但在追求高动态奔跑、跨越障碍或原地跳跃时，它会迅速撞上三堵无法在单帧框架内绕过的物理墙壁：

1. **单腿或两腿线支撑下的瞬时秩亏**：在仅剩单足触地的时刻，Grasp 矩阵退化为 $A \in \mathbb{R}^{6 \times 3}$，$\operatorname{rank}(A) = 3 < 6$；在两足对角支撑瞬间，两足连线方向上的滚转/俯仰自由度无法通过点接触产生控制力矩（$\operatorname{rank}(A) = 5 < 6$）。单帧瞬时静态优化对这些瞬间欠驱动方向毫无办法，只能眼睁睁看着机身绕支撑轴倾倒。
2. **完全缺乏跨步态相位的前瞻能力**：当步态处于腾空相（$\operatorname{rank}(A) = 0$）或准备起跳时，角动量在空中守恒。如果想在落地瞬间姿态端正，机器人必须在**起跳离地之前的支撑相最后几十毫秒**提前蓄积反向俯仰角动量。纯 VMC 只盯住当前一拍误差，做不到“为了未来腾空阶段而在当前提前发力”。
3. **未计入腿部质量、电机极速与接触冲击动力学**：$\tau = -J^T f$ 忽略了摆动腿连杆加速与科氏惯性耦合，同时单级 Grasp QP 也未联立电机力矩极限 $|\tau| \le \tau_{\max}$ 统一分配（当某条腿雅可比接近奇异时，有限的关节力矩无法产生 QP 要求的巨大足底反力）。

图 2 把单腿 VMC 符号契约与纯 VMC 在支撑不足、腾空相下的秩亏天花板汇总在同一视图中：

![单腿 VMC 符号契约与纯 VMC 腾空欠驱动边界](../../assets/figures/vmc_leg_jacobian_and_aerial_limit.svg)

*图 2　单腿 VMC 作用力—反作用力符号约定与纯 VMC 腾空欠驱动边界*

左图厘清了足端踩地力 $f_{\mathrm{foot}}$、地面反力 $f_{\mathrm{grf}}$ 与 $\tau = -J^T f_{\mathrm{grf}}$ 的方向关系；右图则指出了现代足式控制的两条升级路线：为了解决**跨步态前瞻与腾空/欠驱动跨周期平衡**，需要把单帧 Grasp QP 沿未来 $N$ 步时间轴展开为[凸模型预测控制 Convex MPC](../7.模型预测控制/Convex_MPC.md)；为了解决**全机连杆惯量、并联闭链与电机硬力矩约束**，则将足力参考送入下层[全身控制 WBC 与 HQP](../8.全身控制WBC/全身控制WBC与HQP.md)完成全动力学反演。

## 5. 架构对比与工程红线

| 对比维度 | 纯 VMC + WLS 裁剪 | VMC + 约束 Grasp QP | Convex MPC + WBC |
|---|---|---|---|
| 优化视野 | 单帧瞬时 | 单帧瞬时 | 未来 $N$ 步多周期前瞻 + 瞬时全身 |
| 接触与摩擦约束 | 易出拉力，裁剪破坏平衡 | **严格满足 $f_z \ge 0$ 与摩擦锥** | **跨步预测约束 + 全机力矩硬边界** |
| 欠驱动/腾空处理 | 无法处理 | 仅能最小化当前帧残差 | 提前在支撑相跨步调配冲量 |
| 算力需求 | 微秒级 $6\times 6$ 解析解 | 百微秒级 12 维 QP | 毫秒级多步 QP + 500 Hz WBC |

| 易混点 / 红线 | 常见错误做法 | 严格结论与工程处理 |
|---|---|---|
| 足力方向符号 | 直接把地面反力 $f_{\mathrm{grf}}$ 代入 $+J^T f_{\mathrm{grf}}$ | 地面反力指向机身，脚掌施力为 $-f_{\mathrm{grf}}$，关节力矩必须写 $\tau = -J^T f_{\mathrm{grf}}$ |
| 事后裁剪足力 | 对 WLS 解逐腿截断 $f_z \ge 0$ 后直接下发 | 裁剪会直接破坏 $A f = w_d$ 平衡条件，必须使用带不等式约束的 Grasp QP |
| 摩擦棱锥系数 | 在光滑湿滑地面用外近似 $\lvert f_x\rvert \le \mu f_z$ | 外近似角点切向合力达 $\sqrt{2}\mu f_z$（超限 41.4%），高滑风险工况改用内切 $\mu/\sqrt{2}$ |
| 斜坡地形坐标 | 在世界系硬写 $\|f_x\| \le \mu f_z$ | 斜坡上必须先旋转到地形法向局部系 $(R_{\mathrm{surf}}^T f_i)$ 再施加摩擦与非负约束 |

## 6. 自测题

1. 在 2R 单腿站立时，若上层足力分配器算出地面对足端的期望向上反作用力为 $f_{\mathrm{grf}} = [5,\; 16]^T\ \mathrm{N}$，为什么映射为关节力矩时必须写成 $\tau = -J^T f_{\mathrm{grf}}$ 而不是 $+J^T f_{\mathrm{grf}}$？
2. 在矢状面两腿支撑算例（$r_F = [0.20, -0.25]^T,\; r_R = [-0.20, -0.25]^T$）中，当总垂直载荷为 $120\ \mathrm{N}$、俯仰力矩需求为 $12\ \mathrm{N\cdot m}$、向前推力为 $20\ \mathrm{N}$ 时，为何前脚能够承受的最大水平推力远低于后脚？
3. 为什么对无约束 WLS 足力解执行事后 $f_z \ge 0$ 与摩擦锥截断会比约束 Grasp QP 更容易导致机器人翻倒？
4. 为什么单帧 VMC + Grasp QP 即使在四足支撑时表现极稳，却无法独立完成高动态奔跑（含腾空相）与连续跳跃？这分别对应哪两类数学缺失？

??? example "参考解析"
    1. 足端雅可比 $J = \partial p / \partial q$ 对应的虚功对偶力是**足端对外界（地面）施加的力** $f_{\mathrm{foot}}$（$\tau^T \delta q = f_{\mathrm{foot}}^T \delta p$）。根据作用力与反作用力定律，地面对足端的反作用力满足 $f_{\mathrm{grf}} = -f_{\mathrm{foot}}$，因此 $\tau = J^T f_{\mathrm{foot}} = -J^T f_{\mathrm{grf}}$。
    2. 为产生 $+12\ \mathrm{N\cdot m}$ 的抬头俯仰力矩同时抵消 $20\ \mathrm{N}$ 向前推力带来的低头力矩（$-5\ \mathrm{N\cdot m}$），后脚必须承担远高于前脚的垂向压力（$f_{Rz} = 102.5\ \mathrm{N}$ vs $f_{Fz} = 17.5\ \mathrm{N}$）。依据库仑摩擦定律，前脚切向承载上限只有 $0.5 \times 17.5 = 8.75\ \mathrm{N}$，远低于后脚的 $51.25\ \mathrm{N}$。
    3. 事后裁剪只强行压低了违背约束的某几条腿分力，却没有同步调整其余合法支撑腿的受力来补齐差额，导致总合力矩偏离 $w_d$（上文四足算例中引发 $-12.9\ \mathrm{N}$ 推力损失与寄生旋转力矩）。约束 Grasp QP 则在可行域内联立所有支撑腿协同重分配，严格守住合力矩平衡。
    4. 第一是**单帧瞬时秩亏**：单足/腾空瞬间 Grasp 矩阵列空间无法张成 6 维机身扳手空间（$\operatorname{rank}(A) < 6$）；第二是**无时域前瞻性**：腾空相无法发力，必须在离地前的支撑阶段提前规划角动量与冲量积累，这正是 Convex MPC 引入多步预测时域的根本动机。

## 7. 参考资料

- Jerry Pratt et al., "Virtual Model Control: An Intuitive Approach for Bipedal Locomotion", *International Journal of Robotics Research (IJRR)*, 2001
- Michele Focchi et al., "High-slope Terrain Locomotion for Torque-Controlled Quadruped Robots", *Autonomous Robots*, 2017（地形法向 Grasp QP 足力分配）
- Stéphane Caron et al., "Stair Climbing Stabilization of the HRP-4 Humanoid Robot Using Whole-Body Admittance Control", *IEEE ICRA*, 2019
