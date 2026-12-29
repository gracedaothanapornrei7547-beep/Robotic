# 质心动力学与 CMM

!!! abstract "本章定位"
    - **核心问题与动机**：当四足跳跃、轮腿飞跃或人形剧烈摆臂迈步时，四肢相对运动携带的角动量已不可忽略（SRBD 失效），而把 18 维全身动力学塞入多步预测又算不动——如何通过 **质心动量矩阵（CMM）** 将全部连杆动量精准压缩到 6 维而不丢失一克腿部惯性、同时彻底消去关节力矩，并反解出下层 WBC 所需的机身加速任务？
    - **前置依赖**：[浮动基座全身动力学](浮动基座全身动力学.md)、[牛顿欧拉与 RNEA](../4.刚体动力学与递归算法/牛顿欧拉与RNEA.md)（线量在前约定 $h_G=[P_G^T, L_G^T]^T$，与 Pinocchio / OCS2 对齐）。
    - **下游衔接**：置零关节相对动量并满足轻腿条件即严格退化回 [单刚体动力学 SRBD](单刚体动力学SRBD.md)；与 WBC 闭环联合部署见 [MPC 与 WBC 耦合架构及 OCS2](../../05_控制理论与算法/8.全身控制WBC/MPC与WBC耦合架构及OCS2.md)；数值求解此类非线性最优控制见第 03 章 [高斯牛顿与 LM 方法](../../03_数值优化与求解器/1.无约束优化与非线性最小二乘/高斯牛顿与LM方法.md)。
    - **配套验证**：`code/dynamics/test_rigid_body_dynamics.py`（两质量系统全身 vs CMM vs 锁定 SRBD 同源对照）。

## 1. 为什么腾空甩腿会让机身反向旋转，以及 SRBD 为何看不见

一只猫从半空四脚朝天落下时，明明没有任何外力矩作用，却能靠弯腰甩尾和屈伸四肢在落地前翻正身体；同样地，当重腿四足机器人或人形机器人在腾空相快速向前甩腿准备落足时，它的躯干会不由自主地向后仰起。这背后的物理铁律就是**绕整机总质心的角动量守恒**——腿向前摆产生一份正角动量，机身就必须向后反冲一份负角动量予以抵消。

前面学的 SRBD 模型把四肢质量全部压进一块虚拟刚体，对这种“内部零件互推导致的姿态反冲”完全视而不见；而把完整的 18 维全身质量阵放进非线性 MPC（NMPC）又过于昂贵。**质心动力学（Centroidal Dynamics）** 恰恰站在黄金平衡点上：**它保留全部连杆的真实质量、转动惯量与相对运动动量，只做一件事——把所有关节电机力矩当作内力严格消去，将全系统压缩为 6 维质心动量演化方程**。

| 符号 | 维度（12-DOF 四足） | 物理意义 | 单位 |
|---|---|---|---|
| $q = [q_b^T,\ q_j^T]^T$ | $18\times 1$ | 广义坐标（浮动基座 6 维切空间 + 关节 12 维） | $\mathrm{m},\ \mathrm{rad}$ |
| $p_G = \frac{1}{m}\sum_i m_i p_i,\ r_i = p_i - p_G$ | $3\times 1$ | 整机总质心位置、总质心指向第 $i$ 连杆质心矢量 | $\mathrm{m}$ |
| $h_G = [P_G^T,\ L_G^T]^T,\ h_{\mathrm{com}} = h_G/m$ | $6\times 1$ | 总线动量与绕总质心角动量；质量归一化动量（OCS2 状态） | $\mathrm{kg\cdot m/s},\ \mathrm{kg\cdot m^2/s}$ |
| $A_G(q) = [A_b\ \ A_j]$ | $6\times 18$ | 质心动量矩阵（$A_b\in\mathbb{R}^{6\times 6},\ A_j\in\mathbb{R}^{6\times 12}$） | 混合 |
| $I_G(q),\ v_G = I_G^{-1}h_G$ | $6\times 6,\ 6\times 1$ | 锁定质心空间惯量与整机平均空间速度 | 混合 |
| $F_k,\ \tau_k,\ r_k$ | $3\times 1$ | 第 $k$ 接触点的外接触力、力偶及相对总质心力臂 | $\mathrm{N},\ \mathrm{N\cdot m},\ \mathrm{m}$ |

## 2. 核心推导：CMM 聚合、质量阵等价与 NMPC-WBC 桥接 {: .derivation-heading }

### 2.1 从单连杆动量聚合质心动量矩阵 $A_G(q)$

在世界方向对齐系下，第 $i$ 根连杆的线动量为 $P_i = m_i v_i$；而绕整机总质心 $p_G$ 的角动量必须同时计入**连杆绕自身质心的自转**与**连杆质心绕总质心的公转**两部分：$L_i = I_i \omega_i + r_i \times (m_i v_i)$。代入雅可比映射 $v_i = J_{v_i}(q)\dot q$ 与 $\omega_i = J_{\omega_i}(q)\dot q$ 并对全机所有连杆求和，提出公共因子 $\dot q$，即得 Orin 与 Goswami 提出的<span class="ekf-key">质心动量矩阵（Centroidal Momentum Matrix, CMM）</span>：

$$
\boxed{
\begin{aligned}
h_G &= A_G(q)\dot q, \\
A_G(q) &= \sum_{i} \begin{bmatrix}
m_i J_{v_i}(q) \\
I_i J_{\omega_i}(q) + m_i [r_i]_\times J_{v_i}(q)
\end{bmatrix}
\end{aligned}
}\tag{1}
$$

用 6D 空间向量记号表述同一聚合过程为 $A_G(q) = \sum_i {}^i X_G^T \mathcal{I}_i J_i(q)$（注意 Pinocchio 的 `computeCentroidalMap` 正是在 CRBA 的复合刚体惯量上顺带做一次参考点平移即算出 $A_G$，见图 1；同样要留意本篇采用线量在前，而 Featherstone 原著采用角量在前）。

![连杆动量聚合到整机总质心](../../assets/figures/cmm_momentum_aggregation.svg)

*图 1　质心动量矩阵 $A_G(q)$ 的物理聚合过程：逐连杆累加线动量、自转角动量与公转角动量后提取广义速度 $\dot q$*

### 2.2 锁定质心空间惯量 $I_G$ 与质量矩阵上 6 行等价性

若暂时锁死全部关节（$\dot q_j = 0$），让机器人如同一块瞬时刚体绕总质心系 $\{G\}$ 以平均空间速度 $v_G = [v_{G,\mathrm{lin}}^T,\ \omega_G^T]^T$ 运动，则 $h_G = I_G(q) v_G$，其中锁定质心惯量 $I_G(q) = \sum_i {}^i X_G^T \mathcal{I}_i\, {}^i X_G$。与一般参考点 $O$ 不同的是，由于总质心定义天然保证一阶质量矩 $\sum_i m_i(p_i - p_G) = 0$，**非对角线平动–转动耦合块精确消失**，使 $I_G$ 呈现严格的块对角解耦形态：

$$
\begin{aligned}
I_G(q) &= \begin{bmatrix}m I_3 & 0 \\ 0 & I_G^{\mathrm{rot}}(q)\end{bmatrix}, \\
v_G &= I_G(q)^{-1} h_G = \begin{bmatrix}P_G / m \\ \bigl(I_G^{\mathrm{rot}}(q)\bigr)^{-1} L_G\end{bmatrix}.
\end{aligned}\tag{2}
$$

请务必区分**平均角速度 $\omega_G$** 与**机身实际角速度 $\omega_b$**：$\omega_G$ 代表“整机锁死后产生当前总角动量所需的等效角速度”，只有当所有关节静止不动时两者才相等。

进一步审视 $A_G(q)$ 与全身质量矩阵 $M(q)$ 之间的关系：全身质量矩阵的上 6 行 $[M_{bb},\ M_{bj}]$ 本身就是与基座广义速度 $\dot q_b$ 共轭的广义动量（绕基座原点）。若基座采用空间速度表达（$v_b = E_b \dot q_b$ 中 $E_b = I$），直接乘以参考点平移阵 $T_{b\to G} = \begin{bmatrix}I_3 & 0 \\ [p_b - p_G]_\times & I_3\end{bmatrix}$ 把角动量参考点从基座搬到总质心即可；若基座广义坐标采用欧拉角，则须补乘变换因子 $E_b^{-\mathrm{T}}$：

$$
A_G(q) = T_{b\to G}\, E_b(q_b)^{-\mathrm{T}} \begin{bmatrix}M_{bb}(q) & M_{bj}(q)\end{bmatrix} . \tag{3}
$$

式 (3) 从代数根源上证明了：==质心动力学并不是另起炉灶的近似假设，它正是浮动基座全身动力学上 6 行欠驱动方程向总质心的精确投影（见图 2）！==

![锁定惯量解耦与质量阵上行等价](../../assets/figures/cmm_locked_ig_and_mass_equiv.svg)

*图 2　总质心参考系带来的块对角惯量解耦（左）与全身质量阵上 6 行的精确参考点平移等价关系（右）*

### 2.3 质心动量定理：为何内力与重力矩双双消失

规划层面真正需要的是动量变化率 $\dot h_G$。对式 (1) 两部分求时间导数（线动量直接对牛顿第二定律求和；角动量求导时代入 $\dot r_i = v_i - v_G$）：

$$
\dot L_G = \sum_i \Bigl[I_i \dot\omega_i + \omega_i\times(I_i \omega_i) + (v_i - v_G)\times m_i v_i + r_i \times m_i \dot v_i\Bigr].
$$

展开交叉项发现：其一，自身速度叉乘 $v_i \times m_i v_i = 0$ 与 $v_G \times m v_G = 0$ 严格归零；其二，将连杆受力分解为**关节内力**、**重力**与**外接触力**后，所有相邻连杆间的关节驱动力矩和轴承内力按牛顿第三定律成对抵消；其三，所有重力对总质心的合力矩 $\sum_i r_i \times m_i g = (\sum_i m_i r_i)\times g = 0$ 因一阶质量矩为零而完全消失（三类抵消见图 3）！最后只留下干干净净的外部接触作用（若有气动力等额外外力，按同样方式追加于右端）：

$$
\boxed{
\begin{aligned}
\dot P_G &= \sum_k F_k + m\mathbf{g}, \\
\dot L_G &= \sum_k \bigl(r_k \times F_k + \tau_k\bigr).
\end{aligned}
}\tag{4}
$$

![质心动量定理三类抵消](../../assets/figures/cmm_momentum_cancellation.svg)

*图 3　质心动量定理推导中三类项的精确消失机制：仅保留地面外接触力与重力平动贡献，关节内力矩彻底退出上层预测*

### 2.4 列分块反解：打通 NMPC（OCS2）到下层 WBC 的核心桥

上层 NMPC 基于式 (4)（以及运动学几何位置）规划出期望的归一化动量轨迹 $(h_{\mathrm{com}}^d,\ \dot h_G^d)$，但下层 1 kHz WBC 接收的任务指令是**机身期望速度 $\dot q_b^d$ 与加速度 $\ddot q_b^d$**。如何把这 6 维质心动量指令翻译给机身？

将 $A_G(q)$ 按列分块为 $[A_b\ \ A_j]$。由于 $M_{bb}$ 是正定矩阵 $M$ 的主子阵故严格正定、$\det T_{b\to G} = 1$，因此只要空间速度表示下 $E_b$ 可逆，==机身块 $A_b \in \mathbb{R}^{6\times 6}$ 在全构型空间恒可逆==！直接将 $h_G = A_b \dot q_b + A_j \dot q_j$ 及其导数 $\dot h_G = \dot A_G \dot q + A_b \ddot q_b + A_j \ddot q_j$ 移项左乘 $A_b^{-1}$（OCS2 的 `formulateBaseAccelTask` 即按此执行）：

$$
\boxed{
\begin{aligned}
\dot q_b^d &= A_b(q^d)^{-1}\bigl(m h_{\mathrm{com}}^d - A_j(q^d) v_j^d\bigr), \\
\ddot q_b^d &= A_b(q^d)^{-1}\bigl(\dot h_G^d - \dot A_G \dot q^d - A_j(q^d)\ddot q_j^d\bigr).
\end{aligned}
}\tag{5}
$$

式 (5) 清晰地解释了“空中甩腿导致机身反冲”的闭环控制解法：即便期望角动量设为零（$L_G^d = 0$），当摆动腿以加速度 $\ddot q_j^d$ 猛烈向前摆动时，$-A_j \ddot q_j^d$ 项经 $A_b^{-1}$ 映射自动生成期望的机身俯仰/偏航补偿运动，或者反过来在支撑期由腿部姿态调节主动抵消角动量晃动。使用式 (5) 时切记先将归一化 $h_{\mathrm{com}}^d$ 乘回总质量 $m$，且 WBC 内的硬动力学等式约束仍必须采用编码器实测态 $(q, \dot q)$（桥接流程见图 4）。

![期望质心动量反解为机身任务](../../assets/figures/cmm_nmpc_to_wbc_bridge.svg)

*图 4　式 (5) 的工程数据流：将上层 NMPC 期望动量扣除期望关节运动贡献后，经 $A_b^{-1}$ 精确反解为 WBC 机身追踪任务*

### 2.5 从质心模型严格退化至单刚体 SRBD 的三条充要条件

把三层动力学建模放在同一张层级图谱上（图 5）：全身 $\to$ 质心是**零信息丢失的精确投影**；而质心 $\to$ 单刚体 SRBD 则是近似简化，它要求**三条条件必须同时成立**：① 关节相对动量可忽略（$A_j \dot q_j \to 0$）；② 总质心位置近似机身原点（$p_G \approx p_b$）；③ 整机锁定转动惯量近似等于机身常惯量旋转（$I_G^{\mathrm{rot}}(q) \approx R I_B R^T$）。只有三条齐备，式 (4) 才回到 SRBD 方程：

$$
\begin{aligned}
\dot P_G &= m\dot v = \sum_k F_k + m\mathbf{g}, \\
\dot L_G &= I_W \dot\omega + \omega\times(I_W\omega) = \sum_k r_k \times F_k .
\end{aligned}\tag{6}
$$

对于腿部沉重的机器人，即使某瞬间关节正好静止（$\dot q_j=0$），若腿伸展在远端使总质心大幅偏离机身且 $I_G^{\mathrm{rot}}(q)$ 剧烈改变，SRBD 依然会失效。

![三层模型投影与退化](../../assets/figures/cmm_srbd_degradation.svg)

*图 5　浮动基座动力学三层模型谱系：精确投影（绿）与强近似条件下的 SRBD 退化（红）*

## 3. 数值算例：全身、CMM 与 SRBD 同源对照

### 3.1 算例 A：3 kg 机身 + 1 kg 内部滑块

设机身质量 $m_1 = 3\ \mathrm{kg}$、内部滑块 $m_2 = 1\ \mathrm{kg}$，坐标 $q = [x_b, s]^T$，绝对位置 $x_1 = x_b,\ x_2 = x_b + s$，故 $J_{v_1}=[1, 0],\ J_{v_2}=[1, 1]$。组装质量阵与 CMM 得：

$$
\begin{aligned}
M &= 3\begin{bmatrix}1&0\\0&0\end{bmatrix} + \begin{bmatrix}1&1\\1&1\end{bmatrix} = \begin{bmatrix}4&1\\1&1\end{bmatrix}, \\
A_G &= 3[1, 0] + [1, 1] = [4,\ 1].
\end{aligned}
$$

施加外力 $F_{\mathrm{ext}} = 10\ \mathrm{N}$ 与内驱动力 $\tau_s = 4\ \mathrm{N}$：
- **全身动力学解**：联立 $4a_b + a_s = 10$ 与 $a_b + a_s = 4$，解得 $a_b = 2.0\ \mathrm{m/s^2},\ a_s = 2.0\ \mathrm{m/s^2}$。
- **质心模型解（式 (5)）**：代入滑块期望加速 $a_s = 2.0$，反解机身加速度 $a_b = (10 - 1\times 2.0)/4 = 2.0\ \mathrm{m/s^2}$，**与全身结果分毫不差**！
- **单刚体 SRBD 预测**：误以为滑块不动、直接用总质量除外力，得出 $a_{\mathrm{com}} = 10/4 = 2.5\ \mathrm{m/s^2}$，产生 $+0.5\ \mathrm{m/s^2}$ 的机身加速度预测偏差。
- **零外力腾空反冲**：若 $F_{\mathrm{ext}}=0,\ P=0$，滑块以 $\dot s = 2\ \mathrm{m/s}$ 前移时，由 $4\dot x_b + \dot s = 0$ 得出机身向后反冲 $\dot x_b = -0.5\ \mathrm{m/s}$，总动量严格守恒为零（同源对照见图 6）。

![两质量算例对比](../../assets/figures/cmm_two_mass_comparison.svg)

*图 6　三类模型同源对照（左）与零外力腾空反冲验证（右）：CMM 与全身精确一致，SRBD 丢失滑块惯性耦合偏差 $0.5\ \mathrm{m/s^2}$*

### 3.2 算例 B：平面浮动机身 + 摆臂

取机身 $m_0 = 4\ \mathrm{kg},\ I_0 = 0.8\ \mathrm{kg\cdot m^2}$，摆臂 $m_1 = 1\ \mathrm{kg},\ L_1 = 0.5\ \mathrm{m},\ l_{c1} = 0.25\ \mathrm{m},\ I_1 = 0.020833\ \mathrm{kg\cdot m^2}$，状态 $q=[x_b, y_b, \theta, q_1]^T = [0.1, 0.2, 0.3, -0.5]^T$。由式 (1) 平面版组装得：

$$
A_G = \begin{bmatrix}
5.0 & 0 & 0.049667 & 0.049667 \\
0 & 5.0 & 0.245017 & 0.245017 \\
0 & 0 & 0.870833 & 0.070833
\end{bmatrix}.
$$

三条交叉核验全部命中双精度极限：其一，$A_G$ 与 $T_{b\to G} M_{1:3,:}$ 的元素差仅 $10^{-16}$（验证式 (3)）；其二，锁定转动惯量 $I_G^{\mathrm{rot}} = 0.870833\ \mathrm{kg\cdot m^2}$ 恰好等于 $A_G(3,3)$ 且平动/转动严格解耦（验证式 (2)）；其三，当摆臂以 $\dot q_1 = 2\ \mathrm{rad/s}$ 剧烈甩动且要求零动量时，式 (5) 得出机身反冲速度 $\dot q_b = -A_b^{-1} A_j \dot q_1 = [-0.018251,\ -0.090035,\ -0.162679]^T$，回代式 (1) 总动量残差仅 $10^{-17}$ 量级。

## 4. 三层模型工程选型与红线

| 比较维度 | 单刚体 SRBD | 质心动力学 CMM | 浮动基座全身动力学 |
|---|---|---|---|
| **典型层级与频率** | Convex MPC（50–500 Hz） | NMPC / OCS2（50–100 Hz） | WBC-QP / HQP（500–1000 Hz） |
| **核心矩阵规模** | 锁定惯量 $I_W$（$3\times 3$） | 质心动量矩阵 $A_G$（$6\times 18$） | 全身质量矩阵 $M$（$18\times 18$） |
| **腿部相对动量** | 忽略（强依赖轻腿与小角假设） | 完整保留四肢自转与公转动量 | 完整保留 |
| **电机关节力矩 $\tau$** | 不描述 | 不显式描述（作为内力消去），交 WBC 反解 | 显式纳入约束并反解下发 |

!!! warning "CMM 与 NMPC–WBC 对接五大红线"
    1. **漏将归一化动量 $h_{\mathrm{com}}^d$ 乘回总质量 $m$**：直接把 OCS2 输出的 $h_{\mathrm{com}}$ 塞入式 (5) 会使机身速度指令整体缩水 $m$ 倍。
    2. **混用期望态与实测态**：构造机身参考加速 $\ddot q_b^d$ 须用期望轨迹 $(q^d, \dot q^d)$，而下层 WBC 的物理等式 $M\ddot q+h=S^T\tau+J_c^T F_c$ 必须采用编码器实测态。
    3. **混淆偏置力 $h(q,\dot q)$ 与质心动量 $h_G$**：前者量纲为力/力矩（$\mathrm{N}, \mathrm{N\cdot m}$），后者量纲为动量（$\mathrm{kg\cdot m/s}, \mathrm{kg\cdot m^2/s}$）。
    4. **把平均角速度 $\omega_G$ 当作机身陀螺仪角速度 $\omega_b$**：唯有全部关节锁死时两者才相等，剧烈摆腿时偏差显著。
    5. **欧拉角基座下漏掉式 (3) 的 $E_b^{-\mathrm{T}}$ 因子**：基座非空间速度表达时，$A_G$ 与 $M$ 上行之间相差 $E_b^{-\mathrm{T}}$，并在 $\theta=\pm 90^\circ$ 奇异失效。

### 自测题

1. 为何没有任何外力矩的空中，足式机器人靠摆动四肢仍可改变机身朝向？
2. 既然 CMM 已精确包含全部连杆的质量与惯量，为什么 NMPC + WBC 架构还必须依赖下层 WBC？
3. 推导质心动量定理式 (4) 时，内力、内力矩与重力矩分别基于何种机制彻底消失？
4. 为什么总质心处的锁定空间惯量 $I_G(q)$ 必然呈块对角形态？换到机身原点表达时耦合块是什么？
5. 若某瞬间机器人的所有关节速度恰巧为零，能否直接用 SRBD 模型预测重腿机器人的未来运动？

??? example "参考解析"
    - **第 1 题**：空中无外力矩时绕总质心角动量 $L_G = A_{b,\omega}\dot q_b + A_{j,\omega}\dot q_j$ 守恒；甩腿产生的腿部角动量迫使机身产生 $\dot q_b = -A_b^{-1}A_j\dot q_j$ 的反向转动以保持总量守恒。
    - **第 2 题**：式 (4) 聚合时将关节驱动力矩作为内力全部消去了，CMM 无法回答单关节力矩如何分配以及是否触及电机力矩限幅；必须由下层 WBC 用全身动力学下 12 行反解出合法可执行力矩。
    - **第 3 题**：关节内力与内力矩依牛顿第三定律成对抵消；重力矩为 $(\sum m_i r_i)\times g$，因总质心一阶质量矩 $\sum m_i r_i = 0$ 而归零；速度交叉项 $v_i\times v_i$ 自叉为零。
    - **第 4 题**：非对角平动–转动耦合块正比于一阶质量矩 $mc$；参考点取在总质心时 $c=0$ 故完全解耦；换至机身原点 $p_b$ 时耦合块恢复为 $\mp m[p_G - p_b]_\times$。
    - **第 5 题**：不能。仅满足瞬时 $\dot q_j=0$ 而腿部较重时，总质心仍偏离机身质心（$p_G \ne p_b$）且整机锁定惯量随腿部姿态剧变（$I_G^{\mathrm{rot}}(q) \ne R I_B R^T$），§2.5 的三条退化条件仍不成立。

## 5. 参考资料

- Orin, D. E., Goswami, A. "Centroidal momentum matrix of a humanoid robot: Structure and properties." *IEEE/RSJ IROS*, 2008.
- Featherstone, R. *Rigid Body Dynamics Algorithms*. Springer, 2008.
- Carpentier, J., et al. Pinocchio `computeCentroidalMap` specification.
- Farshidian, F., et al. "Real-time motion planning of legged robots: A model predictive control approach." *IEEE RA-L*, 2017.（OCS2 归一化动量与 NMPC-WBC 架构）
