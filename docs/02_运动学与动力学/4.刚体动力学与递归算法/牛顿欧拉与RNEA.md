# 牛顿欧拉与 RNEA

!!! abstract "本章定位"
    - **解决什么问题**：把上一章复杂度高达 $O(n^4)$ 的符号动力学压缩为 1 kHz 实时可用的 $O(n)$ 逆动力学引擎——沿着“**双向因果律 → 三维向量 RNEA → Featherstone 6D 空间算子与对偶 → 空间/经典加速度辨析 → 五种高频退化调用**”打通 Pinocchio / RBDL / MuJoCo 的底层核心。
    - **范围与前置**：前置 [拉格朗日动力学](拉格朗日动力学.md)、[雅可比矩阵 Jacobian](../2.微分运动学与静力学/雅可比矩阵Jacobian.md) 与 [SO3 与 SE3 李代数扰动](../../01_数学基础/3.空间数学与李群李代数/SO3与SE3李代数扰动.md)；正文聚焦给定 $(q,\dot q,\ddot q)$ 求力矩 $\tau$ 与偏置项 $h$，所有算例均在 `code/dynamics/test_rigid_body_dynamics.py` 通过双精度核验。
    - **下游衔接**：本章建立的 6D 空间算子 $(X_i, \mathcal{I}_i, S_i, \operatorname{crm}, \operatorname{crf})$ 原封不动地被 [CRBA 与 ABA 正动力学](CRBA与ABA正动力学.md) 复用；退化算出的 $h(q,\dot q)$ 与 $\dot J\dot q$ 直接供数给 [浮动基座全身动力学](../5.浮动基座与接触动力学/浮动基座全身动力学.md) 与 WBC。

## 1. 全章主线与符号约定

拉格朗日法揭示了动力学方程的对称与无源结构，但自由度升高时符号求导代价高达 $O(n^4)$，无法支撑 1 kHz 实时前馈。**递归牛顿–欧拉算法（RNEA）**直接利用刚体树的两趟扫掠，将逆动力学压到<span class="ekf-key">最优线性复杂度 $O(n)$</span>。全章按五步推进：

- **§2.1–§2.2 双向因果律与三维向量版**：先建立“正向（根 $\to$ 叶）递推运动、反向（叶 $\to$ 根）回传受力”的物理直观，写出完整三维递推式。
- **§2.3 Featherstone 6D 空间向量版**：把线量与角量打包为 6D 旋量，在局部系下让空间惯量 $\mathcal{I}_i$ 成为常矩阵，将整套 RNEA 浓缩为 4 行公式并用虚拟基座加速度 $a_0 = [0;\; -g_0]$ 统一注入重力。
- **§2.4 空间加速度 vs 经典加速度**：厘清对接 IMU 与 OSC 偏置 $\dot J\dot q$ 时最易混淆的交叉项差异 $a_{\mathrm{cl}} = a_{\mathrm{sp}} + \omega \times v_O$。
- **§2.5–§3 统一退化调用与 2R 交叉核验**：展示同一 RNEA 接口如何按输入配置导出 $G, h, C\dot q, M_{:,j}, \dot J\dot q$，并在统一 2R 基准上验证与拉格朗日方程精确一致。

| 符号 | 维度 | 物理意义 | 单位 |
|---|---|---|---|
| $\omega_i, \alpha_i$ | $3\times 1$ | 连杆 $i$ 的三维角速度与角加速度 | $\mathrm{rad/s},\;\mathrm{rad/s^2}$ |
| $a_{O_i}, a_{ci}$ | $3\times 1$ | 关节原点 $O_i$ 与连杆质心 $p_{ci}$ 的经典线加速度 | $\mathrm{m/s^2}$ |
| $F_i, N_i$ | $3\times 1$ | 产生该加速度所需的非重力合力与质心合力矩 | $\mathrm{N},\;\mathrm{N\cdot m}$ |
| $v_i, a_i, f_i$ | $6\times 1$ | 空间速度、空间加速度与空间力旋量 | 混合 |
| $X_i$ | $6\times 6$ | 从父系到连杆 $i$ 系的运动变换矩阵（Featherstone 约定） | 混合 |
| $\mathcal{I}_i$ | $6\times 6$ | 连杆 $i$ 在其局部系原点表达的空间惯量矩阵 | 混合 |
| $S_i$ | $6\times 1$ | 单自由度关节的运动子空间轴向量 | 无量纲 |
| $f_{\mathrm{ext},i}, I_{a,i}$ | $6\times 1,\;$ 标量 | 外界环境作用在连杆 $i$ 上的外力旋量、折算转子惯量 | 混合 |

## 2. 核心数学推导

### 2.1 双向递推因果律

RNEA 之所以能把逆动力学复杂度压到严格 $O(n)$，核心源于刚体树中<span class="ekf-key">正向递推运动（根 $\to$ 叶）、反向回传受力（叶 $\to$ 根）的双向因果律</span>：

- **正向运动因果律（基座 $\to$ 末端）**：父连杆的角速度与角加速度决定了子关节转轴的切向与向心加速度，运动学只能由基座逐级推向末端。
- **反向受力因果律（末端 $\to$ 基座）**：近端关节必须同时承载自身惯性负载与所有下游子连杆的净力及力矩之和，受力平衡只能从末端逐级回传至基座。

下图概括了这两趟扫掠的数据流向与物理量传递路径：

![RNEA 双向递推流程图](../../assets/figures/rnea_two_pass_flow.svg)

### 2.2 三维向量形式 RNEA

明确双向因果后，先在基座系下用直观的三维向量和叉乘把两趟扫掠写成可执行公式。设所有向量在基座系下表达，$O_i$ 为第 $i$ 关节原点，$z_i$ 为其单位转轴，记 $r_{i-1,i} = O_i - O_{i-1}$、$r_i = p_{ci} - O_i$。

**第一遍：正向递推运动与惯性净负载（$i = 1 \to n$）**。利用随动转轴导数 $\dot z_i = \omega_{i-1}\times z_i$ 与 $\dot r_{i-1,i} = \omega_{i-1}\times r_{i-1,i}$ 求导：

$$
\begin{aligned}
\omega_i &= \omega_{i-1} + z_i \dot q_i \\
\alpha_i &= \alpha_{i-1} + z_i \ddot q_i + \omega_{i-1} \times (z_i \dot q_i) \\
a_{O_i} &= a_{O_{i-1}} + \alpha_{i-1}\times r_{i-1,i} + \omega_{i-1}\times(\omega_{i-1}\times r_{i-1,i}) \\
a_{ci} &= a_{O_i} + \alpha_i \times r_i + \omega_i \times (\omega_i \times r_i)
\end{aligned}
$$

由牛顿–欧拉方程计算维持该运动所需的非重力净力与质心合力矩：

$$
F_i = m_i (a_{ci} - g_0), \qquad N_i = I_{ci}^0 \alpha_i + \omega_i \times (I_{ci}^0 \omega_i)
$$

**第二遍：反向累加关节力并投影出驱动力矩（$i = n \to 1$）**：

$$
\begin{aligned}
f_i &= F_i - F_{\mathrm{ext},i} + \sum_{j \in \mathcal{C}(i)} f_j \\
n_i &= N_i - N_{\mathrm{ext},i} + r_i \times F_i \\
&\quad + \sum_{j \in \mathcal{C}(i)} \bigl[n_j + (O_j - O_i)\times f_j\bigr] \\
\tau_i &= z_i^T n_i + I_{a,i}\ddot q_i + b_i\dot q_i
\end{aligned}
$$

其中 $\mathcal{C}(i)$ 表示连杆 $i$ 的所有直接子连杆集合，这一求和写法使 RNEA 原生支持四足、人形等**树形分支结构**。

### 2.3 六维空间向量形式与伴随矩阵对偶

三维向量版虽直观，但每步都要把各连杆惯量张量旋转到基座系且方程分散。为消除重复旋转并统一后续 CRBA/ABA 的算法底座，现代刚体库（Pinocchio / RBDL / MuJoCo）全部采用 **Featherstone 六维空间向量形式**——将线量与角量合并为单个 6D 旋量并在各连杆局部系下递推，使空间惯量成为常矩阵、整个 RNEA 浓缩为 4 行公式。

具体而言，令空间速度旋量 $v = [\omega;\; v_O] \in \mathbb{R}^6$ 与空间力旋量 $f = [n;\; F] \in \mathbb{R}^6$（采用 Featherstone 经典的**角量在前、线量在后** Plücker 约定；注意它与 [雅可比矩阵 Jacobian](../2.微分运动学与静力学/雅可比矩阵Jacobian.md) 和 [浮动基座全身动力学](../5.浮动基座与接触动力学/浮动基座全身动力学.md) 中的线量在前 $[v;\; \omega]$ 上下 3 维互换，写代码对接 Pinocchio 时务必统一顺序）。物理上，这里的 $v_O$ 是固连在刚体上、此刻恰处于坐标系原点 $O$ 处的点线速度，$n$ 是合外力相对原点 $O$ 的合力矩，因此两者内积 $f^T v = n^T\omega + F^T v_O$ 恰好等于刚体瞬时机械功率。设子系 $\{c\}$ 原点在父系 $\{p\}$ 下的位置为 $p$、姿态为 $R = {}^p R_c$，即刚体位姿 $T_{pc} = \begin{bmatrix} R & p \\ 0 & 1 \end{bmatrix} \in SE(3)$。

**1. 运动变换 $X$ 与 $SE(3)$ 伴随矩阵 $\operatorname{Ad}_T$ 的对偶**。由刚体两点速度关系，父系中 $O_c$ 点速度为 $v_{O_p} + \omega_p \times p = v_{O_p} - [p]_\times\omega_p$，再左乘 $R^T$ 投影到子系得 $v_{O_c} = R^T(v_{O_p} - [p]_\times\omega_p)$；与 $\omega_c = R^T\omega_p$ 合并成 $6\times 6$ 矩阵，再由虚功功率不变性 $f_p^T v_p = f_c^T X v_p$ 严格推出力变换为 $X^T$：

$$
\begin{aligned}
X &= \begin{bmatrix} R^T & 0 \\ -R^T[p]_\times & R^T \end{bmatrix} = \operatorname{Ad}_{T_{cp}}, \\
f_p &= X^T f_c
\end{aligned}
$$

对照模块 01 第 3 章定义的 $SE(3)$ 伴随矩阵 $\operatorname{Ad}_{T_{pc}}$（调整为角速度在前顺序），可见 Featherstone 的运动变换矩阵 $X = {}^c X_p$ **正是逆位姿 $T_{cp} = T_{pc}^{-1}$ 的伴随矩阵 $\operatorname{Ad}_{T_{cp}}$**；力变换 $X^T$ 则对应余伴随变换（coadjoint）。

**2. 空间叉乘算子 $\operatorname{crm}$ 与 $\operatorname{crf}$**。纯刚体坐标系运动不对外做功，故 $\frac{d}{dt}(f^T v) = 0$，证明<span class="ekf-key">力叉乘算子是运动叉乘算子的负转置</span>：

$$
\begin{aligned}
\operatorname{crm}(v) &= \begin{bmatrix} [\omega]_\times & 0 \\ [v_O]_\times & [\omega]_\times \end{bmatrix}, \\
\operatorname{crf}(v) &= -\operatorname{crm}(v)^T = \begin{bmatrix} [\omega]_\times & [v_O]_\times \\ 0 & [\omega]_\times \end{bmatrix}
\end{aligned}
$$

对照模块 01 第 3 章的 $\mathfrak{se}(3)$ 李括号 $\operatorname{ad}_v$，空间运动叉乘 $\operatorname{crm}(v)w$ 恰好就是旋量李代数上的伴随算子 $\operatorname{ad}_v(w)$。在质心与原点重合处验证，$\operatorname{crf}(v)(\mathcal{I}v) = [\omega\times(I_c\omega);\; m(\omega\times v_O)]$ 精确还原欧拉陀螺力矩与科氏惯性力。

**3. 局部原点 $6\times 6$ 空间惯量 $\mathcal{I}$**。设局部质心偏移为 $c$，将 $v_c = v_O - [c]_\times \omega$ 代入刚体动能 $K = \frac{1}{2}\omega^T I_c \omega + \frac{1}{2}m v_c^T v_c$，并结合[拉格朗日动力学](拉格朗日动力学.md)第 2.1 节的平行轴定理整理得：

$$
\mathcal{I} = \begin{bmatrix} I_c + m [c]_\times [c]_\times^T & m [c]_\times \\ m [c]_\times^T & m I_3 \end{bmatrix}
$$

在连杆局部系中，质量 $m$、质心偏移 $c$ 与惯量 $I_c$ 均为常数，因此 $\mathcal{I}_i$ **只需在初始化时计算一次**，无需像世界系三维 RNEA 那样每步旋转惯量张量。

在固定基座上初始化 $v_0 = 0$、<span class="ekf-key">基座虚拟加速度 $a_0 = [0;\; -g_0]$（统一计入整机重力）</span>——由等效原理，整机向上以 $+g$ 加速产生的表观惯性力与地球重力场完全等价。空间 RNEA 三步浓缩为：

$$
\begin{aligned}
v_i &= X_i v_{p(i)} + S_i \dot q_i \\
a_i &= X_i a_{p(i)} + S_i \ddot q_i + \operatorname{crm}(v_i)(S_i \dot q_i) \\
f_i &= \mathcal{I}_i a_i + \operatorname{crf}(v_i)(\mathcal{I}_i v_i) - f_{\mathrm{ext},i} \\
\tau_i &= S_i^T f_i + I_{a,i}\ddot q_i + b_i\dot q_i \\
f_{p(i)} &\mathrel{+}= X_i^T f_i
\end{aligned}
$$

对于单自由度旋转关节（局部 $z$ 轴），$S_i = [0,0,1,0,0,0]^T$；对于移动关节（局部 $z$ 轴），$S_i = [0,0,0,0,0,1]^T$。

![Featherstone 6D 空间对偶：运动变换 X、力变换 X^T 与叉乘算子 crf = -crm^T](../../assets/figures/rnea_spatial_duality.svg)

### 2.4 空间加速度与经典加速度辨析

采用 6D 空间递推后，在阅读 Pinocchio / RBDL 源码、对接 IMU 或计算操作空间控制（OSC）偏置加速度 $\dot J\dot q$ 时，最易混淆的一点是将空间加速度 $a_i$ 直接等同于真实质点加速度。两者物理定义不同，必须严格区分：

- **空间加速度（Spatial Acceleration）** $a_i = \dot v_i = [\alpha_i;\; a_{\mathrm{sp},i}]$ 是**空间速度场在惯性系中的时间导数**（描述“通过固定空间点 $O_i$ 的刚体微元速度变化率”），因此在平移运动时不含 $\omega_i \times v_{O_i}$。
- **经典加速度（Classical Acceleration）** $a_{\mathrm{cl},i} = \frac{d}{dt}\big|_0(v_{O_i})$ 是**固连在刚体上的物质点 $O_i$ 的真实线加速度**（IMU 加速度计在无重力下测得的物理量）。

<span class="ekf-key">经典加速度与空间加速度精确相差一个速度交叉项 $a_{\mathrm{cl},i} = a_{\mathrm{sp},i} + \omega_i \times v_{O_i}$</span>：

$$
\begin{aligned}
a_{\mathrm{cl},i} &= a_{\mathrm{sp},i} + \omega_i \times v_{O_i}, \\
\dot J_i \dot q &= \bigl[\alpha_i;\; a_{\mathrm{cl},i}\bigr]_{\ddot q = 0,\; g_0 = 0}
\end{aligned}
$$

这正是 [雅可比矩阵 Jacobian](../2.微分运动学与静力学/雅可比矩阵Jacobian.md) 中提到的 Pinocchio 经典偏置加速度 `pin.getFrameClassicalAcceleration(model, data, id)` 底层公式。

![空间加速度 a_sp 与经典质点加速度 a_cl 的物理差异](../../assets/figures/rnea_spatial_vs_classical_acc.svg)

### 2.5 五种高频退化与扩展调用

明确加速度口径后，工程实现中无需为重力补偿、科氏力、非线性偏置与质量阵单列分别编写独立求解器——<span class="ekf-key">仅需调整输入参数 $(q, \dot q, \ddot q, g_0)$，同一个 $O(n)$ RNEA 接口即可统一导出 $G, h, C\dot q, M_{:,j}, \dot J\dot q$ 五类核心动力学量</span>：

$$
\begin{aligned}
G(q) &= \operatorname{RNEA}(q, 0, 0) && \text{（重力补偿向量）} \\
h(q,\dot q) &= \operatorname{RNEA}(q, \dot q, 0) = C\dot q + G && \text{（非线性偏置项）} \\
C(q,\dot q)\dot q &= \operatorname{RNEA}(q, \dot q, 0) - \operatorname{RNEA}(q, 0, 0) && \text{（纯科氏与离心力）} \\
M_{:,j}(q) &= \operatorname{RNEA}_{g_0=0}(q, 0, e_j) && \text{（逐列构造质量阵）} \\
\dot J_k \dot q &= \operatorname{FK/Acc}_{g_0=0}(q, \dot q, 0) && \text{（任务空间偏置加速度）}
\end{aligned}
$$

其中 $e_j$ 为第 $j$ 分量为 $1$、其余为 $0$ 的单位向量。从这里可以看到本章与下一章 [CRBA 与 ABA 正动力学](CRBA与ABA正动力学.md) 的**直接算法演化关系**：

- **为什么从 RNEA 演进到 CRBA**：逐列调用 $n$ 次 RNEA 虽能算出 $M(q)$，但重复做了 $n$ 遍整树扫掠；下一章的 CRBA 直接复用本章同一套 $(X_i, S_i, \mathcal{I}_i)$ 算子，把反向回传的“力旋量累加”改为“子树空间惯量累加 $\mathcal{I}_i^C = \mathcal{I}_i + \sum X_j^T \mathcal{I}_j^C X_j$”，常数因子大幅缩小且天然保留四足的箭头型块稀疏结构。
- **为什么从 RNEA 演进到 ABA**：RNEA 要求已知 $\ddot q$ 才能正向递推；当仿真器只给定力矩 $\tau$ 求 $\ddot q$ 时，下一章的 ABA 沿用本章完全相同的 $(X_i, S_i, \mathcal{I}_i, \operatorname{crm}, \operatorname{crf})$，在反向遍里用 Schur 补消去子关节未知量 $\ddot q_i$，从而把逆动力学两趟扫掠升级为正动力学三趟 $O(n)$ 扫掠。
- **向上游与下游闭环供数**：在 Pinocchio + WBC 实时控制中，每周期由本章 RNEA 算出的偏置项 $h(q, \dot q) = \operatorname{RNEA}(q, \dot q, 0)$ 与 CRBA 算出的 $M(q)$ 并排送入 [浮动基座全身动力学](../5.浮动基座与接触动力学/浮动基座全身动力学.md) 构成 WBC-QP 的硬等式约束。

!!! derivation "核心推导结论 · 6D 空间 RNEA 与对偶算子体系"
    1. **空间对偶法则**：运动变换 $X_i = \operatorname{Ad}_{T_{cp}}$ 与力变换 $X_i^T$ 保持功率不变，$\operatorname{crf}(v) = -\operatorname{crm}(v)^T$，局部系空间惯量 $\mathcal{I}_i$ 为常矩阵。
    2. **经典加速度修正**：空间加速度 $a_{\mathrm{sp},i}$ 须叠加 $\omega_i \times v_{O_i}$ 才等于固连物质点或 OSC 偏置所需的经典加速度 $a_{\mathrm{cl},i}$。

## 3. 完整数值算例

沿用[拉格朗日动力学](拉格朗日动力学.md)第 3 节同一 2R 模型（$L_1=0.5,\; L_2=0.4,\; m_1=2,\; m_2=1,\; I_1=0.0416667,\; I_2=0.0133333,\; g_0=[0,-9.81,0]^T$），在 $q=[0,\pi/2]^T,\; \dot q=[0,0]^T$ 下取 $\ddot q = [2, 0]^T\;\mathrm{rad/s^2}$ 进行 RNEA 与拉格朗日法交叉核对。

![竖直平面 2R 刚体动力学统一基准模型](../../assets/figures/dynamics_2r_vertical_model.svg)

**步骤 1：正向运动递推**（$z_1 = z_2 = [0,0,1]^T$，$r_1=[0.25,0,0]^T$，$r_{12}=[0.5,0,0]^T$，$r_2=[0,0.2,0]^T$）：

$$
\begin{aligned}
\alpha_1 &= \alpha_2 = [0, 0, 2]^T\;\mathrm{rad/s^2} \\
a_{c1} &= \alpha_1 \times r_1 = [0,\; 0.5,\; 0]^T\;\mathrm{m/s^2} \\
a_{O_2} &= \alpha_1 \times r_{12} = [0,\; 1.0,\; 0]^T\;\mathrm{m/s^2} \\
a_{c2} &= a_{O_2} + \alpha_2 \times r_2 = [-0.4,\; 1.0,\; 0]^T\;\mathrm{m/s^2}
\end{aligned}
$$

**步骤 2：计算各连杆非重力净力与质心合力矩**：

$$
\begin{aligned}
F_1 &= 2([0, 0.5, 0]^T - [0,-9.81,0]^T) = [0,\; 20.62,\; 0]^T\;\mathrm{N} \\
F_2 &= 1([-0.4, 1.0, 0]^T - [0,-9.81,0]^T) = [-0.4,\; 10.81,\; 0]^T\;\mathrm{N} \\
N_1 &= 0.0833333\;\mathrm{N\cdot m}, \qquad N_2 = 0.0266667\;\mathrm{N\cdot m}
\end{aligned}
$$

**步骤 3：反向叉乘回传**（二维叉乘取 $Z$ 分量 $r_x F_y - r_y F_x$）：

$$
\begin{aligned}
\tau_2 &= 0.0266667 + (0 - 0.2\times(-0.4)) = 0.1066667\;\mathrm{N\cdot m} \\
\tau_1 &= 0.0833333 + 0.25\times 20.62 + 0.1066667 + 0.5\times 10.81 = 10.75\;\mathrm{N\cdot m}
\end{aligned}
$$

结果 $[10.75,\; 0.1066667]^T\;\mathrm{N\cdot m}$ 与拉格朗日法完全一致。

![2R 直角构型 RNEA 数值算例：正向加速度递推与反向力矩回传](../../assets/figures/rnea_2r_worked_example.svg)

**步骤 4：非零速度偏置校验（$\dot q=[1,2]^T,\; \ddot q=[0,0]^T$）**。此时仅存向心加速度 $a_{c1}=[-0.25,0,0]^T$、$a_{O_2}=[-0.5,0,0]^T$ 与 $a_{c2}=[-0.5,-1.8,0]^T\;\mathrm{m/s^2}$，反向回传得 $\tau_2 = 0.10$、$\tau_1 = 9.01\;\mathrm{N\cdot m}$，精确等于拉格朗日法 $h = C\dot q + G = [-0.8, 0.1]^T + [9.81, 0]^T$。

**步骤 5：逐列提取 $M(q)$**。关闭重力（$g_0 = 0$），分别调用 $\operatorname{RNEA}_{g_0=0}(q, 0, [1,0]^T) = [0.47, 0.0533333]^T$ 与 $\operatorname{RNEA}_{g_0=0}(q, 0, [0,1]^T) = [0.0533333, 0.0533333]^T$，完整还原质量矩阵。

## 4. 验证覆盖与工程调用速查

仓库脚本 `code/dynamics/test_rigid_body_dynamics.py` 已在 100 组随机位形/速度/加速度下核验 6D 空间向量 RNEA 与拉格朗日解析方程的严格等价性（最大误差 $1.986 \times 10^{-15}$）。工程调用速查如下：

| 调用模式 | 函数输入 | 输出物理量 | 典型控制用途 | 高频工程注意 |
|---|---|---|---|---|
| **重力补偿** | $\operatorname{RNEA}(q, 0, 0)$ | $G(q)$ | 示教拖动、PD+G 补偿 | 仅依赖 $q$，对速度噪声免疫 |
| **非线性偏置** | $\operatorname{RNEA}(q, \dot q, 0)$ | $h(q, \dot q) = C\dot q + G$ | CTC/WBC 动力学右端 | $\dot q$ 需低通滤波，防科氏项放大抖动 |
| **纯科氏离心** | $h(q, \dot q) - G(q)$ | $C(q, \dot q)\dot q$ | 摩擦辨识、动力学调试 | 也可将 $g_0$ 置零调用 $\operatorname{RNEA}_{g_0=0}$ |
| **完整逆动力学** | $\operatorname{RNEA}(q, \dot q, \ddot q_{\mathrm{ref}})$ | $\tau_{\mathrm{ff}}$ | 高速轨迹前馈力矩 | $f_{\mathrm{ext}}$ 统一为“环境作用于连杆” |
| **单列质量阵** | $\operatorname{RNEA}_{g_0=0}(q, 0, e_j)$ | $M_{:,j}(q)$ | 调试/校验 CRBA 输出 | 线上批量求 $M$ 应优先用 CRBA |

## 5. 易混概念与工程红线

!!! warning "高频错误排查清单"
    1. **重复计入重力**：使用 $a_0 = [0; -g_0]$ 虚拟基座加速法时，<span class="ekf-key">切勿再在连杆力方程中额外减去重力</span>。
    2. **旋转系与基座系惯量混插**：在局部系做空间 RNEA 时，$\mathcal{I}_i$ 与 $S_i$ 为常量；若在世界系做三维向量 RNEA，必须每步更新 $I_{ci}^0 = R_i I_{ci}^B R_i^T$。
    3. **外力旋量 $f_{\mathrm{ext}}$ 符号反转**：$f_i = \dots - f_{\mathrm{ext},i}$ 假定 $f_{\mathrm{ext},i}$ 是“外界环境作用在连杆上的外力”（如地面向上托足端的支持力），符号写反会使足式机器人算出的力矩翻倍。
    4. **空间加速度误当经典质心加速度**：空间加速度线分量与经典质点加速度相差交叉项 $\omega_i \times v_{O_i}$，在操作空间控制求 $\dot J\dot q$ 时必须加上该项。

## 6. 自测题

1. RNEA 为什么不能单靠一次调用就替代 ABA 算出正动力学加速度 $\ddot q$？
2. 若机器人在固定基座上倒立安装（基座 Z 轴朝向地面），虚拟基座加速度 $a_0$ 应如何设置？
3. 在局部连杆系实现 6D 空间 RNEA 时，为什么空间惯量 $\mathcal{I}_i$ 和运动子空间轴 $S_i$ 都可以作为常量预先存储？
4. 在 Pinocchio 等动力学库中，计算操作空间加速度偏置 $\dot J\dot q$ 时为什么必须使用经典加速度而非空间加速度？

??? info "自测参考解析（点击展开核对）"
    - **第 1 题**：RNEA 需已知 $\ddot q$ 作为正向递推输入以求 $\tau$；正动力学已知 $\tau$ 而 $\ddot q$ 未知，必须反解 $M\ddot q = \tau - h$ 或使用 ABA 反向消元。
    - **第 2 题**：世界系重力 $g_0$ 始终竖直向下，倒立安装时基座 $+z_0$ 与 $g_0$ 同向，故 $-g_0$ 在基座系下为 $[0, 0, -9.81]^T\;\mathrm{m/s^2}$，虚拟加速度 $a_0 = [0;\; -g_0]$ 依然指向物理竖直上方。
    - **第 3 题**：连杆自身质量分布相对局部系不变，且单自由度关节在自身局部系下始终绕固定轴（如 $z$ 轴）转动/平移，因此 $\mathcal{I}_i$ 和 $S_i$ 不随构型 $q$ 改变；位姿变化全部封装在帧间变换矩阵 $X_i(q_i)$ 中。
    - **第 4 题**：任务空间末端线速度的真实时间导数是固连于末端点上的经典加速度 $a_{\mathrm{cl}} = a_{\mathrm{sp}} + \omega \times v_O$；若直接取空间加速度 $a_{\mathrm{sp}}$ 会漏掉 $\omega \times v_O$ 项，导致高速旋转时操作空间控制出现加速度偏差。
