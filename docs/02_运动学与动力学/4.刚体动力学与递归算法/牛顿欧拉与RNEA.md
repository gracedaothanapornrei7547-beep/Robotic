# 牛顿欧拉与 RNEA

!!! abstract "本章定位"
    - **核心问题与动机**：为什么在 1 kHz 实时全身控制中要抛弃复杂度随自由度立方膨胀的符号拉格朗日法？如何利用树形拓扑的双向因果律，通过两趟 $O(n)$ 扫掠同时解决逆动力学前馈 $\tau$、重力补偿 $G$、偏置力 $h$ 以及任务空间偏置加速度 $\dot J\dot q$？
    - **前置依赖**：[拉格朗日动力学](拉格朗日动力学.md)（标准方程 $\tau = M\ddot q + h$）、[雅可比矩阵 Jacobian](../2.微分运动学与静力学/雅可比矩阵Jacobian.md)（任务速度与偏置加速度口径）、[SO(3)、SE(3) 与李代数局部扰动](../../01_数学基础/3.空间数学与李群李代数/SO3与SE3李代数扰动.md)。
    - **下游衔接**：本篇确立的 6D 空间算子 $X, X^T, \operatorname{crm}, \operatorname{crf}, \mathcal{I}_i$ 被 [CRBA 与 ABA 正动力学](CRBA与ABA正动力学.md) 原封不动地复用；算出的偏置项 $h$ 与经典偏置加速度直接馈入 [浮动基座全身动力学](../5.浮动基座与接触动力学/浮动基座全身动力学.md)。
    - **配套验证**：`code/dynamics/test_rigid_body_dynamics.py`（2R 基准上 RNEA 与拉格朗日法对随机状态的逆动力学对齐精度 $<10^{-11}$）。

## 1. 为什么 1 kHz 控制器抛弃显式克氏符号，拥抱 $O(n)$ 双向扫掠

如果把一台 18 自由度四足机器人或 30 自由度人形机器人的拉格朗日方程硬展开成符号公式，单是科氏张量 $\Gamma_{kij}$ 的独立项数就会随着 $n^3$ 狂飙至上万项；在控制器中做一次稠密矩阵乘加与求解更是 $O(n^3)$ 量级，根本塞不进 1 毫秒的硬实时控制周期。

但仔细审视逆动力学问题——已知运动状态 $(q, \dot q, \ddot q)$ 反求关节力矩 $\tau$——物理世界里的信息传递其实极其朴素：
- **运动学是向外（根 $\to$ 叶）传导的**：只有先知道大臂的角速度与线加速度，才能叠加肘关节转速算出小臂的加速度；
- **受力是向内（叶 $\to$ 根）累加的**：小臂只需平衡自身惯性力，而肩关节必须把自身惯性负载与所有下游连杆传回的反作用力一并扛住。

**递归牛顿–欧拉算法（Recursive Newton–Euler Algorithm, RNEA）** 正是抓住了这条树形双向因果律，彻底绕开显式计算 $M(q)$ 与科氏张量，将单次逆动力学计算压低到线性复杂度 $O(n)$——每根连杆只做常数次局部向量运算。本篇先用三维叉乘写透物理直观（§2），再升维至现代刚体库（Pinocchio / Featherstone）通用的 6D 空间向量常矩阵形式（§3），最后展示如何用同一个 RNEA 接口按需退化出 $G, h, C\dot q$ 乃至 $M$ 的列向量（§4）。

先固定全篇符号（三维关节力记为 $F_i^J, N_i^J$，避免与 6D 空间力旋量 $f_i$ 混用），并明确本篇适用前提为刚体、无闭链树形拓扑、单自由度理想关节与固定基座（外力旋量统一约定为**环境作用于连杆上**）：

| 符号 | 维度 | 物理意义 | 单位 |
|---|---|---|---|
| $q,\ \dot q,\ \ddot q,\ \tau$ | $n\times 1$ | 关节位置、速度、加速度与驱动力/力矩 | $\mathrm{rad}, \mathrm{m}$ 及其导数、$\mathrm{N\cdot m}$ |
| $\omega_i,\ \alpha_i$ | $3\times 1$ | 连杆 $i$ 的角速度与角加速度 | $\mathrm{rad/s},\ \mathrm{rad/s^2}$ |
| $O_i,\ p_{ci},\ a_{O_i},\ a_{ci}$ | $3\times 1$ | 关节 $i$ 原点、质心位置及两者的经典线加速度 | $\mathrm{m},\ \mathrm{m/s^2}$ |
| $F_i,\ N_i$ | $3\times 1$ | 维持运动所需的非重力净力与绕质心合力矩 | $\mathrm{N},\ \mathrm{N\cdot m}$ |
| $F_i^J,\ N_i^J$ | $3\times 1$ | 父连杆经关节 $i$ 施加的力与绕 $O_i$ 的力矩 | $\mathrm{N},\ \mathrm{N\cdot m}$ |
| $g_0$ | $3\times 1$ | 重力加速度向量（指向地面） | $\mathrm{m/s^2}$ |
| $v_i,\ a_i,\ f_i$ | $6\times 1$ | 空间速度、空间加速度与空间力旋量（**角量在前**） | 混合 |
| $X_i,\ \mathcal{I}_i,\ S_i$ | $6\times 6,\ 6\times 6,\ 6\times 1$ | 父到子运动变换、局部原点空间惯量与关节轴 | 混合 |
| $I_{a,i},\ b_i$ | 标量 | 折算转子反射惯量与粘性摩擦系数 | $\mathrm{kg\cdot m^2},\ \mathrm{N\cdot m\cdot s/rad}$ |

## 2. 双向因果律与三维向量 RNEA

### 2.1 两趟扫掠的信息流结构

图 1 清晰描绘了 RNEA 沿运动学树的双向数据流：第一遍从基座向末端推进速度、角加速度与质心加速度；扫到叶节点后折返，第二遍从末端向基座累加所有直接子连杆传回的力与力矩，并向关节轴投影出驱动力矩 $\tau_i$。由于每根连杆在两趟中各访问一次，单次逆动力学耗时严格正比于自由度数 $O(n)$（注意：若要靠调用 $n$ 次 RNEA 逐列拼出完整质量阵 $M(q)$，总代价仍是 $O(n^2)$）。

![RNEA 双向递推](../../assets/figures/rnea_two_pass_flow.svg)

*图 1　RNEA 双向扫掠因果律：正向（根到叶）递推运动状态，反向（叶到根）汇总负载并投影驱动力矩*

### 2.2 第一遍：正向运动学递推（基座 $\to$ 末端）

以转动关节为例（所有向量暂表达在基座固定系中）：记 $z_i$ 为关节 $i$ 的单位转轴，$r_{i-1,i} = O_i - O_{i-1}$ 为父关节原点到本关节原点的臂矢（固连于父连杆，随 $\omega_{i-1}$ 旋转），$r_i = p_{ci} - O_i$ 为关节原点到本连杆质心的臂矢（固连于连杆 $i$，随 $\omega_i$ 旋转）。注意转轴 $z_i$ 固连于父连杆，其时间导数为 $\dot z_i = \omega_{i-1}\times z_i$。

逐级递推角速度、角加速度、关节原点加速度与质心加速度：

$$
\begin{aligned}
\omega_i &= \omega_{i-1} + z_i\dot q_i, \\
\alpha_i &= \alpha_{i-1} + z_i\ddot q_i + \omega_{i-1}\times(z_i\dot q_i), \\
a_{O_i} &= a_{O_{i-1}} + \alpha_{i-1}\times r_{i-1,i} + \omega_{i-1}\times(\omega_{i-1}\times r_{i-1,i}), \\
a_{ci} &= a_{O_i} + \alpha_i\times r_i + \omega_i\times(\omega_i\times r_i).
\end{aligned}
$$

运动量求出后，立即由牛顿–欧拉方程算出维持连杆 $i$ 当前运动所需的非重力净力与合力矩：

$$
\begin{aligned}
F_i &= m_i(a_{ci} - g_0), \\
N_i &= I_{ci}^0 \alpha_i + \omega_i\times(I_{ci}^0 \omega_i).
\end{aligned}\tag{1}
$$

（若为移动棱柱关节，则角速度不叠加 $\omega_i = \omega_{i-1}$，原点线加速度则额外多出沿轴平移加速度与科氏耦合项 $z_i\ddot q_i + 2\omega_{i-1}\times(z_i\dot q_i)$。）仔细看式 (1) 中的 $I_{ci}^0 = R_i I_{ci}^B R_i^T$：在世界系写三维递推，每一拍都必须随着构型重新旋转每根连杆的惯量张量，代码既繁琐又低效——这正是 §3 切换到局部连杆系 6D 空间向量的根本动力。

### 2.3 第二遍：反向受力累加与投影（末端 $\to$ 基座）

设 $\mathcal{C}(i)$ 为连杆 $i$ 的直接子连杆集合，环境作用在连杆 $i$ 上的外力与绕 $O_i$ 的外力矩为 $F_{\mathrm{ext},i}, N_{\mathrm{ext},i}^O$。对连杆 $i$ 列牛顿平动平衡 $F_i^J - \sum_{j\in\mathcal{C}(i)} F_j^J + F_{\mathrm{ext},i} + m_i g_0 = m_i a_{ci}$，结合式 (1) $F_i = m_i(a_{ci}-g_0)$ 移项即得关节力递推：

$$
F_i^J = F_i - F_{\mathrm{ext},i} + \sum_{j\in\mathcal{C}(i)} F_j^J . \tag{2}
$$

再列绕质心的欧拉转动平衡，把作用在 $O_i$ 与 $O_j$ 处的力矩通过力臂搬运至质心 $p_{ci}$ 合并消元（其中外力距 $O_i$ 与质心的偏移恰好抵消，子连杆合力臂合并为 $O_j - O_i$），得到绕 $O_i$ 的关节力矩：

$$
N_i^J = N_i - N_{\mathrm{ext},i}^O + r_i \times F_i + \sum_{j\in\mathcal{C}(i)}\bigl[N_j^J + (O_j - O_i)\times F_j^J\bigr]. \tag{3}
$$

最后沿关节运动轴投影，并补入电机折算转子惯量与粘性阻尼：

$$
\tau_i =
\begin{cases}
z_i^T N_i^J + I_{a,i}\ddot q_i + b_i\dot q_i, & \text{转动关节}, \\
z_i^T F_i^J + I_{a,i}\ddot q_i + b_i\dot q_i, & \text{移动关节}.
\end{cases}\tag{4}
$$

## 3. 六维空间向量形式：让惯量变成常矩阵 {: .derivation-heading }

### 3.1 运动变换 $X$ 与力变换 $X^T$ 的功率对偶

Featherstone 空间向量代数采用**角量在前、线量在后**的排列：空间速度 $v = [\omega^T,\ v_O^T]^T \in \mathbb{R}^6$（$v_O$ 为刚体上此刻重合于坐标系原点 $O$ 的点速度），空间力旋量 $f = [n^T,\ F^T]^T \in \mathbb{R}^6$（$n$ 为绕原点 $O$ 的合力矩）。==两者的内积 $f^T v = n^T \omega + F^T v_O$ 恰等于瞬时机械功率==，这一标量不变性锁死了全部空间变换法则。

> **跨章 6D 排列对齐提醒**：前两节（PoE 与雅可比矩阵）采用 Pinocchio 的线量在前 $[v;\ \omega]$，而本篇与下篇 CRBA/ABA 遵循 Featherstone 原著采用角量在前 $[\omega;\ v_O]$。工程对接时只需把上下三维分块对调，伴随矩阵的非对角块也随之在左下与右上之间对调。

设子系 $\{c\}$ 原点在父系 $\{p\}$ 中位置为 $p$、姿态为 $R = {}^p R_c$。同一刚体运动在子系的角速度与原点线速度分别为 $\omega_c = R^T\omega_p$、$v_{O_c} = R^T(v_{O_p} + \omega_p\times p) = R^T(v_{O_p} - [p]_\times\omega_p)$。整理为父系到子系的运动变换矩阵 $X = {}^c X_p$：

$$
v_c = X v_p, \qquad
X = \begin{bmatrix}R^T & 0 \\ -R^T[p]_\times & R^T\end{bmatrix}. \tag{5}
$$

由功率不变性 $f_p^T v_p = f_c^T v_c = f_c^T X v_p$ 对任意 $v_p$ 成立，力旋量从子系回传至父系的变换矩阵必然是运动变换的转置：

$$
f_p = X^T f_c . \tag{6}
$$

### 3.2 空间叉乘算子与常空间惯量 $\mathcal{I}$

为了描述旋转刚体坐标系内的矢量时间导数，定义运动空间叉乘 $\operatorname{crm}(v)$ 与力旋量空间叉乘 $\operatorname{crf}(v)$：

$$
\begin{aligned}
\operatorname{crm}(v) &= \begin{bmatrix}[\omega]_\times & 0 \\ [v_O]_\times & [\omega]_\times\end{bmatrix}, \\
\operatorname{crf}(v) &= -\operatorname{crm}(v)^T = \begin{bmatrix}[\omega]_\times & [v_O]_\times \\ 0 & [\omega]_\times\end{bmatrix}.
\end{aligned}\tag{7}
$$

其中 $\operatorname{crm}(v)w$ 即李代数伴随 $\operatorname{ad}_v(w)$，而 $\operatorname{crf}(v)f = [\omega\times n + v_O\times F;\ \omega\times F]$ 正是力旋量在运动参考系中的输运率；负转置关系保证 $f^T\operatorname{crm}(v)w + (\operatorname{crf}(v)f)^T w = 0$（纯坐标输运不作虚功）。

将连杆质心相对自身局部系原点的偏移记为 $c$，由 $v_c = v_O - [c]_\times\omega$ 代入动能 $K = \frac{1}{2}\omega^T I_c \omega + \frac{1}{2}m v_c^T v_c$ 并展开合并（利用 $[c]_\times^T = -[c]_\times$），提取出 6D <span class="ekf-key">空间惯量张量 $\mathcal{I}$</span>：

$$
\mathcal{I} = \begin{bmatrix}
I_c + m[c]_\times[c]_\times^T & m[c]_\times \\
m[c]_\times^T & m I_3
\end{bmatrix}. \tag{8}
$$

由于 $m, c, I_c$ 在连杆局部坐标系中全为恒定几何参数，==$\mathcal{I}_i$ 只在机器人模型初始化时计算一次即可永久固化为常矩阵==，所有构型旋转和平移耦合均被封装进帧间矩阵 $X_i(q_i)$ 中（空间对偶关系见图 2）。这正是现代刚体库用 6D 空间向量替代世界系三维公式的核心加速秘诀。

![空间对偶](../../assets/figures/rnea_spatial_duality.svg)

*图 2　Featherstone 6D 空间向量对偶体系：运动与力变换互为转置（式 (5)–(6)），运动与力叉乘互为负转置（式 (7)），局部空间惯量成为常阵（式 (8)）*

### 3.3 空间 RNEA 四行核心递推与虚拟重力注入

选定标准关节轴子空间 $S_i$（如绕局部 $z$ 轴转动取 $S_i=[0,0,1,0,0,0]^T$，移动取 $[0,0,0,0,0,1]^T$），固定基座置 $v_0 = 0$，并利用爱因斯坦等效原理将重力通过基座**虚拟向上加速度 $a_0 = [0_{3\times 1};\ -g_0]$** 一次性注入系统。

- **正向递推（$i = 1 \to n$）**：

$$
\begin{aligned}
v_i &= X_i v_{p(i)} + S_i \dot q_i, \\
a_i &= X_i a_{p(i)} + S_i \ddot q_i + \operatorname{crm}(v_i)(S_i \dot q_i).
\end{aligned}\tag{9}
$$

- **反向累加与投影（先全员初始化局部净负载，再按叶 $\to$ 根逆序执行累加）**：

$$
\begin{aligned}
f_i &\leftarrow \mathcal{I}_i a_i + \operatorname{crf}(v_i)(\mathcal{I}_i v_i) - f_{\mathrm{ext},i}, \\
\tau_i &= S_i^T f_i + I_{a,i}\ddot q_i + b_i\dot q_i, \\
f_{p(i)} &\mathrel{+}= X_i^T f_i .
\end{aligned}\tag{10}
$$

> **重力注入唯一性法则**：一旦设置了虚拟向上加速度 $a_0 = [0;\ -g_0]$，所有下游连杆已经自动带上了 $-g_0$ 偏置，**绝不可再在力旋量 $f_i$ 中减去重力项**。哪怕机器人倒立吸顶安装（基座 $+z$ 朝下），公式依然写为 $a_0 = [0;\ -g_0]$，只因 $g_0$ 在基座系的分量变为正 $+z$，$-g_0$ 永远指向物理竖直上方。

### 3.4 警惕空间加速度与经典加速度的 $\omega \times v_O$ 鸿沟

RNEA 正向扫掠给出的空间加速度 $a_i = [\alpha_i;\ a_{\mathrm{sp},i}]$ 度量的是**空间速度场在空间固定点处的偏导数**，而非固连在连杆上的物质点 $O_i$ 跟随运动的真实加速度（**经典加速度 $a_{\mathrm{cl},i}$**）。在随动旋转系中对其物质点速度 $v_{O_i}$ 求惯性系导数，输运定理多出一项交叉项：

$$
a_{\mathrm{cl},i} = a_{\mathrm{sp},i} + \omega_i \times v_{O_i} . \tag{11}
$$

千万不要以为这一项微不足道：取 $\omega_i = [0, 0, 2]^T\ \mathrm{rad/s}$、$v_{O_i} = [1, 0, 0]^T\ \mathrm{m/s}$，即使空间线加速度为 $0$，交叉项 $\omega_i \times v_{O_i} = [0, 2, 0]^T\ \mathrm{m/s^2}$ 也高达 $2\ \mathrm{m/s^2}$（见图 3）！因此，计算 WBC/OSC 所需的任务空间偏置加速度 $\dot J\dot q$ 时，务必关闭重力与加速度、提取**经典加速度**（对应 Pinocchio 的 `getFrameClassicalAcceleration`）：

$$
\dot J_k \dot q = \begin{bmatrix}\alpha_k \\ a_{\mathrm{cl},k}\end{bmatrix}_{\ddot q = 0,\ g_0 = 0}. \tag{12}
$$

![空间与经典加速度](../../assets/figures/rnea_spatial_vs_classical_acc.svg)

*图 3　空间加速度与经典加速度的量级对比：高速转动时漏掉 $\omega \times v_O$ 交叉项会导致任务空间偏置出现数米每二次方秒的系统偏差*

## 4. 一个接口五种用法：RNEA 的退化调用矩阵

观察含电机转子、摩擦及外力的逆动力学仿射总式：

$$
\tau = M(q)\ddot q + C(q,\dot q)\dot q + G(q) - J_{\mathrm{ext}}^T f_{\mathrm{ext}} + I_a\ddot q + b\dot q . \tag{13}
$$

只需按需开关 $\dot q, \ddot q, g_0$（调用前须置 $f_{\mathrm{ext}}=0$），同一个 RNEA 函数即可无痛复用为全控制栈所需的五种核心算子（见图 4）：

$$
\begin{aligned}
G(q) &= \operatorname{RNEA}(q, 0, 0), \\
h(q,\dot q) &= \operatorname{RNEA}(q, \dot q, 0) = C\dot q + G + b\dot q, \\
C(q,\dot q)\dot q &= \operatorname{RNEA}(q, \dot q, 0) - \operatorname{RNEA}(q, 0, 0) - b\dot q, \\
M_{:,j}(q) &= \operatorname{RNEA}_{g_0=0}(q, 0, e_j) - I_{a,j}e_j, \\
\dot J_k \dot q &= \text{正向递推}_{g_0=0}(q, \dot q, 0)\text{ 取经典加速度}.
\end{aligned}\tag{14}
$$

![RNEA 退化调用](../../assets/figures/rnea_degenerate_calls.svg)

*图 4　RNEA 的五种退化配置：通过开关速度、单位加速度和重力向量，在同一套递归内核上导出五类关键动力学量*

其中逐列提取 $M(q)$ 需要调用 $n$ 次 RNEA，代价为 $O(n^2)$；在需要显式质量阵的场景中，下一篇的 CRBA 算法只需一趟扫掠即可一次组装出整个对称矩阵 $M(q)$。

## 5. 2R 基准算例与拉格朗日法交叉核验

沿用 [拉格朗日动力学](拉格朗日动力学.md) 统一 2R 基准模型：$L_1=0.5\ \mathrm{m},\ L_2=0.4\ \mathrm{m},\ m_1=2\ \mathrm{kg},\ m_2=1\ \mathrm{kg}$，质心在中点，$I_1=0.0416667\ \mathrm{kg\cdot m^2},\ I_2=0.0133333\ \mathrm{kg\cdot m^2}$，$g_0 = [0, -9.81, 0]^T\ \mathrm{m/s^2}$，取直角构型 $q = [0, \pi/2]^T$（见图 5）。

![2R 算例模型](../../assets/figures/rnea_2r_model.svg)

*图 5　竖直平面 2R 算例直角构型（$q = [0, 90^\circ]^T$）：第一杆水平，第二杆竖直向上*

### 5.1 静止加速工况：$\dot q = 0,\ \ddot q = [2, 0]^T$

此时 $z_1=z_2=[0,0,1]^T$、$r_1=[0.25,0,0]^T$、$r_{12}=[0.5,0,0]^T$、$r_2=[0,0.2,0]^T$（单位 $\mathrm{m}$）。正向递推得 $\alpha_1=\alpha_2=[0,0,2]^T\ \mathrm{rad/s^2}$，线加速度为 $a_{c1}=[0, 0.5, 0]^T$、$a_{O_2}=[0, 1.0, 0]^T$、$a_{c2}=[-0.4, 1.0, 0]^T\ \mathrm{m/s^2}$。由式 (1) 算净负载：

$$
\begin{aligned}
F_1 &= 2\bigl([0,0.5,0]^T - [0,-9.81,0]^T\bigr) = [0,\ 20.62,\ 0]^T\ \mathrm{N}, \\
F_2 &= 1\bigl([-0.4,1.0,0]^T - [0,-9.81,0]^T\bigr) = [-0.4,\ 10.81,\ 0]^T\ \mathrm{N}, \\
N_1 &= 0.0833333\ \mathrm{N\cdot m}, \qquad N_2 = 0.0266667\ \mathrm{N\cdot m}.
\end{aligned}
$$

反向回传投影（取 $z$ 分量 $r_x F_y - r_y F_x$，数值流程见图 6）：

$$
\begin{aligned}
\tau_2 &= 0.0266667 + \bigl(0\times 10.81 - 0.2(-0.4)\bigr) = 0.1066667\ \mathrm{N\cdot m}, \\
\tau_1 &= 0.0833333 + 0.25\times 20.62 + 0.1066667 + 0.5\times 10.81 = 10.75\ \mathrm{N\cdot m}.
\end{aligned}
$$

![2R 算例数值](../../assets/figures/rnea_2r_worked_example.svg)

*图 6　RNEA 两遍扫掠数值全流程：左栏展示正向加速度与净负载，右栏展示反向力矩累计传递*

交叉验证：拉格朗日法在同一构型算出 $\tau = M[2,0]^T + G = [10.75,\ 0.1066667]^T\ \mathrm{N\cdot m}$，双算法分毫不差。

### 5.2 非零速度偏置验证：$\dot q = [1, 2]^T,\ \ddot q = 0$

此时 $\omega_1=[0,0,1]^T,\ \omega_2=[0,0,3]^T\ \mathrm{rad/s}$，向心加速度给出 $a_{c1}=[-0.25,0,0]^T$、$a_{c2}=[-0.5,-1.8,0]^T\ \mathrm{m/s^2}$，净力为 $F_1=[-0.5, 19.62, 0]^T\ \mathrm{N},\ F_2=[-0.5, 8.01, 0]^T\ \mathrm{N}$。反向回传立即得到 $\tau_2 = -0.2\times(-0.5) = 0.10\ \mathrm{N\cdot m}$，$\tau_1 = 0.25\times 19.62 + 0.10 + 0.5\times 8.01 = 9.01\ \mathrm{N\cdot m}$，恰好等于拉格朗日法的 $h = C\dot q + G = [-0.8, 0.1]^T + [9.81, 0]^T = [9.01, 0.10]^T\ \mathrm{N\cdot m}$。进一步关闭重力与速度并输入单位加速度 $[1,0]^T$ 和 $[0,1]^T$，可逐列还原出完全对称的 $M(q)$。`code/dynamics/test_rigid_body_dynamics.py` 已在多组随机 $(q, \dot q, \ddot q)$ 下验证 RNEA 与拉格朗日法误差小于 $10^{-11}$。

## 6. 工程速查与高频红线

| 目标调用 | 输入配置 | 典型工程场景 | 易错注意 |
|---|---|---|---|
| 重力补偿 $G(q)$ | $\operatorname{RNEA}(q, 0, 0)$ | 机械臂零力示教拖动、PD+G | 仅依赖 $q$，免疫编码器速度噪声 |
| 偏置项 $h(q,\dot q)$ | $\operatorname{RNEA}(q, \dot q, 0)$ | 计算力矩 CTC、WBC 动力学约束右端 | 含粘性摩擦模型时结果包含 $b\dot q$ |
| 完整前馈 $\tau$ | $\operatorname{RNEA}(q, \dot q, \ddot q_{\mathrm{ref}})$ | 高速圆弧轨迹前馈 | $f_{\mathrm{ext}}$ 须统一为环境作用力 |
| 质量阵列 $M_{:,j}$ | 关重力、$\dot q=0$、$\ddot q=e_j$ | 单元测试校验 CRBA | 结果含 $I_{a,j}$；整阵构造优先用 CRBA |

!!! warning "RNEA 工程开发六条红线"
    1. **重复注入重力**：用了虚拟基座加速度 $a_0=[0;\ -g_0]$ 就绝对不能再在 $f_i$ 里减一次重力。
    2. **世界系/局部系惯量混插**：6D 局部系 RNEA 的 $\mathcal{I}_i, S_i$ 是常阵；三维世界系实现则必须在每步重算 $I_{ci}^0 = R_i I_{ci}^B R_i^T$。
    3. **外力旋量符号写反**：式 (10) 中 $-f_{\mathrm{ext},i}$ 假定外力是环境作用在连杆上的力，反写会使足式接触力矩错算为两倍。
    4. **混淆空间加速度与经典加速度**：计算 $\dot J\dot q$ 或对接 IMU 时必须补入 $\omega_i \times v_{O_i}$（式 (11)）。
    5. **反向累加未按拓扑逆序完成就投影**：计算 $\tau_i$ 前 $f_i$ 必须已吸纳全部直接子连杆贡献。
    6. **6D 旋量上下顺序错位**：本篇角量在前，雅可比篇线量在前，代码接口拼接时先置换上下三维块。

### 自测题

1. 为什么单次 RNEA 调用无法直接替代 ABA 算出正动力学加速度 $\ddot q$？
2. 若固定基座机械臂倒立吸顶安装（基座 $+z$ 轴垂直指向地面），虚拟基座加速度 $a_0$ 应如何设置？
3. 改用连杆局部坐标系编写 6D RNEA 时，为何空间惯量 $\mathcal{I}_i$ 与关节轴 $S_i$ 都无需随 $q$ 更新？
4. 计算任务空间偏置 $\dot J\dot q$ 时为何不能直接读取 RNEA 正向递推的 $a_i$？举例说明量级。
5. 若 RNEA 源码已开启粘性摩擦 $b$ 与转子惯量 $I_a$，按式 (14) 提取纯科氏力 $C\dot q$ 与纯刚体质量阵列各需减去什么？

??? example "参考解析"
    - **第 1 题**：RNEA 需要已知 $\ddot q$ 作为正向输入来求 $\tau$；正动力学恰恰已知 $\tau$ 反求 $\ddot q$，因此必须对 $M\ddot q=\tau-h$ 求逆或在反向扫掠中用 ABA 消去未知加速度。
    - **第 2 题**：$g_0$ 始终定义为指向地面的物理重力向量。倒立安装时基座 $+z$ 指向地面，故 $g_0=[0,0,+9.81]^T\ \mathrm{m/s^2}$，代入 $a_0=[0;\ -g_0]=[0,0,0,0,0,-9.81]^T$ 形式不变，仍指向物理正上方。
    - **第 3 题**：连杆质量分布相对于自身固连坐标系不变，单自由度关节在自身局部系下绕固定轴运动，所有关节构型变化均已完全由帧间变换阵 $X_i(q_i)$ 接管。
    - **第 4 题**：$a_i$ 是空间速度场在空间定点的时间变化率，而 $\dot J\dot q$ 对应物质点的真实经典加速度，两者相差 $\omega_i\times v_{O_i}$。在 §3.4 例中（$\omega=2\ \mathrm{rad/s},\ v_O=1\ \mathrm{m/s}$）偏差高达 $2\ \mathrm{m/s^2}$。
    - **第 5 题**：纯科氏力须在 $\operatorname{RNEA}(q,\dot q,0)-\operatorname{RNEA}(q,0,0)$ 的基础上再减 $b\dot q$；纯刚体质量矩阵第 $j$ 列须在 $\operatorname{RNEA}_{g_0=0}(q,0,e_j)$ 的基础上减去对角转子惯量 $I_{a,j}e_j$。

## 7. 参考资料

- Featherstone, R. *Rigid Body Dynamics Algorithms*. Springer, 2008.
- Murray, R. M., Li, Z., Sastry, S. S. *A Mathematical Introduction to Robotic Manipulation*. CRC Press, 1994.
- Siciliano, B., et al. *Robotics: Modelling, Planning and Control*. Springer, 2009.
- Carpentier, J., et al. "The Pinocchio C++ Library: A Fast and Flexible Implementation of Rigid Body Dynamics Algorithms and Their Analytical Derivatives." *IEEE/SICE SII*, 2019.
