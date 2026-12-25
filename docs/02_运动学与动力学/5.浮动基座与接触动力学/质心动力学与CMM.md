# 质心动力学与 CMM

!!! abstract "本章定位"
    - **解决什么问题**：在轻腿近似的 6 维 SRBD 与含电机力矩的 18 维全身动力学之间，以 Orin–Goswami 质心动量矩阵 $A_G(q)$ 建立**仅 6 维却完整保留四肢动量**的精确模型，并打通上层 NMPC 到下层 WBC 的机身参考任务反解接口。
    - **范围与前置**：前置 [牛顿欧拉与 RNEA](../4.刚体动力学与递归算法/牛顿欧拉与RNEA.md) 与 [浮动基座全身动力学](浮动基座全身动力学.md)；正文采用与 Pinocchio / OCS2 一致的线量在前排列 $h_G = [P_G^T, L_G^T]^T$，数值算例均在 `code/dynamics/test_rigid_body_dynamics.py` 通过双精度核验。
    - **下游衔接**：令 $A_j\dot q_j \to 0$ 即精确退化为 [单刚体动力学 SRBD](单刚体动力学SRBD.md)；NMPC–WBC 完整耦合架构见 [MPC 与 WBC 耦合架构及 OCS2](../../05_控制理论与算法/8.全身控制WBC/MPC与WBC耦合架构及OCS2.md)。

## 1. 全章主线与符号约定

高速跨越、大幅摆腿纠偏或空中翻转时，四肢相对运动对整机角动量的影响不可忽略（SRBD 无法刻画），而直接在 NMPC 中引入 18 维全身动力学又代价过高。**质心动力学与质心动量矩阵（CMM）**恰好居于两者之间：<span class="ekf-key">完整保留全部连杆质量、惯量与相对动量贡献，同时消去全部关节力矩</span>。全章按四步递进：

- **§2.1 空间聚合组装 $A_G(q)$**：把每根连杆的线动量与绕总质心角动量线性汇总为 $h_G = A_G(q)\dot q$。
- **§2.2 锁定质心惯量 $I_G$ 与 $M(q)$ 等价性**：说明为何在总质心处平动/转动严格解耦，并证明 $A_G(q) = T_{b\to G}[M_{bb}, M_{bj}]$。
- **§2.3 质心动量定理**：证明关节内力、内力矩与重力矩全部自动抵消，得到仅由外接触力驱动的 6 维 NMPC 预测方程。
- **§2.4–§2.5 NMPC–WBC 任务反解与向 SRBD 退化**：按 $A_G = [A_b, A_j]$ 分块反解机身参考速度/加速度，并展示如何退化到轻腿 SRBD，最后在 **§3** 用两质量与摆臂算例同源对比三种模型。

| 符号 | 维度（12-DoF 四足） | 物理意义 | 单位 |
|---|---|---|---|
| $p_G$ | $3\times 1$ | 整机总质心位置 $p_G = \frac{1}{m}\sum_i m_i p_i$ | $\mathrm{m}$ |
| $r_i^{\mathrm{link}} = p_i - p_G$ | $3\times 1$ | 总质心指向第 $i$ 连杆质心的向量 | $\mathrm{m}$ |
| $h_G = [P_G^T, L_G^T]^T$ | $6\times 1$ | 整机总质心线动量与绕总质心角动量 | $\mathrm{kg\cdot m/s},\;\mathrm{kg\cdot m^2/s}$ |
| $h_{\mathrm{com}} = h_G / m$ | $6\times 1$ | 质量归一化质心动量（OCS2 状态量） | $\mathrm{m/s},\;\mathrm{m^2/s}$ |
| $A_G(q) = [A_b\;\; A_j]$ | $6\times 18$ | 质心动量矩阵（$A_b\in\mathbb{R}^{6\times 6},\; A_j\in\mathbb{R}^{6\times 12}$） | 混合 |
| $I_G(q)$ | $6\times 6$ | 整机锁定后的复合质心空间惯量矩阵 | 混合 |
| $v_G = I_G^{-1} h_G$ | $6\times 1$ | 平均空间速度（Average Spatial Velocity） | $\mathrm{m/s},\;\mathrm{rad/s}$ |

## 2. 核心数学推导

全节各小节之间的输入输出与推导依赖如下：

![质心动力学 CMM 推导与 NMPC-WBC 接口流水线](../../assets/figures/cmm_derivation_pipeline.svg)

### 2.1 从单连杆动量与空间变换组装 CMM

上一节的 18 维全身动力学适合下层 1 kHz WBC 跟踪，但直接纳入多步预测 NMPC 时维度过高、非线性过强，而规划阶段核心关注整机质心的平动与整体角动量平衡。**质心动量矩阵（CMM）** $A_G(q)$ 的作用，正是将所有连杆的线动量与角动量线性聚合为 6 维总质心动量 $h_G = A_G(q)\dot q$，为上层规划提供低维且完整保留腿部动量的精确模型。世界系下第 $i$ 根连杆的线动量 $P_i$ 以及绕整机总质心 $p_G$ 的角动量 $L_i$（等于连杆自身绕其质心的自转角动量加上该连杆质心绕整机总质心的公转角动量），代入质心雅可比 $v_i = J_{v_i}\dot q$、$\omega_i = J_{\omega_i}\dot q$ 后写为：

$$
\begin{aligned}
P_i &= m_i v_i = m_i J_{v_i}(q)\dot q \\[4pt]
L_i &= \underbrace{I_i \omega_i}_{\text{绕自身质心自转}} + \underbrace{r_i^{\mathrm{link}} \times (m_i v_i)}_{\text{绕整机总质心公转}} \\
&= \bigl(I_i J_{\omega_i}(q) + m_i [r_i^{\mathrm{link}}]_\times J_{v_i}(q)\bigr)\dot q
\end{aligned}
$$

对整机全部连杆求和并提取 $\dot q$，得到 $6\times (6+n_j)$ **质心动量矩阵**：

$$
\begin{aligned}
h_G &= A_G(q)\dot q, \\
A_G(q) &= \sum_i \begin{bmatrix} m_i J_{v_i}(q) \\ I_i J_{\omega_i}(q) + m_i [r_i^{\mathrm{link}}]_\times J_{v_i}(q) \end{bmatrix}
\end{aligned}
$$

若采用 [牛顿欧拉与 RNEA](../4.刚体动力学与递归算法/牛顿欧拉与RNEA.md) 第 2.3 节的 Featherstone 六维空间向量记号（将质心坐标系 $\{G\}$ 定义为原点在 $p_G$、姿态与世界系对齐的坐标系），每个连杆的空间动量为 $h_i = \mathcal{I}_i v_i = \mathcal{I}_i J_i(q)\dot q$。通过力变换矩阵 ${}^i X_G^T$ 把各连杆动量搬运至总质心 $\{G\}$ 后叠加，即得<span class="ekf-key">Orin–Goswami 空间聚合公式 $A_G(q) = \sum_i {}^i X_G^T \mathcal{I}_i J_i(q)$</span>：

$$
A_G(q) = \sum_i {}^i X_G^T\,\mathcal{I}_i\,J_i(q)
$$

（注意：本章动量向量 $h_G = [P_G^T, L_G^T]^T$ 采用与 Pinocchio / OCS2 一致的**线量在前**排列；调用 Featherstone 的角量在前公式实现时需同步调整 ${}^i X_G^T$ 与 $\mathcal{I}_i$ 的上下 3 维分块顺序。）这一表达直接说明了为何 Pinocchio 的 `computeCentroidalMap(model, data, q)` 只需在 CRBA 顺带聚合出的子树空间惯量上做一次平移变换，就能以极低代价算出完整的 $A_G(q)$。

![质心动力学 CMM：全身连杆动量聚合至整机总质心](../../assets/figures/cmm_momentum_aggregation.svg)

### 2.2 锁定质心惯量、平均空间速度与质量阵上行等价性

拿到总动量 $h_G = A_G\dot q$ 后，紧接着要打通两个关键问题：当四肢各自高速摆动时，如何严格定义“整机的平均平动与旋转速度”？以及 $A_G(q)$ 与上一节全身质量阵 $M(q)$ 究竟是什么关系？引入**锁定质心空间惯量 $I_G(q)$**，就能同时给出整机平均速度的物理定义，并证明 $A_G$ 本质上就是 $M(q)$ 上 6 行的质心平移版。假设将机器人所有内部关节锁死（$\dot q_j = 0$），让整机像一块刚体一样随质心坐标系 $\{G\}$ 以空间速度 $v_G = [v_{G,\mathrm{lin}}^T,\; \omega_G^T]^T$ 运动，则第 $i$ 连杆的空间速度为 $v_i = {}^i X_G v_G$。代入 $h_G = \sum_i {}^i X_G^T \mathcal{I}_i ({}^i X_G v_G)$ 即定义**锁定质心空间惯量（Locked Centroidal Inertia）**：

$$
I_G(q) = \sum_i {}^i X_G^T\,\mathcal{I}_i\,{}^i X_G = \begin{bmatrix} m I_3 & 0 \\ 0 & I_G^{\mathrm{rot}}(q) \end{bmatrix}
$$

由于原点选在总质心 $p_G$ 上，一阶质量矩 $\sum_i m_i(p_i - p_G) = 0$，因此<span class="ekf-key">平动与转动惯量严格解耦为块对角阵</span>。据此定义整机的**平均空间速度（Average Spatial Velocity）**：

$$
v_G = I_G(q)^{-1} h_G = \begin{bmatrix} P_G / m \\ \bigl(I_G^{\mathrm{rot}}(q)\bigr)^{-1} L_G \end{bmatrix}
$$

它赋予了“多连杆机器人整体在朝哪个方向平动、以多大平均角速度旋转”的严格物理定义。

更进一步，[浮动基座全身动力学](浮动基座全身动力学.md)中质量矩阵 $M(q)$ 的前 6 行 $[M_{bb}\;\; M_{bj}]$ 本质上就是**在基座坐标系 $\{b\}$ 下表达的总空间动量矩阵**。利用从基座原点 $p_b$ 到总质心 $p_G$ 的动量平移矩阵 $T_{b\to G} = \begin{bmatrix} I_3 & 0 \\ [p_b - p_G]_\times & I_3 \end{bmatrix}$，<span class="ekf-key">$A_G(q) = T_{b\to G}[M_{bb}(q),\; M_{bj}(q)]$ 与全身质量阵上 6 行严格等价</span>：

$$
A_G(q) = T_{b\to G}\,\begin{bmatrix} M_{bb}(q) & M_{bj}(q) \end{bmatrix}
$$

![CMM 两大核心结构：锁定质心惯量块对角解耦与 M(q) 上 6 行等价性](../../assets/figures/cmm_locked_ig_and_mass_equiv.svg)

### 2.3 质心动量定理：内力与重力矩成对抵消

前两节只定义了运动学层面的总动量 $h_G$；要让上层 NMPC 预测未来轨迹，还必须建立“外部足力 $F_k$ 如何驱动动量随时间变化 $\dot h_G$”的动力学方程。对绕总质心角动量 $L_G = \sum_i \bigl(I_i\omega_i + (p_i - p_G)\times m_i v_i\bigr)$ 求导可以发现，整机内部所有关节力矩与重力矩均严格抵消，从而得到只依赖外接触力的**质心动量定理**。内部三项依次化简：

1. **速度交叉项**：$\sum_i v_i\times m_i v_i = 0$，剩余 $-v_G \times (mv_G) = 0$。
2. **关节内力与内力矩**：按牛顿第三定律 $f_{ij}^{\mathrm{int}}+f_{ji}^{\mathrm{int}}=0$、$\tau_{ij}^{\mathrm{int}}+\tau_{ji}^{\mathrm{int}}=0$，对整机求和后<span class="ekf-key">全部内部作用力与力矩严格成对抵消</span>。
3. **重力矩总和**：由总质心定义 $\sum_i m_i(p_i - p_G) = 0$，故 $\sum_i (p_i - p_G)\times m_i g = 0$。

因此整机质心动量变化率完全由外接触反力 $F_k$（以及存在平面接触力矩时的 $\tau_k$）与总重力决定：

$$
\begin{aligned}
\dot P_G &= \sum_k F_k + m g \\
\dot L_G &= \sum_k \bigl[(p_{\mathrm{foot},k} - p_G) \times F_k + \tau_k\bigr] = \sum_k \bigl(r_k^{\mathrm{foot}} \times F_k + \tau_k\bigr)
\end{aligned}
$$

### 2.4 列分块反解机身期望速度与加速度任务

上层 NMPC 依据第 2.3 节规划出最优质心动量轨迹 $(h_{\mathrm{com}}^d, \dot h_G^d)$ 后，下层 WBC 的机身跟踪任务需要的却是机身期望速度 $\dot q_b^d$ 与加速度 $\ddot q_b^d$。这一节的任务正是打通这两层的数据接口：按 $A_G(q) = [A_b\;\; A_j]$ 分块，由第 2.2 节可知 $A_b = T_{b\to G} M_{bb}(q)$，其中基座锁定惯量块 $M_{bb}(q) \succ 0$ 严格正定且平移阵 $\det T_{b\to G} = 1$，因此 $A_b$ 在任意位形下**恒可逆**。对 $h_G = A_b\dot q_b + A_j\dot q_j$ 及时间导数 $\dot h_G = \dot A_G\dot q + A_b\ddot q_b + A_j\ddot q_j$ 移项左乘 $A_b^{-1}$，<span class="ekf-key">得到 NMPC 向 WBC 传递机身速度与加速度任务（`formulateBaseAccelTask`）的核心反解接口</span>：

$$
\begin{aligned}
\dot q_b^d &= A_b(q^d)^{-1}\bigl(m h_{\mathrm{com}}^d - A_j(q^d) v_j^d\bigr) \\
\ddot q_b^d &= A_b(q^d)^{-1}\bigl(\dot h_G^d - \dot A_G\dot q^d - A_j\ddot q_j^d\bigr)
\end{aligned}
$$

在人形/四足全身控制中，常把质心角动量调节项 $L_G^d = -K_L L_G$（或零角动量任务 $A_{G,\omega}\dot q = 0$）作为高优先级任务，<span class="ekf-key">引导手臂或摆动腿产生反向角动量以抑制躯干晃动与跌倒趋势</span>。

![CMM 列分块反解：NMPC 期望质心动量到 WBC 机身任务接口](../../assets/figures/cmm_nmpc_to_wbc_bridge.svg)

### 2.5 承上启下：从 CMM 精确退化到 SRBD

将本章与前后两章放在同一张数学坐标纸上对照，可以清楚看到三层动力学模型并非各自孤立，而是**两步严格的数学约化**：

1. **由全身动力学精确投影而来**：上文第 2.2 节已证明 $A_G(q) = T_{b\to G}[M_{bb},\; M_{bj}]$，因此本章质心动量定理 $\dot h_G = A_G\ddot q + \dot A_G\dot q$ 与 [浮动基座全身动力学](浮动基座全身动力学.md) 上 6 行 $M_b\ddot q + h_b = (J_c^T)_b F_c$ **数学完全等价**，唯一区别在于把参考点从基座平移到总质心并消去了关节力矩 $\tau$。
2. **向 [单刚体动力学 SRBD](单刚体动力学SRBD.md) 的逐项退化**：在 $h_G = A_b\dot q_b + A_j\dot q_j$ 中，若假设轻腿且不计关节相对动量（令 $A_j\dot q_j \to 0$），则整机总质心退化为机身质心 $p_G \approx p$、平均角速度退化为机身角速度 $\omega_G \approx \omega^W$、锁定转动惯量退化为机身常惯量旋转 $I_G^{\mathrm{rot}}(q) \approx I_W = R I_B R^T$。代入本章第 2.3 节外力矩定理，立刻逐项回到前文 [单刚体动力学 SRBD](单刚体动力学SRBD.md) 中的非线性方程：
   - 线动量：$\dot P_G = m\dot v = \sum_k F_k + mg$；
   - 角动量：$\dot L_G = \frac{d}{dt}(I_W\omega^W) = I_W\dot\omega^W + \omega^W\times(I_W\omega^W) = \sum_k r_k\times F_k$。

因此，<span class="ekf-key">SRBD 本质上就是忽略关节相对动量（$A_j\dot q_j = 0$）的特化 CMM</span>；当机器人进入高速甩腿、空中翻身或重腿构型（$A_j\dot q_j$ 不可忽略）时，只需沿此链路退回本章 CMM 即可无缝升级预测模型。

!!! derivation "核心推导结论 · 质心动量矩阵与 NMPC-WBC 衔接公式"
    1. **空间聚合与质量阵等价性**：$h_G = A_G(q)\dot q$，其中 $A_G(q) = \sum_i {}^i X_G^T \mathcal{I}_i J_i(q) = T_{b\to G}[M_{bb}(q), M_{bj}(q)]$；总质心处的锁定空间惯量 $I_G(q) = \operatorname{diag}(m I_3, I_G^{\mathrm{rot}}(q))$ 平动与转动严格解耦。
    2. **外力驱动与任务反解**：全部内力、内力矩与重力矩自动抵消，得到 $\dot P_G = \sum_k F_k + mg$ 与 $\dot L_G = \sum_k (r_k^{\mathrm{foot}}\times F_k + \tau_k)$；按 $A_G = [A_b, A_j]$ 分块后，WBC 机身参考速度与加速度由 $\dot q_b^d = A_b^{-1}(m h_{\mathrm{com}}^d - A_j v_j^d)$ 和 $\ddot q_b^d = A_b^{-1}(\dot h_G^d - \dot A_G\dot q^d - A_j\ddot q_j^d)$ 直接给出。

## 3. 完整数值算例：三种动力学同源对比

### 3.1 算例 A：3 kg 机身 + 1 kg 滑块两质量模型

设机身 $m_1=3\;\mathrm{kg}$、内部滑块 $m_2=1\;\mathrm{kg}$，$q=[x_b, s]^T$，绝对位置 $x_1=x_b$、$x_2=x_b+s$，故 $J_{v_1}=[1,0]$、$J_{v_2}=[1,1]$。同源导出 $M$ 与 $A_G$：

$$
\begin{aligned}
M &= 3\begin{bmatrix}1&0\\0&0\end{bmatrix} + 1\begin{bmatrix}1&1\\1&1\end{bmatrix} = \begin{bmatrix}4&1\\1&1\end{bmatrix} \\[4pt]
A_G &= 3\begin{bmatrix}1&0\end{bmatrix} + 1\begin{bmatrix}1&1\end{bmatrix} = \begin{bmatrix}4&1\end{bmatrix}
\end{aligned}
$$

施加外力 $F_{\mathrm{ext}}=10\;\mathrm{N}$ 与内驱动力 $\tau_s=4\;\mathrm{N}$：

- **全身动力学**：联立 $4a_b + a_s = 10$ 与 $a_b + a_s = 4$，解得 $a_b = 2,\; a_s = 2\;\mathrm{m/s^2}$。
- **全质心动力学（CMM）**：$\dot P = 4a_b + a_s = 10$；代入已知 $a_s = 2$ 反解 $a_b = (10 - 2)/4 = 2\;\mathrm{m/s^2}$。
- **锁定 SRBD**：忽略滑块相对加速，$a_{\mathrm{com}} = 10/4 = 2.5\;\mathrm{m/s^2}$（机身预测产生 $0.5\;\mathrm{m/s^2}$ 偏差）。
- **零外力腾空反冲**：若 $F_{\mathrm{ext}}=0$、$P=0$，滑块前移 $\dot s=2\;\mathrm{m/s}$，机身反冲速度 $\dot x_b = -A_b^{-1}A_j\dot s = -0.5\;\mathrm{m/s}$，总质心速度 $v_G = 0$ 严格守恒。

![两质量算例（3 kg 机身 + 1 kg 滑块）：三种动力学模型与腾空反冲对比](../../assets/figures/cmm_two_mass_comparison.svg)

### 3.2 算例 B：带转动惯量的平面浮动机身 + 摆臂

取机身 $m_0 = 4\;\mathrm{kg},\; I_0 = 0.8\;\mathrm{kg\cdot m^2}$，摆臂 $m_1 = 1\;\mathrm{kg},\; L_1 = 0.5\;\mathrm{m},\; l_{c1} = 0.25\;\mathrm{m},\; I_1 = m_1 L_1^2/12$，广义坐标 $q = [x_b, y_b, \theta, q_1]^T = [0.1, 0.2, 0.3, -0.5]^T$。总质心位置为 $p_G = [0.149003, 0.190067, 0]^T\;\mathrm{m}$，算得质心动量矩阵（$[P_x, P_y, L_{G,z}]^T$）：

$$
A_G = \begin{bmatrix} 5.0 & 0 & 0.049667 & 0.049667 \\ 0 & 5.0 & 0.245017 & 0.245017 \\ 0 & 0 & 0.870833 & 0.070833 \end{bmatrix}
$$

其与 $T_{b\to G} M_{1:3,:}$ 的最大元素差值为 $2.78\times 10^{-17}$；锁死摆臂关节后，锁定空间惯量 $I_G = \operatorname{diag}(5.0,\; 5.0,\; 0.870833)$ 平动与转动严格解耦。当摆臂以 $\dot q_1 = 2\;\mathrm{rad/s}$ 甩动时，零动量机身反冲速度为 $\dot q_b = -A_b^{-1}A_j\dot q_1 = [-0.018251,\; -0.090035,\; -0.162679]^T$，总动量 $\|A_G \dot q\| = 5.55\times 10^{-17}$。

## 4. 验证覆盖与三模型选型总表

仓库脚本 `code/dynamics/test_rigid_body_dynamics.py` 已核验两质量模型三种动力学的全部数值结果以及 $A_G = T_{b\to G} M_{1:6,:}$ 等价性与机身任务反解。三类动力学模型的工程选型对照如下：

| 比较维度 | 单刚体 SRBD | 质心动力学 CMM | 浮动基座全身动力学 |
|---|---|---|---|
| **典型层级与频率** | Convex MPC（50–500 Hz） | NMPC / OCS2（50–100 Hz） | WBC-QP / HQP（500–1000 Hz） |
| **核心矩阵** | 锁定惯量 $I_W$（$3\times 3$） | 质心动量矩阵 $A_G$（$6\times 18$） | 质量矩阵 $M$（$18\times 18$） |
| **腿部相对运动** | 忽略 | 保留动量贡献 | 完整保留 |
| **关节驱动力矩** | 不直接描述 | 未显式描述，由 WBC 补齐 | 显式约束并解析反解 $\tau$ |

## 5. 易混概念与工程红线

!!! warning "高频错误排查清单"
    1. **忘记将归一化动量 $h_{\mathrm{com}}$ 乘回总质量 $m$**：<span class="ekf-key">送入反解公式前必须还原 $h_G^d = m h_{\mathrm{com}}^d$</span>，否则机身速度参考整体差一个质量倍数。
    2. **混用期望态与实测态**：构造 $\ddot q_b^d$ 任务参考用期望态 $(q^d, \dot q^d)$，但 WBC 硬动力学约束 $M\ddot q + h = S^T\tau + J_c^T F_c$ 必须用实测态 $(q, \dot q)$。
    3. **混淆偏置力 $h(q,\dot q)$ 与质心动量 $h_G$**：前者为广义力量纲（$\mathrm{N},\; \mathrm{N\cdot m}$），后者为动量量纲（$\mathrm{kg\cdot m/s},\; \mathrm{kg\cdot m^2/s}$）。
    4. **混淆机身角速度与平均质心角速度**：只有当所有关节锁定（$\dot q_j = 0$）时平均角速度 $\omega_G$ 才等于机身角速度 $\omega_b$；大幅摆腿时两者差异显著。

## 6. 自测题

1. 在无外力与外力矩的空中环境下，为什么足式机器人靠高速摆动四肢仍能改变机身朝向？
2. CMM 已包含全部连杆质量和惯量，为什么 NMPC + WBC 架构里仍需要下层 WBC 来算关节力矩？
3. 推导 $\dot h_G$ 时，为什么内力和内力矩以及重力矩全部自动消失了？
4. 为什么在总质心坐标系下表达的锁定空间惯量 $I_G(q)$ 一定是平动–转动块对角解耦矩阵？

??? info "自测参考解析（点击展开核对）"
    - **第 1 题**：空中零外力矩时角动量 $L_G = A_{b,\omega}\dot q_b + A_{j,\omega}\dot q_j$ 守恒；摆腿产生腿部角动量时，机身必须产生等大反向角动量 $\dot q_b = -A_b^{-1}A_j\dot q_j$ 来保持总角动量不变。
    - **第 2 题**：CMM 在求和过程中刻意消去了 12 个电机内力矩 $\tau$，无法回答单关节力矩分配与限幅问题；下层 WBC 必须用全身动力学下 12 行反解出可执行电机力矩。
    - **第 3 题**：相邻连杆的关节内力与内力矩按牛顿第三定律成对抵消；重力对总质心的合力矩为 $(\sum m_i(p_i-p_G))\times g = 0$。
    - **第 4 题**：$I_G$ 的非对角块是整机相对参考点的一阶质量矩 $m[c]_\times$；当参考点恰好取为整机总质心 $p_G$ 时，相对质心偏移 $c = \frac{1}{m}\sum m_i(p_i - p_G) = 0$，故非对角耦合块恒为零。
