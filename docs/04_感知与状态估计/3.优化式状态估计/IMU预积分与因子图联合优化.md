# IMU 预积分与因子图联合优化

!!! abstract "本章定位"
    - **主线任务**：承接滤波式估计无法回溯修改历史轨迹的局限，讲透如何用局部系 IMU 预积分消除优化迭代中的重积分瓶颈，再借助因子图的块稀疏正规方程实现毫秒级多帧联合平差。
    - **关键对象**：局部系预积分增量 $(\Delta R_{ij}, \Delta v_{ij}, \Delta p_{ij})$、五块零偏雅可比、15 维预积分残差与协方差 $\Sigma_{ij}$、因子图块稀疏正规方程 $H\Delta X = b$。
    - **前置与下游**：前置 [滤波式状态估计算法对比与工程选型](../1.滤波式状态估计/滤波式状态估计算法对比与工程选型.md)、[SO(3)/SE(3) 与李代数扰动](../../01_数学基础/3.空间数学与李群李代数/SO3与SE3李代数扰动.md)、[高斯牛顿与 LM 方法](../../03_数值优化与求解器/1.无约束优化与非线性最小二乘/高斯牛顿与LM方法.md)；下游承接 [滑动窗口与边缘化（Schur 补）](滑动窗口与边缘化Schur补.md)。

| 章节里程碑 | 对应小节 | 上一步留下的痛点 | 本节要拿下的核心武器 |
|---|---|---|---|
| **1. 认清重积分瓶颈** | **§1** | 多帧优化每迭代一次都刷新起点 $R_i, v_i$，普通世界系积分被迫重跑上百帧 IMU | 局部参考系 $B_i$ 预积分思想与全章四步架构 |
| **2. 推导预积分与零偏补偿** | **§2** | 起点解耦后零偏仍在积分号内，且需要给优化器交付带权重的标准因子 | 左乘 $R_i^T$ 解耦 + 零偏一阶雅可比 + 15 维残差与 $\Sigma_{ij}$ |
| **3. 建立因子图稀疏求解** | **§3** | 多传感器联合优化变量高达上万维，稠密求逆 $O(N^3)$ 无法实时 | 二分图拓扑 + MAP 块稀疏正规方程 $H\Delta X = b$ |
| **4. 三节点平差手算验真** | **§4** | 抽象公式看不出优化法如何把末端误差平滑回传给历史帧 | 1D 三节点弹簧链手算（$x_1^*=17/15, x_2^*=34/15$） |

## 1. 多帧优化为什么必须引入 IMU 预积分

从单帧滤波跨入多帧联合优化，工程师遇到的第一道拦路虎并不是收敛慢，而是**普通世界系 IMU 积分会直接拖垮实时性**。

在 VIO、LIO-SAM 或滑动窗口平差中，后端待求状态向量同时包含多个历史关键帧的位姿与速度 $X = \{T_0, v_0, T_1, v_1, \dots, T_N, v_N\}$。高斯–牛顿或 LM 求解器每执行一次线性化迭代，都会刷新所有关键帧的姿态 $R_i$ 与速度 $v_i$。

如果直接把世界坐标系下的常规递推积分写成第 $i \to j$ 帧的运动约束：

$$
v_j = v_i + \sum_{k=i}^{j-1}\left(R_k \hat a_k + g^w\right)\Delta t_k
$$

由于积分每一步内部的瞬时姿态 $R_k = R_i \prod \operatorname{Exp}(\hat\omega \Delta t)$ 都显式乘着起点姿态 $R_i$，一旦优化器微调了 $R_i$，**$t_i$ 到 $t_j$ 之间上百帧高频 IMU 原始采样都必须全部从头重积**。几十个关键帧、十几轮迭代叠在一起，计算开销瞬间不可接受。

| 对比维度 | 普通世界系 IMU 积分 | IMU 预积分（Preintegration） |
|---|---|---|
| **积分参考系** | 世界坐标系 $W$ | 第 $i$ 帧的起始关键帧机体系 $B_i$ |
| **起点位姿/速度更新时** | 必须重跑全部中间高频积分步骤 | **无需重积，直接复用预积分相对增量** |
| **状态变化传播方式** | 积分核与全局初值高度耦合 | 仅重算因子残差对 $(R_i, v_i, p_i)$ 的解析雅可比 |
| **零偏（$b_a, b_g$）微调时** | 必须触发全量重积分 | 一阶零偏雅可比线性补偿，超阈值再重积 |

围绕“解决重积分瓶颈并完成多帧稀疏平差”这一主线，全章按四步层层推进：

```mermaid
flowchart TD
    A["痛点：优化器每迭代一次都刷新起点 R_i, v_i<br/>普通世界系积分被迫重跑上百帧高频 IMU"] --> B["核心 1：左乘 R_iᵀ 局部投影 (§2.1)<br/>把起点全局状态与重力彻底剥离出积分号"]
    B --> C["核心 2：离散递推与零偏一阶雅可比 (§2.2)<br/>解决零偏仍在积分号内的微调免重积问题"]
    C --> D["核心 3：15 维残差与噪声协方差传播 (§2.3)<br/>把预积分量封装为带信息权重 W = Σ⁻¹ 的标准因子"]
    D --> E["核心 4：因子图块稀疏正规方程与联合平差 (§3–§4)<br/>局部连接保持 H 块稀疏，毫秒级回溯平摊历史误差"]
```

## 2. IMU 预积分推导：解耦起点、补偿零偏与封装因子

本节分三步完整走通 IMU 预积分的数学构造：先剥离起点全局状态（§2.1），再解决零偏微调免重积（§2.2），最后组装可接入优化器的 15 维残差与协方差（§2.3）。

### 2.1 左乘起始姿态转置：把全局状态剥离出积分号

既然问题根源在于起点姿态 $R_i$ 混进了积分号内部，破解思路就很直接：把任意时刻的全局姿态拆成起点与相对旋转的乘积 $R_t = R_i \Delta R_{it}$，再在等式两端左乘 $R_i^T$，把全局状态彻底搬出积分号。

在相邻关键帧 $i$（时刻 $t_i$）与 $j$（时刻 $t_j$）之间，记总时长 $\Delta t_{ij} = t_j - t_i$。忽略地球自转，设扣除零偏后的角速度与比力为 $\hat\omega_t = \omega_{m,t} - b_{g,i}$、$\hat a_t = a_{m,t} - b_{a,i}$（短区间 $[t_i, t_j]$ 内零偏近似常值）。

世界系下连续时间刚体运动学积分为：

$$
\begin{aligned}
R_j &= R_i \prod_{t \in [t_i, t_j)} \operatorname{Exp}\left(\hat\omega_t\,dt\right) \\
v_j &= v_i + \int_{t_i}^{t_j} \left(R_t \hat a_t + g^w\right) dt \\
p_j &= p_i + \int_{t_i}^{t_j} v_t\,dt
\end{aligned}
$$

第一步，先把常值重力项 $g^w$ 移出速度积分，再把中间时刻瞬时速度 $v_t = v_i + g^w(t - t_i) + \int_{t_i}^t R_\tau \hat a_\tau\,d\tau$ 代入位置积分并分项积出：

$$
\begin{aligned}
v_j &= v_i + g^w \Delta t_{ij} + \int_{t_i}^{t_j} R_t \hat a_t\,dt \\
p_j &= p_i + v_i \Delta t_{ij} + \frac{1}{2}g^w \Delta t_{ij}^2 + \int_{t_i}^{t_j}\!\!\int_{t_i}^t R_\tau \hat a_\tau\,d\tau\,dt
\end{aligned}
$$

第二步是整个预积分最核心的代数动作：把积分号内部任意时刻的全局姿态拆成起点姿态与相对旋转的乘积，即 **$R_t = R_i (R_i^T R_t) \triangleq R_i\,\Delta R_{it}$**。由于 $R_i$ 不随积分变量 $t$ 或 $\tau$ 变化，直接提出积分号外，再在等式两端同时**左乘 $R_i^T$**：

$$
\begin{aligned}
R_i^T R_j &= \Delta R_{ij} \\
R_i^T \left(v_j - v_i - g^w \Delta t_{ij}\right) &= \int_{t_i}^{t_j} \Delta R_{it} \left(a_{m,t} - b_{a,i}\right) dt \triangleq \Delta v_{ij} \\
R_i^T \left(p_j - p_i - v_i \Delta t_{ij} - \frac{1}{2}g^w \Delta t_{ij}^2\right) &= \int_{t_i}^{t_j}\!\!\int_{t_i}^t \Delta R_{i\tau} \left(a_{m,\tau} - b_{a,i}\right) d\tau\,dt \triangleq \Delta p_{ij}
\end{aligned}
$$

由此获得**仅依赖区间内局部 IMU 测量、与起点全局位姿/速度 $(R_i, v_i, p_i)$ 严格无关**的三大预积分观测量：

$$
\boxed{\begin{aligned}
\Delta R_{ij} &\triangleq R_i^T R_j \\
\Delta v_{ij} &\triangleq R_i^T\left(v_j - v_i - g^w \Delta t_{ij}\right) \\
\Delta p_{ij} &\triangleq R_i^T\left(p_j - p_i - v_i \Delta t_{ij} - \frac{1}{2}g^w \Delta t_{ij}^2\right)
\end{aligned}}
$$

等式两边左乘 $R_i$ 并移项，即得因子图中由第 $i$ 帧预测第 $j$ 帧的运动约束方程：

$$
\begin{aligned}
R_j &\approx R_i \Delta R_{ij} \\
v_j &\approx v_i + g^w \Delta t_{ij} + R_i \Delta v_{ij} \\
p_j &\approx p_i + v_i \Delta t_{ij} + \frac{1}{2}g^w \Delta t_{ij}^2 + R_i \Delta p_{ij}
\end{aligned}
$$

![为何需要 IMU 预积分：世界系重积瓶颈 vs 局部系 Bi 解耦](../../assets/figures/preint_world_vs_local_frame.svg)

!!! warning "关键辨析：预积分位移增量不是两帧坐标差"
    $\Delta p_{ij} \neq p_j - p_i$。即便起始姿态恰好为单位阵 $R_i = I_3$，$\Delta p_{ij}$ 也已经扣除了初速度引起的惯性位移 $v_i \Delta t_{ij}$ 与重力自由落体位移 $\frac{1}{2}g^w\Delta t_{ij}^2$，并且整个向量投影在关键帧 $i$ 的局部机体系 $B_i$ 内表达。

### 2.2 离散步进递推与一阶零偏雅可比补偿

起点位姿与速度已经成功移出积分号，但还有一个变量躲在积分核内部——IMU 零偏 $(b_{a,i}, b_{g,i})$。为了在优化器微调零偏时也避免重跑几百帧高频积分，我们需要在离散递推的同时维护零偏一阶雅可比。

在 $200\text{--}500\,\mathrm{Hz}$ 离散采样下（步长 $\Delta t_k$），预积分从关键帧 $i$ 初始化为 $(\Delta R = I_3,\; \Delta v = 0,\; \Delta p = 0)$，每到一帧去零偏测量 $(\hat a_k, \hat\omega_k)$ 按步进递推：

$$
\begin{aligned}
\Delta p &\leftarrow \Delta p + \Delta v\,\Delta t_k + \frac{1}{2}\Delta R\,\hat a_k\,\Delta t_k^2 \\
\Delta v &\leftarrow \Delta v + \Delta R\,\hat a_k\,\Delta t_k \\
\Delta R &\leftarrow \Delta R \operatorname{Exp}\left(\hat\omega_k\,\Delta t_k\right)
\end{aligned}
$$

注意上式仍依赖积分开始时锁定的零偏基准 $(\bar b_{a,i}, \bar b_{g,i})$。当后端优化将零偏微调了增量 $(\delta b_{a,i}, \delta b_{g,i})$ 时，不必重跑几百帧积分，而是**利用预积分量对零偏的一阶雅可比矩阵直接执行切空间线性补偿**：

$$
\begin{aligned}
\Delta R_{ij}(b_{g,i}) &\approx \Delta\bar R_{ij}\,\operatorname{Exp}\left(J_{\Delta R}^{b_g}\,\delta b_{g,i}\right) \\
\Delta v_{ij}(b_{a,i}, b_{g,i}) &\approx \Delta\bar v_{ij} + J_{\Delta v}^{b_a}\,\delta b_{a,i} + J_{\Delta v}^{b_g}\,\delta b_{g,i} \\
\Delta p_{ij}(b_{a,i}, b_{g,i}) &\approx \Delta\bar p_{ij} + J_{\Delta p}^{b_a}\,\delta b_{a,i} + J_{\Delta p}^{b_g}\,\delta b_{g,i}
\end{aligned}
$$

其中旋转零偏项由 $SO(3)$ 一阶 BCH 伴随关系导出：$\Delta R_{k+1}(\bar b_g+\delta b_g) \approx \Delta R_k\operatorname{Exp}(J_{\Delta R,k}^{b_g}\delta b_g)\operatorname{Exp}((\hat\omega_k-\delta b_g)\Delta t_k) \approx \Delta R_{k+1}\operatorname{Exp}\bigl((\Delta R_{\text{step}}^T J_{\Delta R,k}^{b_g} - J_r\Delta t_k)\delta b_g\bigr)$。由此五块零偏雅可比在预积分递推时同步伴随更新（记 $\Delta R_{\text{step}} = \operatorname{Exp}(\hat\omega_k \Delta t_k)$、$J_r = J_r(\hat\omega_k\Delta t_k)$ 为 $SO(3)$ 右雅可比）：

$$
\begin{aligned}
J_{\Delta p, k+1}^{b_a} &= J_{\Delta p, k}^{b_a} + J_{\Delta v, k}^{b_a}\Delta t_k - \tfrac12 \Delta R_k \Delta t_k^2 \\
J_{\Delta p, k+1}^{b_g} &= J_{\Delta p, k}^{b_g} + J_{\Delta v, k}^{b_g}\Delta t_k - \tfrac12 \Delta R_k [\hat a_k]_\times J_{\Delta R, k}^{b_g}\Delta t_k^2 \\
J_{\Delta v, k+1}^{b_a} &= J_{\Delta v, k}^{b_a} - \Delta R_k \Delta t_k \\
J_{\Delta v, k+1}^{b_g} &= J_{\Delta v, k}^{b_g} - \Delta R_k [\hat a_k]_\times J_{\Delta R, k}^{b_g}\Delta t_k \\
J_{\Delta R, k+1}^{b_g} &= \Delta R_{\text{step}}^T\, J_{\Delta R, k}^{b_g} - J_r(\hat\omega_k\Delta t_k)\,\Delta t_k
\end{aligned}
$$

**工程切换规则**：只要零偏累计变化量较小，就用上式一阶线性补偿；仅当 $\|\delta b_g\|$ 或 $\|\delta b_a\|$ 超过预设阈值（一阶泰勒截断误差不可忽略）时，才触发一次基于新零偏的全量重积分。

### 2.3 15 维预积分因子残差与噪声协方差传播

算完相对增量和零偏雅可比后，最后一步是把它们打包成后端优化器能直接消费的标准接口——**15 维残差向量**与对应的 **$15\times 15$ 噪声协方差（信息权重）**。

在“预测 − 测量”与右扰动约定下，取相邻关键帧状态节点为 $(R_i, v_i, p_i, b_{a,i}, b_{g,i})$ 与 $(R_j, v_j, p_j, b_{a,j}, b_{g,j})$，经零偏一阶补偿后的预积分测量记为 $(\Delta\tilde R_{ij}, \Delta\tilde v_{ij}, \Delta\tilde p_{ij})$，则 **15 维预积分因子残差** $r_{\mathcal B}(x_i, x_j) \in \mathbb{R}^{15}$ 定义为：

$$
\boxed{\begin{aligned}
r_{\Delta R} &= \operatorname{Log}\!\left(\Delta\tilde R_{ij}^T R_i^T R_j\right)^\vee \\
r_{\Delta v} &= R_i^T\left(v_j - v_i - g^w \Delta t_{ij}\right) - \Delta\tilde v_{ij} \\
r_{\Delta p} &= R_i^T\left(p_j - p_i - v_i \Delta t_{ij} - \tfrac12 g^w \Delta t_{ij}^2\right) - \Delta\tilde p_{ij} \\
r_{b_a} &= b_{a,j} - b_{a,i},\qquad
r_{b_g} = b_{g,j} - b_{g,i}
\end{aligned}}
$$

光有残差还不够——优化器必须知道这条 IMU 因子“有多可信”，即信息权重矩阵 $W_{\mathcal B} = \Sigma_{ij}^{-1}$。为此，在离散预积分步进的同时，定义 15 维局部误差向量 $\delta\eta_k = [\delta\theta_k^T, \delta v_k^T, \delta p_k^T, \delta b_{a,k}^T, \delta b_{g,k}^T]^T$ 与 12 维 IMU 噪声向量 $n_k = [n_{a,k}^T, n_{g,k}^T, n_{ba,k}^T, n_{bg,k}^T]^T$（包含比力/陀螺白噪声及零偏随机游走，离散协方差阵为 $Q_n$）。利用一阶线性误差传递 $\delta\eta_{k+1} = A_k \delta\eta_k + B_k n_k$，从初始零协方差 $\Sigma_0 = 0$ 逐帧递推：

$$
\Sigma_{k+1} = A_k \Sigma_k A_k^T + B_k Q_n B_k^T
$$

其中状态传递阵 $A_k$ 与噪声注入阵 $B_k$ 为：

$$
A_k = \begin{bmatrix}
\Delta R_{\text{step}}^T & 0 & 0 & 0 & -J_r \Delta t_k \\
-\Delta R_k [\hat a_k]_\times \Delta t_k & I_3 & 0 & -\Delta R_k \Delta t_k & 0 \\
-\tfrac12 \Delta R_k [\hat a_k]_\times \Delta t_k^2 & I_3 \Delta t_k & I_3 & -\tfrac12 \Delta R_k \Delta t_k^2 & 0 \\
0 & 0 & 0 & I_3 & 0 \\
0 & 0 & 0 & 0 & I_3
\end{bmatrix}
$$

$$
B_k = \begin{bmatrix}
0 & -J_r \Delta t_k & 0 & 0 \\
-\Delta R_k \Delta t_k & 0 & 0 & 0 \\
-\tfrac12 \Delta R_k \Delta t_k^2 & 0 & 0 & 0 \\
0 & 0 & I_3 \Delta t_k & 0 \\
0 & 0 & 0 & I_3 \Delta t_k
\end{bmatrix}
$$

区间结束时得到的 $\Sigma_{ij} = \Sigma_N$ 对称正定，取其逆 $W_{\mathcal B} = \Sigma_{ij}^{-1}$ 即可赋予该条预积分因子严格的物理信息权重。

!!! tip "本节重点：预积分模块向后端交付的三件套"
    每两帧关键帧之间，前端 IMU 预积分器只需跑一遍高频循环，就能向后端因子图交付三件完整资产：**相对增量 $(\Delta R_{ij}, \Delta v_{ij}, \Delta p_{ij})$、五块零偏雅可比、以及 15×15 噪声协方差 $\Sigma_{ij}$**。此后无论后端迭代多少次，都无需再碰原始 IMU 数据流。

## 3. 因子图建模与块稀疏正规方程

拿到独立的 IMU 预积分因子后，下一步就是把它与先验因子、视觉/激光里程计因子以及回环因子装进同一个优化框架，看清因子图如何把多传感器融合写成 $H\Delta X = b$，以及为什么维度上万的 SLAM/VIO 依然能毫秒级求解。

### 3.1 因子图的二分图拓扑：变量与约束分离

**因子图（Factor Graph）** 是将联合概率分布因式分解表达的**二分图模型**，由两类节点交替连接：
- **变量节点（Variables）**：待估状态块 $X = \{x_0, x_1, \dots, x_N\}$（关键帧位姿、速度、IMU 零偏、外参等）。
- **因子节点（Factors）**：来自不同物理传感器的约束函数 $f_k(X_k)$（一元先验因子、二元 IMU 预积分/里程计因子、三元视觉重投影因子、跨时刻回环因子），每个因子仅连接与该次观测直接相关的极少数变量节点，并显式携带残差函数与信息权重 $W_k = \Sigma_k^{-1}$。

```mermaid
flowchart TD
    F0["一元先验因子 f_prior"] --> X0(("x0"))
    X0 --> F1["二元预积分因子 f_01"]
    F1 --> X1(("x1"))
    X1 --> F2["二元预积分因子 f_12"]
    F2 --> X2(("x2"))
    F_map["地图 / GNSS 观测因子"] --> X2
    F_loop["跨时刻回环因子 f_loop"] -.-> X0
    F_loop -.-> X2
```

### 3.2 从最大后验（MAP）到块稀疏正规方程

在各传感器噪声独立且局部高斯的假设下，最大后验估计（MAP）严格等价于最小化所有因子的马氏距离加权平方残差之和：

$$
\min_X \; F(X) = \frac{1}{2}\sum_k r_k(X_k)^T W_k\, r_k(X_k), \qquad
W_k = \Sigma_k^{-1}
$$

在当前迭代点将每条局部残差围绕流形切空间一阶线性化 $r_k(X \boxplus \Delta X) \approx r_k + J_k \Delta X$，令梯度为零即组装出全局正规方程：

$$
H = \sum_k J_k^T W_k J_k, \qquad
b = -\sum_k J_k^T W_k r_k, \qquad
\boxed{H \Delta X = b}
$$

**毫秒级求解的真正根源**：每条预积分或视觉重投影因子 $r_k$ 只关联极少数变量（通常仅 1–2 个关键帧外加 1 个路标），因此其行雅可比 $J_k$ 绝大部分列块都是零。**叠加而成的全局 Hessian 矩阵 $H$ 必然高度块稀疏（以主对角与相邻次对角带状为主，仅在回环或共视枢纽处出现远距非零块）**，借助稀疏 Cholesky / QR 分解或 Schur 消元即可绕过零块，避免稠密求逆 $O(N^3)$ 的复杂度爆炸。

![因子图局部连接拓扑与块稀疏正规矩阵 H 的一一对应](../../assets/figures/preint_factor_graph_sparse_h.svg)

!!! info "三层架构边界：因子图、高斯–牛顿与 iSAM2 各干什么"
    1. **因子图（Factor Graph）** 是**概率建模语言**——刻画“哪些状态变量之间存在哪些传感约束”。
    2. **高斯–牛顿 / LM（GTSAM / Ceres 底层核）** 是**数值求解引擎**——负责求解线性化后的正规方程 $H\Delta X = b$。
    3. **iSAM2（Incremental Smoothing and Mapping）** 是**增量更新架构**——借助贝叶斯树（Bayes Tree）只重分解受新因子或回环影响的局部稀疏分支，而不是每来一帧就把全图从头重算一遍。

## 4. 手算算例：三节点一维因子图联合平差

抛开三维李群细节，下面用 3 个标量位置节点亲手解一遍 $HX = b$，直观看到**优化式估计如何把末端观测冲突平滑分摊到历史关键帧**。

设 3 个一维位置状态 $[x_0, x_1, x_2]$ 满足以下四条约束：
- 锚定起点：$x_0 = 0$（固定基准，消除全局平移自由度）。
- 里程计边 $0 \to 1$：$z_{01} = 1.0\,\mathrm{m}$，权重 $W_{01} = 1$，残差 $r_{01} = x_1 - 1.0$。
- 里程计边 $1 \to 2$：$z_{12} = 1.0\,\mathrm{m}$，权重 $W_{12} = 1$，残差 $r_{12} = x_2 - x_1 - 1.0$。
- 全局地图匹配边观测 $x_2$：$z_{\mathrm{map}} = 2.4\,\mathrm{m}$，权重 $W_{\mathrm{map}} = 1$，残差 $r_{\mathrm{map}} = x_2 - 2.4$。

第一步，写出自由变量 $X = [x_1,\, x_2]^T$ 的总二次代价函数：

$$
F(x_1, x_2) = \frac{1}{2}(x_1 - 1.0)^2 + \frac{1}{2}(x_2 - x_1 - 1.0)^2 + \frac{1}{2}(x_2 - 2.4)^2
$$

第二步，对 $x_1, x_2$ 分别求偏导并置零，组装出线性正规方程 $H X = b$：

$$
\begin{aligned}
\frac{\partial F}{\partial x_1} &= (x_1 - 1.0) - (x_2 - x_1 - 1.0) = 2x_1 - x_2 = 0 \\
\frac{\partial F}{\partial x_2} &= (x_2 - x_1 - 1.0) + (x_2 - 2.4) = -x_1 + 2x_2 - 3.4 = 0
\end{aligned}
\implies
\begin{bmatrix} 2 & -1 \\ -1 & 2 \end{bmatrix}\begin{bmatrix} x_1 \\ x_2 \end{bmatrix} = \begin{bmatrix} 0 \\ 3.4 \end{bmatrix}
$$

第三步，消元求解（由第一行得 $x_2 = 2x_1$，代入第二行得 $3x_1 = 3.4 = \frac{17}{5}$）：

$$
\boxed{
\begin{aligned}
x_1^* &= \frac{17}{15} \approx 1.133333\,\mathrm{m}, \\
x_2^* &= \frac{34}{15} \approx 2.266667\,\mathrm{m}
\end{aligned}
}
$$

**力学与估计机制解读**：两段里程计开环累加给出 $x_2 = 2.0\,\mathrm{m}$，与地图观测 $2.4\,\mathrm{m}$ 存在 $+0.4\,\mathrm{m}$ 冲突。各单位权重因子对应等效刚度为 $1$ 的弹性约束：两段串联里程计等效刚度为 $1/2$，与刚度为 $1$ 的地图观测共同分担冲突——末端 $x_2$ 承担总冲突的 $2/3$（移至 $2.266667\,\mathrm{m}$），而**历史节点 $x_1$ 也同步获得平滑修正（从 $1.0\,\mathrm{m}$ 移至 $1.133333\,\mathrm{m}$）**，两段相对位移各分摊 $+0.133333\,\mathrm{m}$。这从根本上消除了单步滤波“只改末尾一帧导致历史轨迹末帧折断”的结构缺陷。

![三节点一维弹簧链联合平差：冲突如何从末端回传修正历史帧](../../assets/figures/preint_1d_spring_closure.svg)

**向下一篇过渡**：多帧联合平差虽然把历史误差平滑消除了，但如果机器人连续运行一小时、关键帧涨到上万帧，把所有历史帧一直留在 $H\Delta X = b$ 里求解仍会拖垮实时性。下一篇 [滑动窗口与边缘化（Schur 补）](滑动窗口与边缘化Schur补.md) 将解决如何在有界算力下无损压缩移出窗口的老帧。

## 5. 易混概念与工程红线

| 常见误区 / 模糊认知 | 准确机理与工程红线 |
|---|---|
| 认为预积分位移 $\Delta p_{ij}$ 就是两帧世界坐标差 $p_j - p_i$ | **概念错误**。$\Delta p_{ij}$ 已扣除初速度惯性位移 $v_i\Delta t_{ij}$ 与重力位移 $\tfrac12 g^w\Delta t_{ij}^2$，且投影在起点局部系 $B_i$ 内 |
| 认为只要做了预积分，零偏变动多大都不用重积分 | **精度红线**。一阶零偏雅可比仅在小幅漂移下有效；一旦 $\|\delta b_g\|$ 或 $\|\delta b_a\|$ 超出阈值，必须触发一次全量重积分 |
| 认为矩阵 $H$ 是稀疏的，就可以无限保留所有历史关键帧 | **实时性红线**。关键帧无限增长终将拖垮内存与耗时，必须配合滑动窗口与 Schur 补边缘化锁死活跃规模 |
| 把因子图、高斯–牛顿与 iSAM2 混为一谈 | 因子图是**概率建模语言**，高斯–牛顿/LM 是**线性化求解核**，iSAM2 是基于贝叶斯树的**增量更新架构** |
| 盲目消元连接大量关键帧的中心枢纽节点 | **算力红线**。会引发剧烈 Fill-in 使稀疏 $H$ 稠密化，导致复杂度退化为 $O(N^3)$ |

## 6. 自测题

1. 在式 $\Delta p_{ij} \triangleq R_i^T(p_j - p_i - v_i\Delta t_{ij} - \frac{1}{2}g^w\Delta t_{ij}^2)$ 中，为什么优化迭代改变 $v_i$ 时不需要重积 IMU 原始数据，而 $b_{a,i}$ 或 $b_{g,i}$ 发生大幅变化时却必须触发重积分？
2. 对比同样一维的 $x_2$ 地图纠偏，为什么单纯跑一步 KF 后历史帧 $x_1$ 仍停留在 $1.0\,\mathrm{m}$ 原地不动，而因子图却把 $x_1$ 平滑修成了 $1.1333\,\mathrm{m}$？
3. 在 3D SLAM 中，为什么 $H$ 矩阵维度上万仍能毫秒级求解？什么操作一旦泛滥会彻底破坏这种稀疏性？

??? info "自测参考解析（点击展开核对）"
    - **第 1 题**：通过左乘 $R_i^T$，起点姿态 $R_i$ 与初速度 $v_i$ 已被彻底剥离到积分号外部，改变 $v_i$ 只影响残差计算而不改变积分核；而零偏 $b_{a,i}, b_{g,i}$ 直接参与积分内部每一步比力与旋转递推，小幅变化可用一阶雅可比补偿，大幅变化时泰勒截断误差过大，必须全量重积。
    - **第 2 题**：单步 KF 在推进到 $t_2$ 时已将历史状态 $x_1$ 边缘化丢弃，只保留当前帧 $x_2$，因此新观测只能修正 $x_2$（除非额外执行 RTS 后向平滑）；因子图将 $x_1, x_2$ 共同留在活跃状态向量中，所有相连因子联合分摊闭合冲突。
    - **第 3 题**：每条因子仅连接极少数相邻关键帧或共视路标，使 $H$ 保持高度块稀疏，稀疏 Cholesky/QR 分解可跳过大量零块；若盲目消元高连接度的中心枢纽节点（产生大面积 Fill-in）或保留过密全局互连边，则会使 $H$ 稠密化，复杂度退化为 $O(N^3)$。
