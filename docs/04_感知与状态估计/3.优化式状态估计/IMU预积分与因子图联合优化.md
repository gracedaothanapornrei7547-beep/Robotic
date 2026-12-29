# IMU 预积分与因子图联合优化

!!! abstract "本章定位"
    - **核心问题**：如何在不因优化迭代微调历史位姿而反复重算上百拍高频 IMU 积分的前提下，将惯性测量精确封装成可复用的相对运动因子，并与其他传感器约束一起实现毫秒级稀疏联合平差？
    - **输入 / 输出**：关键帧间 $200\text{--}500\,\mathrm{Hz}$ IMU 原始比力/角速度序列与初始零偏基准 $\to$ 15 维预积分因子残差、零偏一阶雅可比、信息权重 $W_{\mathcal B}$ 及多帧联合优化轨迹。
    - **前置依赖**：[SO(3) 与 SE(3) 李代数扰动](../../01_数学基础/3.空间数学与李群李代数/SO3与SE3李代数扰动.md)、[高斯牛顿与 LM 方法](../../03_数值优化与求解器/1.无约束优化与非线性最小二乘/高斯牛顿与LM方法.md)、[滤波式状态估计算法对比与工程选型](../1.滤波式状态估计/滤波式状态估计算法对比与工程选型.md)。
    - **后续与验证**：下游由 [滑动窗口与边缘化（Schur 补）](滑动窗口与边缘化Schur补.md) 限制窗口计算规模；数值验算见 `code/estimation/test_state_estimation.py`（`test_preintegration_and_factor_graph_1d` 与 `test_opt_preintegration_residual_and_schur_fillin_svd`）。

把状态估计从单步滤波器推进到多帧联合优化时，工程师遇到的第一堵性能高墙往往出乎意料：不是求解稀疏线性方程组太慢，而是**IMU 重积分把 CPU 拖垮了**。

如果把两个关键帧之间的惯性约束直接写在世界坐标系里，速度积分式 $v_j = v_i + \sum_{k=i}^{j-1}(R_k \hat a_k + g^w)\Delta t_k$ 中的每一拍姿态 $R_k = R_i \prod \operatorname{Exp}(\hat\omega \Delta t)$ 都显式乘着起点姿态 $R_i$。这意味着非线性优化器只要微调一次 $R_i$，两帧之间上百拍高频 IMU 采样就必须全量从头重算；窗口里几十个关键帧迭代十轮，计算量立刻爆炸。

破解这一瓶颈的数学动作优雅而简洁：==把积分参考系从不断变动的世界系搬进关键帧自身的起始机体系 $B_i$，再为仍在积分号里的零偏配上一阶切空间补偿雅可比==。全篇沿用本分目录统一约定（右扰动更新、残差取“预测 − 测量”），核心符号定义如下：

| 符号 | 维度 | 物理含义与单位 |
|---|---|---|
| $R_i, p_i, v_i$ | $3\times3$、$3\times1$、$3\times1$ | 关键帧 $i$ 的姿态（机体系到世界系）、位置（$\mathrm m$）、速度（$\mathrm{m/s}$），均在世界系 $W$ 表达 |
| $b_{a,i}, b_{g,i}$ | 各 $3\times1$ | 关键帧 $i$ 处的加速度计零偏（$\mathrm{m/s^2}$）与陀螺仪零偏（$\mathrm{rad/s}$） |
| $\bar b_{a,i}, \bar b_{g,i}$ | 各 $3\times1$ | 预积分计算时锁定的线性化零偏基准 |
| $\hat a_t, \hat\omega_t$ | 各 $3\times1$ | 扣除基准零偏后的测量值（$\hat\omega_t = \omega_{m,t} - b_{g,i},\; \hat a_t = a_{m,t} - b_{a,i}$） |
| $\Delta R_{ij}, \Delta v_{ij}, \Delta p_{ij}$ | $3\times3$、$3\times1$、$3\times1$ | 在起始机体系 $B_i$ 下表达的预积分相对增量 |
| $\Sigma_{ij}, W_{\mathcal B}$ | $15\times 15$ | 预积分因子噪声协方差与信息权重矩阵 $W_{\mathcal B} = \Sigma_{ij}^{-1}$ |

---

## 1. 世界系积分与局部预积分的架构分水岭

相比单步滤波将历史压缩进当前协方差，多帧联合优化将关键帧序列 $X = \{x_0, x_1, \dots, x_N\}$（每帧包含位姿、速度与双零偏）同时留在待求向量中。每当新的视觉、激光或回环观测抵达时，求解器都能回溯刷新所有关键帧状态。

![世界系重积分与局部系预积分对比](../../assets/figures/imu_preint_world_vs_local.svg)

*图 1　左：世界系积分将起点姿态耦合进积分号，优化迭代微调起点即触发全量重积；右：预积分投影至起始机体系 $B_i$ 后只积分一次，优化迭代仅在积分号外重算残差。*

如图 1 所示，预积分之所以能够做到“整段 IMU 只积分一次”，依赖两步正交解耦：首先左乘起点姿态逆阵 $R_i^T$ 将 $(R_i, v_i, p_i)$ 与重力项全部移出积分号（§2.1），随后对仍留在积分号内的传感器零偏构造一阶线性补偿雅可比（§2.2），最后配齐 15 维残差与不确定度权重送入因子图（§2.3–§3）。

---

## 2. IMU 预积分核心推导 {: .derivation-heading }

### 2.1 左乘起点姿态转置：剥离全局状态

声明建模前提：忽略地球自转科氏力；关键帧区间 $[t_i, t_j]$（跨度 $\Delta t_{ij} = t_j - t_i$）内传感器零偏近似常值 $b_{a,i}, b_{g,i}$；世界系重力加速度向量 $g^w$ 已知且 IMU 与关键帧时钟已对齐。在世界系下，刚体连续运动学方程为：

$$
\begin{aligned}
R_j &= R_i \prod_{t\in[t_i,t_j)} \operatorname{Exp}\left(\hat\omega_t\,dt\right),\\
v_j &= v_i + \int_{t_i}^{t_j} \left(R_t \hat a_t + g^w\right) dt,\\
p_j &= p_i + \int_{t_i}^{t_j} v_t\,dt.
\end{aligned}
$$

**步骤 1｜移出常值重力与初速度**：先将常向量 $g^w$ 移出速度积分；再将中间速度 $v_t = v_i + g^w(t - t_i) + \int_{t_i}^t R_\tau \hat a_\tau\,d\tau$ 代入位置积分并利用 $\int_{t_i}^{t_j}(t - t_i)\,dt = \tfrac{1}{2}\Delta t_{ij}^2$：

$$
\begin{aligned}
v_j &= v_i + g^w \Delta t_{ij} + \int_{t_i}^{t_j} R_t \hat a_t\,dt,\\
p_j &= p_i + v_i \Delta t_{ij} + \frac{1}{2} g^w \Delta t_{ij}^2 + \int_{t_i}^{t_j}\!\!\int_{t_i}^t R_\tau \hat a_\tau\,d\tau\,dt.
\end{aligned}
$$

**步骤 2｜左乘 $R_i^T$ 消去起点姿态**：将任意中间时刻姿态拆分为 $R_t = R_i (R_i^T R_t) \triangleq R_i \Delta R_{it}$。由于 $R_i$ 不随积分变量变化，可提出积分号外；随后三式两端同时左乘 $R_i^T$ 并利用 $R_i^T R_i = I_3$，即得仅依赖于区间局部惯性测量的三大预积分观测量：

$$
\boxed{\begin{aligned}
\Delta R_{ij} &\triangleq R_i^T R_j \\
&= \prod_{t\in[t_i,t_j)} \operatorname{Exp}\big(( \omega_{m,t} - b_{g,i})\,dt\big),\\
\Delta v_{ij} &\triangleq R_i^T\left(v_j - v_i - g^w \Delta t_{ij}\right) \\
&= \int_{t_i}^{t_j} \Delta R_{it}\left(a_{m,t}-b_{a,i}\right) dt,\\
\Delta p_{ij} &\triangleq R_i^T\left(p_j - p_i - v_i \Delta t_{ij} - \frac{1}{2} g^w \Delta t_{ij}^2\right) \\
&= \int_{t_i}^{t_j}\!\!\int_{t_i}^t \Delta R_{i\tau}\left(a_{m,\tau}-b_{a,i}\right) d\tau\,dt.
\end{aligned}} \tag{1}
$$

式 (1) 右端彻底消失了 $(R_i, v_i, p_i)$ 的踪影——这就是图 1 右侧“无论优化器如何调整起点位姿与速度，积分结果均可直接复用”的代数根源。

!!! warning "常见符号红线：预积分位移增量 Δp_ij 不是两帧位置差"
    即使 $R_i = I_3$，$\Delta p_{ij} \neq p_j - p_i$。预积分位移增量不仅投影在起始机体系 $B_i$ 下，而且已经扣除了初速度惯性位移 $v_i\Delta t_{ij}$ 与重力自由落体位移 $\frac{1}{2}g^w\Delta t_{ij}^2$。任何将其直接当作视觉平移或里程计位移对齐的做法都会产生严重偏差。

### 2.2 离散递推与一阶零偏雅可比补偿

虽然起点 $(R_i, v_i, p_i)$ 已被移出积分号，但零偏 $(b_{a,i}, b_{g,i})$ 依然留在式 (1) 内部。在离散采样间隔 $\Delta t_k$ 下，从 $(\Delta R_0 = I_3,\; \Delta v_0 = 0,\; \Delta p_0 = 0)$ 出发，采用显式欧拉离散化按“先位置、再速度、后旋转”的顺序同步推进：

$$
\begin{aligned}
\Delta p_{k+1} &= \Delta p_k + \Delta v_k\,\Delta t_k + \tfrac{1}{2}\Delta R_k\,\hat a_k\,\Delta t_k^2,\\
\Delta v_{k+1} &= \Delta v_k + \Delta R_k\,\hat a_k\,\Delta t_k,\\
\Delta R_{k+1} &= \Delta R_k \operatorname{Exp}\left(\hat\omega_k\,\Delta t_k\right).
\end{aligned}
$$

当后端优化将零偏估计从积分基准 $(\bar b_{a,i}, \bar b_{g,i})$ 微调至 $\bar b + \delta b$ 时，利用预积分量对零偏的一阶雅可比在切空间执行线性补偿（图 2）：

$$
\boxed{\begin{aligned}
\Delta R_{ij}(b_{g,i}) &\approx \Delta\bar R_{ij}\,\operatorname{Exp}\left(J_{\Delta R}^{b_g}\,\delta b_{g,i}\right),\\
\Delta v_{ij} &\approx \Delta\bar v_{ij} + J_{\Delta v}^{b_a}\,\delta b_{a,i} + J_{\Delta v}^{b_g}\,\delta b_{g,i},\\
\Delta p_{ij} &\approx \Delta\bar p_{ij} + J_{\Delta p}^{b_a}\,\delta b_{a,i} + J_{\Delta p}^{b_g}\,\delta b_{g,i}.
\end{aligned}} \tag{2}
$$

五块 $3\times 3$ 零偏雅可比必须在离散积分循环内同拍递推更新。记步进旋转 $\Delta R_{\mathrm{step}} = \operatorname{Exp}(\hat\omega_k\Delta t_k)$、$SO(3)$ 右雅可比 $J_r = J_r(\hat\omega_k\Delta t_k)$；利用伴随恒等式 $\operatorname{Exp}(\phi)R = R\operatorname{Exp}(R^T\phi)$ 与叉乘偏导 $\partial(\Delta R_k \hat a_k)/\partial\delta b_g = -\Delta R_k[\hat a_k]_\times J_{\Delta R,k}^{b_g}$，逐拍递推为：

$$
\begin{aligned}
J_{\Delta p,k+1}^{b_a} &= J_{\Delta p,k}^{b_a} + J_{\Delta v,k}^{b_a}\Delta t_k - \tfrac{1}{2} \Delta R_k \Delta t_k^2,\\
J_{\Delta p,k+1}^{b_g} &= J_{\Delta p,k}^{b_g} + J_{\Delta v,k}^{b_g}\Delta t_k - \tfrac{1}{2} \Delta R_k [\hat a_k]_\times J_{\Delta R,k}^{b_g}\Delta t_k^2,\\
J_{\Delta v,k+1}^{b_a} &= J_{\Delta v,k}^{b_a} - \Delta R_k \Delta t_k,\\
J_{\Delta v,k+1}^{b_g} &= J_{\Delta v,k}^{b_g} - \Delta R_k [\hat a_k]_\times J_{\Delta R,k}^{b_g}\Delta t_k,\\
J_{\Delta R,k+1}^{b_g} &= \Delta R_{\mathrm{step}}^T J_{\Delta R,k}^{b_g} - J_r(\hat\omega_k\Delta t_k)\,\Delta t_k.
\end{aligned}
$$

![IMU 预积分离散递推与零偏雅可比补偿路径](../../assets/figures/imu_preint_discrete_bias.svg)

*图 2　预积分离散递推与零偏雅可比补偿流水线：常态小幅微调直接通过式 (2) 线性补偿，仅当 $\|\delta b\|$ 超出截断门限时才触发以新基准全量重积。*

注意离散格式必须全链一致：如果将递增格式由显式欧拉切换为中值积分，五块雅可比与下节的误差传递矩阵 $(A_k, B_k)$ 必须按中值形式同步重推，绝不可只改增量不改雅可比。

??? derivation "完整推导：左乘 Riᵀ 剥离全局状态与五块零偏递推雅可比"
    **步骤 1｜连续双重积分分离全局状态与重力（导出式 (1)）**：

    将速度积分式 $v_t = v_i + g^w(t - t_i) + \int_{t_i}^t R_\tau \hat a_\tau\,d\tau$ 代入位置积分 $p_j = p_i + \int_{t_i}^{t_j} v_t\,dt$，先对常向量与线性时间项直接解析积分：

    $$
    \begin{aligned}
    p_j &= p_i + \int_{t_i}^{t_j}\!\Big(v_i + g^w(t - t_i) + \int_{t_i}^t R_\tau\hat a_\tau\,d\tau\Big)dt \\
    &= p_i + v_i\Delta t_{ij} + \frac{1}{2}g^w\Delta t_{ij}^2 + \int_{t_i}^{t_j}\!\!\int_{t_i}^t R_\tau\hat a_\tau\,d\tau\,dt
    \end{aligned}
    $$

    引入相对旋转 $\Delta R_{it} := R_i^T R_t$（从而 $R_t = R_i \Delta R_{it}$）。因 $R_i$ 不随积分变量 $t,\tau$ 变化，将其提出积分号外，再对速度、位置与旋转三式左乘 $R_i^T$，即得仅由区间内部 IMU 读数决定的式 (1)。

    **步骤 2｜伴随恒等式与 BCH 右雅可比导出旋转零偏递推**：

    设零偏产生微扰 $\tilde b_g = \bar b_g + \delta b_g$，则去偏角速度变为 $\hat\omega_k - \delta b_g$。设第 $k$ 步一阶近似为：

    $$
    \Delta R_k(\tilde b_g) \approx \Delta\bar R_k \operatorname{Exp}(J_{\Delta R,k}^{b_g}\delta b_g)
    $$

    对步进旋转做 BCH 一阶展开：

    $$
    \operatorname{Exp}\big((\hat\omega_k - \delta b_g)\Delta t_k\big)
    \approx \Delta R_{\mathrm{step}}\operatorname{Exp}\big(-J_r\Delta t_k\,\delta b_g\big)
    $$

    其中 $J_r = J_r(\hat\omega_k\Delta t_k)$。代回 $\Delta R_{k+1} = \Delta R_k \operatorname{Exp}((\hat\omega_k - \delta b_g)\Delta t_k)$ 得：

    $$
    \begin{aligned}
    \Delta R_{k+1}(\tilde b_g)
    &\approx \Delta\bar R_k \operatorname{Exp}\big(J_{\Delta R,k}^{b_g}\delta b_g\big)\,
    \Delta R_{\mathrm{step}} \operatorname{Exp}\big(-J_r\Delta t_k\,\delta b_g\big)
    \end{aligned}
    $$

    利用 $SO(3)$ 伴随恒等式 $\operatorname{Exp}(\phi)R = R(R^T\operatorname{Exp}(\phi)R) = R\operatorname{Exp}(R^T\phi)$，将 $\Delta R_{\mathrm{step}}$ 越过前一项指数映射左移：

    $$
    \begin{aligned}
    \Delta R_{k+1}(\tilde b_g)
    &\approx \Delta\bar R_k \Delta R_{\mathrm{step}}
    \operatorname{Exp}\big(\Delta R_{\mathrm{step}}^T J_{\Delta R,k}^{b_g}\delta b_g\big)
    \operatorname{Exp}\big(-J_r\Delta t_k\,\delta b_g\big) \\
    &\approx \Delta\bar R_{k+1}
    \operatorname{Exp}\Big[\big(\Delta R_{\mathrm{step}}^T J_{\Delta R,k}^{b_g} - J_r\Delta t_k\big)\delta b_g\Big]
    \end{aligned}
    $$

    比较式 (2) 系数，即证 $J_{\Delta R,k+1}^{b_g} = \Delta R_{\mathrm{step}}^T J_{\Delta R,k}^{b_g} - J_r\Delta t_k$。

    **步骤 3｜一阶比力展开与速度零偏雅可比**：

    同时扰动加计零偏 $\tilde b_a = \bar b_a + \delta b_a$ 与陀螺零偏 $\tilde b_g = \bar b_g + \delta b_g$，利用 $\operatorname{Exp}(\phi) \approx I_3 + [\phi]_\times$ 与 $[u]_\times \hat a_k = -[\hat a_k]_\times u$，并舍去二阶乘积 $\delta b_g \cdot \delta b_a$：

    $$
    \begin{aligned}
    \Delta R_k(\tilde b_g)(\hat a_k - \delta b_a)
    &\approx \Delta\bar R_k\big(I_3 + [J_{\Delta R,k}^{b_g}\delta b_g]_\times\big)(\hat a_k - \delta b_a) \\
    &\approx \Delta\bar R_k\hat a_k - \Delta\bar R_k\delta b_a
    - \Delta\bar R_k[\hat a_k]_\times J_{\Delta R,k}^{b_g}\delta b_g
    \end{aligned}
    $$

    将上式与 $\Delta v_k(\tilde b)$ 一阶式代入 $\Delta v_{k+1} = \Delta v_k + \Delta R_k\hat a_k\Delta t_k$，分别合并 $\delta b_a$ 与 $\delta b_g$ 线性系数：

    $$
    \begin{aligned}
    J_{\Delta v,k+1}^{b_a} &= J_{\Delta v,k}^{b_a} - \Delta\bar R_k\Delta t_k \\
    J_{\Delta v,k+1}^{b_g} &= J_{\Delta v,k}^{b_g} - \Delta\bar R_k[\hat a_k]_\times J_{\Delta R,k}^{b_g}\Delta t_k
    \end{aligned}
    $$

    **步骤 4｜位置零偏雅可比递推**：

    同理将 $\Delta p_k, \Delta v_k$ 与 $\Delta R_k\hat a_k$ 的一阶扰动代入位置更新 $\Delta p_{k+1} = \Delta p_k + \Delta v_k\Delta t_k + \frac{1}{2}\Delta R_k\hat a_k\Delta t_k^2$，对比系数即得：

    $$
    \begin{aligned}
    J_{\Delta p,k+1}^{b_a} &= J_{\Delta p,k}^{b_a} + J_{\Delta v,k}^{b_a}\Delta t_k - \tfrac{1}{2}\Delta\bar R_k\Delta t_k^2 \\
    J_{\Delta p,k+1}^{b_g} &= J_{\Delta p,k}^{b_g} + J_{\Delta v,k}^{b_g}\Delta t_k - \tfrac{1}{2}\Delta\bar R_k[\hat a_k]_\times J_{\Delta R,k}^{b_g}\Delta t_k^2
    \end{aligned}
    $$

    上述五块单步递推已由 `test_opt_preintegration_residual_and_schur_fillin_svd` 在非零前置雅可比步处通过中心有限差分逐列验证（误差 $< 10^{-6}$）。

### 2.3 15 维预积分因子残差与协方差递推

设经式 (2) 补偿后的预积分测量为 $(\Delta\tilde R_{ij}, \Delta\tilde v_{ij}, \Delta\tilde p_{ij})$。依照“预测 − 测量”约定，连接关键帧 $i$ 与 $j$ 的 15 维残差向量 $r_{\mathcal B}(x_i, x_j) \in \mathbb{R}^{15}$ 为：

$$
\boxed{\begin{aligned}
r_{\Delta R} &= \operatorname{Log}\left(\Delta\tilde R_{ij}^T R_i^T R_j\right)^\vee,\\
r_{\Delta v} &= R_i^T\left(v_j - v_i - g^w \Delta t_{ij}\right) - \Delta\tilde v_{ij},\\
r_{\Delta p} &= R_i^T\left(p_j - p_i - v_i \Delta t_{ij} - \tfrac{1}{2} g^w \Delta t_{ij}^2\right) - \Delta\tilde p_{ij},\\
r_{b_a} &= b_{a,j} - b_{a,i},\qquad r_{b_g} = b_{g,j} - b_{g,i}.
\end{aligned}} \tag{3}
$$

为了赋予这 15 维残差物理可信的信息权重，定义 15 维切空间误差状态 $\delta\eta_k = [\delta\theta_k^T, \delta v_k^T, \delta p_k^T, \delta b_{a,k}^T, \delta b_{g,k}^T]^T$ 与 12 维离散噪声向量 $n_k = [n_{a,k}^T, n_{g,k}^T, n_{ba,k}^T, n_{bg,k}^T]^T$（离散噪声协方差阵 $Q_n$ 须由连续传感器噪声密度按采样间隔正确离散化）。一阶传递 $\delta\eta_{k+1} = A_k \delta\eta_k + B_k n_k$ 给出协方差递推：

$$
\Sigma_{k+1} = A_k \Sigma_k A_k^T + B_k Q_n B_k^T, \qquad \Sigma_0 = 0 \tag{4}
$$

其中误差传递矩阵 $A_k \in \mathbb{R}^{15\times 15}$ 与噪声映射矩阵 $B_k \in \mathbb{R}^{15\times 12}$ 分别为：

$$
\begin{aligned}
A_k &= \begin{bmatrix}
\Delta R_{\text{step}}^T & 0 & 0 & 0 & -J_r \Delta t_k \\
-\Delta R_k [\hat a_k]_\times \Delta t_k & I_3 & 0 & -\Delta R_k \Delta t_k & 0 \\
-\tfrac{1}{2} \Delta R_k [\hat a_k]_\times \Delta t_k^2 & I_3 \Delta t_k & I_3 & -\tfrac{1}{2} \Delta R_k \Delta t_k^2 & 0 \\
0 & 0 & 0 & I_3 & 0 \\
0 & 0 & 0 & 0 & I_3
\end{bmatrix}, \\
B_k &= \begin{bmatrix}
0 & -J_r \Delta t_k & 0 & 0 \\
-\Delta R_k \Delta t_k & 0 & 0 & 0 \\
-\tfrac{1}{2} \Delta R_k \Delta t_k^2 & 0 & 0 & 0 \\
0 & 0 & I_3 \Delta t_k & 0 \\
0 & 0 & 0 & I_3 \Delta t_k
\end{bmatrix}.
\end{aligned}
$$

??? derivation "完整推导：15 维预积分误差传递矩阵 (Ak, Bk) 逐块一阶扰动"
    令含噪声与零偏误差的真实预积分状态满足右乘扰动模型 $\Delta\tilde R_k = \Delta R_k \operatorname{Exp}(\delta\theta_k)$、$\Delta\tilde v_k = \Delta v_k + \delta v_k$、$\Delta\tilde p_k = \Delta p_k + \delta p_k$，真实输入为 $\tilde a_k = \hat a_k - \delta b_{a,k} - n_{a,k}$ 与 $\tilde\omega_k = \hat\omega_k - \delta b_{g,k} - n_{g,k}$（名义去偏量 $\hat a_k, \hat\omega_k$ 推进名义轨 $\Delta R_k, \Delta v_k, \Delta p_k$）。

    **步骤 1｜旋转切空间误差 $\delta\theta_{k+1}$ 传递**：

    将扰动代入旋转单步更新 $\Delta\tilde R_{k+1} = \Delta\tilde R_k \operatorname{Exp}(\tilde\omega_k \Delta t_k)$，对后一项做 BCH 一阶近似，并利用伴随性质：

    $$
    \operatorname{Exp}(\delta\theta_k)\Delta R_{\mathrm{step}}
    = \Delta R_{\mathrm{step}}\operatorname{Exp}(\Delta R_{\mathrm{step}}^T\delta\theta_k)
    $$

    将两项小旋转指数合并：

    $$
    \begin{aligned}
    \Delta\tilde R_{k+1}
    &= \Delta R_k \operatorname{Exp}(\delta\theta_k) \operatorname{Exp}\big((\hat\omega_k - \delta b_{g,k} - n_{g,k})\Delta t_k\big) \\
    &\approx \Delta R_k \Delta R_{\mathrm{step}}
    \operatorname{Exp}\big(\Delta R_{\mathrm{step}}^T\delta\theta_k\big)
    \operatorname{Exp}\big(-J_r\Delta t_k(\delta b_{g,k} + n_{g,k})\big)
    \end{aligned}
    $$

    由 $\Delta R_{k+1} = \Delta R_k \Delta R_{\mathrm{step}}$ 及一阶指数合并，得：

    $$
    \delta\theta_{k+1} = \Delta R_{\mathrm{step}}^T\delta\theta_k - J_r\Delta t_k\,\delta b_{g,k} - J_r\Delta t_k\,n_{g,k}
    $$

    **步骤 2｜速度误差 $\delta v_{k+1}$ 传递**：

    将 $\Delta\tilde R_k \approx \Delta R_k(I_3 + [\delta\theta_k]_\times)$ 与 $\tilde a_k$ 代入比力项，舍去二阶乘积 $[\delta\theta_k]_\times(\delta b_{a,k} + n_{a,k})$ 并用 $[\delta\theta_k]_\times\hat a_k = -[\hat a_k]_\times\delta\theta_k$：

    $$
    \begin{aligned}
    \Delta\tilde R_k \tilde a_k
    &\approx \Delta R_k\hat a_k - \Delta R_k[\hat a_k]_\times\delta\theta_k - \Delta R_k(\delta b_{a,k} + n_{a,k})
    \end{aligned}
    $$

    减去名义速度递推 $\Delta v_{k+1} = \Delta v_k + \Delta R_k\hat a_k\Delta t_k$，即得：

    $$
    \delta v_{k+1} = \delta v_k - \Delta R_k[\hat a_k]_\times\Delta t_k\,\delta\theta_k - \Delta R_k\Delta t_k\,(\delta b_{a,k} + n_{a,k})
    $$

    **步骤 3｜位置误差 $\delta p_{k+1}$ 传递**：

    将同一比力展开式与 $\Delta\tilde v_k = \Delta v_k + \delta v_k$ 代入受扰位置更新方程：

    $$
    \Delta\tilde p_{k+1}
    = \Delta\tilde p_k + \Delta\tilde v_k\Delta t_k
    + \frac{1}{2}\Delta\tilde R_k\tilde a_k\Delta t_k^2
    $$

    减去名义位置更新 $\Delta p_{k+1} = \Delta p_k + \Delta v_k\Delta t_k + \frac{1}{2}\Delta R_k\hat a_k\Delta t_k^2$ 即得：

    $$
    \begin{aligned}
    \delta p_{k+1}
    &= \delta p_k + \delta v_k\Delta t_k - \tfrac{1}{2}\Delta R_k[\hat a_k]_\times\Delta t_k^2\,\delta\theta_k \\
    &\quad - \tfrac{1}{2}\Delta R_k\Delta t_k^2\,(\delta b_{a,k} + n_{a,k})
    \end{aligned}
    $$

    **步骤 4｜零偏随机游走与 $(A_k, B_k)$ 组装**：

    由离散随机游走定义 $\delta b_{a,k+1} = \delta b_{a,k} + n_{ba,k}\Delta t_k$ 与 $\delta b_{g,k+1} = \delta b_{g,k} + n_{bg,k}\Delta t_k$，将步骤 1–4 按 $\delta\eta_k$ 与 $n_k$ 列序填入即得 $(A_k, B_k)$（已由 `test_opt_preintegration_residual_and_schur_fillin_svd` 对全 15×15 与 15×12 矩阵元素做有限差分逐列核验）。

当四类噪声密度均非零且区间长度非零时，区间末协方差 $\Sigma_{ij} = \Sigma_N$ 对称正定，求逆即得信息权重 $W_{\mathcal B} = \Sigma_{ij}^{-1}$（图 3）。若某类随机游走噪声设为零导致 $\Sigma_{ij}$ 退化半正定，不可强行求逆，应补全非退化噪声模型或改用信息形式递推。切记：==残差式 (3) 与协方差 $\Sigma_{ij}$ 的 3+3+3+3+3 分块排序必须严格一致，否则信息权重会在矩阵乘法中静默串行错位==。

![15 维预积分因子残差与协方差权重接口](../../assets/figures/imu_preint_residual_covariance.svg)

*图 3　预积分因子的标准优化接口：将 15 维残差分块（式 (3)）与由式 (4) 递推出的信息权重 $W_{\mathcal B} = \Sigma_{ij}^{-1}$ 封装为连接两帧的统一约束边。*

---

## 3. 因子图建模与块稀疏正规方程

### 3.1 二分图组织：把异步多源测量统一为无向约束

因子图是联合概率分布因式分解的二分图表达（图 4）：圆形变量节点代表待优化的关键帧与路标状态 $X = \{x_0, \dots, x_N\}$；方形因子节点代表独立的物理测量约束（一元先验因子、二元 IMU 预积分因子、三元视觉重投影因子或跨时间回环因子）。每条因子边仅连接其直接观测到的少数几个状态变量。

![因子图二分拓扑结构](../../assets/figures/imu_preint_factor_graph.svg)

*图 4　因子图二分拓扑：一元先验锚定全局基准，二元预积分因子串联相邻关键帧，仅回环因子跨时间建立长程关联。*

### 3.2 块稀疏正规方程与填充控制

在独立高斯噪声假设下，最大后验（MAP）估计等价于最小化所有因子加权残差平方和：

$$
\min_X\; F(X) = \frac{1}{2}\sum_k r_k(X_k)^T W_k\, r_k(X_k), \qquad W_k = \Sigma_k^{-1} \tag{5}
$$

围绕当前迭代点做流形一阶线性化 $r_k(X\boxplus\Delta X) \approx r_k + J_k \Delta X$，代入式 (5) 对 $\Delta X$ 求导置零，即组装出 Gauss-Newton 正规方程：

$$
\begin{aligned}
H &= \sum_k J_k^T W_k J_k, \\
b &= -\sum_k J_k^T W_k r_k, \\
\boxed{H\,\Delta X = b}.
\end{aligned} \tag{6}
$$

尽管状态向量维数可达数千甚至上万，式 (6) 仍能毫秒级求解，秘密在于 $H$ 矩阵的**块稀疏结构**（图 5）：$H$ 的第 $(a,b)$ 分块非零，当且仅当存在一条因子同时连接变量 $x_a$ 与 $x_b$。常规预积分链只产生对角块与紧邻次对角块，仅共视路标和回环边贡献远距非零块。稀疏 Cholesky/QR 分解直接跳过大量零块，绕开了稠密求逆的 $O(N^3)$ 灾难。

![因子局部连接与块稀疏正规矩阵非零图案](../../assets/figures/imu_preint_sparse_h.svg)

*图 5　局部连接与块稀疏 $H$ 矩阵：相邻预积分约束形成对角与次对角带状主干（绿），仅跨时间回环边引入远距非零块（红），空白零块在稀疏分解中无需参与运算。*

同时需清晰区分三层概念：因子图是概率建模语言，Gauss-Newton / Levenberg-Marquardt 是求解式 (6) 的数值引擎，而 iSAM2 则是借助贝叶斯树实现局部增量重分解的动态更新架构。消元排序（如 COLAMD）与规范自由度锚定缺一不可：先消去高连接度枢纽变量会诱发 Fill-in 稠密化，而纯相对图缺少首帧先验锚定则会使 $H$ 出现零空间而奇异。

---

## 4. 三节点一维联合平差数值手算

用一组极简的一维三节点链验证联合优化如何将末端冲突均摊回历史帧（`test_preintegration_and_factor_graph_1d` 对齐）：固定 $x_0 = 0$ 锚定规范自由度，三条等权（$W = 1$）因子分别为里程计边 $z_{01} = 1.0\,\mathrm{m}$、$z_{12} = 1.0\,\mathrm{m}$ 以及地图绝对观测 $z_{\mathrm{map}} = 2.4\,\mathrm{m}$。

总代价函数为 $F(x_1, x_2) = \frac{1}{2}(x_1 - 1.0)^2 + \frac{1}{2}(x_2 - x_1 - 1.0)^2 + \frac{1}{2}(x_2 - 2.4)^2$。分别对 $x_1, x_2$ 求偏导置零，得正规方程：

$$
\begin{bmatrix}2 & -1 \\ -1 & 2\end{bmatrix}
\begin{bmatrix}x_1 \\ x_2\end{bmatrix}
=
\begin{bmatrix}0 \\ 3.4\end{bmatrix}
$$

消去得 $3 x_1 = 3.4$，解出：

$$
\begin{aligned}
x_1^* &= \frac{17}{15} \approx 1.133\,\mathrm{m}, \\
x_2^* &= \frac{34}{15} \approx 2.267\,\mathrm{m}
\end{aligned}
$$

验算三条残差：$r_{01} = 2/15 \approx +0.133\,\mathrm{m}$、$r_{12} = 2/15 \approx +0.133\,\mathrm{m}$、$r_{\mathrm{map}} = -2/15 \approx -0.133\,\mathrm{m}$。如图 6 所示，优化前里程计推算末端为 $2.0\,\mathrm{m}$，与地图观测 $2.4\,\mathrm{m}$ 产生 $+0.4\,\mathrm{m}$ 冲突；联合平差像三根等刚度弹簧串联一样，将该冲突精确三等分并把历史帧 $x_1$ 从 $1.000\,\mathrm{m}$ 拉至 $1.133\,\mathrm{m}$——这正是单步滤波（无法回头改写 $x_1$）与因子图优化的结构性分水岭。

![三节点一维因子图联合平差弹簧均摊算例](../../assets/figures/imu_preint_spring_example.svg)

*图 6　三节点联合平差冲突均摊：末端 $+0.400\,\mathrm{m}$ 的测量分歧在等权因子间按比例回传，同步修正了历史节点 $x_1$（$1.000 \to 1.133\,\mathrm{m}$）与末端节点 $x_2$。*

---

## 5. 常见工程红线与自测题

!!! warning "预积分与因子图高频红线"
    - **零偏大改后不触发重积**：式 (2) 只是一阶切空间补偿，当 $\|\delta b_g\|$ 或 $\|\delta b_a\|$ 超过阈值时，必须以新基准全量重积分，否则线性化误差会污染残差。
    - **改离散积分格式却漏改雅可比与协方差**：中值积分与显式欧拉对应不同的五块雅可比和 $(A_k, B_k)$ 阵，三者必须同源同步更新。
    - **退化噪声模型下硬求 $\Sigma_{ij}^{-1}$**：若不建模零偏随机游走等噪声分量，$\Sigma_{ij}$ 半正定奇异，直接求逆会引发数值崩溃。
    - **缺乏先验锚定**：纯相对因子图存在规范零空间，$H$ 矩阵必然奇异，必须固定首帧或接入绝对先验。

### 自测题

1. 在式 (1) 中，为什么优化器每轮更新 $R_i$ 与 $v_i$ 时完全无需重积分 IMU，而 $b_{a,i}$ 发生大幅度改变时却必须重积？
2. 在 §4 算例中，为什么联合平差能把历史节点 $x_1$ 从 $1.000\,\mathrm{m}$ 修正到 $1.133\,\mathrm{m}$，而常规单步 KF 推进到 $t_2$ 时 $x_1$ 却不会再变化？
3. 为什么包含上万维变量的因子图正规方程（式 (6)）依然能实现毫秒级求解？哪两种操作会破坏这一特性？
4. 若将代码里的预积分递推从显式欧拉悄悄换成中值积分，却沿用原来的雅可比和协方差递推代码，会发生什么后果？

??? example "参考解析"
    1. 左乘 $R_i^T$ 后，$(R_i, v_i, p_i)$ 与重力均已被移出积分号外，更新它们只改变式 (3) 代数残差的计算；而零偏位于积分号内参与每一步累加，小幅改变可用式 (2) 一阶补偿，大幅度变化超出线性化邻域时必须全量重积。
    2. 常规单步 KF 已将 $x_1$ 边缘化压缩进先验分布、不再留在状态向量中；因子图将 $x_1, x_2$ 同时作为活跃变量联合求解，使得后期观测冲突能沿着因子链回传均摊。
    3. 因为每条因子仅连接极少数相关状态，使近似 Hessian 阵 $H$ 呈现高度块稀疏结构，稀疏 Cholesky/QR 分解直接跳过零块。破坏稀疏性的常见错误包括：先消元连接大量变量的高共视枢纽节点引发严重 Fill-in，以及长期保留过多跨帧稠密共视边。
    4. 雅可比和协方差矩阵对应的是旧离散格式的一阶导数，与新积分值失配：零偏补偿斜率错位，同时信息矩阵权重 $W_{\mathcal B}$ 与真实残差分布不一致。三者必须严格遵循同一离散格式导出。

---

## 参考资料

- Forster, C., Carlone, L., Dellaert, F., & Scaramuzza, D. On-Manifold Preintegration for Real-Time Visual-Inertial Odometry. *IEEE Transactions on Robotics*, 2017.
- Dellaert, F., & Kaess, M. Factor Graphs for Robot Perception. *Foundations and Trends in Robotics*, 2017.
- Qin, T., Li, P., & Shen, S. VINS-Mono: A Robust and Versatile Monocular Visual-Inertial State Estimator. *IEEE Transactions on Robotics*, 2018.
- Kaess, M., et al. iSAM2: Incremental Smoothing and Mapping Using the Bayes Tree. *IJRR*, 2012.
