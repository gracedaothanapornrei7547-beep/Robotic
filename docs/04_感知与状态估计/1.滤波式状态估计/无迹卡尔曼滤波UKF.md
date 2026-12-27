# 无迹卡尔曼滤波（UKF）：Sigma Points 无迹变换与强非线性估计

!!! abstract "本章定位"
    - **核心问题**：当非线性模型曲率极强导致一阶切线出现明显均值偏置与方差低估，或黑盒动力学根本无法写出解析雅可比时，如何仅用 $2n+1$ 个确定性采样点实现二阶矩高精度递推？
    - **输入 / 输出**：状态先验 $(\hat x, P)$、非线性黑盒映射 $f, h$ 与超参数 $(\alpha, \beta, \kappa)$ $\to$ 捕获曲率偏移的无雅可比滤波更新与平方根/流形稳定实现。
    - **前置依赖**：[误差状态卡尔曼滤波（ESKF）](误差状态卡尔曼滤波ESKF.md)、[扩展卡尔曼滤波（EKF）](扩展卡尔曼滤波EKF.md)、[协方差传播与卡方分布](../../01_数学基础/5.概率统计与随机过程/协方差传播与卡方分布.md)。
    - **后续与验证**：下游由 [滤波式状态估计算法对比与工程选型](滤波式状态估计算法对比与工程选型.md) 收束选型决策；数值验算见 `code/estimation/test_state_estimation.py`（`test_ukf_vs_ekf_polar_to_cartesian`、`test_ukf_full_five_step_update` 与 `test_ukf_sut_moment_recovery_and_second_order_mean`）。

想象一台雷达追踪一架距离 $2.0\,\mathrm{m}$、方位角在 $\pi/2$ 附近且带有 $0.25\,\mathrm{rad}$（约 $14.3^\circ$）不确定度的目标。在直角坐标系里，这片不确定区域根本不是一个扁平椭圆，而是一段**向圆心内弯的圆弧带**。如果直接用 EKF 在顶点画一条水平切线，会发生两重灾难：首先，切线均值会自信地停在 $(0,\; 2.000)\,\mathrm{m}$，比真实弧带质心 $(0,\; 1.9385)\,\mathrm{m}$ 偏高整整 $6.15\,\mathrm{cm}$；更致命的是，切线完全看不见弧带两翼的下弯厚度，直接把纵向方差算成 $0.0025\,\mathrm{m^2}$，比真实方差 $0.0097\,\mathrm{m^2}$ **低估了 $74\%$**！

无迹卡尔曼滤波（Unscented Kalman Filter, UKF）提出了一个反直觉却无比犀利的哲学：**与其近似非线性函数，不如近似概率分布本身**。它不去费力对 $f$ 和 $h$ 求解析偏导，而是精心挑选 $2n+1$ 个确定性代表点（Sigma Points）直接穿过真实非线性黑盒，再从输出点云中把均值与协方差统计重构出来。

---

## 1. 缩放无迹变换（SUT）：矩无损恢复与二阶曲率证明 {: .derivation-heading }

### 1.1 Sigma 点构造与病态超参数陷阱

设 $n$ 维欧氏状态的均值为 $\hat x \in \mathbb{R}^n$、对称正定协方差为 $P \in \mathbb{R}^{n\times n}$。对 $P$ 做 Cholesky 分解 $P = L L^{\mathrm T}$（记第 $i$ 列为 $L_{:,i}$），定义复合缩放因子 $\lambda = \alpha^2(n + \kappa) - n$，生成 $2n+1$ 个对称 Sigma 点及两组权重（均值权重 $W_i^{(m)}$ 与协方差权重 $W_i^{(c)}$，图 1）：

$$
\begin{aligned}
\mathcal{X}_0 &= \hat x, \\
\mathcal{X}_i &= \hat x + \sqrt{n+\lambda}\, L_{:,i}, \\
\mathcal{X}_{i+n} &= \hat x - \sqrt{n+\lambda}\, L_{:,i} && (i = 1, \dots, n), \\
W_0^{(m)} &= \frac{\lambda}{n+\lambda}, \\
W_0^{(c)} &= \frac{\lambda}{n+\lambda} + (1 - \alpha^2 + \beta), \\
W_i^{(m)} &= W_i^{(c)} = \frac{1}{2(n+\lambda)} && (i = 1, \dots, 2n)
\end{aligned} \tag{1}
$$

| 超参数 | 物理控制角色 | 推荐取值 | 典型失效方式 |
|---|---|---|---|
| $\alpha$ | 控制采样点散布半径 $\sqrt{n+\lambda} = \alpha\sqrt{n+\kappa}$ | $0.1 \le \alpha \le 1.0$（算例取 $0.5$） | 盲取 $10^{-3}$ 会引爆大数相消（见下账） |
| $\kappa$ | 二级缩放因子（须满足 $n + \kappa > 0$） | $0$ 或 $3 - n$ | $n + \kappa \le 0$ 导致散布因子无实数根 |
| $\beta$ | 仅修正中心点协方差权重以补偿四阶峰度 | 高斯先验最优取 $\beta = 2$ | 设错仅影响高阶方差匹配，不影响均值 |

必须警惕许多教材盲目推荐 $\alpha = 10^{-3}$ 的数值灾难：当 $n = 2,\; \kappa = 0,\; \alpha = 10^{-3}$ 时，$n + \lambda = 2\times 10^{-6}$，导致中心权重飙升为 $W_0^{(m)} \approx -10^6$、其余权重各 $+2.5\times 10^5$——加权重构瞬间变成放大六个数量级的大数相消！在强非线性分布下，工程更常用 $\alpha \in [0.1, 1.0]$ 在局部精度与数值条件数之间取得稳健折中。

![缩放无迹变换（SUT）采样、穿行与二阶曲率捕获机制](../../assets/figures/ukf_sut_sigma_sampling.svg)

*图 1　缩放无迹变换（SUT）：$2n+1$ 个确定性点精确承载输入一、二阶矩并直接穿过真实非线性黑盒，输出点群质心自动包含二阶曲率内缩偏移。*

### 1.2 输入端矩恢复与输出端二阶曲率精度证明

**步骤 1｜输入端一、二阶矩精确恢复**：所有均值权重之和 $\sum_{i=0}^{2n} W_i^{(m)} = \frac{\lambda}{n+\lambda} + \frac{2n}{2(n+\lambda)} = 1$，正负点对称抵消，故加权均值严格等于 $\hat x$；中心点偏移为零外积不贡献方差，其余 $2n$ 个点的协方差加权和为：

$$
\sum_{i=0}^{2n} W_i^{(c)} (\mathcal{X}_i - \hat x)(\mathcal{X}_i - \hat x)^{\mathrm T}
= 2 \sum_{i=1}^{n} \frac{n+\lambda}{2(n+\lambda)} L_{:,i} L_{:,i}^{\mathrm T}
= L L^{\mathrm T} = P
$$

**步骤 2｜输出端二阶（对称分布下三阶）均值精度证明**：令 $\Delta_i = \sqrt{n+\lambda}\,L_{:,i}$，将光滑非线性标量输出 $g_r(\hat x \pm \Delta_i)$ 泰勒展开至三阶。由于正负对称点相加时所有奇次阶导数（一阶梯度与三阶导数）精确消去，代入式 (1) 权重求均值：

$$
\begin{aligned}
\hat y_r^{\mathrm{SUT}}
&= W_0^{(m)} g_r(\hat x) + \sum_{i=1}^{n} \frac{1}{2(n+\lambda)}\bigl[g_r(\hat x + \Delta_i) + g_r(\hat x - \Delta_i)\bigr] \\
&= g_r(\hat x) + \frac{1}{2(n+\lambda)} \sum_{i=1}^{n} \Delta_i^{\mathrm T}\nabla^2 g_r(\hat x)\Delta_i + \mathcal{O}(\|P\|^2) \\
&= g_r(\hat x) + \frac{1}{2}\sum_{i=1}^{n} L_{:,i}^{\mathrm T}\nabla^2 g_r(\hat x) L_{:,i} + \mathcal{O}(\|P\|^2) \\
&= g_r(\hat x) + \frac{1}{2}\operatorname{tr}\!\big(\nabla^2 g_r(\hat x)\, P\big) + \mathcal{O}(\|P\|^2)
\end{aligned} \tag{2}
$$

式 (2) 右端与真实分布期望 $E[g_r(x)]$ 的二阶泰勒展开逐项重合（对于对称高斯输入，三阶中心矩本身为零，故均值精度直达三阶）。==SUT 全程没有求取任何海森矩阵或雅可比矩阵，却自动捕获了 EKF 丢掉的 $\frac{1}{2}\operatorname{tr}(\nabla^2 g_r P)$ 曲率偏移==。需清醒认识到的是：输出协方差对一般非线性映射仍属近似（$\beta=2$ 仅在轴向匹配四阶峰度），“均值极准”并不代表“方差精确”。

---

## 2. 无雅可比五步递推闭环

不求观测雅可比 $H$，UKF 靠什么算出卡尔曼增益 $K$？答案是利用成对穿行样本的外积直接统计出**状态-观测交叉协方差 $P_{xz,k}$**，再依据线性最小均方准则闭合增益（图 2）。

![UKF 无雅可比五步闭环流程图](../../assets/figures/ukf_five_step_loop.svg)

*图 2　UKF 五步闭环：预测与更新阶段各执行一次采样穿行，量测前须按膨胀后的 $P_k^-$ 重新 Cholesky 采样，最后由交叉协方差 $P_{xz}$ 闭合增益。*

对于加性噪声模型 $x_k = f(x_{k-1}, u_k) + w_{k-1}$、$z_k = h(x_k) + \nu_k$：

**步骤 1｜预测步**：由 $(\hat x_{k-1}, P_{k-1})$ 生成点群 $\mathcal{X}_{k-1}^{(i)}$ 穿过运动模型 $\mathcal{X}_{k|k-1}^{(i)} = f(\mathcal{X}_{k-1}^{(i)}, u_k)$，加权重构 $\hat x_k^-$ 与 $P_k^- = \sum W_i^{(c)} (\mathcal{X}_{k|k-1}^{(i)} - \hat x_k^-)(\cdot)^{\mathrm T} + Q_k$。

**步骤 2｜量测重采样与交叉协方差统计**：对加入 $Q_k$ 后的 $P_k^-$ 重新采样 $\mathcal{X}_k^{-(i)}$ 并穿过观测模型得 $\mathcal{Z}_k^{(i)} = h(\mathcal{X}_k^{-(i)})$：

$$
\begin{aligned}
\hat z_k^- &= \sum_{i=0}^{2n} W_i^{(m)} \mathcal{Z}_k^{(i)}, \\
S_k &= \sum_{i=0}^{2n} W_i^{(c)} \bigl(\mathcal{Z}_k^{(i)} - \hat z_k^-\bigr)\bigl(\mathcal{Z}_k^{(i)} - \hat z_k^-\bigr)^{\mathrm T} + R_k, \\
P_{xz,k} &= \sum_{i=0}^{2n} W_i^{(c)} \bigl(\mathcal{X}_k^{-(i)} - \hat x_k^-\bigr)\bigl(\mathcal{Z}_k^{(i)} - \hat z_k^-\bigr)^{\mathrm T}
\end{aligned} \tag{3}
$$

**步骤 3｜线性 MMSE 更新**：对 $\hat x_k = \hat x_k^- + K_k(z_k - \hat z_k^-)$ 极小化后验协方差迹，导出无雅可比更新律：

$$
\begin{aligned}
K_k &= P_{xz,k} S_k^{-1}, \\
\hat x_k &= \hat x_k^- + K_k(z_k - \hat z_k^-), \\
P_k &= P_k^- - K_k S_k K_k^{\mathrm T}
\end{aligned}
\tag{4}
$$

当噪声以非加性方式耦合（如旋转调制噪声）时，将噪声并入增广状态 $x^a = [x^{\mathrm T}, w^{\mathrm T}, \nu^{\mathrm T}]^{\mathrm T} \in \mathbb{R}^{n_a}$ 联合采样；当分量含角度（如 $\pm\pi$ 边界附近方位角）时，必须以中心点角度为基准将各采样点角度差回绕至 $(-\pi, \pi]$ 后再线性加权平均。

---

## 3. 二维雷达极坐标更新完整算例

对照 `test_ukf_full_five_step_update`，取位置先验 $\hat x^- = [3.0, 4.0]^{\mathrm T}\,\mathrm{m}$、$P^- = \operatorname{diag}(0.25, 0.25)$，极坐标观测模型 $h(p_x, p_y) = [\sqrt{p_x^2 + p_y^2},\; \operatorname{atan2}(p_y, p_x)]^{\mathrm T}$、实测 $z = [5.20\,\mathrm{m},\; 0.90\,\mathrm{rad}]^{\mathrm T}$、量测方差 $R = \operatorname{diag}(0.04, 0.0001)$。选 $\alpha = 0.5,\; \beta = 2,\; \kappa = 0$（得 $\sqrt{n+\lambda} = \sqrt{0.5} \approx 0.707107,\; W_0^{(m)} = -3,\; W_0^{(c)} = -0.25,\; W_{1..4} = 1$）。

| 序号 | 状态 Sigma 点 $[p_x, p_y]^{\mathrm T}$ | 观测传播点 $[r, \theta]^{\mathrm T}$ | $W_i^{(m)}$ | $W_i^{(c)}$ |
|---|---|---|---|---|
| 0 | $[3.000000,\; 4.000000]^{\mathrm T}$ | $[5.000000,\; 0.927295]^{\mathrm T}$ | $-3$ | $-0.25$ |
| 1 | $[3.353553,\; 4.000000]^{\mathrm T}$ | $[5.219801,\; 0.873082]^{\mathrm T}$ | $1$ | $1$ |
| 2 | $[3.000000,\; 4.353553]^{\mathrm T}$ | $[5.287100,\; 0.967429]^{\mathrm T}$ | $1$ | $1$ |
| 3 | $[2.646447,\; 4.000000]^{\mathrm T}$ | $[4.796215,\; 0.986302]^{\mathrm T}$ | $1$ | $1$ |
| 4 | $[3.000000,\; 3.646447]^{\mathrm T}$ | $[4.721925,\; 0.882355]^{\mathrm T}$ | $1$ | $1$ |

按式 (3)–(4) 统计得：预测观测均值 $\hat z^- = [5.025041,\; 0.927282]^{\mathrm T}$——注意预测距离比 EKF 中心点 $5.000\,\mathrm{m}$ 多出 $0.025\,\mathrm{m}$，与海森曲率理论解 $5 + \frac{1}{2}\operatorname{tr}(\nabla^2 r\, P^-) = 5.025\,\mathrm{m}$ 吻合至小数点后第四位！继续算出：

$$
\begin{aligned}
S &= \begin{bmatrix}0.290690 & 0.000078 \\ 0.000078 & 0.010151\end{bmatrix}, \\
P_{xz} &= \begin{bmatrix}0.149760 & -0.040029 \\ 0.199820 & 0.030078\end{bmatrix}, \\
K &= \begin{bmatrix}0.516244 & -3.947283 \\ 0.686606 & 2.957771\end{bmatrix}, \\
\hat x &= \begin{bmatrix}3.198011 \\ 4.039435\end{bmatrix}, \\
P &= \begin{bmatrix}0.014681 & 0.015571 \\ 0.015571 & 0.023839\end{bmatrix}
\end{aligned}
$$

如图 3 所示，后验位置（极坐标等价 $[5.152\,\mathrm{m}, 0.901\,\mathrm{rad}]$）紧贴精度极高的方位角观测线而略离噪声较大的距离测量，同时生成的交叉方差 $0.015571$ 使后验不确定椭圆沿雷达视线切向收缩。

![二维雷达距离-方位角 UKF 单步更新算例图](../../assets/figures/ukf_radar_example.svg)

*图 3　二维雷达算例：5 个 Sigma 点穿过极坐标映射后自动捕获距离凸曲率，后验位置 $(3.198, 4.039)$ 在高精度方位角方向上迅速收敛。*

---

## 4. 强非线性定量对照：为何 UKF 均值误差仅 EKF 的 1/76

回到开篇的极坐标转直角坐标强弯曲问题（`test_ukf_vs_ekf_polar_to_cartesian`）：设 $r \sim \mathcal{N}(2.0, 0.05^2)$、$\theta \sim \mathcal{N}(\pi/2, 0.25^2)$ 经 $[r\cos\theta, r\sin\theta]^{\mathrm T}$ 映射，UKF 取 $(\alpha=0.5, \beta=2, \kappa=0)$（**引用 UKF 数值必须绑定超参数**）：

| 方法 | 纵轴均值 $E[y]\;(\mathrm{m})$ | 均值绝对误差 | 横向方差 ($\mathrm{m^2}$) | 纵向方差 ($\mathrm{m^2}$) |
|---|---|---|---|---|
| **解析真值** | $1.938466$ | $0$ | $0.235153$ | $0.009695$ |
| **EKF（一阶切线）** | $2.000000$ | $0.061534$ | $0.250000$ | $0.002500$（**低估 74%**） |
| **UKF（$\alpha=0.5$）** | $1.937663$ | $0.000804$（**EKF 的 1/76**） | $0.247407$ | $0.011243$（高估约 16%） |

如图 4 所示，弧带质心的真实内缩被左右两个角扰动点直接捕捉；但若把 $\alpha$ 换成 $1.0$，纵向方差高估反而恶化至 $44\%$——超参数没有“全统计量同时最优”的银定值。

![极坐标转直角坐标下真实圆弧分布与 EKF/UKF 对比](../../assets/figures/ukf_polar_curvature_vs_ekf.svg)

*图 4　强弯曲分布定量对比（$\alpha = 0.5$）：EKF 一阶切线椭圆完全丢掉弧带质心内缩与纵向厚度，UKF 均值几乎贴合解析真值 $1.9385\,\mathrm{m}$。*

---

## 5. 三道工程护栏：SR-UKF、UKF-M 与求值成本边界

标准 UKF 在实机长时间运行时有三道不可忽视的工程暗礁（图 5）：

![UKF 数值正定性、流形约束与计算成本三道工程护栏](../../assets/figures/ukf_engineering_guards.svg)

*图 5　UKF 三道工程护栏：负中心权重需升级平方根形式 SR-UKF，三维姿态须采用切空间 UKF-M，稠密观测须先行核算 $(2n+1)$ 倍模型调用代价。*

1. **负中心权重导致 Cholesky 崩溃 $\to$ 平方根形式（SR-UKF）**：由于 $\alpha < 1$ 常使 $W_0^{(c)} < 0$，加之式 (4) 的减法更新 $P^- - K S K^{\mathrm T}$ 缺乏 EKF Joseph 形式的结构正定保障，浮点舍入累积常导致几分钟后 $P$ 出现负特征值并使 Cholesky 分解抛出异常。长期运行的高可靠系统应采用 **SR-UKF**，直接利用 QR 分解与秩一降阶（`cholupdate` downdate）递推协方差平方根因子 $S_x$，从结构上锁定 $P = S_x S_x^{\mathrm T} \succeq 0$。
2. **三维旋转禁止欧氏采样 $\to$ 流形无迹滤波（UKF-M）**：绝不能对 4 分量单位四元数直接加减 $\pm\sqrt{n+\lambda} L_{:,i}$。**UKF-M** 在当前姿态的 3 维欧氏切空间中生成 $2d+1$ 个切向量 $\xi_i$，经指数映射 $\hat x \boxplus \xi_i$ 推至流形穿过模型，再用 $\boxminus$ 拉回切空间统计均值和方差。
3. **计算成本红线在模型调用次数**：每步需调用 $2n+1$ 次运动与观测函数。对于低维稀疏追踪这是极小开销；但在每帧上千个平面点的稠密激光 SLAM 中，每次观测评估都包含全量近邻搜索，$2n+1$ 倍调用量使算力成本远高于 IEKF（见下一篇定量对照）。

---

## 6. 总结与自测题

UKF 用确定性对称采样穿行真实非线性函数，免除了繁琐的解析雅可比求导，并通过 $P_{xz} S^{-1}$ 完美闭合卡尔曼更新；面对极坐标等强弯曲映射，其均值精度远胜 EKF（算例误差压缩至 1/76）。工程部署时必须用 SR-UKF 守住正定性、用 UKF-M 守住三维流形几何，并把“$(2n+1)\times$ 单次模型调用耗时”作为选型准入门槛。

### 自测题

1. UKF 既然完全不求观测雅可比 $H$，更新公式里的增益 $K$ 是怎么闭合出来的？哪两个样本统计量分别替代了 $P^- H^{\mathrm T}$ 与 $H P^- H^{\mathrm T} + R$？
2. 在 §4 极坐标算例中，为什么 EKF 的 $E[y]$ 偏高、纵向方差被严重低估 $74\%$？为什么 UKF 的纵向方差也依然高估了 $16\%$ 而不是零误差？
3. 标准 UKF 在真机跑了几分钟后突然报 Cholesky 分解失败，按什么顺序排查三个根因？
4. 为什么把 $\alpha$ 从 $0.5$ 压小到 $10^{-3}$ 往往会让嵌入式单精度 UKF 变得更差而不是更准？

??? example "参考解析"
    1. 利用成对穿行点云的样本外积算出状态-观测交叉协方差 $P_{xz}$（替代 $P^- H^{\mathrm T}$）与创新协方差 $S = P_{zz} + R$（替代 $H P^- H^{\mathrm T} + R$），由线性 MMSE 准则直接闭合为 $K = P_{xz} S^{-1}$。
    2. 极坐标圆弧带向圆心内弯，真实质心内缩至 $1.9385\,\mathrm{m}$ 且两翼弯曲拉开纵向方差；EKF 沿顶点切线线性化完全丢失曲率。UKF 虽精确捕获了二阶曲率均值，但输出协方差只是加权样本近似，$\beta=2$ 仅在轴向匹配四阶峰度，无法消除高阶交叉曲率误差。
    3. 按顺序排查：① $\alpha$ 是否过小导致负中心权重放大量级与舍入；② 减法更新 $P^- - K S K^{\mathrm T}$ 是否累积浮点误差破坏正定（应升级 SR-UKF）；③ 状态向量是否混入过参数化四元数导致秩亏（应改用切空间 UKF-M）。
    4. $n=2, \kappa=0, \alpha=10^{-3}$ 时 $n+\lambda = 2\times 10^{-6}$，中心点权重 $W_0^{(m)} \approx -10^6$、轴向权重 $+2.5\times 10^5$，加权重构退化为大数相消，将浮点舍入误差放大六个数量级。

---

## 参考资料

- Julier, S. J., & Uhlmann, J. K. A New Extension of the Kalman Filter to Nonlinear Systems. *Proc. SPIE*, 1997.
- Wan, E. A., & van der Merwe, R. The Unscented Kalman Filter for Nonlinear Estimation. *IEEE AS-SPCC*, 2000.
- van der Merwe, R., & Wan, E. A. The Square-Root Unscented Kalman Filter for State and Parameter-Estimation. *IEEE ICASSP*, 2001.
- Hertzberg, C., et al. Integrating Generic Sensor Fusion Algorithms with Sound State Representations Through Encapsulation of Manifolds. *Information Fusion*, 2013.（UKF-M 流形框架）
