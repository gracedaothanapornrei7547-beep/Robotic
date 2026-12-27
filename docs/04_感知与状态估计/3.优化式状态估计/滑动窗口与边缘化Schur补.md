# 滑动窗口与边缘化（Schur 补）

!!! abstract "本章定位"
    - **核心问题**：当滑动窗口长度固定、最老关键帧必须移出时，如何在不丢失全局锚定与历史置信度的前提下，将老帧承载的约束无损压缩为保留帧上的先验因子，并守住长期滚动下的计算稀疏性与可观测性零空间？
    - **输入 / 输出**：滑窗正规方程分块矩阵 $(H, b)$ 与待移出变量集合 $x_m$ $\to$ Schur 补边际先验 $(H_{\mathrm{prior}}, b_{\mathrm{prior}})$、重构冻结先验因子 $(J_{\mathrm{prior}}, e_{\mathrm{prior},0})$ 及 FEJ 雅可比规范。
    - **前置依赖**：[IMU 预积分与因子图联合优化](IMU预积分与因子图联合优化.md)。
    - **后续与验证**：下游由 [回环检测、位姿图优化与滤波对照](回环检测位姿图与滤波对照.md) 消除长程累积漂移；数值验算见 `code/estimation/test_state_estimation.py`（`test_schur_complement_and_loop_closure` 与 `test_opt_preintegration_residual_and_schur_fillin_svd`）。

即使有块稀疏正规方程与 IMU 预积分保驾护航，全轨迹因子图一旦跑上几个小时，成千上万个关键帧与路标点依然会把机载内存与实时预算吃光。以 VINS-Mono、OKVIS 为代表的实时滑动窗口优化器，只允许窗口内常驻最近 $W$ 个关键帧——每滑进一帧新关键帧，就必须把最老的那一帧踢出窗口：$\{x_0, x_1, x_2\} \to \{x_1, x_2, x_3\}$。

但怎么把 $x_0$ 请出门，却藏着两起足以摧毁整套定位系统的暗礁：**直接删边丢点**会瞬间抹掉整条轨迹钉在世界坐标系里的绝对锚定，让剩余窗口退化成自由漂移的孤岛；而如果草率把所有老帧与共视路标一起边缘化，或者在后续迭代中随意刷新线性化基点，系统又会在几分钟后突然**因 Fill-in 稠密化卡死**，或者**在纯 VIO 中凭空泄漏出虚假的偏航可观测信息**，把好端端的直线轨迹掰弯。

---

## 1. 为什么不能直接删除滑出窗口的老帧

相邻关键帧之间的 IMU 预积分因子和视觉共视约束只表达**相对关系** $T_i^{-1} T_j$，它们本身对绝对坐标原点与绕重力轴的偏航角没有任何约束力。真正把整条局部轨迹钉在世界系中的一元绝对先验与历史积累置信度，恰恰挂在最早进入窗口的老帧 $x_0$ 身上（图 1）。

![直接删帧失忆与边缘化先验转交对比](../../assets/figures/sw_delete_vs_marginalize.svg)

*图 1　直接删帧与边缘化对比：直接移除 $x_0$ 及其相连边会连带销毁全局锚定（左）；边缘化则在消去 $x_0$ 的同时，将其历史约束精确压缩为挂载在保留变量上的先验因子（右）。*

概率论给出唯一严密的解决动作——对移出变量 $x_m$ 执行**边缘积分**：

$$
p(x_r \mid Z) = \int p(x_m, x_r \mid Z)\,dx_m
$$

其中 $x_r$ 为留在窗口内的保留状态，$Z$ 为全部历史量测。积分将 $x_m$ 的信息投影成一条加在 $x_r$ 上的边际先验分布。注意，受此次投影影响的仅限于与 $x_m$ 有因子边直接相连的保留变量（即 $x_m$ 的 Markov 毯）；与 $x_m$ 无连接的变量分布不受任何影响。在线性化正规方程中，这一概率积分对应的精确代数操作就是 **Schur 补（Schur Complement）**。

---

## 2. Schur 补分块消元与先验因子重构 {: .derivation-heading }

### 2.1 分块高斯消元推导边际先验

沿用右扰动约定，围绕当前滑窗基准点线性化后，Gauss-Newton 二次代价模型为 $F(\Delta x) \approx F_0 + g^{\mathsf T}\Delta x + \tfrac{1}{2}\Delta x^{\mathsf T} H \Delta x$，其驻点正规方程为 $H\Delta x = b$（其中 $b = -g$）。将变量增量为按“待边缘化 $m$”与“保留 $r$”重新排块（$\Delta x_m \in \mathbb{R}^{n_m},\; \Delta x_r \in \mathbb{R}^{n_r}$）：

$$
\begin{aligned}
\begin{bmatrix} H_{mm} & H_{mr} \\ H_{rm} & H_{rr} \end{bmatrix}
\begin{bmatrix} \Delta x_m \\ \Delta x_r \end{bmatrix}
&=
\begin{bmatrix} b_m \\ b_r \end{bmatrix}, \\
H_{rm} &= H_{mr}^{\mathsf T}
\end{aligned}
$$

展开成上下两行线性方程组：

$$
\begin{aligned}
H_{mm}\Delta x_m + H_{mr}\Delta x_r &= b_m && \text{（待移出状态方程）} \\
H_{rm}\Delta x_m + H_{rr}\Delta x_r &= b_r && \text{（保留状态方程）}
\end{aligned}
$$

假设待消主子块 $H_{mm} \succ 0$ 严格正定。从第一行解出待消变量增量 $\Delta x_m = H_{mm}^{-1}(b_m - H_{mr}\Delta x_r)$，代回第二行并合并 $\Delta x_r$ 项：

$$
\begin{aligned}
H_{rm} H_{mm}^{-1} b_m - H_{rm} H_{mm}^{-1} H_{mr}\Delta x_r + H_{rr}\Delta x_r &= b_r \\
\left(H_{rr} - H_{rm} H_{mm}^{-1} H_{mr}\right)\Delta x_r &= b_r - H_{rm} H_{mm}^{-1} b_m
\end{aligned}
$$

由此直接提取出保留变量所获得的**边际先验信息矩阵（Schur 补）**与**边际先验右端向量**（图 2）：

$$
\begin{aligned}
H_{\mathrm{prior}} &= H_{rr} - H_{rm} H_{mm}^{-1} H_{mr},\\
b_{\mathrm{prior}} &= b_r - H_{rm} H_{mm}^{-1} b_m.
\end{aligned} \tag{1}
$$

![Schur 补分块消元结构图](../../assets/figures/sw_schur_marginalization.svg)

*图 2　Schur 补分块高斯消元：将待消主块 $H_{mm}$ 与耦合块 $H_{mr}$ 的统计约束通过代数消元回代进保留块，产出先验矩阵对 $(H_{\mathrm{prior}}, b_{\mathrm{prior}})$。*

由联合高斯分布的分块求逆恒等式（当 $H = \Sigma^{-1} \succ 0$ 时）：

$$
\left(H_{\mathrm{prior}}\right)^{-1} = \left(H_{rr} - H_{rm} H_{mm}^{-1} H_{mr}\right)^{-1} = \Sigma_{rr} \tag{2}
$$

式 (2) 精确刻画了“无损”的物理边界：**在线性高斯模型（或当前线性化点的二次近似）内部，Schur 补的逆严格等于保留变量的边际协方差**。同时由于扣除项 $H_{rm} H_{mm}^{-1} H_{mr} \succeq 0$，必有 $H_{\mathrm{prior}} \preceq H_{rr}$——积分掉老帧不确定度后的边际确定性，必然不大于“假定老帧真值精确已知”时的条件确定性 $H_{rr}$。

必须牢记三条失效边界：（1）真实测量残差非线性，式 (1) 一旦生成便将当时被消因子的线性化点永久冻结，状态偏离越远该先验越陈旧；（2）若 $H_{mm}$ 奇异（例如待消帧包含了未锚定的规范自由度），不能直接求逆或硬套伪逆，须先锚定或调整消元子集；（3）为控制算力主动丢弃部分约束边属于有损截断，与式 (1) 的无损投影不能混为一谈。

### 2.2 特征分解重构为标准求解器因子

非线性优化库（如 Ceres、GTSAM）要求每个因子提供残差向量与雅可比矩阵，而不是直接输入 $(H_{\mathrm{prior}}, b_{\mathrm{prior}})$。为此对对称化后的 $\tilde H_{\mathrm{prior}} = \frac{1}{2}(H_{\mathrm{prior}} + H_{\mathrm{prior}}^{\mathsf T})$ 执行特征分解 $\tilde H_{\mathrm{prior}} = U\Lambda U^{\mathsf T}$（图 3）。

![先验因子特征分解重构流水线](../../assets/figures/sw_prior_reconstruct.svg)

*图 3　边际先验因子重构流水线：截断数值零空间特征值后分解出冻结雅可比 $J_{\mathrm{prior}}$ 与基准初残差 $e_{\mathrm{prior},0}$，此后残差随保留状态线性推移。*

仅保留特征值 $\lambda_i > \varepsilon$（相对截断阈值约 $\lambda_{\max} \times 10^{-8}$）的 $k$ 个有效方向以避免 $\Lambda^{-1/2}$ 放大舍入误差，构造成冻结先验雅可比 $J_{\mathrm{prior}} \in \mathbb{R}^{k\times n_r}$ 与基准初残差 $e_{\mathrm{prior},0} \in \mathbb{R}^k$：

$$
\begin{aligned}
J_{\mathrm{prior}} &= \Lambda^{1/2} U^{\mathsf T}, && J_{\mathrm{prior}}^{\mathsf T} J_{\mathrm{prior}} = \tilde H_{\mathrm{prior}},\\
e_{\mathrm{prior},0} &= -\Lambda^{-1/2} U^{\mathsf T} b_{\mathrm{prior}}, && J_{\mathrm{prior}}^{\mathsf T} e_{\mathrm{prior},0} = -b_{\mathrm{prior}}.
\end{aligned} \tag{3}
$$

当后续滑窗迭代将保留状态从边缘化基准点 $x_{r,0}$ 更新至 $x_r$ 时，先验因子保持 $J_{\mathrm{prior}}$ **永久冻结**，仅沿切空间偏移线性推进残差：

$$
e_{\mathrm{prior}}(x_r) = e_{\mathrm{prior},0} + J_{\mathrm{prior}}\left(x_r \boxminus x_{r,0}\right)
$$

其中 $\boxminus$ 为与右扰动列序匹配的流形差分。在数值实现上，严禁显式调用 `inv(Hmm)`，应通过 Cholesky 分解求解线性方程组 $H_{mm} X = H_{mr}$；若发现 $b_{\mathrm{prior}}$ 在被截断的零特征值方向存在非零分量，说明先验本身存在规范冲突。

---

## 3. 长期滚动的两大暗礁：Fill-in 与 FEJ

### 3.1 Fill-in 稠密化与 VINS-Mono 两级边缘化

当多帧保留状态 $x_1, x_2, x_3$ 彼此原本没有直接约束，但同时通过观测边连向同一枢纽老帧 $x_0$（星形图）时，对 $x_0$ 执行 Schur 消元会在保留块之间强行填入全连接非零项（Fill-in，图 4）：原本对角稀疏的 $H_{rr}$ 瞬间塌缩成一个稠密团（clique）。

以精确数字说明威力：设 $x_0$ 带先验权 $10$，并分别以权 $10$ 的边连向互不相连的 $x_1, x_2, x_3$，即 $H_{mm} = 40,\; H_{rm} = [-10, -10, -10]^{\mathsf T},\; H_{rr} = 10 I_3$。代入式 (1) 得：

$$
H_{\mathrm{prior}} = 10 I_3 - \frac{100}{40}\mathbf{1}\mathbf{1}^{\mathsf T} =
\begin{bmatrix} 7.5 & -2.5 & -2.5 \\ -2.5 & 7.5 & -2.5 \\ -2.5 & -2.5 & 7.5 \end{bmatrix}
$$

原本零元密布的矩阵立刻变成了对角 $7.5$、非对角全为 $-2.5$ 的稠密满阵（特征值 $[2.5, 10, 10]$）。

![星形因子图 Schur 消元引发的 Fill-in 稠密化](../../assets/figures/sw_fillin_star_graph.svg)

*图 4　Fill-in 稠密化机理：消去中心枢纽 $x_0$ 后，原本毫无直接联系的 $x_1, x_2, x_3$ 经由 Schur 补结成稠密全连接团。*

为防算力雪崩，VINS-Mono 采用**两级边缘化**策略以计算换取稀疏度：（1）**移出最老帧时**，仅同步边缘化只被该老帧及其少数邻帧观测的路标特征，直接丢弃跨越大量保留帧的长周期共视约束边，限制 Markov 毯尺寸；（2）**移出次新帧时**，若该帧视差不足非关键帧，则直接丢弃其视觉特征约束，仅保留相邻 IMU 预积分维持惯性连续，避免白白制造稠密交叉块。

### 3.2 线性化点漂移与 FEJ（First-Estimate Jacobians）

对于无磁力计、无 GPS 的纯 VIO，系统存在 4 维不可观零空间 $N(x)$：三维全局平移与绕重力轴的一维全局偏航角。对于任意线性化工作点 $x$，合法雅可比必须满足 $J(x) N(x) = 0$。

然而在滑窗长期滚动中，旧边缘化先验的雅可比与零空间方向 $N(x_{\mathrm{lin}})$ 已经被式 (3) 冻结在过去的工作点 $x_{\mathrm{lin}}$ 上；若干步后保留帧已被更新至新状态 $x_{\mathrm{now}}$，新进入的视觉与 IMU 因子若直接在新工作点 $x_{\mathrm{now}}$ 求导，其零空间方向变成 $N(x_{\mathrm{now}})$。当新旧雅可比叠加进正规方程 $H = J_{\mathrm{old}}^{\mathsf T}J_{\mathrm{old}} + J_{\mathrm{new}}^{\mathsf T}J_{\mathrm{new}}$ 时，共同零空间退化为交集 $\{v : J_{\mathrm{old}}v = 0 \text{ 且 } J_{\mathrm{new}}v = 0\}$——==一旦两个工作点对应的零空间发生夹角偏转，原本完全不可观的全局偏航角上就会凭空冒出非零特征值（虚假可观信息）==，表现为偏航协方差虚假坍缩、估计轨迹逐步扭曲（图 5）。

![FEJ 首次估计雅可比零空间对齐机理](../../assets/figures/sw_fej_nullspace_alignment.svg)

*图 5　FEJ 零空间对齐：关闭 FEJ 时新旧工作点零空间错位并泄漏虚假可观信息（左）；开启 FEJ 后新因子沿用历史基点求导，强制新旧零空间共线（右）。*

**FEJ（First-Estimate Jacobians）防线**：凡是已经参与过边缘化先验构建的状态变量，后续新因子在计算对其偏导时，一律锁定使用该变量首次线性化时的工作点 $x_{\mathrm{lin}}$ 来求雅可比 $J(x_{\mathrm{lin}})$；但**残差评估 $r(x_{\mathrm{now}})$ 仍采用最新状态，且状态照常迭代更新**。FEJ 本质上是以放弃少许局部线性化精度为代价，换取整个系统可观测性与零空间的一致性。

---

## 4. 两变量链手算验证方差守恒

用最小的一维两变量链检验 Schur 补的信息守恒性质（`test_schur_complement_and_loop_closure` 对齐，图 6）：设 $x_0 \sim \mathcal{N}(0, 0.01)$（先验权 $w_0 = 100$），测距边 $x_1 - x_0 = 1.0\,\mathrm{m}$ 的方差为 $0.04\,\mathrm{m^2}$（权 $w_{01} = 25$）。

![两变量链 Schur 补消元方差叠加验证](../../assets/figures/sw_numeric_chain.svg)

*图 6　两变量链边缘化：消去 $x_0$ 后，保留状态 $x_1$ 的等效先验方差精确等于起点先验方差与测距噪声方差之和（$0.01 + 0.04 = 0.05\,\mathrm{m^2}$）。*

总代价 $F(x_0, x_1) = \frac{1}{2}\cdot 100\, x_0^2 + \frac{1}{2}\cdot 25\,(x_1 - x_0 - 1.0)^2$ 的正规方程为：

$$
\begin{bmatrix} 125 & -25 \\ -25 & 25 \end{bmatrix}
\begin{bmatrix} x_0 \\ x_1 \end{bmatrix}
=
\begin{bmatrix} -25 \\ 25 \end{bmatrix}
$$

将 $x_0$ 边缘化（$H_{mm} = 125,\; H_{mr} = -25,\; H_{rr} = 25,\; b_m = -25,\; b_r = 25$），代入式 (1)：

$$
\begin{aligned}
H_{\mathrm{prior}} &= 25 - (-25)\cdot\frac{1}{125}\cdot(-25) = 20.0, \\
b_{\mathrm{prior}} &= 25 - (-25)\cdot\frac{1}{125}\cdot(-25) = 20.0.
\end{aligned}
$$

于是 $x_1$ 获得等效先验均值 $\hat x_1 = b_{\mathrm{prior}}/H_{\mathrm{prior}} = 1.0\,\mathrm{m}$，等效边际方差 $\sigma_1^2 = 1/H_{\mathrm{prior}} = 0.05\,\mathrm{m^2}$——恰好等于独立误差串联的物理总方差 $0.01 + 0.04 = 0.05\,\mathrm{m^2}$，也与联合协方差矩阵 $H^{-1} = \begin{bmatrix}0.01 & 0.01 \\ 0.01 & 0.05\end{bmatrix}$ 右下元素严格相等。

---

## 5. 常见工程红线与自测题

!!! warning "滑窗边缘化常见误区与红线"
    - **把 FAST-LIO2 的 `ikd-Tree` 局部点云地图混同于状态滑窗**：`ikd-Tree` 维护的是三维空间几何点，FAST-LIO2 本体是单帧 IEKF，并没有多帧状态滑窗与 Schur 补边缘化。
    - **移出最老帧时直接删节点和边**：瞬间丢弃全局先验锚定，使滑窗退化为自由漂移的相对链。
    - **在 Schur 补中直接调用 `inv(Hmm)`**：病态矩阵下显式求逆极易破坏对称性，务必使用 Cholesky 线性求解并对称化 $\frac{1}{2}(H + H^{\mathsf T})$。
    - **误以为开启 FEJ 会冻结保留状态更新**：FEJ 仅冻结新因子的**雅可比求导基点**，残差计算与状态变量本身照常在最新工作点更新。

### 自测题

1. 为什么滑动窗口移出最老关键帧 $x_0$ 时不能直接删除该节点和相连约束边？从全局锚定角度说明。
2. 为什么式 (1) 中的边际先验总满足 $H_{\mathrm{prior}} \preceq H_{rr}$？这两种矩阵各自对应概率论中的什么协方差之逆？
3. 当 50 个共视路标同时连接滑窗内多帧时，为什么将老帧和所有共视路标一起消元会引发计算雪崩？两级边缘化如何破解？
4. 在纯 VIO 系统中关闭 FEJ 会对不可观偏航角造成什么伤害？
5. 在 §4 算例中，若测距边方差改为 $0.09\,\mathrm{m^2}$ 其余不变，边缘化后 $x_1$ 的等效方差是多少？用 Schur 补与方差相加两种方式验证。

??? example "参考解析"
    1. 相邻视觉与预积分因子仅约束相对位姿差分，整个滑窗唯一的全局绝对锚定附着在最老帧 $x_0$ 的先验因子上。直接删除 $x_0$ 会让剩余窗口失去世界系基准，产生规范零空间并自由漂移（图 1）。
    2. 因 $H_{mm} \succ 0$ 时 $H_{rm} H_{mm}^{-1} H_{mr} \succeq 0$，故 $H_{\mathrm{prior}} \preceq H_{rr}$。$H_{rr}^{-1}$ 是“旧状态完全已知”时的条件协方差，而 $H_{\mathrm{prior}}^{-1} = \Sigma_{rr}$ 是旧状态不确定度被积分掉后的边际协方差，边际确定性不可能高于条件确定性。
    3. 消去中心老帧会在所有曾与之共视的保留帧之间填入非零耦合项（Fill-in，图 4），使原本带状稀疏的 Hessian 迅速稠密化。两级边缘化只边缘化少量局部路标、主动丢弃长周期共视连接，代价是有损截断部分跨帧约束换取实时计算边界。
    4. 新旧因子在错位的工作点求雅可比会导致它们的 4 维零空间不共线，叠加进 $H$ 后交集退化，在不可观的全局偏航角方向产生虚假可观信息，引发偏航协方差虚假缩小和轨迹整体歪斜（图 5）。
    5. 方差串联直觉：$\sigma_1^2 = 0.01 + 0.09 = 0.10\,\mathrm{m^2}$。Schur 补验证：$w_{01} = 1/0.09 = 100/9$，$H_{mm} = 100 + 100/9 = 1000/9$，$H_{\mathrm{prior}} = 100/9 - (100/9)^2 / (1000/9) = 10.0$，故 $\sigma_1^2 = 1/10.0 = 0.10\,\mathrm{m^2}$，均值仍为 $1.0\,\mathrm{m}$。

---

## 参考资料

- Sibley, G., Mei, C., Reid, I., & Newman, P. Adaptive Relative Bundle Adjustment. *IJRR*, 2010.
- Huang, G. P., Mourikis, A. I., & Roumeliotis, S. I. Observability-Based Rules for Designing Consistent EKF SLAM Estimators. *IJRR*, 2008.（FEJ 零空间一致性的奠基文献）
- Qin, T., Li, P., & Shen, S. VINS-Mono: A Robust and Versatile Monocular Visual-Inertial State Estimator. *IEEE Transactions on Robotics*, 2018.
- Barfoot, T. D. *State Estimation for Robotics*. Cambridge University Press, 2017.
