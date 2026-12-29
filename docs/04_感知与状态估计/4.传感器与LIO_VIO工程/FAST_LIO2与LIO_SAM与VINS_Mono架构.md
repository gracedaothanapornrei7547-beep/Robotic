# FAST-LIO2、LIO-SAM 与 VINS-Mono 架构精解

!!! abstract "本章定位"
    - **核心问题**：面对同一类“预测观测与实测之差”的几何残差，FAST-LIO2、LIO-SAM 与 VINS-Mono 分别保留多少历史帧、如何控制矩阵求解规模、能否执行回环纠偏，以及在四足平台上应如何选型适配？
    - **输入 / 输出**：时间对齐且去畸变的点云/图像与高频 IMU 序列 $\to$ 实时紧耦合里程计与局部/全局地图。
    - **前置依赖**：[传感器接入、时间同步与点云去畸变](传感器同步与点云去畸变.md)、[误差状态卡尔曼滤波（ESKF）](../1.滤波式状态估计/误差状态卡尔曼滤波ESKF.md)、[滑动窗口与边缘化（Schur 补）](../3.优化式状态估计/滑动窗口与边缘化Schur补.md)。
    - **后续与验证**：下游接入 [Odometry、TF 树、高程图接口与系统排障手册](Odometry_TF_高程图与排障.md)；数值验算见 `code/estimation/test_state_estimation.py`（`test_lio_vio_geometry_woodbury_and_mahony_gating`）。

把机器狗牵进一条五十米长、两侧贴着光滑玻璃墙的办公走廊，你会撞上一个极其反直觉的现象：即使你把雷达降采样放开，让每一帧 Scan-to-Map 匹配塞满一万个甚至两万个墙面点，里程计在走廊前进方向上的估计依然会不断滞后打滑；可只要走廊尽头出现一扇推门，哪怕只有两百个尽头门框点进入视场，前向滑移立刻戛然而止。

另一个工程谜题同样令人着迷：一帧点云上千个残差，如果直接套用标准卡尔曼增益公式 $K = P^- H^{\mathrm T}(H P^- H^{\mathrm T} + R)^{-1}$，光是对 $1000\times 1000$ 的矩阵求逆就需要十亿次浮点运算，机载 CPU 瞬间过载；然而 FAST-LIO2 却能在嵌入式平台以 $100\,\mathrm{Hz}$ 稳稳跑完多轮迭代。

这两件事的背后，分别是**信息矩阵几何退化**与**Woodbury 逆形式降维**——看透了这两层数学底座，FAST-LIO2、LIO-SAM 与 VINS-Mono 三大经典框架的骨架差异也就豁然开朗。

---

## 1. 共性前端底座：Scan-to-Map 残差与长走廊退化 {: .derivation-heading }

拿到上一篇交付的去畸变刚体点云后，现代激光惯性里程计不再使用容易累积误差的帧间匹配（Scan-to-Scan），而是将当前帧点云与局部历史子地图配准（Scan-to-Map），把过去数十帧沉淀出的几何轮廓作为统一锚定基准。无论是直接点云流派还是特征提取流派，这一步都在求解同一类带右扰动的非线性最小二乘残差。

### 1.1 点到平面残差与右扰动雅可比

设第 $i$ 个去畸变激光点在雷达系下的坐标为 $p_i \in \mathbb{R}^3$（单位 $\mathrm{m}$），当前待优化姿态与平移 $(R, t) \in SO(3) \times \mathbb{R}^3$ 将其投影至局部地图系：$p_i^W = R p_i + t$。在局部地图中搜索其近邻点拟合出一张局部平面，该平面过参考锚点 $q_i$、单位法向量为 $n_i$（$\|n_i\|_2 = 1$）。点到平面的有符号距离即残差：

$$
r_i(R, t) = n_i^{\mathrm T}\bigl(R p_i + t - q_i\bigr) \tag{1}
$$

为了用高斯-牛顿或迭代 ESKF 求解，必须计算残差对六维切空间扰动 $[\delta t^{\mathrm T},\; \delta\theta^{\mathrm T}]^{\mathrm T}$ 的一阶灵敏度。注意坐标系的细节：$\delta t$ 处于地图系（世界系）下的平移扰动，而旋转右扰动 $R^+ = R\operatorname{Exp}([\delta\theta]_\times) \approx R(I + [\delta\theta]_\times)$ 中的 $\delta\theta$ 处于机体系（局部系）下，两者不可混用。将扰动代入式 (1) 展开：

$$
\begin{aligned}
r_i(R^+, t^+)
&\approx n_i^{\mathrm T}\bigl(R(I + [\delta\theta]_\times)p_i + t + \delta t - q_i\bigr) \\
&= r_i(R, t) + n_i^{\mathrm T}\delta t + n_i^{\mathrm T} R\,[\delta\theta]_\times p_i \\
&= r_i(R, t) + n_i^{\mathrm T}\delta t - n_i^{\mathrm T} R\,[p_i]_\times\,\delta\theta
\end{aligned}
$$

最后一步利用叉乘反交换律 $[\delta\theta]_\times p_i = -[p_i]_\times \delta\theta$，直接读出平移雅可比 $J_{i,t} = n_i^{\mathrm T}$ 与旋转雅可比 $J_{i,\theta} = -n_i^{\mathrm T} R [p_i]_\times$（图 1）。平移方向上，沿平面切向滑动完全不改变残差，只有法向分量贡献约束；旋转方向上，距离原点越远的点（杆臂 $[p_i]_\times$ 越大）对角误差越敏感。

![点到平面残差几何意义与雅可比灵敏度](../../assets/figures/lio_point_plane_residual.svg)

*图 1　点到平面残差与切空间雅可比：平移雅可比仅投影于平面法向 $n_i$，旋转雅可比则受杠杆臂 $[p_i]_\times$ 调制。*

用一组手算数值验算其符号与量级：取 $R = I_3$、$p_i = (3, 1, 0)^{\mathrm T}\,\mathrm{m}$、$q_i = (3.2, 1, 0)^{\mathrm T}\,\mathrm{m}$、$n_i = (1, 0, 0)^{\mathrm T}$。由式 (1) 得 $r_i = -0.2\,\mathrm{m}$，雅可比 $J_{i,t} = [1, 0, 0]$、$J_{i,\theta} = -[0, 0, 1]$。施加偏航微扰 $\delta\theta = (0, 0, 0.01)^{\mathrm T}\,\mathrm{rad}$，线性预测残差变化 $-0.01\,\mathrm{m}$；精确旋转后的点坐标变为 $(2.98985, 1.02995, 0)^{\mathrm T}$，精确残差为 $-0.21015\,\mathrm{m}$，仅相差 $0.00015\,\mathrm{m}$ 的二阶小量。

### 1.2 长直走廊退化：为什么点数翻倍依然滑移

将单帧 $m$ 个点面残差对三维平移的信息矩阵子块（Hessian 平移子块）累加起来：

$$
H_{tt} = \sum_{i=1}^{m} J_{i,t}^{\mathrm T} J_{i,t} = \sum_{i=1}^{m} n_i n_i^{\mathrm T} \in \mathbb{R}^{3\times 3} \tag{2}
$$

当机器人行进在沿 $X$ 轴延伸的长直光滑走廊中时，两侧墙面、地面和天花板的法向量全部分布在 $Y$-$Z$ 平面内，严格满足 $n_i^{\mathrm T} e_x \approx 0$。代入式 (2) 得：

$$
\begin{aligned}
e_x^{\mathrm T} H_{tt} e_x &= \sum_{i=1}^{m} (n_i^{\mathrm T} e_x)^2 \approx 0 \\
\Longrightarrow\quad \lambda_{\min}(H_{tt}) &\to 0
\end{aligned}
$$

正如开篇的故障现场所揭示的（图 2）：若一万个点中有 $6000$ 个落在两侧墙（法向 $\pm Y$）和 $4000$ 个落在地面/顶板（法向 $\pm Z$），信息矩阵为 $H_{tt} = \operatorname{diag}(0, 6000, 4000)$。即使你把激光点云密度翻倍成两万个点，$H_{tt}$ 也只是变成 $\operatorname{diag}(0, 12000, 8000)$——零特征值依然纹丝不动！唯有补进 $200$ 个尽头门墙点（法向 $\pm X$），矩阵才会恢复满秩 $\operatorname{diag}(200, 6000, 4000)$。

![长直走廊几何退化与信息矩阵特征值](../../assets/figures/lio_corridor_degeneracy.svg)

*图 2　长直走廊几何退化机理：几何可观测性取决于法向量能否张满三维空间，与点云数量无关；缺乏前向法向分量时 $H_{tt}$ 沿前进轴严格秩亏。*

因此，<span class="ekf-key">几何退化是物理观测信息的缺失，不是求解器或降采样的锅</span>。一旦退化发生，必须依靠惯性先验、轮式/腿式本体里程计或前视相机特征去填补前向梯度。

---

## 2. FAST-LIO2：迭代 ESKF、逆形式降维与 `ikd-Tree`

理解了共性残差后，再看三大架构的分水岭。FAST-LIO2 放弃了显式提取边缘与平面特征的耗时分类，直接把降采样后的去畸变点送入增量近邻树寻找局部平面，并将全部几何残差塞进一个单帧**迭代误差状态卡尔曼滤波器（IEKF）**（图 3）。

![FAST-LIO2 数据流与迭代滤波闭环](../../assets/figures/fastlio2_architecture.svg)

*图 3　FAST-LIO2 架构：单状态迭代 ESKF 递推，历史点云沉淀于 `ikd-Tree` 增量空间索引，原版不含多帧位姿窗口与全局回环。*

在开源代码中，FAST-LIO2 的状态流形共 $24$ 维（含姿态、位置、速度、陀螺/加计零偏、重力方向以及雷达-IMU 外参旋转与平移），而重力被约束在单位球面 $S^2$（仅 $2$ 个局部自由度），因此**实际的误差状态维数为 $n = 23$**（网上常见“18 维”说法仅指去掉外参与重力估计的简化变体，与原版代码不符）。

### 2.1 Woodbury 逆形式增益：把十亿次求逆压缩为万次级

当单帧点面约束达到 $m = 1000$ 维时，标准卡尔曼增益 $K = P^- H^{\mathrm T}(H P^- H^{\mathrm T} + R)^{-1}$ 需要对 $1000\times 1000$ 的创新协方差矩阵求逆，立方复杂度高达 $m^3 = 10^9$。利用观测噪声相互独立（$R = \operatorname{diag}(r_1, \dots, r_m)$）及 $n \ll m$ 的结构特征，从矩阵恒等式出发：

$$
\begin{aligned}
\bigl((P^-)^{-1} + H^{\mathrm T} R^{-1} H\bigr) P^- H^{\mathrm T}
&= H^{\mathrm T} + H^{\mathrm T} R^{-1} H P^- H^{\mathrm T} \\
&= H^{\mathrm T} R^{-1}\bigl(R + H P^- H^{\mathrm T}\bigr)
\end{aligned}
$$

两端左乘 $\bigl((P^-)^{-1} + H^{\mathrm T} R^{-1} H\bigr)^{-1}$、右乘 $(R + H P^- H^{\mathrm T})^{-1}$，即得与标准卡尔曼增益代数完全等价的**信息/逆形式增益**：

$$
K = \Big((P^-)^{-1} + H^{\mathrm T} R^{-1} H\Big)^{-1} H^{\mathrm T} R^{-1} \tag{3}
$$

我们来细算这笔账（图 4）：式 (3) 将矩阵求逆规模从 $m \times m$ 锁定在固定低维 $n \times n$（求逆运算量从 $1000^3 = 10^9$ 降至 $23^3 \approx 1.2\times 10^4$，单项降幅达五个数量级），而总计算量的主项转为逐点外积累加 $H^{\mathrm T} R^{-1} H = \sum_i J_i^{\mathrm T} r_i^{-1} J_i$（约 $m n^2 = 1000 \times 529 \approx 5.3\times 10^5$ 次乘法，随点数 $m$ 线性增长）。==正是“固定小矩阵求逆 + 线性逐点累加”，让 FAST-LIO2 在机载 CPU 上以毫秒级延迟跑完多轮迭代重线性化==。

![Woodbury 逆形式增益的计算代价压缩对比](../../assets/figures/fastlio_woodbury_speedup.svg)

*图 4　FAST-LIO2 逆形式增益等价改写：求逆维度锁定为 $n \times n$，总代价转由 $O(m n^2)$ 的逐点矩阵累加主导。*

### 2.2 源码关键锚点与 `curvature` 字段陷阱

二次开发与排查源码时，重点盯防五个核心环节：`sync_packages()`（点云与 IMU 时间切片包裹对齐）、`IMU_Processing.hpp`（静止重力初始化与反向去畸变）、`update_iterated_dyn_share_modified()`（IKFoM 流形迭代更新，每轮重搜近邻重新拟合平面）、`map_incremental()`（维护局部移动盒与 `ikd-Tree` 增量增删）以及 `publish_odometry()`（发布 `camera_init -> body`，注意 `body` 指内置 IMU 系而非机械中心 `base_link`）。

!!! warning "工程陷阱：curvature 字段借用约定"
    许多预处理实现借用 `PointXYZINormal` 的 `curvature` 字段暂存逐点相对时间偏移 $\Delta t_i$（不同驱动版本的单位可能是秒、毫秒或微秒），而非几何曲率。**绝对不可将该字段清零**——清零等于彻底摧毁去畸变时间轴。

---

## 3. LIO-SAM：双因子图分工与 MID360 适配红线

FAST-LIO2 把全部历史轨迹压缩进 `ikd-Tree` 地图点，因而无法在回环闭合时回头修正历史姿态；LIO-SAM 则走向了反面：借助 GTSAM 维护“一慢一快”两张耦合因子图（图 5），既支持全局回环平滑，又保住高频里程计输出。

![LIO-SAM 双因子图协同数据流](../../assets/figures/liosam_dual_graph.svg)

*图 5　LIO-SAM 双因子图架构：低频大图（`mapOptmization`）维护关键帧位姿图、GPS 与回环平滑历史；高频小图（`imuPreintegration`）融合预积分与大图校正位姿输出高频里程计。*

具体包含三层递进模块（注意官方源码文件名 `mapOptmization.cpp` 拼写确实少一个 `i`）：

1. **前端 Scan-to-Map 局部匹配**：按旋转雷达线束曲率提取边缘与平面特征，用边缘点到线残差 $(I - d_i d_i^{\mathrm T})(R p_i + t - q_i)$ 与式 (1) 点面残差计算当前关键帧局部位姿。
2. **全局位姿因子图（大图）**：在关键帧速率（约 $1\text{--}2\,\mathrm{Hz}$）下，联合相邻里程计约束、回环因子与可选 GPS 因子执行 iSAM2 增量平滑，闭合时把累积误差沿全路径摊平。
3. **高频 IMU 预积分图（小图）**：接收大图下发的关键帧校正位姿，与 IMU 预积分因子融合重置零偏，以原生 IMU 频率（官方推荐 $\ge 200\,\mathrm{Hz}$）输出平滑里程计并反哺下一帧去畸变初值。

!!! warning "原版 LIO-SAM 接入 Livox MID360 的两道硬件阻断"
    - **非重复花瓣扫描缺少线束通道**：原版特征提取强依赖 Velodyne/Ouster 等机械旋转雷达的规则线束号（`ring`）与单调方位角投影。MID360 属于非重复扫描准固态雷达，直接接入原版会导致提特征空集甚至内存越界，必须使用 MID360 专用适配分支。
    - **内置六轴 IMU 缺少初始姿态四元数**：原版官方配置明确要求**九轴 IMU**（利用磁力计/内置融合四元数初始化 Roll/Pitch 并对齐 GPS 偏航）；MID360 仅内置六轴 IMU（仅角速度与比力），不修改初始化逻辑无法启动。

---

## 4. VINS-Mono：视觉滑窗重投影与 4-DoF 规范闭合

当机器人因载重或成本限制无法搭载 3D LiDAR 时，VINS-Mono 提供了另一条经典的优化式紧耦合路径：前端通过 KLT 光流追踪稀疏角点，后端在固定滑动窗口内联合求解相机-IMU 预积分约束、视觉重投影残差与 Schur 补边缘化先验（配 FEJ 锁死零空间），再由词袋模型（DBoW2）触发全局闭环（图 6）。

![VINS-Mono 滑动窗口与四自由度全局位姿图](../../assets/figures/vins_mono_architecture.svg)

*图 6　VINS-Mono 架构：上行固定滑窗以 Schur 补边缘化旧帧并锁定 FEJ；下行词袋回环仅在四自由度 $(x, y, z, \psi)$ 位姿图上消除长程漂移。*

### 4.1 针孔重投影残差与深度退化

设三维路标在世界系下的坐标为 $P_W \in \mathbb{R}^3$，经机身位姿 $T_{WB}$ 与相机-机身外参 $T_{BC}$ 变换至相机系：$P_C = (T_{WB} T_{BC})^{-1} P_W = (X, Y, Z)^{\mathrm T}$。通过针孔投影模型 $\pi(P_C) = [f_x X/Z + c_x,\; f_y Y/Z + c_y]^{\mathrm T}$ 与光流实测像素坐标 $z_{\mathrm{pixel}}$ 作差，即得视觉重投影残差：

$$
r_{\mathrm{visual}} = z_{\mathrm{pixel}} - \pi(P_C) \tag{4}
$$

取典型参数 $f_x = f_y = 400\,\mathrm{px}$、主点 $(320, 240)$、路标 $P_C = (0.5, -0.25, 2.0)^{\mathrm T}\,\mathrm{m}$，理论投影为 $(420, 190)\,\mathrm{px}$；若实测像素为 $(421.5, 189)$，残差为 $(1.5, -1)\,\mathrm{px}$。其对相机坐标的雅可比为 $\partial u / \partial X = f_x / Z = 200\,\mathrm{px/m}$、$\partial u / \partial Z = -f_x X / Z^2 = -50\,\mathrm{px/m}$——注意像素敏感度与深度 $Z$ 成反比，远处路标几乎无法提供尺度约束，这正是单目视觉必须依靠 IMU 加速度激励才能恢复绝对尺度的根本原因。

### 4.2 为什么全局位姿图只优化四个自由度

在视觉-惯性系统中，IMU 测量的重力矢量将世界系铅垂方向强力锁定，因此横滚角（Roll）与俯仰角（Pitch）在局部滑窗内始终强可观，不会随时间累积漂移。真正存在规范自由度零空间、会沿长途行进产生累积漂移的，只有三维全局平移与绕重力轴的偏航角（Yaw）：

$$
\begin{aligned}
\text{VINS-Mono 全局位姿图优化变量} &= (x,\; y,\; z,\; \psi), \\
\text{Roll / Pitch} &\text{ 由重力锁定冻结}
\end{aligned} \tag{5}
$$

在四足平台上部署 VIO 必须遵守两条硬件红线：第一，小跑落足高频冲击会引发卷帘快门相机的果冻畸变并撕裂光流，务必选用**硬件全局快门同步相机**并加装橡胶减振垫；第二，在暗光或纯白墙面场景，式 (4) 缺失梯度特征，退化机理与长直走廊的式 (2) 完全同源，需由本体腿式里程计或激光前端兜底。

---

## 5. 三大架构选型决策与开机三核对

| 选型维度 | FAST-LIO2 | LIO-SAM（原版） | VINS-Mono |
|---|---|---|---|
| **核心引擎与延迟** | 23 维迭代 ESKF，延迟最低且单帧耗时最稳定 | 双因子图（iSAM2），回环触发时有计算尖峰 | 固定滑窗（Ceres）+ 4-DoF 位姿图 |
| **最佳传感器配置** | MID360 / 固态或机械 3D LiDAR + 6 轴 IMU | 机械旋转 LiDAR + 9 轴 IMU（+ GPS） | 硬件同步全局快门相机 + 6 轴 IMU |
| **历史回环能力** | 原版无完整回环（需外挂低频位姿图节点） | 原生内置回环与 GPS 融图 | 原生内置词袋回环 |
| **四足平台推荐角色** | **搭载 MID360 时的局部高频前端首选** | 户外大范围机械雷达建图与巡检 | 无激光雷达预算时的轻量视觉方案 |

对于搭载 Livox MID360 与机载工控机（如 Jetson Orin）的四足平台，工业界最稳健的组合是：**用 FAST-LIO2 承担局部 $10\text{--}200\,\mathrm{Hz}$ 连续前端**，直接向下游提供无跳变 `odom -> base_link` 与去畸变点云高程图；若任务需要跨楼层长距离零漂闭环，则由外部独立低频位姿图节点维护 `map -> odom`，彻底防止回环重算阻塞高频平衡控制。

开机试跑前务必核对三项基础参数：（1）外参矩阵方向约定（$T_{BL}$ 还是 $T_{LB}$）；（2）逐点时间偏移字段 `offset_time` / `curvature` 的时间单位倍率；（3）IMU 静止加速度读数基准是 $9.81\,\mathrm{m/s^2}$ 还是归一化 $1.0\,g$。

---

## 6. 总结与自测题

FAST-LIO2、LIO-SAM 与 VINS-Mono 消费的都是“预测减去实测”的残差模型，它们真正的差别在于**历史保留与计算组织方式**：FAST-LIO2 只更新当前状态并借助 Woodbury 恒等式换取极致实时性；LIO-SAM 拆出双因子图兼顾全局回环与高频输出；VINS-Mono 用滑动窗口 Schur 补与 4-DoF 位姿图解决单目视觉-惯性的尺度与重力对齐。无论选用哪一套，一旦前端观测失去方向梯度（长走廊或白墙），求解器都无法凭空变出可观测性。

### 自测题

1. `ikd-Tree` 和因子图分别解决什么问题？为什么说 FAST-LIO2 不是因子图优化算法？
2. 在一条五十米长直走廊里扫描两万个点，为何前进方向里程计依然滑移？式 (3) 的 Woodbury 逆形式能否改善这种滑移？请结合式 (2) 特征值说明。
3. 将内置六轴 IMU 的 Livox MID360 直接塞进原版 LIO-SAM，为什么仅修改配置文件往往会崩溃或初始化失败？
4. 为什么 VINS-Mono 的全局位姿图只优化 $(x, y, z, \psi)$ 四个自由度，而强行优化全 6-DoF 反而有害？

??? example "参考解析"
    1. `ikd-Tree` 是三维空间点云的增量 $k$-d 树索引结构，用于加速近邻搜索与局部平面拟合；因子图则表达多时刻关键帧状态与测量因子之间的联合概率约束。FAST-LIO2 只维护单个当前误差状态执行迭代 ESKF，历史轨迹仅沉淀在静态点云地图中而不回溯优化历史位姿，因此属于纯滤波算法。
    2. 走廊两侧墙面与地面的法向量全部分布在 $Y$-$Z$ 平面内，沿前进轴 $X$ 方向投影为零，导致式 (2) 的 $H_{tt}$ 在前进轴特征值 $\lambda_{\min} \approx 0$；点云数量翻倍只会放大横向与垂向特征值，无法把零特征值变非零。式 (3) 是严格的代数等价改写，只压缩求逆维度，不能凭空产生缺失的几何梯度。
    3. 存在两道结构性阻断：一是原版前端按机械雷达规则线束号（`ring`）与水平方位角投影提取特征，MID360 为非重复花瓣扫描；二是原版初始化强依赖九轴 IMU 提供的绝对姿态四元数，而 MID360 仅内置六轴 IMU。
    4. 重力加速度的强约束使横滚与俯仰角在滑窗内已经强可观，只有三维平移和绕重力轴偏航角构成 4 维不可观规范零空间（式 (5)）。若在回环位姿图中强行优化 6-DoF，回环误差会反过来拉扯并污染原本已由重力精确对齐的横滚与俯仰姿态。

---

## 参考资料

- Xu, W., Cai, Y., He, D., Lin, J., & Zhang, F. FAST-LIO2: Fast Direct LiDAR-Inertial Odometry. *IEEE Transactions on Robotics*, 2022.
- Shan, T., Englot, B., Meyers, D., Wang, W., Ratti, C., & Rus, D. LIO-SAM: Tightly-Coupled Lidar Inertial Odometry via Smoothing and Mapping. *IEEE/RSJ IROS*, 2020.
- Qin, T., Li, P., & Shen, S. VINS-Mono: A Robust and Versatile Monocular Visual-Inertial State Estimator. *IEEE Transactions on Robotics*, 2018.
- Cai, Y., Xu, W., & Zhang, F. ikd-Tree: An Incremental K-D Tree for Robotic Applications. *arXiv:2102.10808*, 2021.
