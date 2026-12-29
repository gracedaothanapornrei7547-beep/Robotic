# Odometry、TF 树、高程图接口与系统排障手册

!!! abstract "本章定位"
    - **核心问题**：状态估计器算出的位姿、速度与去畸变点云，如何无跳变、无参考系错配、无自遮挡地交付给 $500\text{--}1000\,\mathrm{Hz}$ 运动控制器与感知强化学习策略，并在现场故障时快速定位根因？
    - **输入 / 输出**：前端里程计、TF 与去畸变点云 $\to$ 符合 REP-105 契约的连续控制反馈与 2.5D 相对高程图。
    - **前置依赖**：[FAST-LIO2、LIO-SAM 与 VINS-Mono 架构精解](FAST_LIO2与LIO_SAM与VINS_Mono架构.md)。
    - **后续与验证**：与 [Mahony 互补姿态融合](../5.本体与足式状态估计/Mahony互补姿态融合.md) 及 [足式本体里程计与触地状态估计](../5.本体与足式状态估计/足式本体里程计与触地状态估计.md) 协同构成整机感知交付层，并向 [步态时序与 Raibert 落足点规划](../../06_运动规划与轨迹生成/3.足式步态与落足点规划/步态时序与Raibert落足点规划.md) 提供 2.5D 地形投影接口。

真机联调中最令人崩溃的故障，往往发生在算法精度已经很高之后。一只四足机器狗稳稳走完了一圈走廊，就在全局回环闭合的瞬间，估计器把累积的 $0.30\,\mathrm{m}$ 漂移一步拉回真实位置——听起来是件大好事，可如果下游 $50\,\mathrm{Hz}$ 控制器直接订阅 `map` 位姿做差分求速度，这 $0.30\,\mathrm{m}$ 瞬跳瞬间变成了 $15\,\mathrm{m/s}$ 的速度尖峰，足底力矩瞬间饱和把整机掀翻在地。又或者，一切坐标看似连好，刚换上前倾安装的 MID360 走上平地，高程图里就在机头前方凭空冒出两根随机器狗一起奔跑的“高立柱”——原来雷达把机器人自己摆动的前腿当成了前方障碍墙。

从“算法在离线包里跑出漂亮轨迹”到“真机安稳走上楼梯”，中间隔着一整套严密的接口契约：频带隔离、REP-105 双坐标树、杠杆臂与 `twist` 参考系换算、相对高程图自遮挡滤除，以及按数据流顺流定位的排障纪律。

---

## 1. 五类感知输出产物与四足三类接口隔离

状态估计模块绝对不能把内部高维协方差或上万个原始点云直接甩给控制线程，而必须按更新频带与语义向外交付五类标准化产物（图 1）：

| 输出产物 | ROS 2 标准消息 | 典型频率 | 核心语义与下游消费者 |
|---|---|---|---|
| **Odometry 里程计** | `nav_msgs/Odometry` | $50\text{--}200\,\mathrm{Hz}$ | 带时间戳的局部连续位姿 `pose`、速度 `twist` 与协方差；供控制、局部规划与高程图滚动 |
| **TF 空间变换树** | `/tf`、`/tf_static` | $50\text{--}200\,\mathrm{Hz}$ + 静态 | 各刚体坐标系间的按时刻查询变换；供全系统坐标投影 |
| **配准点云地图** | `sensor_msgs/PointCloud2` | $10\text{--}20\,\mathrm{Hz}$ | 去畸变并对齐后的三维点云；供避障与高程栅格聚合 |
| **2.5D 局部高程图** | `grid_map_msgs/GridMap` | $20\text{--}50\,\mathrm{Hz}$ | 机身周围地面高度网格与有效性掩码；供[落足规划](../../06_运动规划与轨迹生成/3.足式步态与落足点规划/步态时序与Raibert落足点规划.md)与地形 RL 策略 |
| **全局优化轨迹** | `nav_msgs/Path` | $1\text{--}2\,\mathrm{Hz}$ | 全局无漂移历史关键帧路径；供重定位与宏观导航 |

![感知层五类输出的频带隔离图](../../assets/figures/odometry_tf_interface_bands.svg)

*图 1　感知层五类标准化输出的典型工作频带（对数频率轴）：越贴近底层平衡控制环，对频率与连续性的要求越严苛；低频全局纠偏信号严禁跨频带直入平衡内环。*

面对四足运动控制与感知 RL 策略，必须将输入切分为三条严格隔离的通道：

1. **本体高频感知（$200\text{--}1000\,\mathrm{Hz}$）**：直接来自 IMU 与关节编码器，追求微秒至毫秒级延迟，驱动底层平衡与触地估计。
2. **连续局部里程计（$50\text{--}200\,\mathrm{Hz}$）**：输出严格的局部连续位姿与速度，==严禁发生任何离散瞬跳==。
3. **2.5D 局部高程图（$20\text{--}50\,\mathrm{Hz}$）**：仅表征机身周围数米范围内的局部相对地形，服务越障感知。

---

## 2. REP-105 坐标树与 `Odometry` 双参考系契约

理清了频率边界，下一步用空间坐标系契约彻底锁死跳变隔离、外参对齐和速度参考系三大隐患。

### 2.1 跳变隔离：`map -> odom` 与 `odom -> base_link`

遵循 ROS 移动机器人坐标系规范（REP-105），整机必须维护唯一一棵无环单向 TF 树（图 2）。记 $T_{A\leftarrow B}$ 表示将 $B$ 系坐标变换到 $A$ 系，机身在全局地图中的位姿由两条变换复合而成：

$$
T_{\mathrm{map}\leftarrow\mathrm{base}}
= T_{\mathrm{map}\leftarrow\mathrm{odom}}\;
  T_{\mathrm{odom}\leftarrow\mathrm{base}} \tag{1}
$$

![REP-105 坐标树与唯一发布权契约](../../assets/figures/odometry_tf_tree_contract.svg)

*图 2　REP-105 坐标树契约：`map -> odom` 吸收全部低频回环与重定位跳变，`odom -> base_link` 由单一估计器独占发布并保持绝对连续。*

当回环检测闭合并拉齐全图时，全局后端**只允许改写式 (1) 中的左因子** $T_{\mathrm{map}\leftarrow\mathrm{odom}}$，而右因子 $T_{\mathrm{odom}\leftarrow\mathrm{base}}$ 始终保持光滑连续。若底层 $50\,\mathrm{Hz}$ 控制器违规读取 `map` 位姿做差分，开篇那场 $0.30\,\mathrm{m}$ 回环纠偏就会被微分放大为 $v_{\mathrm{spike}} = 0.30 / 0.02 = 15\,\mathrm{m/s}$ 的虚假速度脉冲。与此同时，任何子坐标系只能拥有**唯一父节点**——如果腿式本体里程计和 FAST-LIO2 同时发布 `odom -> base_link`，TF 查询会在两者之间疯狂抢占，导致机器人模型与点云在 RViz 中周期性闪烁跳变。

### 2.2 `body` 并非 `base_link`：外参复合与杠杆臂速度

原版 FAST-LIO2 默认发布的 `child_frame_id = "body"` 实际上指的是雷达内置 IMU 芯片坐标系 `imu_link`，而非机械机身质心系 `base_link`。若标定测得 IMU 相对机身的固定外参为 $T_{\mathrm{base}\leftarrow\mathrm{imu}}$，则真正的机身位姿必须经过逆外参复合：

$$
T_{\mathrm{odom}\leftarrow\mathrm{base}}
= T_{\mathrm{odom}\leftarrow\mathrm{imu}}\;
  T_{\mathrm{base}\leftarrow\mathrm{imu}}^{-1} \tag{2}
$$

除了位姿静态偏移，旋转过程中更隐蔽的是**杠杆臂速度项**。设 IMU 原点到机身中心原点在 IMU 系下的向量为常向量 $r^{\mathrm{imu}}$，对 $p^{\mathrm{odom}}_{\mathrm{base}} = p^{\mathrm{odom}}_{\mathrm{imu}} + R_{\mathrm{odom}\leftarrow\mathrm{imu}}\,r^{\mathrm{imu}}$ 关于时间求导，立即出现角速度叉乘项：

$$
v^{\mathrm{odom}}_{\mathrm{base}}
= v^{\mathrm{odom}}_{\mathrm{imu}}
+ R_{\mathrm{odom}\leftarrow\mathrm{imu}}\,
  \big(\omega^{\mathrm{imu}} \times r^{\mathrm{imu}}\big) \tag{3}
$$

算一笔实车账：若 MID360 装在机器狗头顶前方 $0.25\,\mathrm m$、上方 $0.05\,\mathrm m$ 处（即机身中心在 IMU 坐标系中的坐标为 $r^{\mathrm{imu}} = (-0.25,\; 0,\; -0.05)^{\mathrm T}\,\mathrm m$），当机器狗以 $\omega^{\mathrm{imu}} = (0, 0, 1)^{\mathrm T}\,\mathrm{rad/s}$ 原地左转时，叉乘项为 $\omega^{\mathrm{imu}} \times r^{\mathrm{imu}} = (0, -0.25, 0)^{\mathrm T}\,\mathrm{m/s}$。忽略式 (3) 等同于在每次转弯时都给机身注入 $-0.25\,\mathrm{m/s}$ 的虚假横移速度，严重误导落足点控制。

### 2.3 `pose` 住世界系、`twist` 住机体系

ROS 标准消息 `nav_msgs/Odometry` 内部采用双参考系分离约定：`pose.pose` 表示 `child_frame_id` 在 `header.frame_id`（`odom`）世界系下的位姿，而 `twist.twist` 默认表达在局部 `child_frame_id`（`base_link`）机体系下，协方差亦同此分工。两者的线速度与角速度换算必须显式乘以当前姿态旋转矩阵（见图 3）：

$$
\begin{aligned}
v^{\mathrm{odom}} &= R_{\mathrm{odom}\leftarrow\mathrm{base}}\; v^{\mathrm{base}}, \\
\omega^{\mathrm{odom}} &= R_{\mathrm{odom}\leftarrow\mathrm{base}}\; \omega^{\mathrm{base}}
\end{aligned} \tag{4}
$$

![Odometry 消息中 pose 与 twist 的双参考系分离约定](../../assets/figures/odometry_tf_twist_frame.svg)

*图 3　`Odometry` 双参考系契约：机器人左转航向 $90^\circ$ 前进时，机体系 `twist` 仍为 $(1, 0, 0)^{\mathrm T}\,\mathrm{m/s}$，经式 (4) 旋转后才得到世界系速度 $(0, 1, 0)^{\mathrm T}\,\mathrm{m/s}$。*

---

## 3. 2.5D 局部高程图与强化学习部署契约

有了连续的 `odom -> base_link` 和去畸变点云后，复杂地形行走依赖 2.5D 局部高程图向下游提供与仿真训练严格同构的地形观测（图 4）。

![2.5D 局部高程图生成流水线](../../assets/figures/odometry_tf_elevation_pipeline.svg)

*图 4　局部高程图流水线：点云、里程计与关节角按采样时刻对齐后，依次经过机身水平系投影、运动学包围盒滤腿与网格相对高度聚合。*

部署真机高程图（特别是对接 Isaac Lab 训练出的盲走/视觉-地形 RL 策略）必须逐项满足三条硬性契约（图 5）：

**契约 1｜水平投影系只跟随航向 $\psi$**：构造原点位于机身中心、仅保留航向旋转 $R_z(\psi)$ 的水平投影系 $H$，把世界点转换至投影系：

$$
p^{H} = R_z(\psi)^{\mathrm T}\big(p^{\mathrm{odom}} - p^{\mathrm{odom}}_{\mathrm{base}}\big) \tag{5}
$$

为什么绝不能直接沿倾斜机体系采样？若机器狗抬头俯仰 $\theta = 10^\circ$（站高 $0.50\,\mathrm{m}$），前方 $1.0\,\mathrm{m}$ 处平地（投影系 $z^H = -0.50\,\mathrm{m}$）在倾斜机体系下的 $z$ 分量会变成 $z^{\mathrm{base}} = -1.0\sin 10^\circ - 0.50\cos 10^\circ = -0.666\,\mathrm{m}$——平地凭空矮了 $16.6\,\mathrm{cm}$，上下坡与台阶高度被俯仰晃动严重污染。

**契约 2｜相对机身高度 $h_{\mathrm{rel}}$ 而非世界海拔**：每个栅格必须减去实时机身高度：

$$
h_{\mathrm{rel}} = z_{\mathrm{terrain}} - z_{\mathrm{base}} \tag{6}
$$

平地站高 $0.50\,\mathrm{m}$ 时 $h_{\mathrm{rel}} = -0.50\,\mathrm{m}$，前方 $12\,\mathrm{cm}$ 台阶对应 $h_{\mathrm{rel}} = -0.38\,\mathrm{m}$。绝不可输入绝对海拔 $z_{\mathrm{terrain}}$，否则机器人一旦走上二楼，观测值整体飙升数米超出神经网络分布而瞬间失控。

**契约 3｜动态自遮挡滤除与时间戳插值**：前倾 MID360 必会扫到自身摆动的前腿和防撞架。在点云入图前，必须订阅实时关节角计算正运动学包围盒（`CropBox`）剔除自身肢体点云，并将被滤除区域与盲区标记为**未知（有效性掩码置零）**，严禁填零（填零等于伪造与机身齐平的假平台）；同时所有配对必须按采集时间戳插值，因为 $2\,\mathrm{m/s}$ 速度下 $50\,\mathrm{ms}$ 时间错位即对应 $10\,\mathrm{cm}$ 网格偏移。

![四足局部高程图三大部署契约](../../assets/figures/quadruped_elevation_map_contract.svg)

*图 5　四足 2.5D 高程图三大部署契约：水平投影截断俯仰耦合、减去机身高度消除海拔依赖、运动学包围盒剔除前腿自遮挡。*

---

## 4. 顺流分层排障决策流与十二项症状速查

真机一旦出现漂移、重影或发散，最忌讳在输入还没有验证干净时就去乱调后端 $Q/R$ 权重。排障必须严格沿着数据流方向执行五级顺流隔离（图 6）：**上层未过，不许跳层调参**。

![五层顺流分层排障决策流](../../assets/figures/odometry_tf_troubleshooting_flow.svg)

*图 6　感知系统五层顺流排障流：依次核查物理与时钟对齐、静态重力初始化、动态去畸变与外参、几何退化与互补源、以及后端权重与 TF 发布权。*

| 编号 | 可观测工程症状 | 归因层级 | 首选排查与修正动作 |
|---|---|---|---|
| **01** | 点云断流或启动后 `/odom` 零输出 | 硬件 / 时钟对齐 | 检查网口丢包；并排核对激光 `timebase` 与 IMU `stamp` 是否同处于 Unix Epoch 量级 |
| **02** | 静置地面时姿态或高度 $z$ 单向漂移 | IMU 与重力初始化 | 静置打印 `/imu` 确认 $a_z \approx +9.81\,\mathrm{m/s^2}$（非 $1.0\,g$）、核对轴向与静态零偏初始化 |
| **03** | 直线低速正常，快转时墙面变弯或双影 | 同步与去畸变 | 核对 `offset_time`/`curvature` 时间单位倍率、对齐基准（帧头 vs 帧末）及外参旋转 |
| **04** | 静止正常，踏步小跑振动时剧烈抖动 | 支架刚度 / 过程噪声 | 加固雷达-IMU 减振支架，检查加速度计是否饱和并适度放大过程噪声 $Q$ |
| **05** | 进入长直光滑走廊后沿前进轴滑移滞后 | Scan-to-Map 退化 | 禁止盲目堆点数；增强 IMU 先验或融合足式/轮式/视觉前向速度约束 |
| **06** | 建图墙体厚重、长期存在双层拖影 | 外参 / 地图维护 | 先按症状 03 查残余时间错位，再查静态外参标定误差与 `ikd-Tree` 降采样粒度 |
| **07** | 急转弯或近距遮挡瞬间轨迹跳变或 `NaN` | IEKF / 盲区裁剪 | 检查 IMU 量程饱和，合理配置近距盲区半径 `blind` 与延长静态初始化 |
| **08** | 高程图机头前方出现随动的虚假高立柱 | 高程图自遮挡 | 启用基于关节角的正运动学包围盒实时剔除摆动前腿与保护架点云（§3） |
| **09** | 触发回环闭合后，整段历史地图突然拉歪 | 误匹配回环 / 后端 | 收紧 ICP 评分与时间距离门限，核对变换求逆方向并挂载 Huber/Cauchy 鲁棒核 |
| **10** | 局部里程计曲线平滑，但 RViz 闪烁跳变 | TF 抢占 / 误用 `map` | 用 `view_frames` 查多节点抢发 `odom -> base_link`；确认控制层未订阅 `map` |
| **11** | 原版 LIO-SAM 无法初始化或提特征崩溃 | 传感兼容边界 | 缺乏 9 轴姿态或机械 `ring` 字段；换用 MID360 适配分支或切换 FAST-LIO2 |
| **12** | 开机正常，运行数分钟后延迟持续恶化 | 算力过载 / 队列积压 | 监控单帧耗时，适当增大体素降采样 `filter_size` 并限制局部搜索点数与地图盒尺寸 |

---

## 5. 八级真机验收阶梯与自测题

新版本感知栈或 ONNX 策略在正式落地奔跑前，必须按图 7 所示的八级阶梯逐关验收签字，严禁跳过第 8 关的“悬空干跑”。

![八级渐进真机验收阶梯](../../assets/figures/odometry_tf_acceptance_ladder.svg)

*图 7　八级真机验收阶梯：先验证时间基准、静态重力与摇晃锁墙，再验证大闭环、走廊退化与 $12\,\mathrm{cm}$ 标准台阶高程图，最后必须先吊架悬空干跑全闭环方可落地。*

1. **阶段 1–3（静置 $\to$ 直线 $\to$ 摇晃快转）**：确认时钟同步、尺度无偏，且在 $1\text{--}2\,\mathrm{rad/s}$ 旋转刹停时墙面完全钉死无重影。
2. **阶段 4–6（大闭环 $\to$ 长走廊 $\to$ 小跑冲击）**：评估 $20\,\mathrm{m}$ 闭合圈漂移率（目标 $1\%\text{--}2\%$ 内），验证退化与步态冲击下不发散、离线回放 NIS 健康。
3. **阶段 7（标准台阶标高校验）**：在前方放置 $12\,\mathrm{cm}$ 标准木台，确认高程图无大腿立柱且阶跃高度读数落在 $0.11\text{--}0.13\,\mathrm{m}$。
4. **阶段 8（悬空干跑后落地）**：吊起机器狗接通真实在线高程图、`Odometry.twist` 与关节角，确认策略输出摆动步态合理且 `odom`/`map` 无跳变后，才允许落地行进。

!!! warning "四条不可妥协的部署底线"
    - 统一物理时间戳基准，禁用软件回调 `now()` 代替硬件采样时刻；
    - 严格核对 `Odometry` 处于世界系的 `pose` 与处于机体系的 `twist`（式 (4)），以及外参杠杆臂（式 (3)）；
    - 高程图严禁喂世界绝对海拔，未知区域严禁填零；
    - 未验证时序、外参与坐标树前，严禁盲调协方差 $Q/R$。

### 自测题

1. 现场分别遭遇“快转时墙面双影”、“进入长直走廊沿轴打滑”和“触发回环后历史地图拉歪”，各自的第一排查动作是什么？
2. 某四足机器狗上楼后高程图突然失效使步态紊乱，且平时走平地前方总出现两根随行“立柱”，分别对应 §3 的哪两条契约违约？
3. 回环闭合瞬间 `map` 坐标修正了 $0.30\,\mathrm{m}$，为什么对 `map` 以 $50\,\mathrm{Hz}$ 差分求速度会炸出 $15\,\mathrm{m/s}$ 尖峰，而读 `odom -> base_link` 却安然无恙？
4. 为什么第 8 关“悬空干跑”能拦住许多仿真与静态测试根本查不出的致命集成 Bug？

??? example "参考解析"
    1. 快转双影首查时间同步基准、`offset_time`/`curvature` 单位倍率与旋转外参（图 6 第 ③ 层）；走廊打滑首查 $H_{tt}$ 退化并融合 IMU/腿式前向速度先验（第 ④ 层）；回环拉歪首查候选几何内点率、相对变换求逆方向与鲁棒核配置（第 ⑤ 层）。
    2. 上二楼失效是因为未按式 (6) 减去机身高度 $z_{\mathrm{base}}$ 而直接输入了世界绝对海拔；前方随行立柱是因为前倾激光雷达扫到了自身摆动前腿，未用关节正运动学包围盒滤除自遮挡。
    3. 按式 (1) $T_{\mathrm{map}\leftarrow\mathrm{base}} = T_{\mathrm{map}\leftarrow\mathrm{odom}}\,T_{\mathrm{odom}\leftarrow\mathrm{base}}$，回环跳变全部被左因子吸收，差分 `map` 位姿会算得 $\Delta p/\Delta t = 0.30/0.02 = 15\,\mathrm{m/s}$ 的速度脉冲；而 `odom -> base_link` 仅由连续局部估计器发布，完全不受回环瞬跳影响。
    4. 悬空干跑把真实的 `Odometry.twist` 参考系、高程图网格朝向/扁平化点序、自遮挡滤除与 TF 唯一发布权同时串联进板载 ONNX 策略，能在零摔机风险下立即暴露左右/前后镜像反转、速度系错配等致命集成错误。

---

## 参考资料

- ROS REP-105: Coordinate Frames for Mobile Platforms.
- ROS REP-103: Standard Units of Measure and Coordinate Conventions.
- Fankhauser, P., et al. Robot-Centric Elevation Mapping with Uncertainty Estimates. *ICRA*, 2014.
- Xu, W., et al. FAST-LIO2: Fast Direct LiDAR-Inertial Odometry. *IEEE Transactions on Robotics*, 2022.
