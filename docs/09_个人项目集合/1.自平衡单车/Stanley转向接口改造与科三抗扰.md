# 自平衡单车：Stanley 转向接口改造与科三抗扰

!!! abstract "本章定位"
    - **核心工程目标**：在第 21 届智能车单车定向组室外赛题约束下，将经典汽车版 Stanley 改造为适配无飞轮自平衡单车的**增广 Stanley + 双曲率前馈 + 单调滑窗**统一跟踪器，同时支撑科目一（15~30 m 直线往返竞速）、科目二（$R \le 2\ \mathrm{m}$ 八字慢速）与科目三（坡道滞回 + 草地抗扰 + 锥桶绕桩）。
    - **学习收获**：掌握 1 ms 带坡度水平投影的航位推算与可选非 RTK GPS 融合边界，理解“横向反馈禁直驱舵机、运动学曲率前馈同步低通”的嵌套隔离架构，掌握精确 $G^1$ 切线圆弧八字几何与科三抗扰策略。
    - **前置与后续**：前序 [倒立摆机理与三环控制](倒立摆机理与三环控制.md)、[实时任务调度与上车调参](实时任务调度与上车调参.md) 与 [Stanley 横向路径跟踪控制](../../06_运动规划与轨迹生成/4.移动平台路径跟踪/Stanley横向控制.md)。文中数值算例均对齐 `TC264` 仓库 `main` 分支（`51b53ff`），并经 `code/projects/test_projects_and_eng.py` 核验。

> **本篇核心主线**：将路径跟踪算法移植至无飞轮单车面临三大挑战——反向转向控制权冲突、八字慢速低速奇异与交叉点跳段，以及室外坡道/草地打滑漂移。全篇围绕统一增广 Stanley 架构展开，逐一给出定位投影、双曲率前馈接口、三科目几何规划与抗扰验收清单。

## 1. 航位推算、坡度水平投影与可选非 RTK GPS 融合

进入横向路径跟踪之前，先确立定位输入层 `code/algorithm/Map_Nav.h/.c` 的硬件基线、前轴投影与可选组合导航边界：

| 平台基线项 | TC264 工程配置 | 对路径跟踪的直接约束 |
|---|---|---|
| 主控与编码规范 | Infineon TC264D 双核，全工程统一 UTF-8 与单精度 `float` | 禁用 `double` 软浮点数学库，保持硬件 FPU 效率 |
| 车辆几何 | 官方 N1 单车，轴距 $L = 0.205\ \mathrm{m}$，轮径 6.4 cm | 前轴外推距固定取 `MAP_WHEELBASE_L = 0.205f` |
| 传感基线 | `IMU660RB`（倾斜补偿航向 + 坡度）+ 无刷电调回传（285 counts/cm） | 短时航向可信，草地打滑时 $(x, y)$ 易累积漂移 |
| 可选扩展 | 非 RTK GPS `TAU1201`（默认 `ENABLE_GPS_FUSION=0`） | 开启须将 `GNSS_UART` 改为 `UART_1`；科目二强制禁用 |

`Map_SampleFast()` 在 1 ms 最高优先级中断内执行，是内部位姿结构体 `s_pose`（含 `s_pose.speed`）的**唯一写者**；其余模块统一经 `Map_GetPose()` 在嵌套安全短临界区内获取防撕裂快照。当纵向坡度角 $|\theta_{\mathrm{slope}}| > 4.0^\circ$（`MAP_SLOPE_PROJ_MIN_DEG`）时，先将斜坡位移投影至水平面（上限钳位 60°），再沿相对航向角积分更新后轴位姿与**前轴参考点** $(x_f, y_f)$：

$$
\begin{aligned}
\Delta s_{\mathrm{horiz}} &= \begin{cases} \Delta s \cos(|\theta_{\mathrm{slope}}|), & |\theta_{\mathrm{slope}}| > 4.0^\circ \\ \Delta s, & \text{otherwise} \end{cases} \\
x_f &= x + L\cos\psi, \qquad y_f = y + L\sin\psi
\end{aligned}
$$

前轮转向直接改变前轴的瞬时速度方向；若改用后轴坐标 $(x, y)$ 计算横偏，会额外引入一整段轴距的几何滞后而诱发画龙。因此必须以外推后的前轴参考点 $(x_f, y_f)$ 计算横向误差 $e$，满足 Stanley 控制律的相对阶条件。

针对科目一与科目三的长距离直道航向漂移，工程预留了**低权重非 RTK GPS（`TAU1201`）1D 卡尔曼融合接口**（默认关闭），并设置三道工程防线：

- **编译期串口冲突拦截**：`libraries/zf_device/zf_device_gnss.h` 默认 `GNSS_UART = UART_3`，与电机 `SMALL_DRIVER_UART = UART_3` 冲突。因 `UART_*` 为 C 枚举值无法在预处理阶段比对，`Map_Nav.h` 使用负数组长度静态断言 `[(GNSS_UART != SMALL_DRIVER_UART) ? 1 : -1]` 在编译期强制拦截。
- **纯单精度切平面投影**：先用 `int32` 角分差（360000 单位/度）减去原点，再转 `float` 投影为局部东/北坐标 `(east_m, north_m)`，避免大经纬度 `float` 精度截断与 `double` 软浮点开销。
- **门控与延迟外推**：仅在卫星数不少于 6 颗且 $v_{\mathrm{gps}} \ge 1.20\ \mathrm{m/s}$ 时融合航向偏置（门限 `GPS_YAW_GATE_DEG = 35°`）；位置融合叠加 0.20 s 延迟外推（`GPS_LATENCY_S`，门限 3.0 m），以 0.25× 低权重增量交由 1 ms `Map_SampleFast()` 原子应用。科目二强制调用 `Map_GpsSetMode(0, 0)`，防止米级 GPS 漂移污染 $R = 2\ \mathrm{m}$ 场地。

> **核心结论**：定位层以 1 ms 航位推算 + 坡度 $\cos$ 投影 + 前轴外推 $(x_f, y_f)$ 为基线；可选 `TAU1201` 非 RTK GPS 仅限长直道低权重纠偏，并具备编译期 `UART_3` 冲突拦截与科目二强制禁用保护。

## 2. 增广 Stanley 接口改造、双曲率前馈与嵌套隔离

有了无滞后的前轴位姿输入后，接下来要解决移植到无飞轮单车时的核心矛盾：横向路径误差应该通过哪条通道进入平衡系统，才能既不破坏直立稳定，又不出现急弯倾角放大？

### 2.1 反向转向冲突与双曲率前馈嵌套架构

四轮汽车左转时前轮直接向左偏转；无飞轮单车左转压弯前，平衡内环必须先经历**反向转向（Countersteer）**——瞬时向右微打舵使接地点移至重心右侧，借助重力力矩建立左倾角。若直接把汽车版 Stanley 的横偏反馈角叠入舵机 PWM，会与平衡内环直接对抗导致倾倒。

因此，本工程将横向误差反馈与运动学曲率前馈彻底分离：

- **横向误差反馈通道**：严格剥夺直控舵机权限，经 `g_yaw_ref` → `Steering_Control()`（10 ms）→ `steer_lean` → `Angle_Loop_Control()`（5 ms）逐层隔离进入平衡环。
- **双曲率同步前馈通道**：稳态向心倾角前馈 `g_lean_ff`（$\arctan(v^2\kappa/g)$）注入角度中环；运动学前轮转角前馈 `g_steer_ff`（$k_{\mathrm{steer\_ff}}\arctan(L\kappa)$）经同一低通滤波器平滑后叠至舵机内环输出端，直接承担已知参考曲率所需的稳态转角，消除纯反馈压弯时的倾角放大效应。

![增广 Stanley 双曲率前馈与三环平衡系统的嵌套隔离架构](../../assets/figures/bike_stanley_cascade_arch.svg)

> **核心结论**：横向误差反馈严禁直写舵机，仅允许经同步低通的运动学曲率前馈 `g_steer_ff` 叠加于舵机输出端，既守住反向转向控制权边界，又消除弯道稳态倾角放大。

### 2.2 增广 Stanley 核心公式与三套跟踪原语

`code/algorithm/Stanley.c` 中的 `stanley_eval()` 以单精度浮点实现增广 Stanley 与双曲率前馈，计算按以下三步依次推进：

**步骤 1｜有符号横偏投影与一阶低通**

$$
\begin{aligned}
e &= -(x_f - x_{\mathrm{ref}})\sin\psi_{\mathrm{path}} + (y_f - y_{\mathrm{ref}})\cos\psi_{\mathrm{path}} \\
e_f[k] &= \alpha_{\mathrm{ct}}\, e_f[k-1] + (1 - \alpha_{\mathrm{ct}})\, e[k]
\end{aligned}
$$

**步骤 2｜低速软化、高速衰减与航向角速度阻尼**（仅当 $|v| \ge v_{\min}$ 时施加横偏修正，消除静止奇异与起步猛打舵）

$$
\begin{aligned}
\Delta\psi_{\mathrm{ct}} &= \operatorname{clip}\!\left(\mathrm{sgn}_{\mathrm{ct}} \cdot \arctan\!\left(\frac{K\, e_f}{k_s + k_v |v|}\right),\; -\delta_{\lim},\; \delta_{\lim}\right) \\
\mathrm{yaw}_{\mathrm{ref}} &= \operatorname{wrap}\!\left(\psi_{\mathrm{path}} + \Delta\psi_{\mathrm{ct}} - k_{\mathrm{damp}} \cdot \dot\psi\right)
\end{aligned}
$$

**步骤 3｜双曲率同步一阶低通前馈**（其中 $v_{\mathrm{eff}}$ 为限幅后的有效车速；`lean_ff` 与 `steer_ff` 共用 `lean_ff_lpf_alpha`，抹平八字交叉点 M 处的左倾→右倾切换冲击）

$$
\begin{aligned}
\phi_{\mathrm{ff,raw}} &= \operatorname{clip}\!\left(\mathrm{sgn}_{\mathrm{ff}} \cdot \arctan\!\left(\frac{v_{\mathrm{eff}}^2 \kappa}{g}\right),\; -\phi_{\lim},\; \phi_{\lim}\right) \\
\delta_{\mathrm{ff,raw}} &= \operatorname{clip}\!\left(\mathrm{sgn}_{\mathrm{ff}} \cdot k_{\mathrm{steer\_ff}} \cdot \arctan(L\kappa),\; -25^\circ,\; 25^\circ\right)
\end{aligned}
$$

基于上述核心评估函数，模块对外提供三套统一跟踪原语：

1. `Stanley_TrackLine()`：解析直线跟踪（$\kappa = 0$），用于科一去/返程与科三去程。
2. `Stanley_TrackArc()`：解析半圆跟踪（$\kappa = \mathrm{dir}/R$），用于科一/科三 180° 掉头，内置圆心退化保护。
3. `Stanley_TrackPath()`：**单调前向滑窗离散路径跟踪**——仅在 `[cur_idx, cur_idx + search_window]` 内搜索最近点且索引只增不减，彻底杜绝自相交八字在交叉点 M 处跳段或回退。

代入典型横偏 $e = +0.25\ \mathrm{m}$、车速 $v = 1.20\ \mathrm{m/s}$、`ct_sign = -1.0`、$\dot\psi = 0$，三科目横偏修正输出（与 `test_projects_and_eng.py` 一致）如下：

- **科一直道**（$K=0.65,\; k_s=0.50,\; k_v=1.20$，限幅 ±25°）：分母 1.94，输出 **-4.79°**。
- **科二八字**（$K=0.45,\; k_s=0.55,\; k_v=0.50$，限幅 ±22°）：分母 1.15，输出 **-5.59°**。
- **科三抗扰**（$K=0.22,\; k_s=0.55,\; k_v=0.80$，限幅 ±14°）：分母 1.51，输出 **-2.09°**（平路 $K=0.55$ 时为 **-5.20°**）。

![增广 Stanley 横偏修正曲线：低速软化 (k_s + k_v|v|) 与三科目限幅](../../assets/figures/bike_stanley_yaw_interface.svg)

> **核心结论**：增广 Stanley 通过分母 $k_s + k_v|v|$ 化解低速奇异与高速过灵敏，并以直线、圆弧、单调滑窗三套原语统一承接第 21 届全部三个赛题科目。

## 3. 第 21 届三科目路径规划与稳态半径约束

统一跟踪器就绪后，不同科目的成败取决于参考轨迹几何是否与单车倾角上限匹配。本节拆解科目一与科目二的轨迹构造，并用稳态最小转弯半径表校核三个科目的安全裕度。

### 3.1 科目一：15~30 m 直线往返竞速

科目一（`SUBJECT_MODE_1`）按去程加速、半圆掉头、返程刹停三段串联执行：

- **去程阶段（`PHASE_OUT`）**：调用 `Stanley_TrackLine()` 跟踪 $y = 0$；起步巡航 2.00 m/s，行进超过 4.0 m 后冲刺至 2.60 m/s，距 `S1_OUT_DIST_M`（15.0 m）尚余 3.50 m 时提前减速至 1.25 m/s，全程监控直线段航向发散保护（90° 持续 300 ms）。
- **半圆掉头（`PHASE_TURN`）**：调用 `Stanley_TrackArc()` 跟踪半径 0.90 m 的半圆（`S1_TURN_DIR` 取 +1 左转或 -1 右转），启用双曲率前馈（稳态倾角约 10.04°）；满足累计转角不小于 155° 且航向距 180° 在 25° 以内（或 6 s 超时）时切入返程。
- **返程与刹停（`PHASE_BACK` / `PHASE_BRAKING`）**：沿掉头出口直线返程（`S1_RETURN_TO_ORIGIN_Y=1` 可选拉回 $y=0$），距终点 3.50 m 降速至 1.40 m/s，进入 $x \le 0.50\ \mathrm{m}$ 或总里程达到 40 m 后执行两阶段闭环刹停。

### 3.2 科目二：R ≤ 2 m 八字慢速

经典汽车版 Stanley 在科目二（`SUBJECT_MODE_2`）易遇三个障碍：低速 $1/v$ 奇异放大、缺乏曲率前馈导致外冲出界，以及交叉点 M 自相交跳段。本工程通过**精确 $G^1$ 切线圆弧 + 直线过渡八字**配合增广 Stanley 逐一化解：

- **几何参数与边界裕度**：默认锥桶间距 `S2_CONE_DIST_M = 2.00 m`（半距 $d = 1.00\ \mathrm{m}$），单环半径 $R = 0.78\ \mathrm{m}$：
  - 外切角 $\alpha = \arcsin(R/d) = \arcsin(0.78) \approx \mathbf{51.26^\circ}$；
  - 外接最大半径 $r_{\max} = d + R = \mathbf{1.78\ \mathrm{m} < 2.00\ \mathrm{m}}$，留出 22 cm 规则边界裕度；
  - 交叉点 M 处为长约 $2\sqrt{d^2 - R^2} \approx \mathbf{1.25\ \mathrm{m}}$ 的零曲率直线过渡段（T2→T3、T4→T5），全路径 $G^1$ 切线连续、零曲率尖峰；
  - 开启 `S2_LAUNCH_MODE = 1` 时，路径整体旋转 $+\alpha$ 并平移，使发车门位于局部原点 $(0, 0)$ 且初切线对齐 +X（0°）。
- **跟踪与渐进调试策略**：启用单调滑窗 `S2_SEARCH_WINDOW = 12` 与前馈低通 `S2_LEAN_FF_LPF_ALPHA = 0.88f`（抹平 M 点倾角反转），默认目标慢速 `S2_TARGET_SPEED_MPS = 1.15 m/s`。现场可将 `S2_STANLEY_K` 置 0.0，平滑退化为“纯曲率前馈 + 航向跟踪”用于基准验证。

### 3.3 稳态最小转弯半径上限核验表

上述规划中，科一 0.90 m 半圆掉头、科二 0.78 m 八字单环与科三 1.00 m 掉头在物理上是否都留足了倾角安全裕度？通过圆周稳态最小半径 $R_{\min} = v^2 / (g\tan\theta_{\max})$（取 $g = 9.81\ \mathrm{m/s^2}$，已由 `test_projects_and_eng.py` 核验）统一校核：

| 倾角上限 $\theta_{\max}$ | $v = 1.0\ \mathrm{m/s}$ | $v = 1.2\ \mathrm{m/s}$ | $v = 1.5\ \mathrm{m/s}$ | $v = 2.0\ \mathrm{m/s}$ |
|---|---:|---:|---:|---:|
| $10^\circ$ | 0.58 m | 0.83 m | 1.30 m | 2.31 m |
| $15^\circ$ | 0.38 m | 0.55 m | 0.86 m | 1.52 m |
| $20^\circ$ | 0.28 m | 0.40 m | 0.63 m | 1.12 m |
| $25^\circ$ | 0.22 m | 0.31 m | 0.49 m | 0.87 m |

对照本工程默认值：科一掉头（1.25 m/s、$R=0.90\ \mathrm{m}$，上限 16°）、科二八字（1.15 m/s、$R=0.78\ \mathrm{m}$，上限 14°）与科三掉头（1.20 m/s、$R=1.00\ \mathrm{m}$，上限 15°）均处于宽裕的安全区间内。

## 4. 科目三复杂地形抗扰策略与现场验收

科目一与科目二运行在平整硬质路面，航位推算可信度高；进入科目三后，坡道重力突变与草地轮地打滑会直接污染里程坐标。因此，控制策略必须从“依赖位置纠偏”转向“抗扰降权”。

### 4.1 坡道滞回、草地颠簸降权与高斯 S 弯绕桩

针对无 GPS 且存在坡道与草地打滑的室外工况，核心原则是**“信航向，少信横偏”**。`Subject3_Run()` 通过三层协同机制落地这一原则：

**机制 1｜坡道滞回状态机（`Subject3_UpdateRampHysteresis()`）**：依据 `balance_roll` 在 `RAMP_FLAT`、`RAMP_UP`、`RAMP_DOWN` 三态间切换——上坡进入阈值 ≥ 7.0°、下坡进入阈值 ≤ -6.0°（均持续 50 ms 消抖），回平退出阈值 $|\text{balance\_roll}| \le 4.0^\circ$（持续 100 ms 消抖）。不同地形与坡态对应的速度及电机出力上限如下：

| 地形 / 坡态 | 目标车速 (m/s) | `Speed_PID.output_limit` | 调控目的 |
|---|---:|---:|---|
| 平路（`RAMP_FLAT`） | 1.50 | 6000 | 常规稳定巡航 |
| 上坡（`RAMP_UP`） | 1.80 | 7500 | 补足爬坡动力防掉速失稳 |
| 下坡（`RAMP_DOWN`） | 1.25 | 6000 | 主动控速防下坡冲速 |
| 草地区间（13~21 m） | 1.45 | 7000 | 提高扭矩裕度抑制阻力波动 |

**机制 2｜草地与颠簸抗扰降权**：当车辆处于坡道区间（4~11 m）、草地区间（13~21 m）、坡道非平态或实时加速度模长波动 $|a_{\mathrm{norm}} - 1.0| > 0.25\ g$ 时，自动置位 `anti_disturb = 1`。系统同步将去程 Stanley 增益由 0.55 降至 **0.22**、航向修正限幅由 24° 压至 **14°**、横偏低通旧值权重由 0.35 升至 **0.72**，防止失真里程误导转向。

**机制 3｜返程锥桶平滑高斯 S 弯绕桩（`Subject3_GenerateSlalomPath()`）**：根据实测锥桶 X 坐标 `s_s3_cones_x[] = {18.0f, 14.5f, 11.0f}`（满足规则 2~5 m 间距），叠加正负交替高斯包络（幅值 `S3_CONE_SLALOM_AMP_M = 0.60 m`，宽度 $\sigma = 1.15\ \mathrm{m}$）生成 101 点（0.25 m 步长）光滑绕桩曲线，解析求一、二阶导数得到切向角与曲率 $\kappa$。右转掉头（`S3_TURN_DIR = -1`、$R = 1.00\ \mathrm{m}$）后，以 1.30 m/s、单调滑窗宽度 10 连续绕桩返回。

> **核心结论**：科目三不靠强拉横偏硬扛打滑，而是用坡道滞回管理纵向动力、用 `anti_disturb` 降权守住航向稳定、用解析高斯 S 弯配合单调滑窗完成无尖峰绕桩。

### 4.2 现场调参起点与 Step 0–6 验收清单

外场部署三科目导航时，先对照下表核定 4 组关键参数起点，再按 Step 0–6 逐项打卡验收：

| 参数名 | 源码默认值 | 现场调节准则 |
|---|---|---|
| `STANLEY_CT_SIGN` / `LEAN_FF_SIGN` | -1.0 / +1.0 | 放偏 20~30 cm 越偏越远则翻转 `CT_SIGN`；弯道外冲复核 `LEAN_FF_SIGN` |
| `STEER_FF_GAIN` | 1.0 | 按前叉实际连杆传动比缩放（置 0 可禁用，用于观察纯倾角控制） |
| `S1_OUT_DIST_M` / `S3_COURSE_LEN_M` | 15.0 m / 25.0 m | 按赛场实际卷尺丈量更新，同时更新 `s_s3_cones_x[]` |
| `S2_TARGET_SPEED_MPS` / `S2_STANLEY_K` | 1.15 m/s / 0.45 | 先置 $K=0$ 验纯前馈单环，再开 $K$ 并按 0.05 m/s 步进下探慢速 |

外场逐项验收单（前一步未稳严禁跳步）：

- [ ] **Step 0（标定与极性）**：静止等 `C:2`（LED 熄灭）→ 推车直行 2.00 m 核对 `X_m` 与 `MAP_COUNTS_PER_CM`。
- [ ] **Step 1（符号验证）**：直道放偏 20~30 cm，确认平滑回归中线且 `STANLEY_CT_SIGN` 正确。
- [ ] **Step 2（科一贯通）**：验证巡航 2.00 m/s → 冲刺 2.60 m/s → 180° 圆弧掉头 → 返程闭环刹停。
- [ ] **Step 3（科二前馈）**：`S2_STANLEY_K = 0.0f` 验证 $G^1$ 八字几何与交叉点 M 倾角反转平滑。
- [ ] **Step 4（科二闭环）**：开启 `S2_STANLEY_K = 0.45f`，确认外接不越 $R=2\ \mathrm{m}$ 圆且不刮擦双锥桶，再逐步下探慢速。
- [ ] **Step 5（科三抗扰）**：分段核验坡道滞回、草地抗扰降权与 `s_s3_cones_x[]` 返程绕桩，再串联全程。
- [ ] **Step 6（可选 GPS 核查）**：若需启用 `ENABLE_GPS_FUSION=1`，确认已将 `GNSS_UART` 改为 `UART_1` 且源码维持干净 UTF-8 编码。

## 5. 易混概念与工程红线

以下四类路径跟踪误区在单车实测中最易导致摔车或出界，调参时须严格规避：

| 常见误区 | 工程真相与源码红线 |
|---|---|
| 把横偏修正反馈角直接叠入舵机 PWM | 会与平衡内环反向转向对抗引发倾倒；仅允许同步低通的运动学曲率前馈 `g_steer_ff` 叠加 |
| 八字路径使用全局最近点搜索 | 自相交交叉点 M 处极易跳段或回退；必须使用 `Stanley_TrackPath()` 的单调前向滑窗 |
| 科目二也开启非 RTK GPS 融合 | 非 RTK `TAU1201` 存在米级定位漂移，会严重破坏 $R = 2\ \mathrm{m}$ 场地控制；`Subject_Init(SUBJECT_MODE_2)` 已强制关闭 |
| 草地打滑跑偏后试图加大 `k` 强行拉回 | 轮地打滑污染里程坐标，调大 `k` 只会放大误转向；必须依靠 `anti_disturb` 降权并坚持“信航向、少信横偏” |

## 6. 自测题

1. 为什么经典汽车版 Stanley 的低速 $1/v$ 形式在科目二八字慢速下会失稳？本工程用哪三项改进化解？
2. `Stanley_TrackPath()` 为什么要在交叉点 M 使用单调前向滑窗搜索而不是全局最近点？
3. 科目二 $G^1$ 切线八字在 $d = 1.00\ \mathrm{m}$、$R = 0.78\ \mathrm{m}$ 下，最大外接半径与交叉点过渡段长度各是多少？为什么比尖角折线更利于自平衡单车？
4. 科目三的 `anti_disturb` 模式会同步调整哪三个 Stanley 参数？各自起到什么抗扰作用？

??? info "自测参考解析（点击展开核对）"
    1. 低速下 $Ke/v$ 趋近无穷导致舵角饱和骤跳，且无曲率前馈和自相交滑窗保护。本工程通过分母低速软化与高速衰减 $k_s + k_v|v|$（叠加 `min_speed_mps` 门限）、同步低通的双曲率前馈（`g_lean_ff` + `g_steer_ff`）以及单调前向滑窗 `Stanley_TrackPath()` 加以解决。
    2. 八字曲线在中心 M 点自相交，前后两段轨迹距离几乎为零；全局最近点搜索会因微小航位误差跳到另一段路径或回退死循环。单调滑窗仅在 `[cur_idx, cur_idx + 12]` 前向推进，确保顺序穿越 M 点。
    3. 最大外接半径为 $d + R = 1.78\ \mathrm{m} < 2.00\ \mathrm{m}$，交叉点直线过渡长度约 $2\sqrt{d^2 - R^2} \approx 1.25\ \mathrm{m}$。$G^1$ 切线连续与零曲率直线过渡消除了曲率突变尖峰，使平衡内环无需在 M 点承受倾角阶跃冲击。
    4. 同步调整 `k`（0.55 → 0.22，降低对打滑失真横偏的灵敏度）、`corr_limit_deg`（24° → 14°，限制极端修正角不挤占平衡裕度）、`ct_lpf_alpha`（0.35 → 0.72，强化横向误差低通滤波抑制高频颠簸噪声）。

## 7. 参考资料

- 固件源码：`TC264` 仓库 `main` 分支（`51b53ff`）—— `code/algorithm/Map_Nav.h/.c`、`code/algorithm/Stanley.h/.c`、`code/app/Subject_Tasks.h/.c`
- 关联章节：[倒立摆机理与三环控制](倒立摆机理与三环控制.md)、[实时任务调度与上车调参](实时任务调度与上车调参.md)、[Stanley 横向路径跟踪控制](../../06_运动规划与轨迹生成/4.移动平台路径跟踪/Stanley横向控制.md)
- 同仓数值检验：`code/projects/test_projects_and_eng.py`（`test_bicycle_steady_turn_radius_and_stanley_yaw_interface`）
