# Pinocchio、MuJoCo 与 Isaac Lab 跨仿真平台对齐规范

!!! abstract "本课核心目标与三条工程铁律"
    - **本课核心目标**：在按上一章 7 步 SOP 执行真机通电之前，使**解析动力学库（Pinocchio）**、**GPU 强化学习训练平台（Isaac Lab）**与**高精度物理验证平台（MuJoCo）**在统一物理语义下严格对齐，确保接口、惯量、离散控制与接触行为一致。
    - **三条核心工程铁律**：
      1. **四大静默失配源须先行对齐**：四元数分量序（Pinocchio/ROS `[x,y,z,w]` vs MuJoCo/Isaac `[w,x,y,z]`）、按关节名显式重排、`armature` 反射惯量对角项，以及 **`qfrc_actuator` $\ne$ `ctrl`**。
      2. **跨引擎高频振荡核查显式 PD 稳定红线**：低惯量腾空腿须满足 **$K_d \Delta t / I_{\mathrm{eff}} < 2$**；Isaac Lab 隐式 PD 无条件稳定易掩盖过大阻尼，迁移至 MuJoCo 体检时须加密物理子步至 `500 Hz`（$\Delta t = 0.002\ \mathrm{s}$）。
      3. **以定量不变量闸门取代肉眼观察动画**：新模型上机前须依次通过**五项定量不变量断言**与 **500 Hz Sim-to-Sim 闭环体检**。
    - **前置与下游**：前置 [ROS 2、OCS2 软件架构、DDS QoS 与工程排障 SOP](../3.机器人软件架构/ROS2与OCS2接口及工程排障规范.md)、[CRBA 与 ABA 正动力学](../../02_运动学与动力学/4.刚体动力学与递归算法/CRBA与ABA正动力学.md)、[足式 RL 接口、模块分工与 Sim-to-Real 边界](../../07_机器人学习与强化学习/3.足式RL系统与奖励工程/足式RL接口与Sim2Real.md)；下游衔接 [九、个人项目集合](../../09_个人项目集合/index.md)；验证代码 `code/projects/test_projects_and_eng.py`。

为降低昂贵真机的试错风险，现代运控与强化学习研发均需在仿真中充分验证策略。然而工程实践中常见一类棘手现象：策略在单一仿真器中运行平稳，一旦跨引擎迁移便立刻出现**关节反向扭曲、腾空高频振荡或落地明显侧滑**。全篇围绕“跨引擎物理一致性”这一目标按以下三节递进展开：

| 章节 | 要解决的工程瓶颈 | 本节核心内容 | 交付给下一节的基础 |
|---|---|---|---|
| **1. 三大工具栈职责分工**（第 1 节） | 单一仿真器无法兼顾微秒级在线动力学、万级 GPU 并发与精确接触 | **Pinocchio / Isaac Lab / MuJoCo 三角分工闭环** | 明确各引擎在研发链路中的职责与交接边界 |
| **2. 跨引擎四大隐蔽差异与对齐规范**（2.1–2.4） | 跨库不报错却静默反号、惯量不一致、显式 PD 发散、落地侧滑 | **六大静默失配红线**、**平行轴定理**、**$K_d\Delta t/I_{\mathrm{eff}} < 2$**、**接触模型对比** | 实现三引擎在接口、惯量、控制与接触四层的全面对齐 |
| **3. 五项定量校验与闭环体检**（第 3 节及第 4 节算例） | 肉眼观察动画难以暴露隐蔽误差，缺乏自动化的上机前验收标准 | **五项定量不变量协议** + **500 Hz Sim-to-Sim 闭环体检流程** | 全项通过后方可放行进入 8.3 节 7 步真机联调 SOP |

## 1. 三大工具栈职责分工与串联链路

没有任何单一工具能同时兼顾微秒级在线刚体解析、GPU 万级并发采样与高精度多点接触验证，因此现代研发必须从同一份 URDF/MJCF 物理真源出发，把三者串联成闭环工作流：

```mermaid
flowchart TD
    URDF["同一物理真源模型: URDF / MJCF + 惯量/限幅标定"] --> P["Pinocchio: C++/Python 刚体代数库"]
    URDF --> M["MuJoCo: 接触约束精确动力学验证"]
    URDF --> IL["Isaac Lab: GPU 大规模并行 RL 训练"]
    P -->|"供应在线 M / h / J / CMM"| CTRL["MPC / WBC 控制器与解析校验"]
    IL -->|"导出策略权重"| M
    M -->|"500Hz 物理体检 (Sim-to-Sim)"| VER{"是否全通过不变量验收?"}
    VER -- "是" --> REAL["真机低风险台架实测"]
    VER -- "否" --> FIX["回溯模型参数 / 坐标 / 接口"]
```

| 平台 / 库 | 核心擅长领域 | 典型工程调用接口（按实装版本核对） | 在工作流中的定位 |
|---|---|---|---|
| **Pinocchio** | 高效树形空间代数（$O(n)$ RNEA/ABA、CRBA、CMM） | `crba` / `nonLinearEffects` / `computeFrameJacobian` / `computeCentroidalMomentum` | 理论控制器大脑与离线/在线解析基准 |
| **MuJoCo** | 精确连续时间步、柔顺多点摩擦接触与闭链测试 | `qM`、`qfrc_bias`、`qacc`、`mj_jacSite`、`qfrc_actuator` | 传统控制验证与 **Sim-to-Sim 500 Hz 物理体检** |
| **Isaac Lab** | PhysX GPU 数千并行环境 PPO/RL 采样与域随机化 | 批量观测、`dof_pos`、`dof_vel`、`root_lin_vel_b` | 大规模强化学习策略训练工厂 |

明确三方职责边界后，决定跨引擎迁移成败的关键在于四层不会主动报错的隐蔽差异——第 2 节逐层剖析并给出对齐规范。

## 2. 跨引擎四大隐蔽差异与对齐规范

将“单引擎运行正常、跨引擎对接即异常”的隐患按**接口约定 → 刚体惯量 → 离散 PD → 地面接触**四层逐一拆解，绝大多数跨引擎异常均可快速定位。

### 2.1 接口约定差异：六大静默失配红线

跨引擎对接最具隐蔽性的风险并非编译报错，而是程序正常执行、内部数值却发生反号或错位。编写对齐脚本前，须逐条核清以下六项底层约定：

1. **四元数与空间向量分量次序**：Pinocchio / ROS 2 多采用 **`[x, y, z, w]`**，MuJoCo `qpos` 与 Isaac Lab 默认 **`[w, x, y, z]`**；空间旋量方面，Featherstone 教材采用 $[\omega; v],\;[n; f]$，而 **Pinocchio API 默认线前角后 $[v; \omega],\;[f; n]$**。
2. **Jacobian 参考系约定**：Pinocchio 区分 `LOCAL`、`WORLD` 与 `LOCAL_WORLD_ALIGNED`；MuJoCo `mj_jacSite` 返回世界系轴向、Site 原点定义的 `jacp`/`jacr`，比对前须先对齐原点与旋转。
3. **关节索引序列化与零位定义**：不同导入器可能按 BFS、DFS 或字母序重排 `dof_names`，**严禁依赖数字下标硬对齐，必须按关节名建立显式重排映射表**。
4. **转子附加惯量 `armature`**：MuJoCo `<joint armature="..."/>` 直接叠加在质量矩阵对角元 $M_{ii} \leftarrow M_{ii} + I_{\mathrm{arm}}$（即 8.1 节 $N^2 J_m$）；纯 URDF 下 Pinocchio 默认 `0`，比对 $M(q)$ 时须显式补齐。
5. **执行器 `ctrl` $\ne$ 广义驱动力矩 $\tau$**：定义 `<position>`、`<velocity>` 或 `<motor gear="N">` 后，`data.ctrl` 仅代表控制输入而非广义力矩，与 Pinocchio `aba`/`rnea` 对账必须读取 **`data.qfrc_actuator`**（并剔除接触项）。
6. **C++ `Data` 原地覆写陷阱**：Pinocchio 与 MuJoCo 大量接口会原地覆写内存，保存历史矩阵对比时**务必执行 `.copy()`**。

!!! warning "启动瞬间关节反向扭曲？优先排查以下三项"
    1. **关节名重排表**（`isaac_to_mj_idx` / `mj_to_isaac`）是否双向严格对齐；
    2. **四元数分量序**（`wxyz` vs `xyzw`）是否导致机身重力投影 $g_b$ 反号；
    3. **力矩对账接口**是否误将 `data.ctrl` 当作 `data.qfrc_actuator`。

三套工具栈在四元数、旋量、反射惯量与力矩接口上的核心差异对照如下：

![Pinocchio / MuJoCo / Isaac Lab 四大隐蔽约定差异速查](../../assets/figures/eng08_cross_engine_conventions.svg)

### 2.2 刚体模型对齐：惯量张量旋转与平行轴定理

对齐四元数与关节索引等接口约定后，跨引擎核对质量矩阵 $M(q)$ 时常会出现一类困惑：同一份 CAD 导出的连杆，在不同引擎中打印出的惯量张量数值却无法直接匹配。原因在于**各引擎采用的惯量参考系与表示法不同**——URDF 在 `<inertial>` 中以 `<origin xyz="..." rpy="..."/>` 在连杆自定义系下给出完整 $3\times 3$ 对称阵，而 MuJoCo 编译 MJCF 时会自动执行特征分解，改以质心主轴系下的 `inertiapos`、`inertiaquat` 与三个主惯量对角元表达。

因此，跨引擎比对连杆惯量前不可直接按分量数值对比，须先通过**正交相似变换**将质心惯量 $I_C$ 旋转至统一坐标系（旋转矩阵 $R$），再由**平行轴定理（Steiner 定理）**平移至同一公共参考点 $O$（质心偏移 $d = p_C - p_O$）：

$$
I_O = R I_C R^T + m\Big(\|d\|_2^2 I_3 - d d^T\Big)
$$

导入前同步复核三项底线：$I_C = I_C^T \succ 0$（对称正定）、主惯量满足三角不等式 $I_1 + I_2 \ge I_3$（承接 8.3 节体检要求），以及欧拉角旋转顺序（URDF 采用固定轴 XYZ，等价于绕动轴 ZYX）。接口与刚体模型全部对齐后，2.3 节进一步分析为何模型完全一致时，策略跨引擎迁移仍会激发高频振荡。

### 2.3 离散控制差异：显式与隐式 PD 稳定边界

接口与惯量全部对齐后，在 Isaac Lab 中训练收敛的大 $K_p/K_d$ 策略迁移至 MuJoCo 显式力矩模式或真机时，最先出现高频振荡发散的往往是**腾空摆动腿**——因为腾空状态下足端脱离地面约束与机身大惯量耦合，关节仅驱动轻量化小腿连杆，等效惯量 $I_{\mathrm{eff}}$ 骤降一个数量级。设单关节连续闭环固有频率 $\omega_n = \sqrt{K_p/I_{\mathrm{eff}}}$、阻尼比 $\zeta = K_d/(2\sqrt{K_p I_{\mathrm{eff}}})$。

在**显式前向欧拉**步进下，纯阻尼方程 $I_{\mathrm{eff}}\ddot q = -K_d\dot q$ 离散更新为 $\dot q_{k+1} = (1 - K_d\Delta t/I_{\mathrm{eff}})\dot q_k$，其特征根位于单位圆内（$|\lambda| < 1$）的充要条件为：

$$
\frac{K_d\,\Delta t}{I_{\mathrm{eff}}} < 2
$$

!!! warning "低惯量腾空腿显式 PD 稳定红线：步长与阻尼比必须受控"
    - **为何发散**：四足小腿腾空时 $I_{\mathrm{eff}} \approx 0.02\ \mathrm{kg\cdot m^2}$，若沿用 $K_d = 3.0$ 且步长 $\Delta t = 0.015\ \mathrm{s}$，则 $K_d\Delta t/I_{\mathrm{eff}} = 2.25 > 2$，特征根 **$\lambda = -1.25$ 越出单位圆，导致逐拍反号高频发散**。
    - **为何 Isaac Lab 未报错**：PhysX Implicit Actuator 采用隐式欧拉，$\lambda_{\mathrm{imp}} = \frac{1}{1 + K_d\Delta t/I_{\mathrm{eff}}} \in (0, 1)$ **无条件稳定**，从而掩盖了过大的阻尼配置。
    - **工程解法**：MuJoCo 体检务必加密物理子步至 **`500 Hz`（$\Delta t = 0.002\ \mathrm{s}$）**，此时 $\lambda = +0.70$ 回归单调收敛，同时核查 $K_d$ 是否超出真机低惯量极限。

不同积分步长与显式/隐式求解下的特征根衰减曲线对比如下图所示：

![显式欧拉 PD 稳定性边界对比（低惯量腾空腿）](../../assets/figures/eng08_explicit_vs_implicit_pd.svg)

### 2.4 地面接触模型：PhysX 与 MuJoCo 接触参数差异

即便运动学、惯量与 PD 步长均已对齐，将 Isaac Lab 训练的策略部署至 MuJoCo 执行高速小跑或急转弯时，落地弹跳高度与转弯侧滑量仍常出现明显差异。这并非模型导入错误，而是源于两套物理引擎在底层**对地面碰撞与摩擦的数学建模机制不同**：PhysX 偏向刚性速度迭代互补（TGS/LCP），在离散步长内直接结算冲量；而 MuJoCo 将接触建模为允许微小弹性穿透的强凸软约束优化问题，通过 `solref` 与 `solimp` 调节接触刚度与阻尼。

| 对比维度 | Isaac Lab（PhysX GPU TGS） | MuJoCo（柔顺凸优化接触约束） | 典型跨引擎症状 |
|---|---|---|---|
| 约束数学形式 | 刚性互补 LCP / TGS 速度迭代 | 强凸软约束优化（允许微穿透） | 足垫落地弹跳高度与触地冲击峰值不同 |
| 关键软硬参数 | `restitution`、`static/dynamic_friction`、`contact_offset` | `solref="[timeconst, dampratio]"`、`solimp="[dmin, dmax, width]"` | `timeconst` 过大表现为接触过软、穿透偏深，过小则易引发刚性抖振 |
| 摩擦锥处理 | 多边形近似 + 静动摩擦分离 | 椭圆/棱锥凸约束（支持 `impratio` 提高切向刚度） | 相同 $\mu$ 下转弯/急停侧滑量可能差 `10%–30%` |

!!! note "MuJoCo 接触参数直觉与时间常数稳定下界"
    `solref = [t_c, d_r]` 等效于临界频率 $\omega_c \approx 1/t_c$、阻尼比 $\zeta \approx d_r$ 的接触弹簧阻尼。为防穿透反弹抖振，必须守住 **$t_c \ge 2\Delta t$**（如 `500 Hz`、`dt = 0.002 s` 时硬橡胶地面常设 `solref="0.004 1.0"` 或 `"0.01 1.0"`，配 `impratio="5–10"` 抑制微滑）。

完成上述四层差异对齐后，最后一步是将排查准则固化为一套不依赖肉眼观感的自动化定量验收闸门——即第 3 节的五项不变量断言与 500 Hz Sim-to-Sim 闭环体检。

## 3. 跨引擎五项定量校验与 Sim-to-Sim 闭环体检

新导入任何机器人模型前，必须严格按照**“静态几何质量 → 一阶运动学 → 动力学矩阵 → 正逆动力学互逆 → 自由摆能量守恒”**的递进顺序依次通过以下五项定量不变量断言。该顺序不可颠倒：若前置的静态质心或 Jacobian 尚未通过，后续 $M(q)$ 与能量漂移误差将相互耦合叠加，难以定位根因：

| 不变量断言项 | 推荐容差门限 | 超过门限时的优先排查方向 |
|---|---|---|
| 1. 静态构型、总质量 $m_{\mathrm{total}}$ 与质心 $p_G$ | `< 1e-6`（同源 URDF） | 世界重力方向、虚连杆附加质量或单位 `mm/m` 错位 |
| 2. 解析 Jacobian vs 中心有限差分 | `< 1e-8` | `LOCAL` / `WORLD` / `LOCAL_WORLD_ALIGNED` 参考系混用 |
| 3. 质量矩阵 $M(q)$ 与偏置力 $h(q, \dot q)$ | `< 1e-6` | 遗漏 `armature`、`damping` 或四元数序 `xyzw`/`wxyz` |
| 4. 正逆动力学互逆 `ID(q, v, FD(q, v, tau)) - tau` | `< 1e-10`（双精度） | 检查 `qfrc_actuator` vs `ctrl` 齿轮比缩放、是否误含接触力 |
| 5. 零阻尼自由摆能量漂移（500 步 $\Delta t = 2\ \mathrm{ms}$） | `< 1e-4 J`（RK4） | 检查隐藏关节阻尼、隐式数值耗散或步长过粗 |

### 3.1 500 Hz Sim-to-Sim 闭环体检流程（PyTorch 策略 → MuJoCo）

五项不变量断言全部通过后，最后一道上机前闸门是 **500 Hz 物理步进 / 50 Hz 策略推理（`decimation = 10`，$\Delta t = 0.002\ \mathrm{s}$）的 Sim-to-Sim 体检闭环**。完整执行流程分为四步：

**步骤 1（四元数转机身重力投影）**：读取 MuJoCo `data.qpos[3:7]` 的 `[w, x, y, z]` 四元数，按解析式映射为机身系单位重力向量 $g_b = R(q)^T [0, 0, -1]^T$：

$$
g_b = \begin{bmatrix} -2(xz - wy) \\ -2(yz + wx) \\ -(1 - 2(x^2 + y^2)) \end{bmatrix}
$$

**步骤 2（按关节名重排观测（每 10 步 / 50 Hz 触发））**：通过 `isaac_to_mj_idx` 将 MuJoCo 关节位置与速度重排至 Isaac Lab 顺序并扣除标称站姿 `default_q`，与角速度 `data.qvel[3:6]`、$g_b$、期望指令及上一帧动作拼接为观测向量，送入策略推理并对输出限幅（如 $\pm 10.0$）；

**步骤 3（逆映射回 MuJoCo 顺序计算显式 PD（每步 / 500 Hz 执行））**：通过逆索引 `mj_to_isaac` 将动作还原至 MuJoCo 关节顺序，计算期望角 $q^d = q_{\mathrm{default}} + \alpha \cdot a$ 与显式力矩 $\tau = K_p(q^d - q) - K_d\dot q$；

**步骤 4（力矩包络钳位与物理步进）**：将 $\tau$ 限幅在 $\pm\tau_{\mathrm{limit}}$ 内写入 `data.ctrl`，调用 `mj_step` 连续运行 `5000` 步（`10 s` 体检剧本），核查站立稳态、指令跟踪与力矩饱和率（完整验证用例见仓库 `code/projects/test_projects_and_eng.py`）。

以下第 4 节给出上述四元数分量序与 2R 五项不变量的具体数值算例，供跨引擎对账时直接核验。

## 4. 完整数值算例（Python 验算）

**算例 1（对应 2.1 节）：四元数分量序混淆导致的重力投影反号**。设机身向前抬头俯仰 $\theta = +30^\circ$（绕 $Y$ 轴正转），标准 `[w, x, y, z]` 为 $[\cos 15^\circ,\; 0,\; \sin 15^\circ,\; 0]$，代入得正确机身重力投影 **$g_b = [+0.5000,\; 0,\; -0.8660]^T$**。若误将 ROS/Pinocchio 的 `[x, y, z, w]` 格式 $[0,\; \sin 15^\circ,\; 0,\; \cos 15^\circ]$ 直接传入该函数，输出立即反号为 **$[-0.5000,\; 0,\; -0.8660]^T$**，策略将误判为向后仰倒并反向剧烈蹬地导致翻覆。

**算例 2（对应第 3 节）：2R 机械臂跨引擎五项不变量基准（匹配 `code/projects/test_projects_and_eng.py`）**。对连杆参数 $l_1 = 0.5\ \mathrm{m},\; l_2 = 0.4\ \mathrm{m},\; m_1 = 2.0\ \mathrm{kg},\; m_2 = 1.0\ \mathrm{kg}$ 的 2R 机械臂：

- 在参考构型 $q = (0,\; \pi/2),\; \dot q = 0$ 处，$M = \begin{bmatrix} 0.47 & 0.053333 \\ 0.053333 & 0.053333 \end{bmatrix}$，$G = [9.81,\; 0]^T\ \mathrm{N\cdot m}$，$J_p = \begin{bmatrix} -0.4 & -0.4 \\ 0.5 & 0 \end{bmatrix}$；
- 在随机构型 $q = (0.6,\; -1.1),\; \dot q = (1.2,\; -0.7)$ 下，解析 $J_p$ 与中心有限差分误差 **`< 1e-8`**，正逆动力学闭环误差 **`< 1e-12`**，零外力矩 RK4 自由摆 500 步（`1.0 s`）能量漂移 **`< 1e-7 J`**。

## 5. 易混概念、实测边界与工程红线

- **URDF 自动转 MJCF 的隐蔽丢参**：MuJoCo 自动导入 URDF 时默认合并固定关节并可能丢失减速比、阻尼或限幅；导出后务必核对 `forcerange`、`armature`、`damping` 及足端 `solref`/`solimp`，再重跑五项断言。
- **本仓库实测边界声明**：当前 Python 虚拟环境仅安装 `numpy` 与 `scipy`，尚未安装并实测运行真实 Pinocchio / MuJoCo / Isaac Lab 二进制库。理论解析部分（2R 机械臂与五杆 3D 闭链）已通过 `pytest` 交叉复算；跨真库对接实验在 [UR5e 全链路控制与选型](../../09_个人项目集合/4.六轴机械臂UR5e/UR5e全链路控制与选型.md) 的 E01–E15 计划表及 `progress.yaml` 中如实维持 `待确认 / 未运行`。

至此，第八大章已完成从底层电机执行器（8.1）、硬实时多速率调度（8.2）、ROS 2 / OCS2 软件架构（8.3）到跨物理引擎验证（8.4）的全栈工程闭环；下一步可进入 [九、个人项目集合](../../09_个人项目集合/index.md)，查看上述工程规范如何在真实机器人项目中完整落地。

## 6. 自测题

1. 将 Isaac Lab 策略迁移到 MuJoCo 做 500 Hz 体检时，若启动瞬间四条腿沿反方向剧烈扭曲发散，应最先排查哪三项索引与约定对齐清单？
2. 为什么将 MuJoCo `data.ctrl` 当作纯广义力矩送入 Pinocchio `aba`/`rnea` 核对加速度时经常差出一个减速比甚至完全不对等？正确应读取哪个字段？
3. 为什么在 Isaac Lab 隐式 PD 里表现良好的高阻尼参数 $K_d = 3.0$，搬到显式力矩欧拉步进仿真或低惯量腾空腿上会立刻激发高频发散？请用稳定判据 $K_d \Delta t / I_{\mathrm{eff}} < 2$ 说明。
4. MuJoCo 中 `solref = [timeconst, dampratio]` 在 500 Hz（`dt = 0.002 s`）仿真时为什么一般不应把 `timeconst` 设得小于 `0.004 s`？
5. 在自由下摆能量守恒检查中，若无外力无阻尼下 1 秒内机械能持续增长超过 `5%`，应先排查哪些模型或数值积分设置？

??? info "自测参考解析（点击展开核对）"
    - **第 1 题**：优先排查三项约定：一是按关节名建立显式重排映射表（`isaac_to_mj_idx` 与 `mj_to_isaac`），禁止靠数字下标硬对齐；二是四元数序转换（MuJoCo/Isaac Lab 默认 `[w, x, y, z]` 与 ROS/Pinocchio `[x, y, z, w]`），确认机身重力投影 `g_b` 符号正确；三是 `default_q` 零位偏置、正方向定义与 `action_scale` 是否两端一致。
    - **第 2 题**：当 MuJoCo 定义了 `<position>`、`<velocity>` 或带减速比 `<motor gear="N">` 的执行器时，`data.ctrl` 只是上层控制器输入指令而非直接注入关节的广义力矩。正确做法是读取 `data.qfrc_actuator`（并确保无碰撞外力或单独剔除接触项），再送入 Pinocchio `aba`/`rnea` 核对。
    - **第 3 题**：显式欧拉积分下单个关节的稳定性要求满足 $K_d \Delta t / I_{\mathrm{eff}} < 2$。腾空摆动小腿的折算惯量 $I_{\mathrm{eff}}$ 极小（如 `0.02 kg·m²`），若步长偏粗（如 $\Delta t = 0.015\ \mathrm{s}$），则 $3.0 \times 0.015 / 0.02 = 2.25 > 2$，离散特征根 $\lambda = -1.25$ 跑出单位圆引发高频发散；而 Isaac Lab PhysX 隐式 PD 特征根恒在 $(0, 1)$ 内无条件稳定，掩盖了这一问题。
    - **第 4 题**：在 `solref = [t_c, d_r]` 中，约束恢复等效临界频率约为 $1/t_c$。经验稳定约束要求时间常数至少满足 $t_c \ge 2\Delta t$；在 `500 Hz`（`dt = 0.002 s`）下小于 `0.004 s` 会导致约束过硬、超出离散步长积分稳定范围，容易诱发接触反弹抖振与数值发散。
    - **第 5 题**：优先排查两类来源：一是数值积分器设置，若使用了显式欧拉等非辛/低阶积分器或仿真步长 $\Delta t$ 过粗，离散截断误差会持续向系统注入虚假能量（应改用更小步长与 RK4 或隐式/辛积分器）；二是模型隐藏项，检查是否残留了非零执行器偏置、`passive` 弹性项或未清零的接触/限位穿透冲量。

## 7. 参考资料

- 原学习底稿：`运控_只读源稿/机械臂.md`（第 5.6 节与附录 B E03）与 `运控_只读源稿/Reinforce_learning.md`（第 12 章）
- 同仓数值检验：`code/projects/test_projects_and_eng.py`（`test_ur5e_2r_baseline_and_cross_engine_consistency_checks`）与 `code/dynamics/test_rigid_body_dynamics.py`
