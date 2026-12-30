# Pure Pursuit 与 Stanley 横向路径跟踪控制

!!! abstract "本篇定位"
    - **核心问题**：给定上游（如 Hybrid A\*）规划出的参考路径 $(x_{\mathrm{ref}},y_{\mathrm{ref}},\psi_{\mathrm{path}},\kappa)$ 与实时定位 $(x,y,\mathrm{yaw},v)$，如何在不辨识轮胎侧偏力学的前提下，仅凭几何运动学让前轮转向移动平台在起步、直道与急弯中稳健收敛回参考线？
    - **前置依赖**：[图搜索 A\* 与 Hybrid A\* 规划](../2.路径规划与避障/图搜索A星与Hybrid_A星规划.md)（上游曲率连续参考路径的来源）与阿克曼自行车运动学；[构型空间与 RRT](../2.路径规划与避障/构型空间与RRT.md) 面向高维机械臂、与本篇无依赖关系，仅作规划层对照。
    - **下游衔接**：[自平衡单车：Stanley 转向接口改造与科三抗扰](../../09_个人项目集合/1.自平衡单车/Stanley转向接口改造与科三抗扰.md)。
    - **代码验证**：`code/planning/test_motion_planning.py`（`test_stanley_geometry_and_closed_loop_convergence`）

刚把地面无人小车或自平衡单车放上跑道时，最令初学者抓狂的往往不是参数没调好，而是两件完全相反的诡异现象：要么用 **Pure Pursuit（纯追踪）** 一到急弯就毫不留情地顺着弯心内侧“切弯抄近道”，直接压上内圈路沿；要么换上 **Stanley** 后，刚把车偏离中线 $20\,\mathrm{cm}$ 放手，舵轮非但不往回拉，反而猛打满舵越跑越偏——或者在零速起步瞬间原地左右疯狂抽搐。

这两幕分别揭示了移动平台路径跟踪的三大底层机理：**参考点锚定在哪（后轴前视 vs 前轴直驱）**、**符号正反馈红线（`CT_SIGN`）**以及**低速奇异与弯道稳态外偏的增广补偿**。

> **全篇统一符号约定**：标准右手平面坐标系，航向角 $\mathrm{yaw}$ 与最近路点切向角 $\psi_{\mathrm{path}}$ 逆时针为正；前轮转角左转 $\delta>0$；航向误差 $\psi_e=\operatorname{wrap}_{(-\pi,\pi]}(\psi_{\mathrm{path}}-\mathrm{yaw})$；前轴在路径左法向投影 $e_{\mathrm{left}}$（车在路径左侧为正），控制器横向误差 $e=-e_{\mathrm{left}}$（**右偏为正**）；左弯路径曲率 $\kappa>0$；仅讨论前进工况，轴距记为 $L$；$v$ 在 §2.3 的收敛证明中指前轴速度大小（与后轴速度差一个 $1/\cos\delta$ 因子，小转角下二阶小量，见该节说明）。

---

## 1. Pure Pursuit：后轴前视几何与切弯硬伤

在低中速无强侧滑场景中，动力学 MPC 需要辨识轮胎侧偏刚度并在线解 QP，部署门槛较高。模仿人类“盯着前方一段距离打方向盘”的 **Pure Pursuit（纯追踪）** 则将跟踪简化为极简的圆弧几何问题：

1. 以后轴中心 $(x,y)$ 为圆心、前视距离 $L_d>0$ 为半径，沿参考路径前方寻找前视目标点 $(x_g,y_g)$。以下 $L_d$ 指后轴至目标点的真实弦长；若实现按弧长前推 $L_d$ 选点，弦长小于弧长，式 (1) 分母必须换成实际弦长 $\|(x_g,y_g)-(x,y)\|$，否则指令曲率被系统性低估（$R_{\mathrm{path}}=2\,\mathrm{m}$、弧长 $2\,\mathrm{m}$ 时低估约 $4.1\%$），定曲率稳态误差也不再为零。
2. 计算车头航向指向视线向量的有符号夹角 $\alpha = \operatorname{wrap}_{(-\pi,\pi]}\big(\operatorname{atan2}(y_g-y,\;x_g-x)-\mathrm{yaw}\big)$。
3. 转弯圆心 $O$、后轴与前视点构成腰长为 $R$、底边为弦长 $L_d$、顶角为 $2\alpha$ 的等腰三角形（两底角为 $\frac{\pi}{2}-\alpha$）。由正弦定理：

$$
\begin{aligned}
\frac{L_d}{\sin(2\alpha)} &= \frac{R}{\sin\left(\frac{\pi}{2}-\alpha\right)} \\
\implies \frac{L_d}{2\sin\alpha\cos\alpha} &= \frac{R}{\cos\alpha} \implies \kappa = \frac{1}{R} = \frac{2\sin\alpha}{L_d}
\end{aligned}
$$

（当 $\cos\alpha=0$ 即目标点正处于车体正侧方时，意味着路径检索已出错，应先重置索引而非硬算。）代入阿克曼几何 $\tan\delta = L\kappa$，即得 **Pure Pursuit 控制律**：

$$
\delta_{\mathrm{PP}} = \arctan\!\left(\frac{2L\sin\alpha}{L_d}\right)
\tag{1}
$$

尽管式 (1) 仅有一个核心参数 $L_d$ 且天生平滑抗毛刺，它却存在无法调和的结构性短板：工程上必须按车速线性调度 $L_d=\operatorname{clip}(k_{ld}|v|+L_{d,\min},\;L_{d,\min},\;L_{d,\max})$。若 $L_d$ 太小，高速下等效增益飙升导致画龙振荡；若 $L_d$ 太大，在曲率突变或折角处前视点会跨过弯顶落到下一段路径上，车辆随之向弯心内侧切入（**Corner Cutting**）。

这里必须把一个常用几何量与跟踪误差的口径分清。前视弦相对参考圆弧的最大法向偏离称为**弓高**（sagitta）：弯道半径 $R_{\mathrm{path}}=2.0\,\mathrm{m}$ 时，$R_{\mathrm{path}}-\sqrt{R_{\mathrm{path}}^2-(L_d/2)^2}$ 在 $L_d=1.0\,\mathrm{m}$ 时为 $0.0635\,\mathrm{m}$，$L_d=2.0\,\mathrm{m}$ 时为 $0.2679\,\mathrm{m}$（近似按 $L_d^2/(8R_{\mathrm{path}})$ 增长，见图 1）。==弓高是弦与弧之间的几何距离，不是车辆的稳态横向跟踪误差==：车辆并不沿弦行驶，而是沿式 (1) 给出的圆弧行驶并逐拍重选前视点。理想定曲率圆弧上若后轴恰在路径上，则 $\sin\alpha=L_d/(2R_{\mathrm{path}})$，式 (1) 给出 $\kappa=1/R_{\mathrm{path}}$，稳态横向误差为零（前提：连续更新、无延迟与舵角饱和、$L_d$ 为真实弦长）。真实切弯发生在入弯/出弯的曲率过渡、折线顶点与路径离散采样处，其幅值由 $L_d$、曲率变化率、入弯状态与采样方式共同决定，只与弓高同量级相关、并不等于弓高；弓高适合用作「$L_d$ 相对弯道半径是否过大」的几何尺度指标，不能直接当作 $e_{\mathrm{ss}}$ 填入误差预算。

![Pure Pursuit 几何与切弯弓高](../../assets/figures/plan_pure_pursuit_geometry.svg)

*图 1　左：Pure Pursuit 以后轴为基准构建连接前视点的等腰圆弧三角形；右：$R_{\mathrm{path}}=2.0\,\mathrm{m}$ 弯道上，$L_d$ 由 $1.0\,\mathrm{m}$ 增至 $2.0\,\mathrm{m}$ 时弦弧弓高由 $0.0635\,\mathrm{m}$ 增至 $0.2679\,\mathrm{m}$（几何尺度指标，非稳态跟踪误差）。*

---

## 2. Stanley 前轴锚定几何与闭合收敛证明 {: .derivation-heading }

Pure Pursuit 之所以依赖前视距离提前预瞄，是因为它把参考点拴在了后轴上：打舵后必须通过车身旋转积分才能改变后轴的横向位移，相对阶更高、相位滞后明显。**Stanley**（2005 年 DARPA 无人车冠军 Stanley 车队核心算法）的破局点极为干脆——**直接把参考点前移至前轴中心**。

### 2.1 前轴坐标映射与双分量经典控制律

转向轮直接安装在前轴上，前轴瞬时速度方向严格等于 $\mathrm{yaw}+\delta$，因此前轮转角直接出现在前轴横向误差的一阶导数中（相对阶降为 $1$），无需前视距离即可消除入弯相位滞后与切弯。已知后轴定位 $(x,y,\mathrm{yaw})$ 时，沿车头方向前推轴距 $L$（若定位天线在质心，须改用质心至前轴的真实纵向距）得前轴位置：

$$
x_f = x + L\cos(\mathrm{yaw}), \qquad y_f = y + L\sin(\mathrm{yaw})
$$

经典 Stanley 将纠偏职责清晰拆为两项相加：

$$
\delta = \psi_e + \arctan\!\left(\frac{Ke}{v}\right)
\tag{2}
$$

第一项 $\psi_e=\operatorname{wrap}_{(-\pi,\pi]}(\psi_{\mathrm{path}}-\mathrm{yaw})$ 负责把车头摆正平行于路径切线（必须做跨 $\pm\pi$ 归一化，否则过 $180^\circ$ 瞬间舵机会猛打一整圈）；第二项 $\arctan(Ke/v)$ 经反正切函数软饱和在 $(-\pi/2,\pi/2)$ 内，负责将前轴横向拉回中线，且高速时自动调低相同偏差下的打舵烈度（增益 $K$ 单位为 $\mathrm{s^{-1}}$）。

### 2.2 左法向投影与 `CT_SIGN` 符号铁律

设最近参考路点为 $(x_0,y_0)$、单位切向 $\hat t=[\cos\psi,\sin\psi]^T$，逆时针旋转 $90^\circ$ 得左法向单位向量 $\hat n_L=[-\sin\psi,\cos\psi]^T$。前轴相对路径的左偏距离为：

$$
e_{\mathrm{left}} = -(x_f-x_0)\sin\psi + (y_f-y_0)\cos\psi
$$

!!! danger "符号铁律：控制器横向误差必须取右偏为正（CT_SIGN = -1）"
    在左转 $\delta>0$ 约定下，当车位于路径**左侧**（$e_{\mathrm{left}}>0$）时，前轮必须向**右**打舵（$\delta<0$）才能回到中线。如果糊涂地把 $e_{\mathrm{left}}$ 直接塞进式 (2) 的 $+\arctan(Ke/v)$，左偏反而输出正转角继续往左死拐，形成正反馈发散（见图 2）！因此控制器内部必须取 $e = -e_{\mathrm{left}}$（工程参数常命名为 `CT_SIGN = -1.0`）。**实车首测第一动作**：人工将车放到路径一侧静置或低速起步，观察舵轮打角方向；只要往偏外侧反打，立刻翻转 `CT_SIGN`，绝不要先调增益。

![Stanley 前轴几何与符号约定](../../assets/figures/plan_stanley_front_axle_geometry.svg)

*图 2　前轴锚定几何与 `CT_SIGN = -1` 符号校准：车在路径左侧（$e_{\mathrm{left}}>0$）时横向项输出负角（右打舵回中线），否则形成右侧卡片所示的正反馈发散。*

### 2.3 非线性闭合收敛方程：大小误差双模态稳定性

在局部直道近似（$\psi_{\mathrm{path}}=0$、无侧滑、舵机未饱和）下，记 $\theta=\mathrm{yaw}$，此时 $e=-y_f$、$\psi_e=-\theta$。前轴速度方向为 $\theta+\delta$、大小记为 $v$（前轴速度），故横向误差满足 $\dot e = -\dot y_f = -v\sin(\theta+\delta) = -v\sin(\delta-\psi_e)$。若传感器给出的是后轴速度 $v_r$，两者关系是 $v=v_r/\cos\delta$，代入后 $\dot e=-v_r\sin(\delta-\psi_e)/\cos\delta$，不再是只含 $e$ 的闭合方程；小转角下 $\cos\delta\approx1$，两式差别为二阶小量，式 (3) 的双模态结论不变，但把式 (3) 称为“精确”时必须声明 $v$ 的口径。将式 (2) 的 $\delta-\psi_e=\arctan(Ke/v)$ 代入并利用三角恒等式 $\sin(\arctan u)=u/\sqrt{1+u^2}$，消去角变量得闭合一阶非线性自治 ODE：

$$
\dot e = -v\sin\!\left(\arctan\frac{Ke}{v}\right) = -\frac{Ke}{\sqrt{1+(Ke/v)^2}}
\tag{3}
$$

==式 (3) 完美揭示了 Stanley 同时兼顾小误差精确跟踪与大误差安全切入的双模态本性==：

- **小误差指数收敛**：当 $|Ke/v|\ll 1$ 时分母趋近 $1$，$\dot e\approx -Ke$，横向误差按时间常数 $\tau=1/K$ 指数衰减 $e(t)\approx e(0)e^{-Kt}$；
- **大误差恒速切入**：当 $|Ke/v|\to\infty$ 时 $\delta-\psi_e\to\pm\pi/2$，$\dot e\to \mp v$，车辆以垂直中线的最大法向分速（受物理舵角限幅 $\delta_{\max}$ 制约上限为 $v\sin\delta_{\max}$）稳健切回路径，绝不发散画圈。

---

## 3. 增广 Stanley：修补起步抽搐与弯道稳态外偏 {: .derivation-heading }

经典律式 (2) 在中速直道极其惊艳，但刚上真车起步和过弯时会立刻暴露两个致命缺陷：

1. **极低速分母除零抽搐**：起步或临停 $v\to 0$ 时，哪怕里程计只有 $2\,\mathrm{cm}$ 高频抖动，$Ke/v$ 也被吹大至无穷大，导致转向舵机在原地 $\pm 90^\circ$ 剧烈抽搐。
2. **定曲率弯道稳态外偏**：在左弯道（$\kappa=1/R>0$）上，纯阿克曼几何客观需要维持前轮基础转角 $\delta_{\mathrm{ff}}=\arctan(L\kappa)$ 才能贴弯行驶。纯反馈律式 (2) 在车头已经对齐切线（$\psi_e=0$）时，被迫靠留出一段稳态横向偏移 $e_{\mathrm{ss}}$ 来硬凑出这个转角：$\arctan(Ke_{\mathrm{ss}}/v)=\arctan(L\kappa)\implies e_{\mathrm{ss}}=vL\kappa/K>0$——也就是说，**没有曲率前馈，车辆过弯必然稳态偏出弯道外侧**。式中 $e_{\mathrm{ss}}$ 是前轴参考点口径、且用了 $\psi_e=0$ 与 $L\ll R$、$e\ll R$ 的局部近似；严格圆弧几何下前轴轨迹半径与后轴相差 $\sqrt{R^2+L^2}-R\approx L^2/(2R)$ 量级（$L=0.205\,\mathrm{m}$、$R=2\,\mathrm{m}$ 时约 $1.0\,\mathrm{cm}$），所以加前馈后外偏是压到厘米量级残差、不是数学上严格归零，报告误差预算时要留这一项。

在分母引入<span class="ekf-key">低速软化常数 $k_s>0$</span>（单位 $\mathrm{m/s}$）并叠加<span class="ekf-key">阿克曼曲率前馈 $\arctan(L\kappa)$</span>，即得工程标准**增广 Stanley 控制律**：

$$
\delta = \psi_e + \arctan\!\left(\frac{Ke}{v + k_s}\right) + \arctan(L\kappa)
\tag{4}
$$

- **低速软化的平滑代价**：分母改为 $v+k_s$（比硬分段速度地板更连续）彻底消除了零速奇异，代价是小误差等效收敛时间常数由 $1/K$ 拉长为 $(v+k_s)/(Kv)$，且若只加软化不加前馈，弯道稳态外偏还会略微放大为 $L\kappa(v+k_s)/K$——因此**软化与前馈必须成对启用**。
- **曲率平滑纪律**：前馈项 $\kappa$ 必须来自样条拟合或低通平滑后的参考路径（如 Hybrid A\* 后处理平滑轨），严禁用原始离散三点差分求曲率，否则路径毛刺会直接变成方向盘高频抖振。
- **高速阻尼（可选）**：高速段（如 $>5\,\mathrm{m/s}$）受舵机与定位延迟影响仍可能出现蛇行画龙，工程上可随车速衰减 $K(v)$ 或引入航向角速率阻尼 $-k_d\dot{\mathrm{yaw}}$（阻尼符号须结合角速度正方向实测确认）。最终输出必须叠加机械舵角与舵速限幅。

---

## 4. 数值验算、选型对比与单车接口边界

以实测自平衡单车轴距 $L=0.205\,\mathrm{m}$、横向增益 $K=1.5\,\mathrm{s}^{-1}$ 对照验证核心指标：

| 验证维度 | 算例工况 | 解析与仿真结果 | 物理意义 |
|---|---|---|---|
| **前轴与法向投影** | 直道 $(0.205, 0.25)$；$45^\circ$ 斜道偏离 $(0,\sqrt2)$ | $e_{\mathrm{left}}=+0.25\,\mathrm{m}$ 与 $+1.00\,\mathrm{m}$ | 坐标旋转正交距离精确，锁定 `CT_SIGN` 基准 |
| **瞬时闭环收敛率** | $e=+0.25\,\mathrm{m},\;\psi_e=-0.1\,\mathrm{rad},\;v=2.0\,\mathrm{m/s}$ | $\delta=+0.08535\,\mathrm{rad}\,(4.89^\circ)$；$\dot e=-0.3686\,\mathrm{m/s}$ | 与非线性收敛律式 (3) 精确吻合 |
| **低速软化抑制** | 起步 $v=0.05\,\mathrm{m/s},\;e=0.30\,\mathrm{m},\;k_s=0.5\,\mathrm{m/s}$ | 首拍横向角由 $83.7^\circ$ 柔和压至 $39.3^\circ$；$2\,\mathrm{m/s}$ 下 $\tau=0.833\,\mathrm{s}$ | 消除原地打死抽搐，巡航仅轻微变慢 |
| **弯道曲率前馈** | $R=2.0\,\mathrm{m}\,(\kappa=0.5\,\mathrm{m}^{-1}),\;v=2.0\,\mathrm{m/s}$ | $\delta_{\mathrm{ff}}=0.10214\,\mathrm{rad}\,(5.85^\circ)$；无前馈稳态外漂 $13.67\,\mathrm{cm}$ | 预先抵消阿克曼转向几何需求，外偏压至厘米量级残差 |

上述收敛轨迹与低速软化对比见图 3：

![Stanley 收敛曲线与低速软化对比](../../assets/figures/plan_stanley_convergence_and_ff.svg)

*图 3　左：式 (3) 闭环收敛轨迹对比（$k_s=0$ 与 $k_s=0.5$ 平滑过渡，低速 $v=0.4$ 呈现大转角切入特征）；右：极低速软化将首拍舵角从 $83.7^\circ$ 压至 $39.3^\circ$，曲率前馈将 $R=2\,\mathrm{m}$ 弯道的 $13.67\,\mathrm{cm}$ 稳态外偏压至厘米量级残差（见 §3 参考点口径说明）。*

将三种主流平面横向跟踪器放在同一选型坐标下：

| 算法 | 核心结构 | 优点与短板 | 典型适用场景 |
|---|---|---|---|
| **Pure Pursuit** | 后轴 + 前视距离 $L_d(v)$ | 极平滑、抗路径噪点强；曲率突变/折角处向内切弯、无显式航向修正（理想定曲率稳态误差为零，弓高不是 $e_{\mathrm{ss}}$） | 仓库 AMR、农机、低中速温和循迹 |
| **增广 Stanley** | 前轴 + $K, k_s, \arctan(L\kappa)$ | 无前视跨段切弯机制、双模态收敛强、可改接航向环；依赖准确定位与平滑曲率，最近点投影跳变时仍会瞬时打舵 | 园区无人车、中速精准循迹、**平衡单车外环** |
| **MPC 路径跟踪** | 运动学/动力学预测 + QP | 显式处理前瞻曲率、轮胎侧偏与执行限幅；调参及算力门槛高 | 高速赛道、低附着漂移极限动态 |

> **自平衡单车非最小相位接口边界**：四轮汽车版直接把 $\delta$ 发给前轮舵机；但两轮自平衡单车必须靠车体侧倾（$\mathrm{lean}=\arctan\frac{v^2}{gR}$）产生向心力，且存在著名的**反向舵（非最小相位）效应**——欲向右转弯必须先瞬间向左微打舵让车身向右倾倒！因此绝不可把汽车横向反馈角直接喂给单车舵机。在[Stanley 转向接口改造与科三抗扰](../../09_个人项目集合/1.自平衡单车/Stanley转向接口改造与科三抗扰.md)中，增广 Stanley 输出改接为目标航向 `g_yaw_ref` 驱动三环平衡内环，并叠加经同步低通滤波的倾斜与转向双前馈。

---

## 5. 实车调试排查顺序

上车跑歪时切勿盲目乱拧增益，按以下顺序逐级排障：

1. **越走越偏、放到两侧皆猛打反** $\to$ 立即检查并翻转 `CT_SIGN` 符号约定；
2. **跨越正南/正西（$\pm\pi$ 跳变处）舵机瞬间猛转一圈** $\to$ 核查 $\alpha$ 与 $\psi_{\mathrm{path}}-\mathrm{yaw}$ 是否漏掉 `wrap_to_pi`；
3. **直线来回画龙振荡** $\to$ 调低增益 $K$、增加纯延迟检查或加入航向阻尼，确认不是后轴/前轴位置推算错位；
4. **原地起步舵机咔咔抽搐** $\to$ 启用并增大低速软化 $k_s$；
5. **过弯稳态压外圈** $\to$ 检查平滑曲率 $\kappa$ 符号是否与左弯正对齐并启用 $\arctan(L\kappa)$；
6. **过路口或路径自交处突然猛打一舵** $\to$ 检查最近点投影是否跳到另一支路径上，投影搜索应带上一拍索引的连续性约束、只在邻域窗口内找最近点。

此外切记：**倒车工况（$v<0$）必须重新推导全套符号与稳定性，严禁直接把 $|v|$ 代入式 (2)–(4)**。舵角与舵速限幅、定位延迟都会破坏 §2.3 的无饱和证明，高速下先按延迟估算相位裕度再定 $K$，不要只看直道收敛曲线。

跟踪层最后拼的不是公式，是口径：参考点在哪、误差哪边为正、速度是哪个轴的速度、曲率是哪个参考点的曲率。四样对齐，Pure Pursuit 和 Stanley 都好调；一样对不齐，增益调得再细也是在错误的方向上用力。

## 6. 参考资料

- R. Craig Coulter, *Implementation of the Pure Pursuit Path Tracking Algorithm*, CMU-RI-TR-92-01, 1992.
- Gabriel M. Hoffmann et al., "Autonomous Automobile Trajectory Tracking for Off-Road Driving: Controller Design, Experimental Validation and Racing", *ACC*, 2007（Stanley 原始推导）.
- Jarrod M. Snider, *Automatic Steering Methods for Autonomous Automobile Path Tracking*, CMU-RI-TR-09-08, 2009.
