# 构型空间与 RRT

!!! abstract "本章定位"
    - **核心问题**：当工作台存在立柱、夹具或自碰撞约束时，如何在 $6\text{–}7$ 维高维关节空间中突破网格搜索的维度灾难，为机械臂自动搜出一条全连杆无碰撞、足够短且平滑的可执行路径？
    - **前置依赖**：[正运动学与 DH 参数](../../02_运动学与动力学/1.刚体与串联运动学/正运动学与DH参数.md)、[图搜索 A\* 与 Hybrid A\* 规划](图搜索A星与Hybrid_A星规划.md)（理解低维网格搜索如何被高维维度灾难击垮）。
    - **下游衔接**：[多轴同步与三维姿态插值](../1.轨迹生成与时间参数化/多轴同步与三维姿态插值.md)、[全身控制 WBC 与 HQP](../../05_控制理论与算法/8.全身控制WBC/全身控制WBC与HQP.md)。
    - **代码验证**：`code/planning/test_motion_planning.py`（`test_cspace_collision_and_rrt_rewire`）

在二维仓库里，[图搜索 A\* 与 Hybrid A\* 规划](图搜索A星与Hybrid_A星规划.md)能用网格确定性地找到完美路径；可一旦把舞台换成一台六轴或七轴协作机械臂，情况瞬间失控：哪怕每根关节轴只粗略切出 $50$ 格，全空间节点数也暴涨到 $50^6\approx 1.56\times 10^{10}$ 个——既装不进内存，也算不完。更致命的现场事故发生在自以为聪明的“只规划末端轨迹”上：工程师让机械爪灵巧地绕过了桌上的立柱，上电一跑，肘部却连同大臂一头撞歪了立柱——末端安全，不代表整条机械臂安全。

因此，高维避障规划必须完成两次思维跃迁：先把整台带体积的多连杆机械臂压缩成高维<span class="ekf-key">构型空间（C-Space）</span>中的一个抽象点并造出严密的**全连杆防穿墙裁判**；再放弃显式网格，改用随机采样树沿着 **RRT $\to$ RRT\* $\to$ Informed RRT\* $\to$ Shortcut** 四级演进搜出高质量路径，最终把干净的航点折线交由时间参数化与底层全身控制消费。

---

## 1. 构型空间建模与全连杆防穿墙裁判

### 1.1 为什么不能只规划末端 TCP

机械臂是一串具有三维几何包络的多连杆刚体。在三维工作空间里只检查末端工具中心点（TCP）是否碰障，等同于假定中间所有大臂、小臂和手腕都没有体积。

构型空间把整台 $n$ 自由度机械臂的几何形态浓缩为广义关节向量 $q\in\mathcal{C}\subseteq\mathbb{R}^n$。整个 $n$ 维构型空间按物理合法性严格切分为两块：

- **障碍构型空间 $\mathcal{C}_{\mathrm{obs}}$**：只要满足以下任一条件即判为禁区——任意连杆、夹爪或负载几何包络与环境障碍干涉；非相邻连杆自碰撞；任意关节超出软限位。
- **自由构型空间 $\mathcal{C}_{\mathrm{free}}=\mathcal{C}\setminus\mathcal{C}_{\mathrm{obs}}$**：合法规划域。路径规划的目标是寻找连续映射 $\sigma:[0,1]\to\mathcal{C}_{\mathrm{free}}$ 连通 $q_{\mathrm{start}}$ 与 $q_{\mathrm{goal}}$。

> **2R 机械臂穿柱反例**：考虑平面 2R 臂（$l_1=0.5\,\mathrm{m},\;l_2=0.4\,\mathrm{m}$）处于构型 $q=[0,\;\pi/2]^{\mathrm T}$，此时末端 TCP 位于 $[0.5,\;0.4]^{\mathrm T}\,\mathrm{m}$。若 $(0.25,\;0)^{\mathrm T}$ 处立有一根半径 $0.08\,\mathrm{m}$ 的立柱，TCP 到柱心距离为 $\sqrt{0.25^2+0.4^2}\approx 0.472\,\mathrm{m}\gg 0.08\,\mathrm{m}$，表面看似极其安全；然而第一连杆沿 $x$ 轴从原点伸向 $(0.5,0)$，其中点恰好穿过立柱中心！**碰撞检查必须覆盖 URDF/SRDF 定义的全连杆胶囊体或凸包集合**。

实现中还须注意两点：其一，各关节量程与扫掠臂展不同，距离 $\|\cdot\|$ 常采用正定对角加权范数 $\|q\|_W=\sqrt{q^{\mathrm T}Wq}$；其二，连续转动关节具有 $2\pi$ 周期拓扑（$-\pi$ 与 $\pi$ 为同一物理角），求距与插值必须走最短环绕角。

### 1.2 边碰撞检查：分段步距与二分递归防穿墙

即使两个相邻采样节点 $q_1,q_2\in\mathcal{C}_{\mathrm{free}}$ 都无碰撞，直接连线 $q(s)=(1-s)q_1+s q_2$ 仍可能发生“穿墙漏检”——粗步长直接跨越薄壁或细立柱。

防漏检的关键在于限制相邻两个校验姿态之间机械臂任意点在三维空间扫过的最大位移。设最大位移放大系数为 $L_{\max}$（单位 $\mathrm{m/rad}$，平面臂可保守取总臂展，一般机械臂取各连杆点雅可比范数上界），环境最薄障碍或包络最小半径为 $r_{\min}$。要求单步校验间隔 $\Delta q_{\mathrm{chk}}$ 扫掠不超过半个最小半径，即 $L_{\max}\Delta q_{\mathrm{chk}}\le r_{\min}/2$，从而一条长度为 $\|q_2-q_1\|$ 的边最少须均分为：

$$
N_{\mathrm{seg}} = \left\lceil\frac{2L_{\max}\,\|q_2-q_1\|}{r_{\min}}\right\rceil
\tag{1}
$$

沿用上述 2R 算例（$L_{\max}=0.9\,\mathrm{m},\;r_{\min}=0.08\,\mathrm{m}$），一条长 $\|q_2-q_1\|=0.5\,\mathrm{rad}$ 的采样边必须切分至少 $N_{\mathrm{seg}}=\lceil 2\times 0.9\times 0.5/0.08\rceil=12$ 段（$11$ 个内点）。校验顺序强烈建议采用**二分递归次序**（先查 $s=0.5$，再查 $0.25,0.75$，依次加密）：若障碍恰好挡在边中段，第 $1$ 步即可提前拦截并中止，大幅节省碰撞检测时间（图 1）。

![2R 机械臂全连杆穿柱反例与边加密防穿墙](../../assets/figures/plan_cspace_full_link_collision.svg)

*图 1　左：末端 TCP 距立柱 $0.472\,\mathrm{m}$ 看似安全、第一连杆却正中穿柱的反例；右：粗步长直接跨过薄壁障碍漏检，按式 (1) 加密并使用二分优先检查中点 $s=0.5$ 立即实现拦截。*

---

## 2. 从确定性网格到概率采样引擎

有了可靠的黑盒裁判 `is_edge_free(q1, q2)` 后，在 $6$ 维空间该选用何种搜索引擎？

如果尝试沿用二维栅格图搜索，每轴按 $50$ 格离散时总节点数随维数指数级膨胀：$2$ 维仅 $2.5\times 10^3$，$3$ 维升至 $1.25\times 10^5$，$6$ 维高达 $50^6\approx 1.56\times 10^{10}$——**维度灾难（Curse of Dimensionality）彻底宣告显式网格方法在高维失效**。高维规划因此转向**概率采样规划（Sampling-Based Planning）**：在连续空间里随机撒点，只连接通过碰撞裁判的局部边，换取 **概率完备性**（样本趋于无穷时有解必找到解的概率趋于 $1$）。

| 算法类别 | 代表算法 | 核心机理 | 工程选型边界 |
|---|---|---|---|
| **栅格图搜索** | Dijkstra / A\* / Hybrid A\* | 显式网格 + 一致启发式 | 2D/3D 移动底盘（见上篇）；$6\text{–}7$ 维完全不可用 |
| **多查询路线图** | PRM（概率路线图） | 离线预采样建静态连通图，在线多次查询 | 环境障碍固定的工站高频重复作业；障碍一变即需重建 |
| **单查询采样树** | RRT / RRT-Connect | 起止点单/双向随机树伸展，不预建全图 | $6\text{–}7$ 轴动态换障场景；双向 RRT-Connect 过窄缝极快 |
| **渐近最优树** | RRT\* / Informed RRT\* | 邻域换父重连 + 首解后焦点椭球收缩采样 | 百毫秒预算内兼顾无碰撞可行性与路径短度 |

维度指数爆炸规律与采样选型对比见图 2：

![维度灾难与采样算法选型](../../assets/figures/plan_cspace_sampling_selection.svg)

*图 2　每轴切 $50$ 格时网格总节点数随维数指数爆发（纵轴为对数坐标），$6$ 维达到 $1.56\times 10^{10}$ 迫使高维机械臂放弃显式网格、转向概率采样家族。*

---

## 3. RRT 四级演进：连通、重连、剪枝与平滑 {: .derivation-heading }

### 3.1 第一级 RRT：Voronoi 偏置快速连通

快速探索随机树（RRT）的首要目标是尽快把树从 $q_{\mathrm{start}}$ 伸展到 $q_{\mathrm{goal}}$：

**步骤 1｜目标偏置采样**：在自由空间范围随机生成样本 $q_{\mathrm{rand}}$，并以 $5\%\text{–}15\%$ 的概率直接取 $q_{\mathrm{goal}}$ 牵引搜索方向。

**步骤 2｜最近邻检索与步长截断延伸**：在已有树中找出离 $q_{\mathrm{rand}}$ 最近的节点 $q_{\mathrm{near}}$，沿方向 $d=q_{\mathrm{rand}}-q_{\mathrm{near}}$ 迈出不超过最大步长 $\eta>0$ 的一步：

$$
q_{\mathrm{new}} = q_{\mathrm{near}} + \min(\eta,\|d\|)\,\frac{d}{\|d\|}
\tag{2}
$$

**步骤 3｜边校验入树**：若 `is_edge_free(q_near, q_new)` 为真，则将 $q_{\mathrm{new}}$ 挂入树中；当 $\|q_{\mathrm{new}}-q_{\mathrm{goal}}\|\le\eta$ 且终点边无碰时即打通首解。

==RRT 之所以能在陌生空间迅速扩张，秘密在于隐式的 Voronoi 偏置==：在树中拥有越大未探索“领地”（Voronoi 胞腔）的边界节点，在均匀随机撒点中落入其领地成为最近邻的概率越高，树枝因而自动向最空旷的方向积极生长（图 3）。但基础 RRT 一旦连通便立即停工，交出的往往是一条剧烈绕远的“醉汉折线”。

![RRT 单步延伸](../../assets/figures/plan_rrt_extend_step.svg)

*图 3　RRT 单步延伸机制：随机样本 $q_{\mathrm{rand}}$ 仅提供方向牵引，新节点被式 (2) 截断在半径 $\eta$ 的紫虚线步长球内，通过边碰撞检测后才挂接至树中。*

### 3.2 第二级 RRT\*：邻域换父（ChooseParent）与重连（Rewire）

为了在持续采样中把弯路逐步拉直，Karaman 与 Frazzoli（2011）在 **RRT\*** 中为每个节点维护从起点出发的累计路径代价 $c(v)$，并在新节点 $q_{\mathrm{new}}$ 入树时对其半径 $r_n$ 内的邻域 $\mathcal{N}(q_{\mathrm{new}},r_n)$ 执行两步重构：

1. **ChooseParent（选最优父节点）**：遍历邻域节点 $q\in\mathcal{N}$，在所有无碰撞连边中挑选使累计代价 $c(q)+\|q_{\mathrm{new}}-q\|$ 最小者作为 $q_{\mathrm{new}}$ 的正式父节点，而非机械挂在 $q_{\mathrm{near}}$ 名下。
2. **Rewire（重连老邻居降本）**：检查邻域内其余老节点 $q_{\mathrm{nb}}$，只要经由刚落地的 $q_{\mathrm{new}}$ 中转能严格缩短路径且连线无碰，即：

$$
c(q_{\mathrm{new}}) + \|q_{\mathrm{nb}} - q_{\mathrm{new}}\| < c(q_{\mathrm{nb}})
$$

就果断剪断 $q_{\mathrm{nb}}$ 原有的绕远父边改接为 $q_{\mathrm{new}}$ 的子节点，并递归更新其子树代价。

渐近最优性要求邻域半径随已采样点数 $n$ 按对数规律缓慢收缩：

$$
r_n = \min\left\{\gamma_{\mathrm{RRT}^*}\left(\frac{\log n}{n}\right)^{1/d},\;\; \eta\right\}
\tag{3}
$$

其中指数 $1/d$ 揭示了高维计算瓶颈：当 $n=10{,}000$ 时，平面问题（$d=2$）的收缩因子 $(\log n/n)^{1/d}$ 已降至 $0.0303$，而六轴机械臂（$d=6$）仍高达 $0.3119$——邻域内包裹着海量老节点，逐边检查极其耗时，必须配合 KD-Tree 空间索引与下一级的椭球剪枝。

!!! example "算例：RRT* 四节点 Rewire 局部降本"
    根节点 $q_{\mathrm{root}}=(0,0)$，已有绕远路径 $q_{\mathrm{root}}\to(0,3)\to q_{\mathrm{child}}(2,3)$，老代价 $c(q_{\mathrm{child}})=3.00+2.00=5.00$。新落地节点 $q_{\mathrm{new}}=(2,1)$ 由根直连的代价为 $\sqrt{2^2+1^2}=\sqrt5\approx 2.236$。Rewire 检验发现经 $q_{\mathrm{new}}$ 转接至 $q_{\mathrm{child}}$ 的新代价仅 $2.236+2.00=4.236 < 5.00$，立即剪断 $(0,3)\to(2,3)$ 改接 $q_{\mathrm{new}}$，单次重连便缩短路径 $15.3\%$。

### 3.3 第三级 Informed RRT\*：焦点椭球定向剪枝

拿到第一条可行路径（总长度 $c_{\mathrm{best}}$）之后，若继续在整个构型空间均匀撒点，高维空间中绝大多数样本根本不可能带来任何改进。

设起终点直线下界 $c_{\min}=\|q_{\mathrm{goal}}-q_{\mathrm{start}}\|$。根据三角不等式，任何经过样本 $q$ 的路径长度至少为 $\|q-q_{\mathrm{start}}\|+\|q_{\mathrm{goal}}-q\|$。因此**只有落入以 $q_{\mathrm{start}},q_{\mathrm{goal}}$ 为焦点的超椭球内部的样本才有可能刷新 $c_{\mathrm{best}}$**：

$$
\mathcal{X}_{\hat f} = \Big\{\,q\in\mathcal{C}\ \Big|\ \|q-q_{\mathrm{start}}\|+\|q_{\mathrm{goal}}-q\|\le c_{\mathrm{best}}\,\Big\}
\tag{4}
$$

该椭球长轴直径为 $c_{\mathrm{best}}$，其余 $d-1$ 根短轴直径均为 $\sqrt{c_{\mathrm{best}}^2 - c_{\min}^2}$。以 $c_{\min}=8.0$ 为例，当找到首解 $c_{\mathrm{best}}=9.0$ 时，短轴直径瞬间收缩至 $\sqrt{9^2-8^2}=\sqrt{17}\approx 4.1231$（不到长轴的一半），后续碰撞检测火力被全部集中到真正有价值的狭窄通道周围（RRT\* 重连与 Informed 椭球剪枝见图 4）。（注意：若距离改用加权范数，椭球度量也须同步替换。）

![RRT 星重连与焦点椭球剪枝](../../assets/figures/plan_rrt_star_rewire.svg)

*图 4　左：RRT\* 单次 Rewire 剪断旧边将 $q_{\mathrm{child}}$ 代价由 $5.00$ 降至 $4.236$；右：Informed RRT\* 在拿到首解后将采样区锁定在短轴直径 $\sqrt{c_{\mathrm{best}}^2-c_{\min}^2}=4.123$ 的焦点椭球内。*

### 3.4 第四级 Shortcut 切角与平滑后全边二次复查

有限时间预算内 RRT\* 仍会产出带尖锐折点的折线。**Shortcut 剪枝**反复随机抽取路径上两个非相邻节点 $(i,j)$，只要 `is_edge_free(q_i, q_j)` 通过，就直接删掉中间冗余折点；也可进一步结合 B 样条拟合提升曲率平滑度。

!!! warning "任何几何平滑之后必须执行全边二次碰撞复查"
    无论是 Shortcut 切角还是 B 样条光顺，都会改变航点折线的原始几何位置，极易把原本贴着障碍物边缘拐弯的线段拉进 $\mathcal{C}_{\mathrm{obs}}$！**平滑完成后必须对整条新路径再执行一次全连杆全边碰撞复查**，确认 $100\%$ 无碰才允许送入时间参数化器。

---

## 4. 规划层与底层全身控制（WBC）的分层契约

经过平滑与复查的离散航点折线，经由[多轴同步与三维姿态插值](../1.轨迹生成与时间参数化/多轴同步与三维姿态插值.md)生成满足速度、加速度与力矩上限的连续参考轨迹 $(q_d,\dot q_d,\ddot q_d)$ 后，才正式交接给底层控制环。两者运行在截然不同的时间尺度上：

| 架构层次 | 代表模块 | 运行周期 | 核心决策变量 | 约束与职责边界 |
|---|---|---|---|---|
| **全局路径规划层** | MoveIt 2 / OMPL (RRT\*) | 异步 $50\text{–}500\,\mathrm{ms}$ | 无碰撞拓扑航点折线 | 解决“绕哪边走”，覆盖全连杆干涉、自碰撞与软限位 |
| **底层全身控制层** | [WBC-QP / HQP](../../05_控制理论与算法/8.全身控制WBC/全身控制WBC与HQP.md) | 硬实时 $0.5\text{–}2\,\mathrm{ms}$ | 瞬时 $\ddot q$、接触力与力矩 $\tau_{\mathrm{cmd}}$ | 跟踪参考轨迹，满足刚体动力学、摩擦锥、力矩与局部 CBF 安全边界 |

Shortcut 切角与上述规划—控制分层接口如图 5 所示：

![Shortcut 拉直与规划控制分层](../../assets/figures/plan_rrt_shortcut_layers.svg)

*图 5　左：Shortcut 拉直切角极易逼近障碍边界，因此必须全边二次复查；右：百毫秒级异步规划、时间参数化与毫秒级硬实时 WBC-QP 串行分层契约。*

---

## 5. 工程红线汇总与思考自测

> **高维避障四条铁律**：(1) 碰撞检查必须覆盖全连杆与夹具，不可只查 TCP；(2) 采样边必须按式 (1) 加密并优先二分检查中点，防止薄墙穿模；(3) 不要把百毫秒预算下的 RRT\* 渐近最优当成全局最短，善用 RRT-Connect 与 Informed 椭球提速；(4) Shortcut 或样条平滑后必须全边二次复查，且严禁将异步规划器塞进 $1\,\mathrm{kHz}$ 硬实时 WBC 线程。

1. 为什么只检查末端 TCP 位姿的避障规划在真机上极其危险？式 (1) 中 $N_{\mathrm{seg}}$ 表示的是什么？
2. 比较标准 RRT 与 RRT\*：后者为什么能在持续采样中把路径拉直？为什么 $6$ 维空间中式 (3) 的邻域半径收缩得比 $2$ 维慢得多？
3. Informed RRT\* 凭什么断言超椭球外部的样本绝对不可能改进当前路径长度 $c_{\mathrm{best}}$？
4. 为什么经过 Shortcut 剪枝或 B 样条平滑之后，必须对本来“全是从无碰路径里派生出来的航点”重新做一次全边碰撞复查？

??? example "参考解析"
    1. 因为机械臂是带包络体积的多连杆串联机构，末端远离立柱时大臂、肘部或手腕仍可能正中穿障（见 §1.1 的 2R 反例）。式 (1) 给出的 $N_{\mathrm{seg}}$ 是边被切分的**分段数**（含两端共 $N_{\mathrm{seg}}+1$ 个检验姿态，内点 $N_{\mathrm{seg}}-1$ 个）。
    2. RRT\* 在新节点入树时执行 ChooseParent 挑选代价最低邻居作父节点，并对邻域老节点执行 Rewire 换父剪断绕远旧边，从而在样本增加过程中渐近收敛至最短路。因为收缩因子为 $(\log n/n)^{1/d}$，维数 $d$ 越大指数 $1/d$ 越小，导致 $6$ 维下邻域收缩极慢、每次 Rewire 需要检查大批邻居边。
    3. 根据欧氏三角不等式，经样本 $q$ 的任何路径长度必不小于 $\|q-q_{\mathrm{start}}\|+\|q_{\mathrm{goal}}-q\|$；该下界超过 $c_{\mathrm{best}}$ 的样本无论如何连边都不可能产生比当前最优解更短的路径，因此可安全剪除。
    4. Shortcut 通过跨节点直连切掉了原有中间转折点，B 样条拟合也会改变曲线局部几何位置，新线段很可能会切进原本险险绕过的障碍角点内部，因此任何改变几何位置的后处理之后都必须全边复查无碰。

## 6. 参考资料

- Steven M. LaValle, *Planning Algorithms*, Cambridge University Press, 2006（Chapter 5: Sampling-Based Motion Planning）.
- Sertac Karaman, Emilio Frazzoli, "Sampling-based Algorithms for Optimal Motion Planning", *IJRR*, 2011.
- Jonathan D. Gammell, Siddhartha S. Srinivasa, Timothy D. Barfoot, "Informed RRT\*: Optimal Sampling-based Path Planning Focused via Direct Sampling of an Admissible Ellipsoidal Heuristic", *IEEE/RSJ IROS*, 2014.
- James J. Kuffner Jr., Steven M. LaValle, "RRT-Connect: An Efficient Approach to Single-Query Path Planning", *IEEE ICRA*, 2000.
