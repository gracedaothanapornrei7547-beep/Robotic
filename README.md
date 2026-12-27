# 机器人运动控制研究知识库

以**理论推导、工程实践、科研探索**三条主线为核心的个人机器人运动控制知识库，基于 VitePress 构建，配套 475 张自绘矢量 SVG 图与可复现的 Python 数值验证算例。

- **在线阅读**：https://gracedaothanapornrei7547-beep.github.io/Robotic/
- **仓库地址**：https://github.com/gracedaothanapornrei7547-beep/Robotic

## 核心亮点

- **9 大知识体系 / 90 篇 `L4` 专题**：覆盖数学基础、运动学与动力学、数值优化、状态估计、控制理论、运动规划、机器人学习与具身前沿、工程系统实现与个人项目实战。
- **475 张自绘 SVG 矢量图**：几何直觉、坐标变换、算法架构与收敛曲线配套可视化。
- **96 项 Python 数值验证（`pytest`）**：核心矩阵推导、动力学、滤波、优化、规划、控制与跨范式算例均通过自动化单元测试核验，并在 GitHub Actions CI 中持续运行。
- **VitePress 现代文档体验**：支持 MathJax 3 公式渲染、Mermaid 流程图、图片点击缩放、本地全文检索与浅/深色主题切换。

## 知识体系总览

| 板块 | 章节 | 专题数 | 核心内容 |
|---|---|---|---|
| 基础底座 | 一、数学基础 | 6 | 线性代数与零空间投影、矩阵求导、SO(3)/SE(3) 李代数、ZOH 离散化、协方差传播与最小二乘 |
| 基础底座 | 二、运动学与动力学 | 10 | DH/PoE 旋量/IK、Jacobian、拉格朗日、RNEA/CRBA/ABA、SRBD、浮动基座动力学与 CMM |
| 基础底座 | 三、数值优化与求解器 | 5 | GN/LM、QP/KKT、NLP/SQP、ADMM/OSQP、IPM 与主动集法对比 |
| 估计与控制 | 四、感知与状态估计 | 13 | KF/EKF/ESKF/UKF、一致性诊断、IMU 预积分与因子图、滑窗边缘化、LIO/VIO、Mahony 与足式接触里程计 |
| 估计与控制 | 五、控制理论与算法 | 17 | PID 与前馈、PD+G/CTC/OSC、阻抗与力位混控、VMC 足力分配、CARE/DARE/iLQR、Convex MPC/NMPC、WBC/HQP |
| 估计与控制 | 六、运动规划与轨迹生成 | 7 | 多项式轨迹、梯形/S 曲线、多轴同步与姿态插值、A\*/Hybrid A\*/RRT、步态与 Raibert 落足点、Stanley 控制 |
| 机器人学习 | 七、机器人学习与强化学习 | 14 | MDP/GAE、PPO、足式 RL 与五层奖励工程、HiMLoco/CTS/MoE-CTS/DreamWaQ/AMP、BC/Diffusion Policy/VLA 与横评 |
| 工程与项目 | 八、机器人工程与系统实现 | 4 | 电机建模与摩擦辨识、多频实时控制环、ROS 2/OCS2 五层解耦与联调 SOP、Pinocchio/MuJoCo/Isaac Lab 跨引擎对齐 |
| 工程与项目 | 九、个人项目与研究前沿 | 14 | 自平衡单车、12-DOF 并联腿四足、六状态轮腿 LQR、UR5e 机械臂、研究问题集与跨范式融合前沿 |

## 目录结构

```text
.
├── docs/                # VitePress 文档站点源码、9 大知识体系与 assets/figures/*.svg
├── code/                # 按领域组织的 Python 数值验证算例（pytest）与绘图脚本
├── scripts/             # 进度表自动同步（update_progress.py）与链接排版检查脚本
├── templates/           # 理论 / 算法 / 工程 / 论文 / 项目五类标准笔记模板
├── 撰写规范.md          # 作者撰写要求：中心、衔接、推导、图文对应与简约版式（改文档前先读）
├── archive/             # 已被拆分专题替代的旧汇总页归档（不发布、不计入进度）
├── progress.yaml        # 各专题掌握等级（L0–L5）与验证标签元数据
├── package.json         # VitePress 与前端依赖
├── pyproject.toml       # Python 数值验证依赖与 pytest 配置
└── .github/workflows/   # GitHub Actions 自动测试与 GitHub Pages 部署
```

## 本地预览与验证

### 1. 本地启动文档站点

需要 Node.js 20+（推荐 22 LTS）：

```bash
npm install
npm run dev
```

Windows 用户也可以直接双击根目录下的 `启动知识库.bat`（无系统 Node.js 时会自动下载便携版 Node.js 并启动开发服务器）。

构建生产静态站点：

```bash
npm run build
npm run preview
```

### 2. 运行 Python 数值验证

需要 Python 3.10+：

```bash
pip install .
pytest -q
```

### 3. 同步进度总表

当新增/调整专题或更新 `progress.yaml` 后运行：

```bash
python scripts/update_progress.py
```

## 许可协议

本项目采用 [MIT License](LICENSE) 开源。
