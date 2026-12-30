import { defineConfig } from 'vitepress'
import { mkdocsCompatPlugin } from './plugins/mkdocsCompat'
import { fastMathjaxPlugin } from './plugins/fastMathjax'

export default defineConfig({
    lang: 'zh-CN',
    base: '/Robotic/',
    title: '机器人运动控制研究知识库',
    description: '融合理论推导、工程实现与论文研究的个人运动控制知识库',
    cleanUrls: true,
    ignoreDeadLinks: false,

    markdown: {
      math: true,
      config(md) {
        md.use(mkdocsCompatPlugin)
        md.use(fastMathjaxPlugin)
      },
    },

    themeConfig: {
      siteTitle: '机器人运控知识库',

      nav: [
        { text: '首页', link: '/' },
        {
          text: '基础理论',
          items: [
            { text: '01 数学基础', link: '/01_数学基础/' },
            { text: '02 运动学与动力学', link: '/02_运动学与动力学/' },
            { text: '03 数值优化与求解器', link: '/03_数值优化与求解器/' },
          ],
        },
        {
          text: '核心算法',
          items: [
            { text: '04 感知与状态估计', link: '/04_感知与状态估计/' },
            { text: '05 控制理论与算法', link: '/05_控制理论与算法/' },
            { text: '06 运动规划与轨迹生成', link: '/06_运动规划与轨迹生成/' },
            { text: '07 机器人学习与强化学习', link: '/07_机器人学习与强化学习/' },
          ],
        },
        {
          text: '工程与项目',
          items: [
            { text: '08 工程与系统实现', link: '/08_机器人工程与系统实现/' },
            { text: '09 个人项目与研究前沿', link: '/09_个人项目集合/' },
          ],
        },
        { text: '进度总表', link: '/progress' },
      ],

      sidebar: [
        {
          items: [
            { text: '首页总览', link: '/' },
            { text: '全库进度总表', link: '/progress' },
          ],
        },
        {
          text: '基础理论',
          items: [
            {
              text: '01  数学基础',
              link: '/01_数学基础/',
              collapsed: true,
              items: [
                {
                  text: '分块矩阵、伪逆与零空间投影',
                  link: '/01_数学基础/1.线性代数与矩阵计算/分块矩阵伪逆与零空间投影',
                },
                {
                  text: '矩阵求导、链式法则与泰勒展开',
                  link: '/01_数学基础/2.微积分与矩阵求导/矩阵求导与泰勒展开',
                },
                {
                  text: 'SO(3)、SE(3) 与李代数局部扰动',
                  link: '/01_数学基础/3.空间数学与李群李代数/SO3与SE3李代数扰动',
                },
                {
                  text: '状态空间模型与零阶保持离散化 ZOH',
                  link: '/01_数学基础/4.微分方程与动态系统/状态空间与ZOH离散化',
                },
                {
                  text: '高斯协方差传播与卡方检验分布',
                  link: '/01_数学基础/5.概率统计与随机过程/协方差传播与卡方分布',
                },
                {
                  text: '最小二乘、MAP 与 Kalman 估计同源性',
                  link: '/01_数学基础/5.概率统计与随机过程/最小二乘与估计同源性',
                },
              ],
            },
            {
              text: '02  运动学与动力学',
              link: '/02_运动学与动力学/',
              collapsed: true,
              items: [
                {
                  text: '串联与微分运动学',
                  collapsed: false,
                  items: [
                    {
                      text: '正运动学与 DH 参数',
                      link: '/02_运动学与动力学/1.刚体与串联运动学/正运动学与DH参数',
                    },
                    {
                      text: '旋量理论与指数积 PoE 正运动学',
                      link: '/02_运动学与动力学/1.刚体与串联运动学/旋量理论与指数积PoE正运动学',
                    },
                    {
                      text: '逆运动学与奇异性',
                      link: '/02_运动学与动力学/1.刚体与串联运动学/逆运动学与奇异性',
                    },
                    {
                      text: '雅可比矩阵 Jacobian',
                      link: '/02_运动学与动力学/2.微分运动学与静力学/雅可比矩阵Jacobian',
                    },
                  ],
                },
                {
                  text: '刚体动力学与递归算法',
                  link: '/02_运动学与动力学/4.刚体动力学与递归算法/',
                  collapsed: false,
                  items: [
                    {
                      text: '拉格朗日动力学',
                      link: '/02_运动学与动力学/4.刚体动力学与递归算法/拉格朗日动力学',
                    },
                    {
                      text: '牛顿欧拉与 RNEA',
                      link: '/02_运动学与动力学/4.刚体动力学与递归算法/牛顿欧拉与RNEA',
                    },
                    {
                      text: 'CRBA 与 ABA 正动力学',
                      link: '/02_运动学与动力学/4.刚体动力学与递归算法/CRBA与ABA正动力学',
                    },
                  ],
                },
                {
                  text: '浮动基座与接触动力学',
                  link: '/02_运动学与动力学/5.浮动基座与接触动力学/',
                  collapsed: false,
                  items: [
                    {
                      text: '单刚体动力学 SRBD',
                      link: '/02_运动学与动力学/5.浮动基座与接触动力学/单刚体动力学SRBD',
                    },
                    {
                      text: '浮动基座全身动力学',
                      link: '/02_运动学与动力学/5.浮动基座与接触动力学/浮动基座全身动力学',
                    },
                    {
                      text: '质心动力学与 CMM',
                      link: '/02_运动学与动力学/5.浮动基座与接触动力学/质心动力学与CMM',
                    },
                  ],
                },
              ],
            },
            {
              text: '03  数值优化与求解器',
              link: '/03_数值优化与求解器/',
              collapsed: true,
              items: [
                {
                  text: '高斯–牛顿与 Levenberg–Marquardt 非线性最小二乘',
                  link: '/03_数值优化与求解器/1.无约束优化与非线性最小二乘/高斯牛顿与LM方法',
                },
                {
                  text: '标准二次规划与 KKT 最优性条件',
                  link: '/03_数值优化与求解器/2.凸优化与二次规划/标准QP与KKT条件',
                },
                {
                  text: '非线性规划与 SQP 序列二次规划',
                  link: '/03_数值优化与求解器/3.非线性规划与轨迹优化/NLP与SQP序列二次规划',
                },
                {
                  text: 'ADMM 变量分裂与 OSQP 求解器原理',
                  link: '/03_数值优化与求解器/4.数值求解器原理与选型/ADMM与OSQP原理',
                },
                {
                  text: '内点法 IPM、主动集法与求解器选型对比',
                  link: '/03_数值优化与求解器/4.数值求解器原理与选型/内点法IPM与主动集法对比',
                },
              ],
            },
          ],
        },
        {
          text: '核心算法',
          items: [
            {
              text: '04  感知与状态估计',
              link: '/04_感知与状态估计/',
              collapsed: true,
              items: [
                {
                  text: '滤波式状态估计',
                  link: '/04_感知与状态估计/1.滤波式状态估计/',
                  collapsed: false,
                  items: [
                    {
                      text: '经典卡尔曼滤波（KF）：线性最优递推估计与传感器融合',
                      link: '/04_感知与状态估计/1.滤波式状态估计/经典卡尔曼滤波KF',
                    },
                    {
                      text: '扩展卡尔曼滤波（EKF）：非线性推导、二维定位与一致性诊断',
                      link: '/04_感知与状态估计/1.滤波式状态估计/扩展卡尔曼滤波EKF',
                    },
                    {
                      text: '误差状态卡尔曼滤波（ESKF）：名义轨迹与局部切空间误差估计',
                      link: '/04_感知与状态估计/1.滤波式状态估计/误差状态卡尔曼滤波ESKF',
                    },
                    {
                      text: '无迹卡尔曼滤波（UKF）：Sigma Points 无迹变换与强非线性估计',
                      link: '/04_感知与状态估计/1.滤波式状态估计/无迹卡尔曼滤波UKF',
                    },
                    {
                      text: '滤波式状态估计算法对比与工程选型',
                      link: '/04_感知与状态估计/1.滤波式状态估计/滤波式状态估计算法对比与工程选型',
                    },
                  ],
                },
                {
                  text: '优化式状态估计',
                  link: '/04_感知与状态估计/3.优化式状态估计/',
                  collapsed: false,
                  items: [
                    {
                      text: 'IMU 预积分与因子图联合优化',
                      link: '/04_感知与状态估计/3.优化式状态估计/IMU预积分与因子图联合优化',
                    },
                    {
                      text: '滑动窗口与边缘化（Schur 补）',
                      link: '/04_感知与状态估计/3.优化式状态估计/滑动窗口与边缘化Schur补',
                    },
                    {
                      text: '回环检测、位姿图优化与滤波对照',
                      link: '/04_感知与状态估计/3.优化式状态估计/回环检测位姿图与滤波对照',
                    },
                  ],
                },
                {
                  text: '传感器与 LIO/VIO 工程',
                  link: '/04_感知与状态估计/4.传感器与LIO_VIO工程/',
                  collapsed: false,
                  items: [
                    {
                      text: '传感器接入、时间同步与点云去畸变',
                      link: '/04_感知与状态估计/4.传感器与LIO_VIO工程/传感器同步与点云去畸变',
                    },
                    {
                      text: 'FAST-LIO2、LIO-SAM 与 VINS-Mono 架构精解',
                      link: '/04_感知与状态估计/4.传感器与LIO_VIO工程/FAST_LIO2与LIO_SAM与VINS_Mono架构',
                    },
                    {
                      text: 'Odometry、TF 树、高程图接口与系统排障手册',
                      link: '/04_感知与状态估计/4.传感器与LIO_VIO工程/Odometry_TF_高程图与排障',
                    },
                  ],
                },
                {
                  text: '本体与足式状态估计',
                  link: '/04_感知与状态估计/5.本体与足式状态估计/',
                  collapsed: false,
                  items: [
                    {
                      text: 'Mahony 互补姿态融合与机械零点标定',
                      link: '/04_感知与状态估计/5.本体与足式状态估计/Mahony互补姿态融合',
                    },
                    {
                      text: '足式本体里程计与触地状态估计',
                      link: '/04_感知与状态估计/5.本体与足式状态估计/足式本体里程计与触地状态估计',
                    },
                  ],
                },
              ],
            },
            {
              text: '05  控制理论与算法',
              link: '/05_控制理论与算法/',
              collapsed: true,
              items: [
                {
                  text: '控制基础与经典控制',
                  collapsed: false,
                  items: [
                    {
                      text: '一般非线性系统与误差动力学',
                      link: '/05_控制理论与算法/1.控制理论基础/一般非线性系统与误差动力学',
                    },
                    {
                      text: '质量—弹簧—阻尼闭环与传递函数分析',
                      link: '/05_控制理论与算法/1.控制理论基础/质量弹簧阻尼闭环与传递函数分析',
                    },
                    {
                      text: '数字 PID 实现与抗积分饱和',
                      link: '/05_控制理论与算法/2.经典控制与前馈/数字PID实现与抗积分饱和',
                    },
                    {
                      text: '串级、并联、多变量解耦与控制谱系',
                      link: '/05_控制理论与算法/2.经典控制与前馈/串级并联多变量解耦与控制谱系',
                    },
                  ],
                },
                {
                  text: '机械臂模型与交互控制',
                  collapsed: false,
                  items: [
                    {
                      text: 'PD、重力补偿与动力学前馈',
                      link: '/05_控制理论与算法/3.机械臂模型控制/PD重力补偿与动力学前馈',
                    },
                    {
                      text: '计算力矩控制 CTC 与反馈线性化',
                      link: '/05_控制理论与算法/3.机械臂模型控制/计算力矩控制CTC与反馈线性化',
                    },
                    {
                      text: '操作空间控制 OSC 与动态一致零空间',
                      link: '/05_控制理论与算法/3.机械臂模型控制/操作空间控制OSC与动态一致零空间',
                    },
                    {
                      text: '阻抗控制与导纳控制',
                      link: '/05_控制理论与算法/4.交互与力控制/阻抗控制与导纳控制',
                    },
                    {
                      text: '力控制与力位混合控制',
                      link: '/05_控制理论与算法/4.交互与力控制/力控制与力位混合控制',
                    },
                  ],
                },
                {
                  text: '足式虚拟模型与足力分配',
                  link: '/05_控制理论与算法/5.足式虚拟模型与足力分配/',
                  collapsed: false,
                  items: [
                    {
                      text: '虚拟模型控制 VMC 与足力分配',
                      link: '/05_控制理论与算法/5.足式虚拟模型与足力分配/虚拟模型控制VMC与足力分配',
                    },
                  ],
                },
                {
                  text: '最优控制与模型预测',
                  collapsed: false,
                  items: [
                    {
                      text: '连续 LQR 与代数 Riccati 方程 CARE',
                      link: '/05_控制理论与算法/6.最优控制理论/连续LQR与CARE',
                    },
                    {
                      text: '离散 LQR 与离散 Riccati 方程 DARE',
                      link: '/05_控制理论与算法/6.最优控制理论/离散LQR与DARE',
                    },
                    {
                      text: '迭代 LQR 与微分动态规划 iLQR / DDP',
                      link: '/05_控制理论与算法/6.最优控制理论/迭代LQR与微分动态规划iLQR',
                    },
                    {
                      text: '凸模型预测控制 Convex MPC',
                      link: '/05_控制理论与算法/7.模型预测控制/Convex_MPC',
                    },
                    {
                      text: '非线性模型预测控制 NMPC 与 SQP',
                      link: '/05_控制理论与算法/7.模型预测控制/NMPC与SQP',
                    },
                  ],
                },
                {
                  text: '全身控制 WBC',
                  link: '/05_控制理论与算法/8.全身控制WBC/',
                  collapsed: false,
                  items: [
                    {
                      text: '全身控制 WBC 与分层优化 HQP',
                      link: '/05_控制理论与算法/8.全身控制WBC/全身控制WBC与HQP',
                    },
                    {
                      text: 'MPC 与 WBC 耦合架构及 OCS2 工程落地',
                      link: '/05_控制理论与算法/8.全身控制WBC/MPC与WBC耦合架构及OCS2',
                    },
                  ],
                },
              ],
            },
            {
              text: '06  运动规划与轨迹生成',
              link: '/06_运动规划与轨迹生成/',
              collapsed: true,
              items: [
                {
                  text: '路径与多项式轨迹规划',
                  link: '/06_运动规划与轨迹生成/1.轨迹生成与时间参数化/路径与多项式轨迹规划',
                },
                {
                  text: '梯形速度与 S 曲线时间参数化',
                  link: '/06_运动规划与轨迹生成/1.轨迹生成与时间参数化/梯形速度与S曲线时间参数化',
                },
                {
                  text: '多轴同步与三维姿态插值',
                  link: '/06_运动规划与轨迹生成/1.轨迹生成与时间参数化/多轴同步与三维姿态插值',
                },
                {
                  text: '图搜索 A* 与 Hybrid A* 规划',
                  link: '/06_运动规划与轨迹生成/2.路径规划与避障/图搜索A星与Hybrid_A星规划',
                },
                {
                  text: '构型空间与 RRT',
                  link: '/06_运动规划与轨迹生成/2.路径规划与避障/构型空间与RRT',
                },
                {
                  text: '足式步态与落足点规划',
                  link: '/06_运动规划与轨迹生成/3.足式步态与落足点规划/',
                  collapsed: false,
                  items: [
                    {
                      text: '步态时序与 Raibert 落足点规划',
                      link: '/06_运动规划与轨迹生成/3.足式步态与落足点规划/步态时序与Raibert落足点规划',
                    },
                  ],
                },
                {
                  text: 'Pure Pursuit 与 Stanley 横向路径跟踪控制',
                  link: '/06_运动规划与轨迹生成/4.移动平台路径跟踪/Stanley横向控制',
                },
              ],
            },
            {
              text: '07  机器人学习与强化学习',
              link: '/07_机器人学习与强化学习/',
              collapsed: true,
              items: [
                {
                  text: '强化学习基础与 PPO',
                  collapsed: false,
                  items: [
                    {
                      text: 'MDP、Bellman 方程与 GAE 优势估计',
                      link: '/07_机器人学习与强化学习/1.强化学习基础/MDP与Bellman与GAE',
                    },
                    {
                      text: 'PPO 算法原理与裁剪更新',
                      link: '/07_机器人学习与强化学习/2.核心强化学习算法/PPO算法原理与更新',
                    },
                  ],
                },
                {
                  text: '足式 RL 系统与奖励工程',
                  link: '/07_机器人学习与强化学习/3.足式RL系统与奖励工程/',
                  collapsed: false,
                  items: [
                    {
                      text: '足式 RL 接口、模块分工与 Sim-to-Real 边界',
                      link: '/07_机器人学习与强化学习/3.足式RL系统与奖励工程/足式RL接口与Sim2Real',
                    },
                    {
                      text: '五层奖励设计与 Reward Hacking 防护',
                      link: '/07_机器人学习与强化学习/3.足式RL系统与奖励工程/五层奖励设计与Hacking防护',
                    },
                    {
                      text: '课程学习、多维监控与训练异常诊断',
                      link: '/07_机器人学习与强化学习/3.足式RL系统与奖励工程/课程学习与训练诊断',
                    },
                  ],
                },
                {
                  text: '历史表征与特权学习',
                  link: '/07_机器人学习与强化学习/4.历史表征与特权学习/',
                  collapsed: false,
                  items: [
                    {
                      text: 'HiMLoco：历史表征与双向原型学习',
                      link: '/07_机器人学习与强化学习/4.历史表征与特权学习/HiMLoco历史表征与原型学习',
                    },
                    {
                      text: 'CTS：并发师生强化学习',
                      link: '/07_机器人学习与强化学习/4.历史表征与特权学习/CTS并发师生强化学习',
                    },
                    {
                      text: 'MoE-CTS：多专家门控历史表征',
                      link: '/07_机器人学习与强化学习/4.历史表征与特权学习/MoE_CTS多专家门控表征',
                    },
                  ],
                },
                {
                  text: '隐式估计与多模态感知',
                  link: '/07_机器人学习与强化学习/5.隐式估计与多模态感知/',
                  collapsed: false,
                  items: [
                    {
                      text: 'DreamWaQ：隐式状态估计与 VAE 上下文表征',
                      link: '/07_机器人学习与强化学习/5.隐式估计与多模态感知/DreamWaQ隐式估计与VAE表征',
                    },
                    {
                      text: 'DreamWaQ++：多模态融合、HEM 与对比感知',
                      link: '/07_机器人学习与强化学习/5.隐式估计与多模态感知/DreamWaQ_PP多模态感知与融合',
                    },
                  ],
                },
                {
                  text: '模仿学习与训练机制横评',
                  collapsed: false,
                  items: [
                    {
                      text: 'AMP：对抗运动先验与风格奖励',
                      link: '/07_机器人学习与强化学习/6.模仿学习与运动先验/AMP对抗运动先验',
                    },
                    {
                      text: '行为克隆、Diffusion Policy 与 VLA 具身前沿',
                      link: '/07_机器人学习与强化学习/6.模仿学习与运动先验/行为克隆与Diffusion_Policy及VLA前沿',
                    },
                    {
                      text: '损失梯度归属、停止梯度与符号总览',
                      link: '/07_机器人学习与强化学习/7.训练机制对照与Sim2Real/损失梯度与停止梯度总览',
                    },
                    {
                      text: '七大足式强化学习框架横评与纠错清单',
                      link: '/07_机器人学习与强化学习/7.训练机制对照与Sim2Real/七大足式RL框架横评与纠错清单',
                    },
                  ],
                },
              ],
            },
          ],
        },
        {
          text: '工程与项目',
          items: [
            {
              text: '08  工程与系统实现',
              link: '/08_机器人工程与系统实现/',
              collapsed: true,
              items: [
                {
                  text: '电机建模、FOC 包络、摩擦辨识与混合执行器控制',
                  link: '/08_机器人工程与系统实现/1.执行器与电机控制/电机建模与摩擦辨识',
                },
                {
                  text: '多频率控制环、硬实时调度与异步无锁架构',
                  link: '/08_机器人工程与系统实现/2.嵌入式与实时系统/多频率控制环与异步实时架构',
                },
                {
                  text: 'ROS 2 与 OCS2 接口及工程排障规范',
                  link: '/08_机器人工程与系统实现/3.机器人软件架构/ROS2与OCS2接口及工程排障规范',
                },
                {
                  text: 'Pinocchio、MuJoCo 与 Isaac Lab 跨仿真平台对齐规范',
                  link: '/08_机器人工程与系统实现/4.仿真平台与跨引擎验证/Pinocchio与MuJoCo与IsaacLab跨引擎对齐',
                },
              ],
            },
            {
              text: '09  个人项目与研究前沿',
              link: '/09_个人项目集合/',
              collapsed: true,
              items: [
                {
                  text: '自平衡单车',
                  link: '/09_个人项目集合/1.自平衡单车/',
                  collapsed: false,
                  items: [
                    {
                      text: '倒立摆机理、三环结构与执行器控制',
                      link: '/09_个人项目集合/1.自平衡单车/倒立摆机理与三环控制',
                    },
                    {
                      text: '实时任务调度、参数基线与上车调参',
                      link: '/09_个人项目集合/1.自平衡单车/实时任务调度与上车调参',
                    },
                    {
                      text: 'Stanley 转向接口改造与科三抗扰',
                      link: '/09_个人项目集合/1.自平衡单车/Stanley转向接口改造与科三抗扰',
                    },
                  ],
                },
                {
                  text: '十二自由度并联腿四足',
                  link: '/09_个人项目集合/2.十二自由度并联腿四足/',
                  collapsed: false,
                  items: [
                    {
                      text: '整机架构、机构构型与控制总览',
                      link: '/09_个人项目集合/2.十二自由度并联腿四足/整机架构与系统总览',
                    },
                    {
                      text: '硬件驱动、实时时序与感知规划',
                      link: '/09_个人项目集合/2.十二自由度并联腿四足/硬件驱动与实时感知规划',
                    },
                    {
                      text: '闭链约化动力学与 MPC + WBC 核心算法',
                      link: '/09_个人项目集合/2.十二自由度并联腿四足/闭链动力学与MPC_WBC核心算法',
                    },
                  ],
                },
                {
                  text: '六状态轮腿机器人 LQR',
                  link: '/09_个人项目集合/3.六状态轮腿LQR/',
                  collapsed: false,
                  items: [
                    {
                      text: '系统构型与拉格朗日动力学建模',
                      link: '/09_个人项目集合/3.六状态轮腿LQR/系统构型与拉格朗日动力学建模',
                    },
                    {
                      text: '静态平衡兼容线与误差动力学',
                      link: '/09_个人项目集合/3.六状态轮腿LQR/静态平衡兼容线与误差动力学',
                    },
                    {
                      text: '离散 LQR 求解与变腿长工程落地',
                      link: '/09_个人项目集合/3.六状态轮腿LQR/离散LQR求解与变腿长工程落地',
                    },
                  ],
                },
                {
                  text: '六轴机械臂（UR5e / 2R / Panda）',
                  link: '/09_个人项目集合/4.六轴机械臂UR5e/',
                  collapsed: false,
                  items: [
                    {
                      text: '系统分层、2R 解析基准与跨引擎对齐',
                      link: '/09_个人项目集合/4.六轴机械臂UR5e/系统分层与2R跨引擎对齐',
                    },
                    {
                      text: '八级控制器演进、平台选型与双频学习接口',
                      link: '/09_个人项目集合/4.六轴机械臂UR5e/控制器演进与平台选型',
                    },
                    {
                      text: '公式依赖排障、抓取状态机与仿真验证矩阵',
                      link: '/09_个人项目集合/4.六轴机械臂UR5e/公式排障与抓取仿真验证',
                    },
                  ],
                },
                {
                  text: '个人研究问题集（Research Questions）',
                  link: '/09_个人项目集合/研究问题集',
                },
                {
                  text: '研究前沿与跨范式融合专题',
                  link: '/09_个人项目集合/研究前沿与跨范式融合专题',
                },
              ],
            },
          ],
        },
      ],

      outline: {
        level: [2, 3],
        label: '本页目录',
      },

      search: {
        provider: 'local',
        options: {
          miniSearch: {
            searchOptions: {
              fuzzy: 0.2,
              prefix: true,
              boost: { title: 4, text: 2, titles: 1 },
            },
          },
          translations: {
            button: {
              buttonText: '搜索文档',
              buttonAriaLabel: '搜索文档',
            },
            modal: {
              noResultsText: '无法找到相关结果',
              resetButtonTitle: '清除查询条件',
              footer: {
                selectText: '选择',
                navigateText: '切换',
                closeText: '关闭',
              },
            },
          },
        },
      },

      docFooter: {
        prev: '上一篇',
        next: '下一篇',
      },

      darkModeSwitchLabel: '主题切换',
      lightModeSwitchTitle: '切换到浅色模式',
      darkModeSwitchTitle: '切换到深色模式',
      sidebarMenuLabel: '目录',
      returnToTopLabel: '回到顶部',
      socialLinks: [{ icon: 'github', link: 'https://github.com/gracedaothanapornrei7547-beep/Robotic' }],
    },
})
