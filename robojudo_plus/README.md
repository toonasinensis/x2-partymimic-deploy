# X2 Ultra · RoboJuDo-Plus 接入

当前包只包含 v005 第 10,000 轮 EMA 的直行动作 `Neutral_walk_forward_002__A057`，389 帧，7.78 秒。策略内嵌这段参考，不能用改文件名的方式播放其他动作。这里没有接入空翻策略。

[上游 RoboJuDo-Plus](https://github.com/chifongip/RoboJuDo-Plus/tree/f7bb21c37f9b1a7587484dbfc40e3fd89b16ce4a) 提供 X2 模型、行走策略、四模式状态机、切换插值、AimDK 和手柄接口。安装脚本把上游放在本仓库的同级目录，不修改上游源码。上游 README 标示 CC BY-NC 4.0，LICENSE 文件写 CC BY 4.0，商用前请与作者确认代码和模型授权。

## 1　先跑 MuJoCo

需要 Linux、git 和 uv，窗口需要 OpenGL。以下命令在部署仓库根目录执行。

```bash
git clone -b feat/robojudo-x2 git@github.com:toonasinensis/x2-partymimic-deploy.git
cd x2-partymimic-deploy
bash setup_robojudo.sh
bash run_robojudo.sh sim --headless
bash run_robojudo.sh sim
```

默认目录为 `../RoboJuDo-Plus`，环境为其中的 `.venv`（Python 3.11，CPU ONNX Runtime）。若已有其他版本，先执行 `export ROBOJUDO_DIR="$HOME/RoboJuDo-Plus-x2"`，后续所有命令沿用同一变量。启动会检查上游版本及本仓库 SHA256SUMS。

仿真自动从被动模式进入准备姿态，然后进入零速度行走策略，插值切到 PartyMimic，片段结束再切回行走策略。单台 X2、自由相机，无吊带力。跑完后保持行走策略 3 秒才输出 PASS。仿真准备姿态用 0.30 秒，硬件用 1.50 秒。无支撑仿真中直接慢速准备曾失稳，**硬件准备阶段必须有防坠支撑**。本机无窗口仿真终点约 (6.46, 1.59) 米，实际运动可能偏航，须留出足够的前向和侧向空间。

## 2　准备机器人端环境

在厂商许可的二开容器中按上面的分支克隆代码。遵守[智元二开边界](https://x2-aimdk.agibot.com/zh-cn/latest/end_notes.html)，不要在 PC1 安装，不改系统网络或 DDS 配置。使用与目标机器人匹配的 AimDK、ROS 2 Humble、C++ 编译工具、CMake、colcon、git、uv 和可用的 Python 3.11 依赖。核对板端架构和 ROS 消息定义，不能直接复制开发机的 x86 二进制。首次安装需要能访问上游仓库与依赖源。

```bash
source /opt/ros/humble/setup.bash
bash setup_robojudo.sh native
bash run_robojudo.sh sim --headless
bash run_robojudo.sh monitor --seconds 10
bash run_robojudo.sh joy --seconds 30 --profile ps5_bluetooth_jetson
```

- `native` 在上游目录的 `.x2_native` 编译 aimdk_msgs、aimdk_cpp 和 ros2_joy_cpp。看到 CTest 通过和 Native modules OK 再继续。若消息版本与目标固件不匹配，停止接入并核对版本。
- `monitor` 仅订阅腿、腰、臂和基座 IMU，运行影子推理。检查 29 个关节、状态更新、姿态方向和时间戳。输出的目标与实测之差来自未执行的动作，不能作跟踪精度或上机许可。基座信号使用上游的 `/aima/hal/imu/torso/state`，需核实目标机上该话题对应的物理传感器和坐标系。不依赖里程计。
- `joy` 只订阅 `/joy`，逐个按下表的按钮，核对终端打印的命令。手柄须连续发布。若无发布者且手柄直接接入，可在有权限的 ROS 终端用 `ros2 run joy joy_node --ros-args -p autorepeat_rate:=50.0`。已有发布者时不要再开一个。手柄驱动不同可选 `ps5`、`ps5_bluetooth`、`xbox` 或 `xbox_bluetooth`，两条命令使用相同 profile。

## 3　受保护的真机联调

**尚未在物理 X2 上验证。** 先由现场人员核对机型、零位、关节方向、限位、IMU、频率和两组策略的 PD 增益。按[官方仿真说明](https://x2-aimdk.agibot.com/zh-cn/latest/sim_rl/index.html)校核实机参数。确认头部独立处置、测试区无人、可靠吊挂防坠、专人掌握硬件急停，且没有其他关节指令发布者。通过[官方模式管理](https://x2-aimdk.agibot.com/zh-cn/latest/Interface/system_state/index.html)确认具备 Develop_MC 权限并按现场规程交接控制权。程序不自动切换官方运控模式。

**启动 real 就会发指令，初始 PASSIVE_DEFAULT 为零力矩，机器人可能倒下。** 确认上述条件均满足后才执行。

```bash
bash run_robojudo.sh real --enable-actuation --profile ps5_bluetooth_jetson
```

| PS5 默认键位 | 命令 | 作用 |
|---|---|---|
| R1 + △ | JOINT_DEFAULT | 先按住 R1 再按 △，等待 1.5 秒插值完成提示 |
| R1 + □ | RL_DEFAULT | 进入上游行走策略，零速度，先观察站稳情况 |
| Options | POLICY_MIMIC | 开始直行，结束自动切回行走策略 |
| Create | POLICY_LOCO | 请求提前回到行走策略，切换有过渡时间 |
| R1 + ○ | DAMPING_DEFAULT | 阻尼，无法保持站姿 |
| R1 + × | PASSIVE_DEFAULT | 零力矩，须有外部支撑 |

不接收摇杆速度命令。不要用策略切换、软件阻尼或 Ctrl+C 代替硬件急停。先分别验证准备姿态、站立、回退和停机，再单独测试直行。失联后停止试验，检查原因，按厂商流程恢复。正常退出前先支撑机身、进入阻尼，再退出程序并按现场规程归还控制权。

## 4　实现与验证范围

- [policy.py](policy.py) 对齐 29 个关节，历史输入为 10 × 95，单帧按关节位置、关节速度、基座角速度、wxyz 四元数、上一帧原始动作、帧号排列。激活时重置历史和航向，原始动作经逐关节缩放加默认角。切换时按策略加载增益。更新模型时要同时更新 ONNX、motion_control.yaml、sim_state.npz 和校验清单。
- [pipeline.py](pipeline.py) 复用 X2LocomanipulationLocoMimicPipeline。控制列表只包括 12 腿、3 腰、14 臂，两个头部关节均不发指令。策略 50 Hz，AimDK 指令线程配置为 500 Hz。状态超时 100 ms 进入保持，超过 500 ms 进入阻尼。准备或 RL 模式下手柄断流超过 500 ms 也进入阻尼。
- [run.py](run.py) 分离仿真、只读状态、只读手柄和执行。已在开发机 MuJoCo 验证一次完整往返切换，在隔离 ROS 2 容器使用官方仿真器验证只读订阅，另用合成状态和手柄检查指令与断流。未验证目标机实时性和实机稳定性。
- 运行离线单测可在仓库根目录执行 `source robojudo_plus/env.sh && PYTHONPATH="$RJ:$ROOT" "$VENV/bin/python" -m unittest robojudo_plus.test_adapter`。
