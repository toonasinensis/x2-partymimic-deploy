# X2 Ultra · PartyMimic 部署

**RoboJuDo-Plus 入口**　[安装、状态切换与上机检查](robojudo_plus/README.md)。在此目录运行 `bash setup_robojudo.sh` 和 `bash run_robojudo.sh sim` 即可验证整套切换。下方保留独立的单策略播放器。

用 MuJoCo 和 ONNX Runtime 运行 X2 Ultra 的固定头部 29 关节策略。仓库包含 v005 第 10,000 轮 EMA 策略、直行参考、机器人模型和 AimDK ROS 2 控制器源码。单机器人仿真可直接从 Git 克隆运行，无需下载训练数据或安装 ROS。

## 快速运行

本机验证环境为 Linux、Python 3.10。可视化需要桌面和 OpenGL。第一条播放命令仅跑一遍并打印统计，第二条打开自由视角窗口并循环演示。

```bash
git clone git@github.com:toonasinensis/x2-partymimic-deploy.git
cd x2-partymimic-deploy
sha256sum -c SHA256SUMS
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash play_sim2sim.sh --headless
bash play_sim2sim.sh
```

- `--once` 在窗口中跑完一遍后退出。
- `--stock-head` 保留原始模型的两个头部关节，头部电机无输出。默认在内存里将两个关节固定在零位，保留头部惯量。
- 播放器仅在每段开始时加载 [sim_state.npz](sim_state.npz) 的初始位置和速度。随后策略根据传感器观测闭环输出动作，PD 控制和 MuJoCo 物理仿真推进机器人。参考根位置用于误差统计和相机初始摆放。

## 示例和验证结果

[policy.onnx](policy.onnx) 内置 Roto 动作 `Neutral_walk_forward_002__A057`，共 389 帧，时长 7.78 秒。固定头部仿真中，水平位移约 6.95 m，骨盆最低高度 0.537 m。每个控制步结束后与下一参考帧对齐，388 个对齐点的世界系 XY 平均误差为 0.250 m，末点误差为 0.413 m。单条直行样本只用于验证部署流程。

| 项目 | 约定 |
| --- | --- |
| 输入 obs | float32 [1, 950]，由旧到新排列的 10 帧历史 |
| 每帧 95 个数 | 关节角 29、角速度 29、基座局部角速度 3、基座 wxyz 四元数 4、上次原始动作 29、参考帧号 1 |
| 初始历史 | 首帧重复 10 次，上次动作置零 |
| 输出 actions | float32 [1, 29]，关节顺序见 [motion_control.yaml](motion_control.yaml) 的 seq |
| 目标角 | default_dof_pos + action_scales × actions，无参考关节角残差 |
| 频率 | 策略 50 Hz，ROS 控制循环 500 Hz，MuJoCo 物理步长 1 ms |

[导出信息](export.json) 记录模型来源、参考动作及关节顺序。SHA256SUMS 覆盖模型、配置、仿真初态和机器人资产。

## AimDK ROS 2 仿真接入

[控制器节点](ros2_ws/src/x2_rl_deploy_controller/src/motion_control_node.cc) 负责消息、控制模式和关节映射，[策略适配器](ros2_ws/src/x2_rl_deploy_controller/include/x2_rl_deploy_controller/partymimic_policy.h) 维护历史并计算目标角。控制器读取 YAML 同目录的 policy.onnx，29 关节配置下所有模式都不发布头部指令。

先准备 ROS 2 Humble、colcon、Cyclone DDS、Eigen3、yaml-cpp 和含 CMake 配置的 ONNX Runtime 1.23.2 开发包。下列命令从仓库根目录运行。若 ONNX Runtime 安装在自定义路径，请给 colcon 的 CMake 参数追加 `-DCMAKE_PREFIX_PATH=/path/to/ort` 并将对应 lib 加入 LD_LIBRARY_PATH。

```bash
source /opt/ros/humble/setup.bash
export ROS_LOCALHOST_ONLY=1 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
cd ros2_ws
colcon build --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
source install/setup.bash
ros2 run x2_rl_deploy_controller x2_rl_deploy_controller "$PWD/../motion_control.yaml"
```

ROS 2 模式需另行启动 AimDK 的 aima-sim-app 和手柄节点，保持 ROS 域和通信设置一致。选择 lx2501_3_t2d5 模型。手柄三角进入首帧关节位控，方块启动策略，圆圈切换阻尼。动作结束时自动进入阻尼。此节点不读取 sim_state.npz，也不会自动对齐初始航向。

**仅验证了仿真。** 实机联调前需要核对关节零位和方向、IMU 安装坐标系、头部固定方式、关节限幅以及控制权切换。当前控制器缺少针对实机的状态超时保护和结束后的平稳站立接管。

## 更换动作或权重

[导出脚本](tools/export_x2_aimdk.py) 需要另行准备含 x2_fixed_head 的 PartyMimic 训练环境、对应 checkpoint 及单段参考。对 Roto 打包数据，参考目录应含 motion_pack.json 和配套的 .npy 文件，source_pack 应与训练参数中的 motion_dir 一致。切换动作需要重新导出。

```bash
python tools/export_x2_aimdk.py "$CHECKPOINT" "$REFERENCE" "$BUNDLE" "$VALIDATION"
python play_sim2sim.py "$BUNDLE" robot/model_info/scene.xml --headless
```

请将 BUNDLE 和 VALIDATION 指向不同的新目录，分别保存部署文件和训练端对照数据。更换仓库内默认模型时，应成套更新 policy.onnx、motion_control.yaml、sim_state.npz、export.json 和校验清单。

机器人资产和 ROS 2 示例源自智元 AimDK Extra x2_rl_deploy v1.1，控制器已适配 PartyMimic 接口。仓库不含原厂模拟器可执行文件、训练集或训练 checkpoint。
