# LYT 肌腱机器人训练

在当前 LocoMuJoCo 中训练 `robot/MJCFmodelposition.xml`。实现使用项目现有的 `AMPJax` 和 `PPOJax`，不依赖、不修改 `/home/yeah/code/lytrobot-amp/`。

## 数据与地形

| 用途 | 算法 | 动作文件 | 地形 |
| --- | --- | --- | --- |
| 平地、上坡、下坡、粗糙地面 | AMP + PPO | `robot/reference_data/walk1_mjcf.npz` | 平地、`slope_up.xml`、`slope_down.xml`、`rough.xml` |
| 上楼梯、下楼梯 | DeepMimic 奖励 + PPO | `robot/reference_data/multimotion/stairs_supported.npz` | 原始 `robot/terrains/stairs.xml` |

上下楼梯是同一条固定路线的连续动作，保持原世界坐标；每次训练重置混合参考状态初始化（RSI）与路线起点初始化，评估从固定起点开始。策略得到的路线相位来自控制器时钟。

楼梯模仿奖励采用姿态/速度/足端/根位置 0.65/0.10/0.15/0.10 的权重，误差取总和；姿态匹配根朝向和 12 个腿部角度，左右脚分别匹配当前参考帧。关节、足端与路线误差只通过奖励和质量报告约束，提前终止只检测摔倒及异常物理状态。0.60 弧度关节误差、0.20 米脚位误差和 0.75 米路线误差仅用于评估诊断；`termination_reason` 给出实际回合结束原因，并拢跳不会被判为合格模仿。

原始首次迈步包含 25 毫秒内约 30° 的膝角跳变。仅将任意一侧膝关节弯曲速度超过 10 弧度/秒的区间按 4 倍时长播放，其他区间保持原速，整帧姿态共用同一时间轴。当前 911 个区间只有 10 个被慢放，关键帧路线从 22.775 秒延长到 23.525 秒；100 Hz 重采样为 2353 帧、23.52 秒。训练 `horizon` 为 2400，部署与参考可视化使用同一局部时间轴。非循环参考结束后 PPO 的未来回报为零。

AMP 的地形选择和初始位置独立于动作相位，不要求机器人按参考数据逐帧走到固定位置。判别器只读取干净的身体运动特征；传感器、控制命令、历史和地形类别不会成为判别器的输入。

### 地形文件

- `slope_up.xml`、`slope_down.xml` 及对应 `.bin` 是本次生成的地形资产，主行走区间 `x=2.5..6.5m` 分别为 **+6° 和 −6°**。坡段两端各有 0.5m 的坡度过渡，主体前后还有平台和接回地面的坡段，地形外沿平滑回到平地。
- `rough.xml` 的 **50m × 50m、0.3m 高度**保持原定义。训练加载原高度图的中间区域，在四周 1.5m 内平滑降至地面，使用生成的 `rough_transition.bin`；高度图样本与主体地形几何保持原定义。
- 楼梯直接导入 `stairs.xml` 中的台阶与平台，**不增加任何过渡**，不导入该文件的另一套机器人。
- 多地形在同一个模型中用相隔的地形区域批量训练；平移只改变 AMP 地形的 Y 坐标，不缩放地形。楼梯世界位置保持原样。
- 粗糙地形 XML 已清除遗留的 G1 引用，高度图路径统一指向同目录的 `height_field.png`。
- 生成记录在 `robot/terrains/training_terrain_manifest.json`。

重新生成地形：

```bash
.venv/bin/python -m loco_mujoco.lytrobot.prepare_terrains
```

## 实机观测与动作

策略每帧输入共 73 维，默认保留 5 帧因果历史，合计 **365 维**：

1. 7 个 IMU，每个依次是加速度 xyz（m/s²）和角速度 xyz（rad/s）：骨盆、右大腿、右小腿、右脚、左大腿、左小腿、左脚。
2. 14 路肌腱/肌肉长度（m），顺序与 MJCF actuator 一致，使用控制范围归一化。
3. 上一拍实际发送的 14 路归一化长度命令。
4. 前进速度命令，以及楼梯路线相位的 sin/cos。AMP 的相位项固定为零。

策略不读取关节编码器、地面高度、足底力、接触标签、世界位置、实测根部速度或模拟肌肉激活状态。价值网络和 AMP 判别器可以使用模拟状态，导出文件只包含 actor 及其自身归一化参数。

模型使用 **14 路拉力受限的肌腱长度位置驱动**，不是 Hill 肌肉激活驱动；当前先以仿真行走为目标，肌腱行程、增益与拉力已经校准，不代表实机参数。位置驱动加入速度阻尼并使用 `implicitfast` 积分器，髋关节左右阻尼统一。动作归一化到 [-1,1]，再经过限幅、平滑和长度变化率限制，输出长度目标。实机的 IMU 安装坐标系、长度零点和长度伺服接口需要与此契约对应。

肌腱走线固定为原始模型。膝后的 `r125`、`r12`、`l125`、`l12` 四个连接点已恢复原坐标。后续步态调整使用原走线下的驱动参数、控制和模仿目标；`stairs_reference_control`、`stairs_stride_control`、`stairs_stride_long` 实验使用改动走线，其检查点不能继续用于当前模型。

楼梯控制使用当前参考帧的肌腱零拉力命令，加上策略输出的长度残差；残差尺度为各驱动的 `Fmax/kp`。合成命令仍经过物理行程限幅、延迟、平滑和变化率限制。部署导出包含同一参考命令表及其哈希，策略读取的上一拍命令仍为实际绝对长度的归一化值。

训练默认控制周期为 10ms，传感器历史在重置时填充首帧，不跨 episode；包含传感器噪声、固定偏置、0–2 拍延迟、质量/惯量、摩擦、关节阻尼、肌腱驱动力和外力扰动的随机化。地形入口、主体、出口都可被重置采样。

## 参考动作审计

两个动作文件都是对着**宽限位**机器人重定向的：楼梯文件出自 `robot/terrains/stairs.xml` 内嵌的机器人，`walk1_mjcf.npz` 出自 GMR 工程同名的 `MJCFmodelposition.xml`。此前 `MJCFmodelposition.xml` 的腿关节限位窄 3–5 倍（`hip_rotation` 只有 9° 窗，而参考需要 ±14°，62.6% 的帧越界），限位投影把腿型压坏，脚位最多偏移 361 毫米。现在 `MJCFmodelposition.xml` 的腿关节限位已改为参考数据所用模型的取值，并补上 `hip_flexion` 的 `ref="-0.08"` 与 `ankle_angle` 的 `ref="0.028"`（`ref` 参与运动学，不对齐时同样关节角下脚位差 61 毫米）。两个参考动作现在均无越界，`clip_to_joint_limits: true` 只是兜底。

楼梯文件另需根节点 x 平移 **−0.39 米**（`environment.reference.root_x_offset`）：其 qpos 原点比楼梯实体靠后 0.39 米。施加后支撑脚落在踏面上，最大穿模 1.0 毫米，与 `stairs_supported.audit.json` 的最深帧 375、几何对 `top_platform`/`foot_l`、踏面接触帧数 531 逐项吻合；漏掉偏移则为 131 毫米、23% 的帧，并污染足端奖励目标与 RSI 重置。

楼梯文件缺少两个被动脚趾关节，接入时按名称匹配、补齐被动脚趾、以四元数插值重采样到 100Hz，不改写源 NPZ。

`walk1_mjcf.npz` 的根部 XY 固定为零，但其 qvel 中有约 1.28m/s 的前进速度。转换保留该 XY 速度，并重新计算其余速度，避免把行走示范误解释成站立。默认速度命令为 1.0–1.4m/s，可通过 `environment.sensors.speed_range` 调整。

每次运行写出 `reference_audit.json`、`observation_contract.json` 和配置快照。审计覆盖逐帧肌腱长度、速度和可用拉力范围：根据 `u₀ = length + kv/kp × velocity` 与 `uF = u₀ − Fmax/kp` 校准行程。恢复原走线后，两份动作的全部 14 路驱动仍均能放松并达到满拉力。膝前长度命令范围为 0.339–0.432 米，膝后为 0.292–0.422 米；此前膝后上限 0.405 米造成最高约 554 N 的不可释放拉力。审计证明驱动范围覆盖参考，不能单独证明动作动力学可行或策略已学会行走；实机可达性未验证。

重置在设定初始长度命令后重新计算 IMU，修复了此前使用所有肌腱满拉力状态读数的问题。检查点保存并核对动作范围、增益、阻尼、拉力和关节动力学；模型修改前的检查点需要重新训练。

## 运行

在项目根目录执行。脚本关闭 JAX 显存预分配。所有训练默认开启在线 WandB，项目名为 `lytrobot`，记录每次 PPO 更新的训练指标；同一输出目录恢复训练时恢复对应的 WandB run。可用 `wandb.mode=offline` 离线记录，或 `wandb.enabled=false` 关闭。

先检查 CPU 模型、观测和数据：

```bash
JAX_PLATFORMS=cpu .venv/bin/python scripts/train.py \
  --config amp --dry-run --output runs/lytrobot_check_amp
JAX_PLATFORMS=cpu .venv/bin/python scripts/train.py \
  --config deepmimic --dry-run --output runs/lytrobot_check_stairs
```

运行四个很小的 JAX 更新，检查实际训练、检查点恢复和重复使用编译函数：

```bash
.venv/bin/python scripts/train.py \
  --config amp --smoke --output runs/lytrobot_smoke_amp environment.expert_samples=128
.venv/bin/python scripts/train.py \
  --config deepmimic --smoke --output runs/lytrobot_smoke_stairs
```

正式训练：

```bash
.venv/bin/python scripts/train.py \
  --config amp --output runs/lytrobot_amp
.venv/bin/python scripts/train.py \
  --config deepmimic --output runs/lytrobot_stairs
```

可先用 `--config amp_warmup` 在平地训练，再用其检查点配合 `--config amp --resume /绝对路径/AMPJax_saved.pkl` 进入全部地形和随机化训练。`total_timesteps` 指包括已完成训练在内的目标总步数。每 100 个 PPO 更新保存一次检查点，检查点之间保留环境状态、传感器历史、回合累计值和随机数状态，回合结束时重置对应环境。训练期间每次更新实时写入 WandB，默认每 10 次更新输出终端进度，编译期间每 30 秒输出状态；相同配置的编译函数在后续训练批次复用。保留参数、归一化统计、优化器状态和更新计数；AMP 恢复时会重新附上示范数据。

参数可用点式覆盖，例如 `experiment.num_envs=32`、`environment.sensors.history_steps=10`、`environment.rsi_probability=0.5`。恢复训练时，传感器/历史维度、动作契约和网络结构必须保持一致。可在后期减小楼梯 RSI 概率，提高完整路线训练占比。

## 评估与部署导出

分别评估四种 AMP 地形，或固定上下楼梯完整路线。报告记录成功率、摔倒、前进距离及楼梯根部位置跟踪误差；楼梯报告另外列出上楼与下楼完成率。

```bash
JAX_PLATFORMS=cpu .venv/bin/python -m loco_mujoco.lytrobot.evaluate \
  /绝对路径/AMPJax_saved.pkl --episodes 3 --output runs/amp_evaluation.json
JAX_PLATFORMS=cpu .venv/bin/python -m loco_mujoco.lytrobot.evaluate \
  /绝对路径/PPOJax_saved.pkl --episodes 3 --output runs/stairs_evaluation.json

JAX_PLATFORMS=cpu .venv/bin/python -m loco_mujoco.lytrobot.deploy \
  /绝对路径/PPOJax_saved.pkl --output runs/stairs_deploy
```

`--render` 可显示评估过程。增加 `--randomized` 可使用训练的传感器和物理扰动评估鲁棒性。

导出目录内有 `actor.npz`、`manifest.json` 与独立的 `sensor_policy.py`，包含传感器顺序、单位、归一化统计、控制范围、100Hz 周期和参考路线时长。复制整个目录到实机后，在该目录中用 NumPy 加载，无需安装 LocoMuJoCo、JAX 或 MuJoCo：

```python
from sensor_policy import SensorPolicy

policy = SensorPolicy(".")
policy.reset(measured_lengths_m)  # 楼梯在已知起点开始计时
target_lengths_m = policy.step(imu_7x6, measured_lengths_m)
```

IMU 和肌肉长度无法直接提供可靠的全局路线位置；楼梯部署依赖已知起点和时钟相位。模式切换由上层任务控制器在已知楼梯路线入口触发。没有实现传感器自动识别并切换所有地形。

## 验证

```bash
JAX_PLATFORMS=cpu .venv/bin/python -m pytest tests/test_lytrobot.py -q
```

专项测试覆盖限位与名称映射、固定楼梯世界坐标、传感器历史重置、动作限制、观测隔离、导出数值一致性、±6° 坡度、粗糙地面边缘过渡及楼梯无过渡。

## WandB 曲线指标

`train/episode_return`、`train/episode_length` 保留当前更新内结束回合的原始均值；没有结束回合时留空。RSI 初始相位和随机扰动会造成回合长度与总回报的自然变化。

`train/task_step_reward` 每次更新都有值，表示环境任务奖励在本次采样中的平均单步奖励。AMP 的此项不包含判别器风格奖励。

`train/episode_return_smoothed`、`train/episode_length_smoothed` 是最近 20 次更新内，按结束回合数加权的移动均值；`wandb.smoothing_window_updates` 可调整窗口。原始数据仍保留。

图表横轴使用 `train/timesteps`。WandB 内部记录编号自动连续递增，兼容旧版本使用物理步数作为内部编号的在线 run。

从磁盘恢复训练时会初始化新的仿真回合；一次运行中保存检查点不会再重置全部环境。
