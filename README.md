# 任务训练与测试命令

`scripts/train.py` 使用 MJX-Warp 后端，启动日志会显示 `[仿真] MJX-warp`。
上下楼梯训练使用 `robot/MJCFmodel_stair.xml`（包含楼梯和平台），其余训练使用 `robot/MJCFmodelfinal.xml`；评估使用对应任务的同一模型。
依赖为 MuJoCo / MJX 3.14 及以上、JAX CUDA 12、PyTorch CUDA 12.9 和 Warp 1.17.0 的官方 CUDA 13.0 构建。
训练环境为 Linux x86-64，需要 NVIDIA 580 或更新驱动。

安装依赖使用项目指定的 CUDA 包来源：

```bash
uv sync
```

评估默认在同一个 MuJoCo 窗口中持续运行，关闭窗口后结束并保存报告、视频。
每次启动评估只生成一个完整视频，保存在本次评估目录的 `videos/simulation.mp4`；reset、回合结束、循环和地形切换都会继续录制到同一个文件，关闭仿真时完成保存。多台机器人合并录制在同一画面中。
窗口按仿真时间以 1 倍真实速度播放，显示最多刷新 60 次/秒；物理步长和 100 Hz 控制频率保持不变，视频按仿真时间采样并异步编码。
`--num-robots` 设置同时运行的机器人台数，默认 1；各台机器人独立重置和统计回合。
例如，同时显示 4 台机器人：

```bash
JAX_PLATFORMS=cpu .venv/bin/python scripts/evaluate.py runs/amp --num-robots 4 --episodes 3 --randomized --output runs/amp/evaluation.json
```

`--episodes` 表示每台机器人在每种地形每轮评估的回合数；窗口模式会持续重复各轮。
使用 `--headless` 时只执行一轮，不打开窗口。

## SuperMimic 平地行走：先站立，再平滑起步

### 训练

```bash 平地
cd /home/yeah/code/loco-mujoco/supermimic_training
TORCHINDUCTOR_COMPILE_THREADS=4 uv run --locked python train.py

```
```bash 复杂地形
cd /home/yeah/code/loco-mujoco/supermimic_training
TORCHINDUCTOR_COMPILE_THREADS=4 uv run --locked python train_terrain.py

```
### 测试

```bash 平地
cd /home/yeah/code/loco-mujoco/supermimic_training
# 自动评估
uv run --locked --project supermimic_training python supermimic_training/evaluate.py \
  "supermimic_training/runs/1206-23:01/latest.pt" \
  --viewer

uv run --locked --project supermimic_training python supermimic_training/evaluate.py \
  "supermimic_training/runs/1206-23:01/best.onnx" --keyboard

```

```bash 复杂地形
cd /home/yeah/code/loco-mujoco/supermimic_training
uv run --locked python evaluate.py "terrain_runs/1225-09:07/best_full.onnx" --keyboard --domain-randomization
```
```bash 在不同地形上测试
cd /home/yeah/code/loco-mujoco/supermimic_training
uv run --locked python evaluate.py "terrain_runs/1225-09:07/best_full.onnx" --keyboard --rough --domain-randomization
```
## 转身、变速与停车站立：0–1.0 m/s

### 训练

```bash
cd /home/yeah/code/loco-mujoco
.venv/bin/python scripts/train.py --config amp_command
cd /home/yeah/code/loco-mujoco
.venv/bin/python scripts/train.py --config amp_command_terrain
```
### MuJoCo 键盘控制

```bash
cd /home/yeah/code/loco-mujoco
.venv/bin/python scripts/evaluate.py "runs/amp_command_terrain/1230-17:02/best.onnx" --terrain complex --keyboard --randomized
```

点击 MuJoCo 窗口使其获得焦点后操作，初始零速站立：

| 按键 | 操作 |
| --- | --- |
| ↑ | 首次按键目标速度直接跳到 0.6 m/s，再按 0.2 m/s² 逐渐增加到 1.4 m/s |
| ↓ | 降低选定速度，最低 0.6 m/s；到最低后继续按住直接停车；松开全部方向键也会减速停车 |
| ← / → | 按住连续转向，以 1.2 rad/s² 加减速，最大角速度 0.6 rad/s；松开平滑停止转向 |
| 松开全部方向键 | 目标速度归零，以 0.2 m/s² 逐渐减速到 0 后原地站立 |
| Esc | 关闭窗口并保存报告、视频 |

可以同时按转向键和 ↑；松开 ↑ 后自动减速停车，松开转向键后角速度平滑降为零。窗口失去焦点时自动减速停车。
速度为 0 时转向指令为 0，保持停车时的目标朝向；按 ↑ 可重新起步。
窗口显示平滑变化的指令速度、实际速度、目标朝向和转向角速度。速度范围约束作用于策略指令，实际运动由训练后的策略跟踪。
`--num-robots` 大于 1 时，同一组方向键同时控制所有机器人。

换指令时以 20% 概率原地站立，其余 80% 在闭区间 [0.6, 1.4] m/s 内均匀采样；起步时目标速度直接跳到 0.6 m/s，再按加速度逐渐升到采样速度。
行走时独立采样转向：40% 直行、40% 随机转向、各 10% 向左或向右以最大角速度转向，覆盖各速度与转向组合。
速度和角速度按配置的加速度逐步达到目标，达到后保持 4–8 秒再重采样；每回合最长 20 秒。
低于 0.6 m/s 时保持低速步频、缩短步幅，参考腱长和姿态奖励逐步向模型的双脚支撑站姿过渡；零速时冻结相位，奖励保持位置、静止和双脚支撑，AMP 专家数据包含站立参考。
起步过渡、停车和减速到停车期间清空前进统计；过渡完成后累计完整窗口再检查，最小进度要求随指令速度降低。修改配置不会改变已有模型权重。




## 综合行走：平地、上坡、下坡、粗糙地面

### 训练

```bash
cd /home/yeah/code/loco-mujoco
.venv/bin/python scripts/train.py --config amp
```

只训练平地时请使用下方“AMP 平地”的 `--config amp_flat`。不要用 `--config amp 'environment.terrain.types=[flat]'`：
该组合只有速度和直立奖励，判别器会饱和，策略学会前扑而不是行走，约 1 秒后摔倒。

所有行走训练统一使用 `robot/reference_data/walk_1p0mps_40hz.npz` 和机器人模型 `robot/MJCFmodelfinal.xml`。参考轨迹从文件标注的 40 Hz 插值到 100 Hz 控制时钟，保留原始时长和位移，按完整的 10.2 秒轨迹循环；接触标签使用训练模型的脚掌、脚趾碰撞几何和训练时相同的接触判定计算。

综合 AMP 的判别器使用间隔 0.1 秒的动作对和身体离地高度，并用梯度正则约束判别器；双脚腾空时不发放速度、直立奖励，改为腾空惩罚。请用上面的命令重新训练；旧模型的观测结构与当前训练不一致，不能续训。坡面使用当前 `robot/terrains/slope.xml`，粗糙地面直接读取 `rough.xml` 内嵌高度场。

### 测试

```bash
cd /home/yeah/code/loco-mujoco
.venv/bin/python scripts/evaluate.py runs/amp_flat/1019-10:37/best.onnx --num-robots 4 --episodes 3 --randomized --output runs/amp/evaluation.json
```

## AMP 平地


### 训练

```bash
cd /home/yeah/code/loco-mujoco
.venv/bin/python scripts/train.py --config amp_flat
```

### 测试

```bash
cd /home/yeah/code/loco-mujoco
.venv/bin/python scripts/evaluate.py runs/amp_flat --terrain flat --episodes 3 --randomized --output runs/amp_flat/evaluation.json
```

## AMP 上坡：3°

### 训练

```bash
cd /home/yeah/code/loco-mujoco
.venv/bin/python scripts/train.py --config amp_slope_up
```

### 测试

```bash
cd /home/yeah/code/loco-mujoco
.venv/bin/python scripts/evaluate.py runs/amp_slope_up --terrain slope_up --episodes 3 --randomized --output runs/amp_slope_up/evaluation.json
```

## AMP 下坡：3°

### 训练

```bash
cd /home/yeah/code/loco-mujoco
.venv/bin/python scripts/train.py --config amp_slope_down
```

### 测试

```bash
cd /home/yeah/code/loco-mujoco
.venv/bin/python scripts/evaluate.py runs/amp_slope_down --terrain slope_down --episodes 3 --randomized --output runs/amp_slope_down/evaluation.json
```

## AMP 粗糙地面

### 训练

```bash
cd /home/yeah/code/loco-mujoco
.venv/bin/python scripts/train.py --config amp_rough
```

### 测试

```bash
cd /home/yeah/code/loco-mujoco
.venv/bin/python scripts/evaluate.py runs/amp_rough --terrain rough --episodes 3 --randomized --output runs/amp_rough/evaluation.json
```

## AMP 平地热身与继续训练

### 平地热身训练

```bash
cd /home/yeah/code/loco-mujoco
.venv/bin/python scripts/train.py --config amp_warmup
```

### 继续综合地形训练

```bash
cd /home/yeah/code/loco-mujoco
.venv/bin/python scripts/train.py --config amp --resume runs/amp_warmup
```

### 平地热身测试

```bash
cd /home/yeah/code/loco-mujoco
.venv/bin/python scripts/evaluate.py runs/amp_warmup --terrain flat --episodes 3 --output runs/amp_warmup/evaluation.json
```

## DeepMimic 上下楼梯：固定路线

### 训练

```bash
cd /home/yeah/code/loco-mujoco
.venv/bin/python scripts/train.py --config deepmimic
```

### 从最新检查点恢复训练

```bash
cd /home/yeah/code/loco-mujoco

### 测试

```bash
cd /home/yeah/code/loco-mujoco
JAX_PLATFORMS=cpu .venv/bin/python scripts/evaluate.py runs/stairs/1218-12:19/best.onnx --episodes 3 --output runs/stairs/evaluation.json
```
### 随机扰动测试

```bash
cd /home/yeah/code/loco-mujoco
JAX_PLATFORMS=cpu .venv/bin/python scripts/evaluate.py runs/stairs --terrain stairs --episodes 3 --randomized --output runs/stairs/evaluation_randomized.json
```

## 训练链路测试

### AMP

```bash
cd /home/yeah/code/loco-mujoco
.venv/bin/python scripts/train.py --config amp --smoke --output runs/smoke_amp environment.expert_samples=128
```

### DeepMimic

```bash
cd /home/yeah/code/loco-mujoco
.venv/bin/python scripts/train.py --config deepmimic --smoke --output runs/smoke_stairs
```

## 机器人与地形专项测试

```bash
cd /home/yeah/code/loco-mujoco
JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q
```
