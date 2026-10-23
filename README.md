# 任务训练与测试命令

训练统一使用 MJX-Warp 后端，启动日志会显示 `[仿真] MJX-warp`。
上下楼梯训练使用 `robot/MJCFmodel_stair.xml`（包含楼梯和平台），其余训练使用 `robot/MJCFmodelfinal.xml`；评估使用对应任务的同一模型。
依赖为 MuJoCo / MJX 3.14 及以上和 Warp 1.17.0 的官方 CUDA 13.0 构建，安装项目时会一并安装。
训练环境为 Linux x86-64，需要 NVIDIA 580 或更新驱动。

评估默认在同一个 MuJoCo 窗口中持续运行，关闭窗口后结束并保存报告、视频。
窗口按仿真时间以 1 倍真实速度播放，显示最多刷新 60 次/秒；物理步长和 100 Hz 控制频率保持不变，视频按仿真时间采样并异步编码。
`--num-robots` 设置同时运行的机器人台数，默认 1；各台机器人独立重置和记录。
例如，同时显示 4 台机器人：

```bash
JAX_PLATFORMS=cpu .venv/bin/python scripts/evaluate.py runs/amp --num-robots 4 --episodes 3 --randomized --output runs/amp/evaluation.json
```

`--episodes` 表示每台机器人在每种地形每轮评估的回合数；窗口模式会持续重复各轮。
使用 `--headless` 时只执行一轮，不打开窗口。

## 转身与变速行走：0.6–1.28 m/s

### 训练

```bash
cd /home/yeah/code/loco-mujoco
.venv/bin/python scripts/train.py --config amp_command
```

### MuJoCo 键盘控制

```bash
cd /home/yeah/code/loco-mujoco
.venv/bin/python scripts/evaluate.py "runs/amp_command/1022-16:32/best.onnx" --terrain flat --keyboard
```

点击 MuJoCo 窗口使其获得焦点后操作，初始速度为 0.6 m/s：

| 按键 | 操作 |
| --- | --- |
| ↑ | 每次增加 0.02 m/s；长按以 0.2 m/s² 持续加速，最高 1.28 m/s |
| ↓ | 每次降低 0.02 m/s；长按以 0.2 m/s² 持续减速，最低 0.6 m/s |
| ← / → | 每次向左 / 向右调整 5°；长按连续转向，最大角速度 0.6 rad/s |
| Esc | 关闭窗口并保存报告、视频 |

可以同时按转向键和速度键；松开后保持目标速度和目标朝向，窗口失去焦点时停止连续按键输入。
窗口显示目标速度、实际速度、目标朝向和转向角速度。速度范围约束作用于策略指令，实际运动由训练后的策略跟踪。
`--num-robots` 大于 1 时，同一组方向键同时控制所有机器人。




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
.venv/bin/python scripts/train.py
```

### 从最新检查点恢复训练

```bash
cd /home/yeah/code/loco-mujoco

### 测试

```bash
cd /home/yeah/code/loco-mujoco
JAX_PLATFORMS=cpu .venv/bin/python scripts/evaluate.py runs/stairs/1019-16:13/best.onnx --episodes 3 --output runs/stairs/evaluation.json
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
