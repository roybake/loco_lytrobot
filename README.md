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

## 综合行走：平地、上坡、下坡、粗糙地面

### 训练

```bash
cd /home/yeah/code/loco-mujoco
.venv/bin/python scripts/train.py --config amp
```

只训练平地时请使用下方“AMP 平地”的 `--config amp_flat`。不要用 `--config amp 'environment.terrain.types=[flat]'`：
该组合只有速度和直立奖励，判别器会饱和，策略学会前扑而不是行走，约 1 秒后摔倒。

AMP 参考动作统一使用 `robot/reference_data/walk1_lyt_contact.npz`，保留循环位移和接触标签；0.765 秒的周期在 100 Hz 下展开两个周期，共 153 帧，不改变原步频。AMP 使用原始脚掌、脚趾网格碰撞，与该参考动作的接触几何一致。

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
JAX_PLATFORMS=cpu .venv/bin/python scripts/evaluate.py runs/stairs/1010-15:15/latest.onnx --episodes 3 --output runs/stairs/evaluation.json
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
