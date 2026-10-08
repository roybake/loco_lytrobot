# 任务训练与测试命令

## 录屏视频

所有录屏统一输出 H.264（`yuv420p`）MP4，可在 VS Code 和浏览器中预览。运行录屏需要系统安装带 `libx264` 编码器的 FFmpeg（Ubuntu：`sudo apt install ffmpeg`）；编码失败会报错。

## 所有任务的默认配置

所有训练任务统一使用 **1024 个并行环境、64 个 minibatch、每 12 次更新保存模型、100 Hz 控制频率**。
这些参数集中在 `configs/base.yaml`，启动时只需选择任务，不必重复指定训练参数或输出目录。
每次自动创建 `runs/任务/月日-时:分/`，只保留最新和最佳两套 PT、ONNX 模型及配置。

| 任务 | 从头训练命令 | 默认目录 |
| --- | --- | --- |
| 综合 AMP | `.venv/bin/python scripts/train.py --config amp` | `runs/amp/时间/` |
| 平地 | `.venv/bin/python scripts/train.py --config amp_flat` | `runs/amp_flat/时间/` |
| 上坡 | `.venv/bin/python scripts/train.py --config amp_slope_up` | `runs/amp_slope_up/时间/` |
| 下坡 | `.venv/bin/python scripts/train.py --config amp_slope_down` | `runs/amp_slope_down/时间/` |
| 粗糙地面 | `.venv/bin/python scripts/train.py --config amp_rough` | `runs/amp_rough/时间/` |
| 平地热身 | `.venv/bin/python scripts/train.py --config amp_warmup` | `runs/amp_warmup/时间/` |
| 上下楼梯 | `.venv/bin/python scripts/train.py` | `runs/stairs/时间/` |

## AMP 综合行走：平地、上坡、下坡、粗糙地面

### 训练

```bash
cd /home/yeah/code/loco-mujoco
.venv/bin/python scripts/train.py --config amp
```

### 测试

```bash
cd /home/yeah/code/loco-mujoco
JAX_PLATFORMS=cpu .venv/bin/python scripts/evaluate.py runs/amp --episodes 3 --randomized --output runs/amp/evaluation.json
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
JAX_PLATFORMS=cpu .venv/bin/python scripts/evaluate.py runs/amp_flat --terrain flat --episodes 3 --randomized --output runs/amp_flat/evaluation.json
```

## AMP 上坡：6°

### 训练

```bash
cd /home/yeah/code/loco-mujoco
.venv/bin/python scripts/train.py --config amp_slope_up
```

### 测试

```bash
cd /home/yeah/code/loco-mujoco
JAX_PLATFORMS=cpu .venv/bin/python scripts/evaluate.py runs/amp_slope_up --terrain slope_up --episodes 3 --randomized --output runs/amp_slope_up/evaluation.json
```

## AMP 下坡：6°

### 训练

```bash
cd /home/yeah/code/loco-mujoco
.venv/bin/python scripts/train.py --config amp_slope_down
```

### 测试

```bash
cd /home/yeah/code/loco-mujoco
JAX_PLATFORMS=cpu .venv/bin/python scripts/evaluate.py runs/amp_slope_down --terrain slope_down --episodes 3 --randomized --output runs/amp_slope_down/evaluation.json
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
JAX_PLATFORMS=cpu .venv/bin/python scripts/evaluate.py runs/amp_rough --terrain rough --episodes 3 --randomized --output runs/amp_rough/evaluation.json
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
JAX_PLATFORMS=cpu .venv/bin/python scripts/evaluate.py runs/amp_warmup --terrain flat --episodes 3 --output runs/amp_warmup/evaluation.json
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
JAX_PLATFORMS=cpu .venv/bin/python scripts/evaluate.py runs/stairs/1007-21:57/latest.onnx --episodes 3 --output runs/stairs/evaluation.json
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
