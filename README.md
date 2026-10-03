# 任务训练与测试命令

## AMP 综合行走：平地、上坡、下坡、粗糙地面

### 训练

```bash
cd /home/yeah/code/loco-mujoco
.venv/bin/python scripts/train.py --config amp --output runs/amp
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
.venv/bin/python scripts/train.py --config amp --output runs/amp_flat 'environment.terrain.types=[flat]'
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
.venv/bin/python scripts/train.py --config amp --output runs/amp_slope_up 'environment.terrain.types=[slope_up]'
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
.venv/bin/python scripts/train.py --config amp --output runs/amp_slope_down 'environment.terrain.types=[slope_down]'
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
.venv/bin/python scripts/train.py --config amp --output runs/amp_rough 'environment.terrain.types=[rough]'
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
.venv/bin/python scripts/train.py --config amp_warmup --output runs/amp_warmup
```

### 继续综合地形训练

```bash
cd /home/yeah/code/loco-mujoco
.venv/bin/python scripts/train.py --config amp --resume runs/amp_warmup --output runs/amp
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
.venv/bin/python scripts/train.py --config deepmimic --output runs/stairs
```

### 从最新检查点恢复训练

```bash
cd /home/yeah/code/loco-mujoco
.venv/bin/python scripts/train.py --config deepmimic --output runs/stairs --resume runs/stairs
```

### 测试

```bash
cd /home/yeah/code/loco-mujoco
JAX_PLATFORMS=cpu .venv/bin/python scripts/evaluate.py runs/stairs --terrain stairs --episodes 3 --output runs/stairs/evaluation.json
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
