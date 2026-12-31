"""Timestamped runs, resumable PyTorch checkpoints and ONNX actor exports."""
from dataclasses import fields
from datetime import datetime
import json
from pathlib import Path
import re
import tempfile
from zoneinfo import ZoneInfo

import numpy as np
from omegaconf import OmegaConf


FORMAT = "lytrobot_training_v2"
TIME_PATTERN = re.compile(r"^\d{4}-\d{2}:\d{2}(?:_\d+)?$")
ACTIVATIONS = {"gelu": "Gelu", "tanh": "Tanh", "relu": "Relu", "elu": "Elu", "sigmoid": "Sigmoid"}


def timed_directory(root, timezone="Asia/Singapore", now=None):
    root = Path(root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    stamp = (now or datetime.now(ZoneInfo(timezone))).strftime("%m%d-%H:%M")
    index = 0
    while True:
        path = root / (stamp if index == 0 else f"{stamp}_{index:02d}")
        try:
            path.mkdir()
            return path
        except FileExistsError:
            index += 1


def create_run_directory(config, output=None):
    if output is None:
        if config.get("run_task"):
            task = str(config.run_task)
        elif config.algorithm == "deepmimic":
            task = "stairs"
        else:
            kinds = list(config.environment.get("terrain", {}).get("types", []))
            task = f"amp_{kinds[0]}" if len(kinds) == 1 else "amp"
        output = Path("runs") / task
    root = Path(output).expanduser().resolve()
    if TIME_PATTERN.fullmatch(root.name):
        root = root.parent
    return timed_directory(root, str(config.get("run_timezone", "Asia/Singapore")))


def resolve_checkpoint(location, which="latest", allow_onnx=False):
    """Accept a model, a timestamped run, a task folder or an old pickle run."""
    if which not in ("latest", "best"):
        raise ValueError("which must be latest or best")
    path = Path(location).expanduser().resolve()
    if path.is_dir():
        for name in (which, "latest"):
            candidate = path / f"{name}.pt"
            if candidate.is_file():
                return candidate
        sessions = sorted((p for p in path.iterdir() if p.is_dir() and TIME_PATTERN.fullmatch(p.name)),
                          key=lambda p: (
                              (p / "config.yaml").stat().st_mtime_ns
                              if (p / "config.yaml").is_file() else p.stat().st_mtime_ns,
                              p.name.partition("_")[0],
                              int(p.name.partition("_")[2] or 0)), reverse=True)
        for session in sessions:
            if (session / "latest.pt").is_file():
                return resolve_checkpoint(session, which, allow_onnx)
        progress = path / "progress.json"
        if progress.is_file():
            recorded = Path(json.loads(progress.read_text())["checkpoint"])
            for candidate in (path / recorded.name, path / recorded.parent.name / recorded.name, recorded):
                if candidate.is_file() and candidate.suffix in (".pt", ".pkl"):
                    return candidate.resolve()
        candidates = sorted(path.glob("step_*/*Jax_saved.pkl")) + sorted(path.glob("*Jax_saved.pkl"))
        if not candidates:
            raise FileNotFoundError(f"No resumable latest/best model in {path}")
        path = candidates[-1]
    if path.suffix == ".onnx" and not allow_onnx:
        raise ValueError("ONNX is an inference model; resume training from the corresponding .pt file")
    allowed = (".pt", ".pkl", ".onnx") if allow_onnx else (".pt", ".pkl")
    if not path.is_file() or path.suffix not in allowed:
        raise FileNotFoundError(f"Not a saved model: {path}")
    return path


def checkpoint_run_directory(path):
    path = Path(path)
    return path.parent.parent if path.parent.name.startswith("step_") else path.parent


def _tensor_tree(value):
    """Use tensors and primitive containers so torch.load(weights_only=True) works."""
    import torch
    if OmegaConf.is_config(value):
        return _tensor_tree(OmegaConf.to_container(value, resolve=True))
    if isinstance(value, dict):
        return {key: _tensor_tree(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_tensor_tree(item) for item in value)
    if isinstance(value, np.generic):
        return value.item()
    if hasattr(value, "dtype") and hasattr(value, "shape"):
        return torch.from_numpy(np.array(value, copy=True))
    return value


def _numpy_tree(value):
    import torch
    if isinstance(value, torch.Tensor):
        return value.cpu().numpy()
    if isinstance(value, dict):
        return {key: _numpy_tree(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_numpy_tree(item) for item in value)
    return value


def read_pt(path, *, mmap=False):
    import torch
    data = torch.load(path, map_location="cpu", weights_only=True, mmap=mmap)
    if data.get("format") != FORMAT:
        raise ValueError(f"Unsupported training checkpoint format in {path}; "
                         "the bounded actor requires a new training run")
    return data


def load_checkpoint(location, which="latest"):
    from loco_mujoco.algorithms import AMPJax, PPOJax, ActorCritic, FullyConnectedNet
    path = resolve_checkpoint(location, which)
    if path.suffix == ".pkl":
        algorithm = AMPJax if path.name.startswith("AMPJax") else PPOJax
        conf, state = algorithm.load_agent(path)
        progress = path.parent / "progress.json"
        metadata = json.loads(progress.read_text()) if progress.is_file() else {}
        return conf, state, metadata
    data = read_pt(path)
    algorithm = AMPJax if data["algorithm"] == "amp" else PPOJax
    if data["algorithm"] == "amp" and data["config"]["environment"].get("reward_type") == "LYTReferenceReward":
        from .amp import LYTReferenceAMPJax
        algorithm = LYTReferenceAMPJax
    elif data["algorithm"] == "amp" and data["config"]["environment"].get("reference", {}).get("recorded_commands", False):
        from .amp import LYTCommandAMPJax
        algorithm = LYTCommandAMPJax
    elif data["algorithm"] == "amp" and data["config"]["environment"].get("walking_commands") is not None:
        from .amp import LYTWalkingAMPJax
        algorithm = LYTWalkingAMPJax
    # The serialized optimizer recipe describes the actual saved state. Keep
    # the full requested recipe separately, including chunked LR annealing.
    serialized = _numpy_tree(data["agent"])
    if data["config"]["environment"].get("student_policy", False):
        from .student import StudentActorCritic
        serialized["agent_conf"]["network"] = StudentActorCritic(**serialized["agent_conf"]["network"])
    else:
        serialized["agent_conf"]["network"] = ActorCritic(**serialized["agent_conf"]["network"])
    if "discriminator" in serialized["agent_conf"]:
        serialized["agent_conf"]["discriminator"] = FullyConnectedNet(**serialized["agent_conf"]["discriminator"])
    conf, state = algorithm.from_dict(serialized)
    metadata = _numpy_tree(data["metadata"])
    metadata["training_config"] = data["config"]
    metadata["observation_contract"] = data["observation_contract"]
    return conf, state, metadata


def actor_arrays(conf, state):
    if conf.config.environment.get("student_policy", False):
        params = state.train_state.params
        arrays = {f"gru_{name}": np.asarray(value, dtype=np.float32)
                  for name, value in params["recurrent"].items()}
        for i in range(len(conf.network.hidden_layer_dims)+1):
            layer = params["actor"][f"Dense_{i}"]
            arrays[f"kernel_{i}"] = np.asarray(layer["kernel"], dtype=np.float32)
            arrays[f"bias_{i}"] = np.asarray(layer["bias"], dtype=np.float32)
        return arrays
    return _dense_actor_arrays(state.train_state.params, state.train_state.run_stats,
                               conf.network.actor_obs_ind, len(conf.network.hidden_layer_dims))


def _dense_actor_arrays(params, run_stats, actor_indices, hidden_count):
    indices = np.asarray(actor_indices, dtype=int)
    stats = run_stats["RunningMeanStd_0"]
    layers = params["FullyConnectedNet_0"]
    arrays = {"mean": np.asarray(stats["mean"], dtype=np.float32)[indices],
              "variance": np.asarray(stats["var"], dtype=np.float32)[indices]}
    for i in range(hidden_count+1):
        arrays[f"kernel_{i}"] = np.asarray(layers[f"Dense_{i}"]["kernel"], dtype=np.float32)
        arrays[f"bias_{i}"] = np.asarray(layers[f"Dense_{i}"]["bias"], dtype=np.float32)
        if f"LayerNorm_{i}" in layers:
            norm = layers[f"LayerNorm_{i}"]
            arrays[f"norm_scale_{i}"] = np.asarray(norm["scale"], dtype=np.float32)
            arrays[f"norm_bias_{i}"] = np.asarray(norm["bias"], dtype=np.float32)
        if f"ResidualProjection_{i}" in layers:
            arrays[f"skip_kernel_{i}"] = np.asarray(layers[f"ResidualProjection_{i}"]["kernel"], dtype=np.float32)
    return arrays


def _actor_state_dict(arrays):
    import torch
    if "gru_weight_ih" in arrays:
        weights = {}
        for name in ("weight_ih", "weight_hh", "bias_ih", "bias_hh"):
            value = arrays[f"gru_{name}"]
            weights[f"recurrent.{name}"] = torch.from_numpy((value.T if name.startswith("weight") else value).copy())
        for i in range(sum(name.startswith("kernel_") for name in arrays)):
            weights[f"layers.{i}.weight"] = torch.from_numpy(arrays[f"kernel_{i}"].T.copy())
            weights[f"layers.{i}.bias"] = torch.from_numpy(arrays[f"bias_{i}"].copy())
        return weights
    weights = {"mean": torch.from_numpy(arrays["mean"].copy()),
               "variance": torch.from_numpy(arrays["variance"].copy())}
    for i in range(sum(name.startswith("kernel_") for name in arrays)):
        weights[f"layers.{i}.weight"] = torch.from_numpy(arrays[f"kernel_{i}"].T.copy())
        weights[f"layers.{i}.bias"] = torch.from_numpy(arrays[f"bias_{i}"].copy())
        if f"norm_scale_{i}" in arrays:
            weights[f"norms.{i}.weight"] = torch.from_numpy(arrays[f"norm_scale_{i}"].copy())
            weights[f"norms.{i}.bias"] = torch.from_numpy(arrays[f"norm_bias_{i}"].copy())
        if f"skip_kernel_{i}" in arrays:
            weights[f"skips.{i}.weight"] = torch.from_numpy(arrays[f"skip_kernel_{i}"].T.copy())
    return weights


def _module_config(module):
    return {field.name: getattr(module, field.name) for field in fields(module)
            if field.init and field.name not in ("parent", "name")}


def write_onnx(path, arrays, activation, config, contract, actor_indices):
    if "gru_weight_ih" in arrays:
        from .student_export import write_student_onnx
        return write_student_onnx(path, arrays, config, contract, actor_indices)
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    if activation not in ACTIVATIONS:
        raise ValueError(f"PT/ONNX export supports {', '.join(ACTIVATIONS)}; got {activation}")
    initializers = [numpy_helper.from_array(arrays["mean"], "mean"),
                    numpy_helper.from_array(np.sqrt(arrays["variance"]+np.float32(1e-8)), "std")]
    nodes = [helper.make_node("Sub", ["observations", "mean"], ["centered"]),
             helper.make_node("Div", ["centered", "std"], ["normalized"])]
    current = "normalized"
    count = sum(name.startswith("kernel_") for name in arrays)
    for i in range(count):
        residual = current
        kernel, bias = f"kernel_{i}", f"bias_{i}"
        initializers.extend([numpy_helper.from_array(arrays[kernel], kernel),
                             numpy_helper.from_array(arrays[bias], bias)])
        output = f"linear_{i}"
        nodes.extend([helper.make_node("MatMul", [current, kernel], [f"matmul_{i}"]),
                      helper.make_node("Add", [f"matmul_{i}", bias], [output])])
        current = output
        if i+1 < count:
            if f"norm_scale_{i}" in arrays:
                scale, shift = f"norm_scale_{i}", f"norm_bias_{i}"
                initializers.extend(numpy_helper.from_array(arrays[name], name) for name in (scale, shift))
                output = f"normalized_{i}"
                nodes.append(helper.make_node("LayerNormalization", [current, scale, shift], [output], epsilon=1e-5))
            current = f"activation_{i}"
            nodes.append(helper.make_node(ACTIVATIONS[activation], [output], [current]))
            if config["experiment"].get("residual_connections", False):
                skip_kernel = f"skip_kernel_{i}"
                if skip_kernel in arrays:
                    initializers.append(numpy_helper.from_array(arrays[skip_kernel], skip_kernel))
                    nodes.append(helper.make_node("MatMul", [residual, skip_kernel], [f"skip_{i}"]))
                    residual = f"skip_{i}"
                nodes.append(helper.make_node("Add", [current, residual], [f"residual_{i}"]))
                current = f"residual_{i}"
    nodes.append(helper.make_node("Tanh", [current], ["actions"]))
    graph = helper.make_graph(nodes, "LYTSensorActor",
        [helper.make_tensor_value_info("observations", TensorProto.FLOAT, ["batch", len(arrays["mean"])])],
        [helper.make_tensor_value_info("actions", TensorProto.FLOAT, ["batch", arrays[f"bias_{count-1}"].size])],
        initializers)
    model = helper.make_model(graph, producer_name="loco-mujoco", opset_imports=[helper.make_opsetid("", 20 if activation == "gelu" else 17)])
    model.ir_version = 8
    helper.set_model_props(model, {"config": json.dumps(config),
        "actor_indices": json.dumps(actor_indices),
        "observation_contract": json.dumps(contract),
        "input": ("actor sensor history (oldest frame first), then controller clock features"
                  if contract.get("task") == "deepmimic" else
                  "actor sensor history only; oldest frame first"),
        "output": ("normalized tendon length residuals about the phase reference; apply control_contract.json"
                   if contract.get("control_mode") == "reference_length_residual" else
                   "normalized offsets about standing tendon lengths; apply control_contract.json"
                   if contract.get("control_mode") == "standing_length_offset" else
                   "normalized tendon actions before control smoothing and rate limits")})
    onnx.checker.check_model(model)
    onnx.save_model(model, path)


def save_checkpoint(output, name, algorithm, conf, state, config, contract, metadata, *, walking_reference=None):
    """Stage the complete bundle before replacing a latest or best checkpoint."""
    import torch
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    recipe = OmegaConf.to_container(config, resolve=True)
    metadata = {key: value for key, value in metadata.items()
                if key not in ("training_config", "observation_contract")}
    arrays = actor_arrays(conf, state)
    actor_config = {"activation": str(config.experiment.activation),
                    "hidden_layers": list(config.experiment.hidden_layers),
                    "layer_norm": config.experiment.get("layer_norm", False),
                    "residual_connections": bool(config.experiment.get("residual_connections", False)),
                    "observation_dim": (arrays["gru_weight_ih"].shape[0] if "gru_weight_ih" in arrays
                                        else len(arrays["mean"])),
                    "action_dim": arrays[f"bias_{len(config.experiment.hidden_layers)}"].size,
                    "actor_indices": np.asarray(conf.network.actor_obs_ind).tolist()}
    if "gru_weight_ih" in arrays:
        actor_config.update({"recurrent": True, "recurrent_hidden_dim": conf.network.recurrent_hidden_dim})
    serialized = algorithm.serialize(conf, state)
    serialized["agent_conf"]["network"] = _module_config(conf.network)
    if hasattr(conf, "discriminator"):
        serialized["agent_conf"]["discriminator"] = _module_config(conf.discriminator)
    data = {"format": FORMAT, "algorithm": str(config.algorithm), "config": recipe,
            "observation_contract": contract,
            "metadata": _tensor_tree({**metadata, "checkpoint": str(output / f"{name}.pt")}),
            "actor_config": actor_config, "actor_state_dict": _actor_state_dict(arrays),
            "agent": _tensor_tree(serialized)}
    with tempfile.TemporaryDirectory(prefix=f".{name}-", dir=output) as staging:
        staging = Path(staging)
        torch.save(data, staging / f"{name}.pt")
        if name == "latest" and recipe["environment"].get("reference", {}).get("recorded_commands", False):
            return (staging / f"{name}.pt").replace(output / f"{name}.pt")
        write_onnx(staging / f"{name}.onnx", arrays, actor_config["activation"], recipe, contract,
                   actor_config["actor_indices"])
        OmegaConf.save(config, staging / f"{name}_config.yaml")
        suffixes = [".onnx", "_config.yaml", ".pt"]
        if walking_reference is not None:
            from .torch_policy import SensorActor
            from .walking_export import write_controller_onnx

            actor = SensorActor(**actor_config)
            actor.load_state_dict(data["actor_state_dict"])
            write_controller_onnx(staging / f"{name}_controller.onnx", actor, contract, walking_reference)
            suffixes.insert(0, "_controller.onnx")
        for suffix in suffixes:
            (staging / f"{name}{suffix}").replace(output / f"{name}{suffix}")
    return output / f"{name}.pt"


def save_command_best(output, data, stage, rank, promote):
    import torch

    name = f"best_{stage}"
    data["metadata"].update(randomization_stage=stage, gait_rank=rank, checkpoint=str(output / f"{name}.pt"))
    train_state = data["agent"]["agent_state"]["train_state"]
    actor = data["actor_config"]
    arrays = _dense_actor_arrays(train_state["params"], train_state["run_stats"],
                                 actor["actor_indices"], len(actor["hidden_layers"]))
    with tempfile.TemporaryDirectory(dir=output) as staging:
        temporary = Path(staging)
        torch.save(data, temporary / "model.pt")
        write_onnx(temporary / "model.onnx", arrays, actor["activation"], data["config"],
                   data["observation_contract"], actor["actor_indices"])
        for suffix in ("onnx", "pt"):
            path = (temporary / f"model.{suffix}").replace(output / f"{name}.{suffix}")
            if promote:
                link = temporary / f"best.{suffix}"
                link.hardlink_to(path)
                link.replace(output / link.name)


def mean_episode_return(metrics):
    values = np.asarray(metrics.mean_episode_return)
    counts = np.asarray(metrics.completed_episodes)
    valid = np.isfinite(values) & (counts > 0)
    return float(np.average(values[valid], weights=counts[valid])) if valid.any() else None
