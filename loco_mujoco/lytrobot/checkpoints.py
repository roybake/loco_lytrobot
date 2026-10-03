"""Resolve a saved agent from a checkpoint file or a training output folder."""
import json
from pathlib import Path


def resolve_checkpoint(location):
    path = Path(location).expanduser().resolve()
    if path.is_dir():
        progress = path / "progress.json"
        if progress.is_file():
            recorded = Path(json.loads(progress.read_text())["checkpoint"])
            for candidate in (path / recorded.parent.name / recorded.name, path / recorded.name, recorded):
                if candidate.is_file() and candidate.suffix == ".pkl":
                    return candidate.resolve()
        candidates = sorted(path.glob("step_*/*Jax_saved.pkl")) + sorted(path.glob("*Jax_saved.pkl"))
        if not candidates:
            raise FileNotFoundError(f"No AMP/PPO checkpoint in {path}")
        path = candidates[-1]
    if not path.is_file() or path.suffix != ".pkl":
        raise FileNotFoundError(f"Not a saved agent: {path}")
    return path
