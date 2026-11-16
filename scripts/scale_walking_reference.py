"""Generate time-scaled walking archives from the 1.0 m/s reference."""
from pathlib import Path

import numpy as np


def main():
    root = Path(__file__).resolve().parents[1] / "robot" / "reference_data"
    with np.load(root / "walk_1p0mps_40hz.npz", allow_pickle=True) as source:
        original = {name: source[name] for name in source.files}
    output = root / "speed_scaled"
    output.mkdir(exist_ok=True)
    for tenth in range(6, 15):
        speed = tenth / 10
        motion = dict(original)
        # Keeping poses and changing their timestamps preserves stride length.
        # Every recorded velocity must follow the same time derivative.
        motion["frequency"] = original["frequency"] * speed
        motion["qvel"] = original["qvel"] * speed
        motion["cvel"] = original["cvel"] * speed
        motion["speed_m_s"] = np.asarray(speed)
        path = output / f"walk_{tenth // 10}p{tenth % 10}mps.npz"
        np.savez_compressed(path, **motion)
        duration = (len(motion["qpos"]) - 1) / float(motion["frequency"])
        print(f"{path.name}: {speed:.1f} m/s, {duration:.6f} s")


if __name__ == "__main__":
    main()
