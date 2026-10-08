"""Verify the actual encoded files used by video previews."""
import json
import subprocess

import cv2
import numpy as np
import pytest

from loco_mujoco.core.visuals.video_recorder import VideoRecorder
from loco_mujoco.core.visuals.mp4 import MP4Writer


@pytest.mark.parametrize("compress", [True, False])
def test_recording_is_h264_even_without_compression(tmp_path, compress):
    recorder = VideoRecorder(tmp_path, tag="videos", fps=24, compress=compress)
    frame = np.zeros((33, 65, 3), dtype=np.uint8)
    frame[:, :, 0] = 240
    for _ in range(3):
        recorder(frame)
    path = recorder.stop()
    assert recorder.stop() == path
    probe = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-show_streams", "-of", "json", path,
    ]))["streams"][0]
    assert probe["codec_name"] == "h264"
    assert probe["pix_fmt"] == "yuv420p"
    assert probe["r_frame_rate"] == "24/1"
    assert int(probe["nb_frames"]) == 3
    assert (probe["width"], probe["height"]) == (66, 34)
    data = open(path, "rb").read()
    assert data.index(b"moov") < data.index(b"mdat")
    capture = cv2.VideoCapture(path)
    try:
        ok, decoded = capture.read()
        assert ok
        assert decoded[:33, :65, 2].mean() > 220
        assert decoded[:33, :65, :2].mean() < 20
    finally:
        capture.release()
    recorder(frame)
    assert recorder.stop().endswith("recording-1.mp4")


def test_missing_ffmpeg_reports_recording_failure(tmp_path, monkeypatch):
    monkeypatch.setattr("loco_mujoco.core.visuals.mp4.shutil.which", lambda _: None)
    with pytest.raises(RuntimeError, match="install ffmpeg"):
        MP4Writer(tmp_path / "missing.mp4", 30, 64, 32)
