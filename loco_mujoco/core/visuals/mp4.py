"""Stream RGB frames into browser-compatible H.264 MP4 files."""
import shutil
import subprocess
import tempfile
from pathlib import Path


class MP4Writer:
    def __init__(self, path, fps, width, height, compress=True):
        if fps <= 0 or width < 2 or height < 2:
            raise ValueError("Video FPS and dimensions must be positive")
        executable = shutil.which("ffmpeg")
        if executable is None:
            raise RuntimeError("Recording requires FFmpeg with libx264; install ffmpeg first")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.shape = (height, width, 3)
        self._errors = tempfile.TemporaryFile()
        try:
            self._process = subprocess.Popen(
                [executable, "-hide_banner", "-loglevel", "error", "-y",
                 "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
                 "-r", str(fps), "-i", "pipe:0", "-an", "-c:v", "libx264",
                 "-preset", "fast", "-crf", "23" if compress else "18",
                 "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-pix_fmt", "yuv420p",
                 "-movflags", "+faststart", str(path)],
                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=self._errors,
            )
        except Exception:
            self._errors.close()
            raise
        self._closed = False

    def write(self, frame):
        if self._closed:
            raise RuntimeError("Video writer is closed")
        if frame.shape != self.shape or frame.dtype.name != "uint8":
            raise ValueError(f"Expected uint8 RGB frame with shape {self.shape}")
        try:
            self._process.stdin.write(frame.tobytes())
        except BrokenPipeError:
            self.release()
            raise RuntimeError("FFmpeg stopped accepting video frames")

    def release(self):
        if self._closed:
            return
        self._closed = True
        try:
            try:
                self._process.stdin.close()
            except BrokenPipeError:
                pass
            code = self._process.wait()
            if code:
                self._errors.seek(0)
                message = self._errors.read().decode(errors="replace")
                raise RuntimeError(f"H.264 video encoding failed: {message.strip()}")
        finally:
            self._errors.close()
