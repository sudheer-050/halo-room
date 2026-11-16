"""Live stem separation (vocals / drums / bass / other) with Meta's HTDemucs on the GPU.

The PC's audio is cut into overlapping chunks, separated by a worker process, and stitched back together with a
cross-fade. Separation needs a few seconds of context, so the output is delayed by about CHUNK seconds."""
from __future__ import annotations

import os
import struct
import subprocess
import threading

import numpy as np
from scipy import signal

STEMS = ["drums", "bass", "other", "vocals"]            # the order htdemucs returns
# (chunk seconds, hop seconds, safety margin seconds): shorter = less delay, rougher separation
MODES = {"fast": (1.0, 0.6, 0.35), "balanced": (1.8, 1.2, 0.3), "best": (3.0, 2.0, 0.8)}
WORK_RATE = 44100
_HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(_HERE)
DEFAULT_PYTHON = os.path.join(os.path.dirname(ROOT), "bark-tts", "venv", "Scripts", "python.exe")


def find_python() -> str | None:
    """A Python that has PyTorch with CUDA (override with the HALO_STEMS_PYTHON environment variable)."""
    for p in (os.environ.get("HALO_STEMS_PYTHON"), DEFAULT_PYTHON):
        if p and os.path.exists(p):
            return p
    return None


class StemSeparator:
    def __init__(self, rate: int, python: str | None = None, mode: str = "fast"):
        self.rate = rate
        self.mode = mode if mode in MODES else "fast"
        chunk, hop, self.margin = MODES[self.mode]
        self.L = int(chunk * rate)
        self.H = int(hop * rate)
        self.ov = self.L - self.H
        fade = np.sin(0.5 * np.pi * np.linspace(0, 1, self.ov, endpoint=False)) ** 2
        self.fade_in = fade.astype(np.float32)
        self.fade_out = (1.0 - fade).astype(np.float32)
        self.gains = np.ones(4, dtype=np.float32)
        self.ready = False
        self.gpu = False
        self.error = ""
        self.running = True
        self.underruns = 0
        self._in = np.zeros((2, 0), dtype=np.float32)         # input not yet sent
        self._in_pos = 0                                      # absolute index of _in[:, 0]
        self._out = np.zeros((4, 2, 0), dtype=np.float32)     # separated audio waiting to be played
        self._out_pos = 0                                     # absolute index of _out[:, :, 0]
        self._rp = 0                                          # absolute read position
        self._k = 0                                           # chunks finished
        self._total = 0                                       # input samples received so far
        self._playing = False
        self._cv = threading.Condition()
        self._python = python or find_python()
        self._proc: subprocess.Popen | None = None
        threading.Thread(target=self._run, daemon=True).start()

    # ------------------------------------------------------------------ worker plumbing
    def _spawn(self) -> None:
        if not self._python:
            raise RuntimeError("No Python with PyTorch + CUDA found (set HALO_STEMS_PYTHON)")
        env = dict(os.environ)
        env["PYTHONPATH"] = os.path.join(ROOT, "stems_lib")
        env["PYTHONIOENCODING"] = "utf-8"
        self._proc = subprocess.Popen([self._python, os.path.join(_HERE, "stem_worker.py")], stdin=subprocess.PIPE,
                                      stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env,
                                      creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        head = self._read(9)
        if head[:5] != b"READY":
            raise RuntimeError("The separation worker did not start")
        self.gpu = bool(struct.unpack("<i", head[5:9])[0])

    def _read(self, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            part = self._proc.stdout.read(n - len(buf))
            if not part:
                raise RuntimeError("The separation worker stopped")
            buf += part
        return bytes(buf)

    def _separate(self, chunk: np.ndarray) -> np.ndarray:
        """chunk (2, L) at the engine rate -> stems (4, 2, L) at the engine rate."""
        x = signal.resample_poly(chunk, WORK_RATE, self.rate, axis=1).astype(np.float32)
        x = np.ascontiguousarray(x)
        self._proc.stdin.write(struct.pack("<i", x.shape[1]) + x.tobytes())
        self._proc.stdin.flush()
        n = struct.unpack("<i", self._read(4))[0]
        y = np.frombuffer(self._read(4 * 2 * n * 4), dtype=np.float32).reshape(4, 2, n)
        y = signal.resample_poly(y, self.rate, WORK_RATE, axis=2).astype(np.float32)
        if y.shape[2] < chunk.shape[1]:
            y = np.pad(y, ((0, 0), (0, 0), (0, chunk.shape[1] - y.shape[2])))
        return y[:, :, : chunk.shape[1]]

    def _run(self) -> None:
        try:
            self._spawn()
        except Exception as e:  # noqa: BLE001
            self.error = str(e)
            self.running = False
            return
        self.ready = True
        while self.running:
            with self._cv:
                while self.running and self._in.shape[1] < self.L:
                    self._cv.wait(0.2)
                if not self.running:
                    break
                chunk = self._in[:, : self.L].copy()
                start = self._in_pos
                self._in = self._in[:, self.H:]
                self._in_pos += self.H
            try:
                y = self._separate(chunk)
            except Exception as e:  # noqa: BLE001
                self.error = str(e)
                self.running = False
                break
            w = np.ones(self.L, dtype=np.float32)
            if start > 0:
                w[: self.ov] = self.fade_in
            w[self.H:] = self.fade_out                         # the next chunk takes over from here
            y = y * w[None, None, :]
            with self._cv:
                end = start + self.L
                need = end - self._out_pos
                if self._out.shape[2] < need:
                    pad = np.zeros((4, 2, need - self._out.shape[2]), np.float32)
                    self._out = np.concatenate([self._out, pad], axis=2)
                off = start - self._out_pos
                self._out[:, :, off: off + self.L] += y
                self._k += 1

    # ------------------------------------------------------------------ audio path
    def process(self, x: np.ndarray) -> np.ndarray:
        """x (channels, n) -> (channels, n): the separated, re-mixed audio, about CHUNK seconds late
        (silence until the first chunk is done)."""
        n = x.shape[1]
        out = np.zeros((x.shape[0], n), dtype=np.float32)
        with self._cv:
            self._in = np.concatenate([self._in, x[:2].astype(np.float32)], axis=1)
            self._total += n
            self._cv.notify()
            if not self._playing:                              # start with a safety margin so a slow chunk never starves playback
                if self._k == 0 or self._total < self.L + int(self.margin * self.rate):
                    return out
                self._playing = True
            final = self._k * self.H                           # everything before this point will not change any more
            take = max(0, min(n, final - self._rp))
            if take < n:
                self.underruns += 1
            if take > 0:
                a = self._rp - self._out_pos
                seg = self._out[:, :, a: a + take]
                out[:2, :take] = np.tensordot(self.gains, seg, axes=(0, 0))
                self._rp += take
                drop = self._rp - self._out_pos - self.rate        # keep one second behind the read point
                if drop > 0:
                    self._out = self._out[:, :, drop:]
                    self._out_pos += drop
        return out

    def set_gains(self, d: dict) -> None:
        self.gains = np.array([max(0.0, min(2.0, float(d.get(s, 1.0)))) for s in STEMS], dtype=np.float32)

    def stop(self) -> None:
        self.running = False
        with self._cv:
            self._cv.notify_all()
        p = self._proc
        if p is not None:
            try:
                p.stdin.close()
            except Exception:  # noqa: BLE001
                pass
            try:
                p.terminate()
            except Exception:  # noqa: BLE001
                pass

    @property
    def delay_ms(self) -> float:
        return (self.L / self.rate + self.margin) * 1000.0 + 60.0

    def status(self) -> dict:
        return {"ready": self.ready, "gpu": self.gpu, "error": self.error, "delay_ms": round(self.delay_ms),
                "underruns": self.underruns}
