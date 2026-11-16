"""GPU worker: reads stereo chunks (44.1 kHz float32) on stdin, writes the four separated stems on stdout.
Run with a Python that has PyTorch + CUDA; the demucs package is found through PYTHONPATH (stems_lib)."""
import os
import struct
import sys

out = os.fdopen(os.dup(sys.stdout.fileno()), "wb")      # keep the real stdout for data ...
os.dup2(sys.stderr.fileno(), sys.stdout.fileno())        # ... and send stray prints to stderr
inp = sys.stdin.buffer

import numpy as np  # noqa: E402
import torch  # noqa: E402
from demucs.apply import apply_model  # noqa: E402
from demucs.pretrained import get_model  # noqa: E402

dev = "cuda" if torch.cuda.is_available() else "cpu"
model = get_model("htdemucs").to(dev).eval()
with torch.no_grad():                                  # the first call compiles GPU kernels: do it before saying READY
    for _n in (132300, 132300):
        apply_model(model, torch.zeros(1, 2, _n, device=dev), split=False, shifts=0, overlap=0.0, progress=False)
out.write(b"READY" + struct.pack("<i", 1 if dev == "cuda" else 0))
out.flush()


def read_exact(n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        part = inp.read(n - len(buf))
        if not part:
            raise EOFError
        buf += part
    return bytes(buf)


while True:
    try:
        frames = struct.unpack("<i", read_exact(4))[0]
        x = np.frombuffer(read_exact(frames * 2 * 4), dtype=np.float32).reshape(2, frames)
    except EOFError:
        break
    t = torch.from_numpy(x.copy())[None].to(dev)
    with torch.no_grad():
        y = apply_model(model, t, split=False, shifts=0, overlap=0.0, progress=False)[0]   # (4, 2, frames)
    out.write(struct.pack("<i", frames) + y.cpu().numpy().astype(np.float32).tobytes())
    out.flush()
