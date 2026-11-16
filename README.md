# Halo Room
Multi-speaker spatial audio for Windows. Captures system audio (WASAPI loopback) and renders it across
Bluetooth speakers / Echo / Nest dots placed around your room, time-aligned and level-matched.

Run `run.bat`, pair speakers in Windows first, then assign each to a spot on the room map, Start, and Auto-calibrate.
Set a muted/unused Windows default output so the app doesn't capture its own speakers.
Not real Dolby Atmos (Windows exposes no object audio): it's a spatial upmix + alignment + bass management.

## Stem separation (optional)

The Stems row in the Sound card splits music into vocals, drums, bass and other with Meta's HTDemucs on the GPU.
It runs as a separate worker process and needs a Python that has PyTorch with CUDA:

1. Set `HALO_STEMS_PYTHON` to that Python (default: `..\bark-tts\venv\Scripts\python.exe`).
2. Install the separator next to the app (does not touch that Python's own packages):

   `<that python> -m pip install --target stems_lib --no-deps demucs dora-search einops julius lameenc openunmix pyyaml tqdm`

The model weights download automatically on first use. Speed setting trades delay (about 1.4 s to 3.9 s) for quality.
