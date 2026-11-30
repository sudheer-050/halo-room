# Halo Room
Multi-speaker spatial audio for Windows. Captures system audio (WASAPI loopback) and renders it across
Bluetooth speakers / Echo / Nest dots placed around your room, time-aligned and level-matched.

## Install

Download `Halo-Room-Setup-<version>.exe` from [Releases](https://github.com/sudheer-050/halo-room/releases) and run it
(per-user install, no admin rights). Halo Room opens in its own window; closing the window keeps the sound playing and
leaves it in the tray (bottom right). Quit from the tray stops it and puts Windows' sound settings back.
Settings and calibration live in `%LOCALAPPDATA%\Halo Room`. The installer is unsigned, so SmartScreen may ask once.

## Video sync (on by default)

The slowest speaker becomes Windows' own output, so YouTube, Netflix, VLC and every other player are told its delay and
keep the picture in sync. Halo Room listens to that output and delays the faster speakers to land with it (measured with
the laptop microphone on Start). With one speaker, Windows simply plays to it directly. Turn video sync off for the
spatial modes (stereo / 3D stage / 360), where the sound runs behind the picture.

## Run from source

`run.bat` (Python 3.12 venv). Build the installer with `powershell -ExecutionPolicy Bypass -File packaginguild.ps1`
(needs PyInstaller in the venv and Inno Setup 6).

Not real Dolby Atmos (Windows exposes no object audio): it's a spatial upmix + alignment + bass management.

## Stem separation (optional)

The Stems row in the Sound card splits music into vocals, drums, bass and other with Meta's HTDemucs on the GPU.
It runs as a separate worker process and needs a Python that has PyTorch with CUDA:

1. Set `HALO_STEMS_PYTHON` to that Python (default: `..\bark-tts\venv\Scripts\python.exe`).
2. Install the separator next to the app (does not touch that Python's own packages):

   `<that python> -m pip install --target stems_lib --no-deps demucs dora-search einops julius lameenc openunmix pyyaml tqdm`

The model weights download automatically on first use. Speed setting trades delay (about 1.4 s to 3.9 s) for quality.
