"""Audio I/O: capture system audio (WASAPI loopback) and play it out over many devices in sync."""
from __future__ import annotations

import queue
import threading
import os
import time

import numpy as np
import pyaudiowpatch as pa
from scipy import signal

from .dsp import Renderer, compute_delays_ms, compute_totals, enabled_speakers

import warnings

warnings.filterwarnings("ignore", module="pycaw")

# PortAudio initialisation and the Windows COM device enumeration are not thread-safe. Two threads doing them at the
# same time (device list polling vs. an engine restart) crashed the whole app, so every such call takes this lock.
_AUDIO_LOCK = threading.RLock()

BLOCK = 480            # frames requested from the capture device (10 ms @ 48 kHz)
BASE_MS = 90.0         # jitter cushion in every speaker buffer (on top of its alignment delay)
OUT_BUFFER = 512


# ----------------------------------------------------------------------------- devices
def _pa_wasapi(p: "pa.PyAudio") -> int:
    return p.get_host_api_info_by_type(pa.paWASAPI)["index"]


ENUM_KEY = "{A45C254E-DF1C-4EFD-8020-67D146A850E0} 24"      # PKEY_Device_EnumeratorName
FORM_KEY = "{1DA5D803-D492-4EDD-8C23-E0C0FFEE7F0E} 0"       # PKEY_AudioEndpoint_FormFactor


def _coinit() -> None:
    """Initialise COM on this thread. A thread that is already initialised in the other mode can use COM as it is
    (the desktop app sets the modes up front), so that refusal is not an error."""
    import comtypes
    try:
        comtypes.CoInitialize()
    except OSError:
        pass


def _endpoint_info() -> dict:
    """Friendly name -> (enumerator, form factor): tells Bluetooth / USB / HDMI / optical / built-in apart."""
    info: dict = {}
    try:
        _coinit()
        from pycaw.pycaw import AudioUtilities
        for d in AudioUtilities.GetAllDevices():
            pr = d.properties or {}
            active = "Active" in str(d.state)
            if d.FriendlyName not in info or active:
                info[d.FriendlyName] = (pr.get(ENUM_KEY), pr.get(FORM_KEY))
    except Exception:  # noqa: BLE001
        pass
    return info


def _kind(name: str, enum, form) -> str:
    low = name.lower()
    if form in (7, 8) or any(w in low for w in ("s/pdif", "spdif", "optical", "toslink")):
        return "Optical / S/PDIF"
    if form == 9 or enum == "HDAUDIO" or any(w in low for w in ("hdmi", "displayport", "nvidia", "amd high")):
        return "HDMI / DisplayPort"
    if enum == "BTHENUM":
        return "Bluetooth"
    if enum == "BTHHFENUM" or "hands-free" in low:
        return "Bluetooth (call mode)"
    if enum == "USB" or "usb" in low:
        return "USB"
    return "Built-in / analog"


_DEV_CACHE: dict = {"t": 0.0, "v": None}


def list_devices(max_age: float = 2.0) -> dict:
    """Every output Windows currently has *present*: unplugged / powered-off devices are not listed."""
    with _AUDIO_LOCK:
        if _DEV_CACHE["v"] is not None and time.time() - _DEV_CACHE["t"] < max_age:
            return _DEV_CACHE["v"]
        v = _list_devices_uncached()
        _DEV_CACHE.update(t=time.time(), v=v)
        return v


def _list_devices_uncached() -> dict:
    p = pa.PyAudio()
    try:
        wi = _pa_wasapi(p)
        info = _endpoint_info()
        outs, ins = [], []
        default_out = p.get_device_info_by_index(p.get_host_api_info_by_index(wi)["defaultOutputDevice"])["name"]
        for d in p.get_device_info_generator():
            if d["hostApi"] != wi or d.get("isLoopbackDevice"):
                continue
            if d["maxOutputChannels"] > 0:
                enum, form = info.get(d["name"], (None, None))
                kind = _kind(d["name"], enum, form)
                outs.append({"name": d["name"], "rate": int(d["defaultSampleRate"]), "kind": kind,
                             "hands_free": kind == "Bluetooth (call mode)",
                             "default": d["name"] == default_out})
            if d["maxInputChannels"] > 0:
                ins.append({"name": d["name"]})
        return {"outputs": outs, "inputs": ins, "default_output": default_out}
    finally:
        p.terminate()


def _find(p: "pa.PyAudio", name: str, *, output: bool, loopback: bool = False) -> dict | None:
    wi = _pa_wasapi(p)
    for d in p.get_device_info_generator():
        if d["hostApi"] != wi or bool(d.get("isLoopbackDevice")) != loopback:
            continue
        if loopback:
            base = d["name"].replace(" [Loopback]", "")
            if base == name:
                return d
        elif d["name"] == name and d["maxOutputChannels" if output else "maxInputChannels"] > 0:
            return d
    return None


def _norm(name: str) -> str:
    return name.replace(" [Loopback]", "").strip().lower()


# ----------------------------------------------------------------------------- one speaker
class Out:
    """One physical speaker: a ring buffer + its own output stream with drift correction."""

    def __init__(self, spk_id: str, dev: dict, engine_rate: int, base_ms: float = None):
        self.id = spk_id
        self.dev = dev
        self.src_rate = engine_rate
        self.dev_rate = int(dev["defaultSampleRate"])
        self.cap = engine_rate * 14
        self.buf = np.zeros(self.cap, dtype=np.float32)
        self.w = 0
        self.r = 0.0
        self.primed = False
        self.base_ms = BASE_MS if base_ms is None else base_ms
        self.target = int(self.base_ms / 1000 * engine_rate)
        self.underruns = 0
        self.peak = 0.0
        self.state = "ok"
        self.inject: np.ndarray | None = None
        self.inject_pos = 0
        self.stream = None
        self.channels = 2

    def target_ms(self) -> float:
        return self.target / self.src_rate * 1000.0

    def set_target_ms(self, ms: float) -> None:
        new = int((self.base_ms + ms) / 1000 * self.src_rate)
        if abs(new - self.target) > 0.02 * self.src_rate and self.primed:
            self.r = self.w - new  # big change: jump instead of slowly resampling
        self.target = new

    def write(self, y: np.ndarray) -> None:
        n = len(y)
        idx = (self.w + np.arange(n)) % self.cap
        self.buf[idx] = y
        self.w += n

    def fill_ms(self) -> float:
        return max(0.0, (self.w - self.r) / self.src_rate * 1000.0)

    def callback(self, in_data, frames, time_info, status):  # PortAudio thread
        out = np.zeros((frames, self.channels), dtype=np.float32)
        fill = self.w - self.r
        if fill > self.cap * 0.9:  # writer ran away: resync
            self.r = self.w - self.target
            fill = self.target
        if not self.primed:
            if fill >= self.target:
                self.primed = True
            else:
                return out.tobytes(), pa.paContinue
        base = self.src_rate / self.dev_rate
        corr = float(np.clip((fill - self.target) / (self.src_rate * 4.0), -0.004, 0.004))
        step = base * (1.0 + corr)
        if fill < frames * step + 2:  # underrun -> silence, re-prime on resume
            self.primed = False
            self.underruns += 1
            return out.tobytes(), pa.paContinue
        pos = self.r + np.arange(frames) * step
        i0 = np.floor(pos).astype(np.int64)
        fr = (pos - i0).astype(np.float32)
        y = self.buf[i0 % self.cap] * (1 - fr) + self.buf[(i0 + 1) % self.cap] * fr
        self.r = float(pos[-1] + step)
        self.peak = max(self.peak, float(np.abs(y).max()))
        out[:] = y[:, None]
        return out.tobytes(), pa.paContinue


# ----------------------------------------------------------------------------- engine
class Engine:
    def __init__(self) -> None:
        self.p: pa.PyAudio | None = None
        self.cfg: dict | None = None
        self.running = False
        self.outs: dict[str, Out] = {}
        self.renderer = Renderer()
        self.rate = 48000
        self.n_in = 2
        self.cap_stream = None
        self.cap_name = ""
        self.q: queue.Queue = queue.Queue(maxsize=64)
        self.thread: threading.Thread | None = None
        self.in_peak = 0.0
        self.muted = False
        self.warnings: list[str] = []
        self.skipped: set[str] = set()   # devices the engine deliberately did not open
        self.base_ms = BASE_MS
        self.room_latency_ms = 0.0
        self.lead_id: str | None = None  # video-sync mode: the speaker Windows plays to directly (we listen to it)
        self.only: str | None = None     # calibration: let only this speaker sound ("" = none of ours)
        self.boost = 1.0                 # calibration: undo the master volume so the test tweet is heard
        self.live = None                 # LiveBalancer, set by the server
        self.stems = None                # StemSeparator while stem separation is on
        self.lock = threading.RLock()

    # ------------------------------------------------------------------ lifecycle
    def start(self, cfg: dict) -> None:
        if self.running:
            self.stop()
        with self.lock:
            self.cfg = cfg
            self.base_ms = 40.0 if cfg.get("low_latency") else BASE_MS
            self.warnings = []
            self.skipped = set()
            self.lead_id = None
            self.only = None
            with _AUDIO_LOCK:
                self.p = pa.PyAudio()
            _DEV_CACHE["v"] = None
            p = self.p
            wi = _pa_wasapi(p)
            # --- capture device (whatever Windows plays by default, unless overridden)
            want = cfg.get("capture_device")
            if want:
                cap = _find(p, want, output=True, loopback=True)
            else:
                cap = p.get_default_wasapi_loopback()
            if cap is None:
                raise RuntimeError(f"Capture device not found: {want}")
            self.cap_name = cap["name"]
            self.rate = int(cap["defaultSampleRate"])
            self.n_in = int(cap["maxInputChannels"])

            # --- one output per enabled speaker
            self.outs = {}
            for s in enabled_speakers(cfg):
                if not s.get("device"):
                    self.warnings.append(f"{s['name']}: no device chosen")
                    continue
                self.skipped.add(_norm(s["device"])) if _norm(s["device"]) == _norm(self.cap_name) else None
                if _norm(s["device"]) == _norm(self.cap_name) and cfg.get("video_sync", True):
                    self.lead_id = s["id"]          # Windows plays to it directly; the others follow it
                    continue
                if _norm(s["device"]) == _norm(self.cap_name):
                    self.warnings.append(
                        f"{s['name']} is skipped: Windows is currently sending all sound to it, and Halo Room "
                        "listens to that output. Fix: Windows Settings > System > Sound > Output > choose "
                        "'Speakers (Realtek(R) Audio)' (your laptop speakers, then mute them), then press Start again."
                    )
                    continue
                dev = _find(p, s["device"], output=True)
                if dev is None:
                    self.skipped.add(_norm(s["device"]))
                    self.warnings.append(f"{s['name']}: device '{s['device']}' not found (powered off?)")
                    continue
                o = Out(s["id"], dev, self.rate, self.base_ms)
                try:
                    o.stream = p.open(
                        format=pa.paFloat32, channels=o.channels, rate=o.dev_rate, output=True,
                        output_device_index=dev["index"], frames_per_buffer=OUT_BUFFER,
                        stream_callback=o.callback,
                    )
                except Exception as e:  # noqa: BLE001
                    self.skipped.add(_norm(s["device"]))
                    self.warnings.append(f"{s['name']}: cannot open '{s['device']}': {e}")
                    continue
                self.outs[s["id"]] = o

            self._reconfigure()
            self.q = queue.Queue(maxsize=64)
            self.running = True
            self.thread = threading.Thread(target=self._loop, name="halo-render", daemon=True)
            self.thread.start()
            self.cap_stream = p.open(
                format=pa.paFloat32, channels=self.n_in, rate=self.rate, input=True,
                input_device_index=cap["index"], frames_per_buffer=BLOCK,
                stream_callback=self._capture_cb,
            )
            if cfg.get("live_balance") and self.live is not None:
                try:
                    self.live.start(cfg.get("mic_device", ""))
                except Exception as e:  # noqa: BLE001
                    self.warnings.append(f"Live balance could not start the microphone: {e}")

    def stop(self) -> None:
        self.running = False
        self._set_stems(False)
        if self.live is not None:
            self.live.stop()
        th = self.thread
        if th and th is not threading.current_thread():
            th.join(timeout=1.0)  # must happen without holding the lock the render loop needs
        with self.lock:
            for st in [self.cap_stream] + [o.stream for o in self.outs.values()]:
                try:
                    if st is not None:
                        st.stop_stream()
                        st.close()
                except Exception:  # noqa: BLE001
                    pass
            self.cap_stream = None
            self.outs = {}
            self.thread = None
            if self.p:
                with _AUDIO_LOCK:
                    self.p.terminate()
                self.p = None
                _DEV_CACHE["v"] = None

    def update(self, cfg: dict) -> None:
        with self.lock:
            self.cfg = cfg
            if self.running:
                self._reconfigure()

    def _reconfigure(self) -> None:
        cfg = self.cfg
        self.base_ms = 40.0 if cfg.get("low_latency") else BASE_MS
        active = [s for s in enabled_speakers(cfg) if s["id"] in self.outs]
        lead = next((s for s in cfg["speakers"] if s["id"] == self.lead_id), None)
        if lead is not None:
            # video sync: each follower waits exactly as long as measured so it lands with the lead speaker
            lc = cfg.get("lead_cal") or {}
            same = lc.get("lead") == lead.get("device")
            delays = [float((lc.get("delays") or {}).get(s["id"], 0.0)) if same else 0.0 for s in active]
            # players are told the lead's delay by Windows and compensate: nothing is left behind the picture
            self.room_latency_ms = 0.0
            rcfg = dict(cfg, mode="mono", stage=0.0, orbit_dps=0.0)   # followers play the same full mix as the lead
        else:
            delays = compute_delays_ms(cfg, active)
            # how far the sound is behind the picture: the slowest speaker + our safety buffer + capture block
            self.room_latency_ms = (max(compute_totals(cfg, active)) + self.base_ms + 10.0) if active else 0.0
            rcfg = cfg
        for s, d in zip(active, delays):
            o = self.outs[s["id"]]
            if hasattr(o, "base_ms"):
                o.base_ms = self.base_ms
            o.set_target_ms(d)
        self.renderer.configure(rcfg, active, self.rate, self.n_in)
        self._set_stems(bool(cfg.get("stems_on")) and self.n_in >= 2, cfg.get("stem_latency", "fast"))
        if self.stems is not None:
            self.stems.set_gains(cfg.get("stem_gains", {}))
            self.room_latency_ms += self.stems.delay_ms

    def _set_stems(self, on: bool, mode: str = "fast") -> None:
        if on and self.stems is not None and self.stems.mode != mode:   # speed setting changed: start a new separator
            st, self.stems = self.stems, None
            st.stop()
        if on and self.stems is None:
            from .stems import StemSeparator
            self.stems = StemSeparator(self.rate, mode=mode)
        elif not on and self.stems is not None:
            st, self.stems = self.stems, None
            st.stop()

    # ------------------------------------------------------------------ realtime path
    def _capture_cb(self, in_data, frames, time_info, status):
        x = np.frombuffer(in_data, dtype=np.float32).reshape(-1, self.n_in).T.copy()
        try:
            self.q.put_nowait(x)
        except queue.Full:
            try:
                self.q.get_nowait()
            except queue.Empty:
                pass
        return None, pa.paContinue

    def _loop(self) -> None:
        """Render blocks. WASAPI loopback goes silent when nothing plays, so when no data
        arrives we synthesise silence at wall-clock pace to keep every speaker's buffer alive."""
        t_last = time.perf_counter()
        while self.running:
            try:
                x = self.q.get(timeout=0.008)
            except queue.Empty:
                now = time.perf_counter()
                n = int((now - t_last) * self.rate)
                if n < BLOCK // 2:
                    continue
                n = min(n, self.rate // 2)
                x = np.zeros((self.n_in, n), dtype=np.float32)
            self.in_peak = max(self.in_peak * 0.9, float(np.abs(x).max()))
            st = self.stems
            if st is not None:
                if st.error:
                    self.warnings = [w for w in self.warnings if not w.startswith("Stem separation")]
                    self.warnings.append(f"Stem separation stopped: {st.error}")
                    self.cfg["stems_on"] = False
                    self.stems = None
                    st.stop()
                else:
                    x = st.process(x)
            t_last += x.shape[1] / self.rate
            now = time.perf_counter()
            t_last = min(max(t_last, now - 0.5), now + 0.1)
            try:
                with self.lock:
                    ids = self.renderer.spk_ids
                    Y = self.renderer.process(np.zeros_like(x) if self.muted else x)
                    for i, sid in enumerate(ids):
                        o = self.outs.get(sid)
                        if o is None:
                            continue
                        y = Y[i]
                        if self.only is not None:
                            y = y * self.boost if sid == self.only else np.zeros_like(y)
                        if o.inject is not None:
                            seg = o.inject[o.inject_pos:o.inject_pos + len(y)] * getattr(o, "inject_gain", 1.0)
                            y = y.copy()
                            y[: len(seg)] += seg
                            o.inject_pos += len(seg)
                            if o.inject_pos >= len(o.inject):
                                o.inject = None
                        if self.live is not None and self.live.running:
                            y = self.live.mix_probe(sid, y, self.rate)
                        o.write(y)
            except Exception as e:  # noqa: BLE001  keep the audio thread alive
                self.warnings = [f"render error: {e}"]

    # ------------------------------------------------------------------ status / tests
    def status(self) -> dict:
        spk = {}
        for sid, o in self.outs.items():
            spk[sid] = {"peak": round(o.peak, 3), "fill_ms": round(o.fill_ms()), "underruns": o.underruns,
                        "state": "ok" if o.primed else "buffering"}
            o.peak = 0.0
        return {"running": self.running, "capture": self.cap_name, "channels": self.n_in, "rate": self.rate,
                "in_peak": round(self.in_peak, 3), "speakers": spk, "warnings": self.warnings,
                "live": self.live.status if self.live is not None else {"state": "off", "message": "Off"},
                "room_latency_ms": round(self.room_latency_ms), "base_ms": self.base_ms, "lead": self.lead_id,
                "stems": self.stems.status() if self.stems is not None else None}

    def test(self, spk_id: str) -> bool:
        o = self.outs.get(spk_id)
        if not o:
            return False
        o.inject = _test_burst(self.rate)
        o.inject_pos = 0
        return True

    def test_sync(self) -> int:
        """Click train on every speaker at once (goes through the alignment delays): if the
        clicks sound like one click, the speakers are matched; a double click means a speaker is late."""
        n = 0
        for o in self.outs.values():
            o.inject = _click_train(self.rate)
            o.inject_pos = 0
            n += 1
        return n

    # ------------------------------------------------------------------ calibration
    def calibrate(self, mic_name: str, progress=lambda msg: None, reps: int = 2) -> dict:
        """Play a chirp from each speaker, record it at the listening spot, measure
        latency (Bluetooth + air) and level. Returns {speaker_id: {...}}."""
        if not self.running:
            raise RuntimeError("Start the engine first")
        p = self.p
        mic = _find(p, mic_name, output=False) if mic_name else None
        if mic is None:
            mic = p.get_default_input_device_info()
        mrate = int(mic["defaultSampleRate"])
        mch = max(1, min(int(mic["maxInputChannels"]), 2))
        chirp_len = 0.3
        chirp_out = _chirp(self.rate, chirp_len)
        chirp_mic = _chirp(mrate, chirp_len)
        results: dict = {}
        self.muted = True
        try:
            for sid, o in list(self.outs.items()):
                name = next((s["name"] for s in self.cfg["speakers"] if s["id"] == sid), sid)
                progress(f"Measuring {name}…")
                runs = []
                for _ in range(reps):
                    r = self._measure_once(mic, mrate, mch, o, chirp_out, chirp_mic)
                    if r:
                        runs.append(r)
                if not runs:
                    results[sid] = {"ok": False}
                    continue
                results[sid] = {"ok": True, "latency_ms": float(np.median([r[0] for r in runs])),
                                "level": float(np.median([r[1] for r in runs])),
                                "snr": float(np.median([r[2] for r in runs])),
                                "arrival_ms": float(np.median([r[3] for r in runs]))}
        finally:
            self.muted = False
        return results

    def measure_lead_paths(self, mic_name: str, lead_device: str, set_lead, progress=lambda msg: None,
                           reps: int = 2) -> dict:
        """Video-sync mode. Play a tweet into the lead speaker exactly like a video player would, and time when it is
        heard: once from the lead itself (our speakers silent), then once per follower (the lead muted: Windows still
        hands us the sound, so it reaches the follower through our delay). Same start reference for every path, so
        the differences are exactly what each follower must add or remove. Returns {"lead": ms, sid: ms, ...}."""
        if not self.running:
            raise RuntimeError("Start the engine first")
        p = self.p
        mic = _find(p, mic_name, output=False) if mic_name else None
        if mic is None:
            mic = p.get_default_input_device_info()
        mrate = int(mic["defaultSampleRate"])
        mch = max(1, min(int(mic["maxInputChannels"]), 2))
        dev = _find(p, lead_device, output=True)
        if dev is None:
            raise RuntimeError(f"Lead speaker not found: {lead_device}")
        drate = int(dev["defaultSampleRate"])
        chirp_dev = _chirp(drate) * 0.45
        chirp_mic = _chirp(mrate)
        emit = {"pending": False, "pos": 0, "t": None}

        def out_cb(in_data, frames, ti, status):
            out = np.zeros((frames, 2), dtype=np.float32)
            if emit["pending"]:
                if emit["pos"] == 0:
                    emit["t"] = time.perf_counter()
                seg = chirp_dev[emit["pos"]:emit["pos"] + frames]
                out[: len(seg)] = seg[:, None]
                emit["pos"] += len(seg)
                if emit["pos"] >= len(chirp_dev):
                    emit["pending"] = False
            return out.tobytes(), pa.paContinue

        def one(wait_s: float):
            rec: list = []
            t0: dict = {}

            def cb(in_data, frames, ti, status):
                if "t" not in t0:
                    t0["t"] = time.perf_counter() - frames / mrate
                rec.append(np.frombuffer(in_data, dtype=np.float32).reshape(-1, mch)[:, 0].copy())
                return None, pa.paContinue

            st = p.open(format=pa.paFloat32, channels=mch, rate=mrate, input=True, input_device_index=mic["index"],
                        frames_per_buffer=1024, stream_callback=cb)
            try:
                time.sleep(0.5)
                emit.update(pos=0, t=None, pending=True)
                time.sleep(0.6 + 1.2 + wait_s)
            finally:
                st.stop_stream()
                st.close()
            if not rec or "t" not in t0 or emit["t"] is None:
                return None
            x = np.concatenate(rec).astype(np.float64)
            x -= x.mean()
            env = np.abs(signal.hilbert(signal.fftconvolve(x, chirp_mic[::-1].astype(np.float64), mode="valid")))
            pk = int(env.argmax())
            if env[pk] / (np.median(env) + 1e-12) < 6.0:
                return None
            return (t0["t"] + pk / mrate - emit["t"]) * 1000.0

        def median_of(wait_s: float):
            runs = [r for r in (one(wait_s) for _ in range(reps)) if r is not None]
            if len(runs) == 2 and abs(runs[0] - runs[1]) > 15.0:     # the two disagree: a third one decides
                r = one(wait_s)
                if r is not None:
                    runs.append(r)
            return float(np.median(runs)) if runs else None

        res: dict = {}
        ostream = p.open(format=pa.paFloat32, channels=2, rate=drate, output=True, output_device_index=dev["index"],
                         frames_per_buffer=256, stream_callback=out_cb)
        master = self.renderer.master
        self.boost = min(60.0, 0.5 / master) if master > 0 else 0.0
        try:
            progress("Timing the main speaker…")
            self.only = ""                                    # none of ours
            set_lead("measure")                               # audible, at a volume the microphone can time
            res["lead"] = median_of(0.6)
            set_lead("muted")                                 # Windows still passes the sound to us when muted
            for sid, o in list(self.outs.items()):
                name = next((s["name"] for s in self.cfg["speakers"] if s["id"] == sid), sid)
                progress(f"Timing {name}…")
                self.only = sid
                res[sid] = median_of(0.6 + o.target_ms() / 1000.0)
        finally:
            self.only = None
            self.boost = 1.0
            set_lead("normal")
            ostream.stop_stream()
            ostream.close()
        return res

    def measure_levels(self, mic_name: str, progress=lambda msg: None, reps: int = 3) -> dict:
        """Loudness of every speaker at the microphone (put the microphone where you sit).

        A laptop microphone changes its own sensitivity (automatic gain control) between recordings, so speakers are
        measured *alternately inside one continuous recording*: A, B, A, B, ... The drift is the same for both and
        cancels in the comparison. The first 0.5 s of each burst is ignored (the gain control is still reacting).
        Returns {speaker_id: {"ok", "level_db", "spread_db", "snr"}}."""
        if not self.running:
            raise RuntimeError("Start the engine first")
        p = self.p
        mic = _find(p, mic_name, output=False) if mic_name else None
        if mic is None:
            mic = p.get_default_input_device_info()
        mrate = int(mic["defaultSampleRate"])
        mch = max(1, min(int(mic["maxInputChannels"]), 2))
        noise_out = _level_noise(self.rate)
        from fractions import Fraction
        fr = Fraction(mrate, self.rate).limit_denominator(1000)
        noise_mic = signal.resample_poly(noise_out.astype(np.float64), fr.numerator, fr.denominator)
        n_noise = len(noise_mic)

        rec: list = []
        t0: dict = {}

        def cb(in_data, frames, ti, status):
            if "t" not in t0:
                t0["t"] = time.perf_counter() - frames / mrate
            rec.append(np.frombuffer(in_data, dtype=np.float32).reshape(-1, mch)[:, 0].copy())
            return None, pa.paContinue

        order = [(sid, o) for sid, o in self.outs.items()]
        schedule: list = []
        self.muted = True
        st = p.open(format=pa.paFloat32, channels=mch, rate=mrate, input=True, input_device_index=mic["index"],
                    frames_per_buffer=1024, stream_callback=cb)
        try:
            time.sleep(0.8)                                              # room noise floor
            for r in range(reps):
                for sid, o in order:
                    name = next((s_["name"] for s_ in self.cfg["speakers"] if s_["id"] == sid), sid)
                    progress(f"Measuring volume ({r + 1}/{reps}): {name}…")
                    ids = self.renderer.spk_ids
                    o.inject_gain = self.renderer.speaker_gain(ids.index(sid)) if sid in ids else 1.0
                    t_inj = time.perf_counter()
                    o.inject, o.inject_pos = noise_out.copy(), 0
                    schedule.append((sid, t_inj, o.target_ms()))
                    time.sleep(len(noise_out) / self.rate + o.target_ms() / 1000.0 + 0.9)
        finally:
            for _, o in order:
                o.inject_gain = 1.0
            st.stop_stream()
            st.close()
            self.muted = False
        if not rec or "t" not in t0:
            return {sid: {"ok": False} for sid, _ in order}

        x = np.concatenate(rec).astype(np.float64)
        x -= x.mean()
        sos = signal.butter(4, [150 / (mrate / 2), min(8000, mrate / 2 - 500) / (mrate / 2)], "band", output="sos")
        xf = signal.sosfilt(sos, x)
        floor = float(np.mean(xf[: int(0.6 * mrate)] ** 2))
        skip, tail = int(0.4 * mrate), int(0.1 * mrate)
        per: dict = {sid: [] for sid, _ in order}
        snrs: dict = {sid: [] for sid, _ in order}
        for sid, t_inj, tgt in schedule:
            i0 = max(0, int((t_inj - t0["t"]) * mrate) - int(0.1 * mrate))
            i1 = min(len(xf), i0 + int((tgt / 1000.0 + 2.6) * mrate) + n_noise)
            win = xf[i0:i1]
            if len(win) <= n_noise:
                continue
            env = np.abs(signal.fftconvolve(win, noise_mic[::-1], mode="valid"))
            pk = int(env.argmax())
            snr = float(env[pk] / (np.median(env) + 1e-12))
            try:
                open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "level_debug.txt"), "a").write(
                    f"{sid} snr={snr:.1f} pk={pk} win={len(win)} tgt={tgt:.0f}\n")
            except Exception:  # noqa: BLE001
                pass
            if snr < 8.0:
                continue
            seg = win[pk + skip: pk + n_noise - tail]
            power = float(np.mean(seg ** 2) - floor)
            per[sid].append(10.0 * np.log10(max(power, 1e-14)))
            snrs[sid].append(snr)
        out = {}
        for sid, _ in order:
            v = np.array(per[sid])
            if len(v) >= 3:                                              # throw away bursts that disagree with the rest
                med = float(np.median(v))
                keep = np.abs(v - med) <= max(2.0, 2.5 * 1.4826 * float(np.median(np.abs(v - med))))
                v = v[keep] if keep.sum() >= 2 else v
            out[sid] = ({"ok": True, "level_db": float(np.median(v)), "spread_db": float(np.max(v) - np.min(v)),
                         "snr": float(np.median(snrs[sid])), "n": int(len(v))} if len(v) >= 2 else {"ok": False, "heard": int(len(v))})
        return out

    def _measure_once(self, mic, mrate, mch, o: Out, chirp_out, chirp_mic):
        rec: list[np.ndarray] = []
        t0 = {}

        def cb(in_data, frames, ti, status):
            if "t" not in t0:
                t0["t"] = time.perf_counter() - frames / mrate
            a = np.frombuffer(in_data, dtype=np.float32).reshape(-1, mch)
            rec.append(a[:, 0].copy())
            return None, pa.paContinue

        st = self.p.open(format=pa.paFloat32, channels=mch, rate=mrate, input=True,
                         input_device_index=mic["index"], frames_per_buffer=1024, stream_callback=cb)
        try:
            time.sleep(0.5)
            tgt = o.target_ms()
            t_inj = time.perf_counter()
            o.inject, o.inject_pos = chirp_out * 0.45, 0
            time.sleep(0.6 + 1.6 + tgt / 1000.0)
        finally:
            st.stop_stream()
            st.close()
        if not rec or "t" not in t0:
            return None
        x = np.concatenate(rec).astype(np.float64)
        x -= x.mean()
        corr = signal.fftconvolve(x, chirp_mic[::-1].astype(np.float64), mode="valid")
        env = np.abs(signal.hilbert(corr))
        pk = int(env.argmax())
        snr = float(env[pk] / (np.median(env) + 1e-12))
        if snr < 6.0:
            return None
        arrive = t0["t"] + pk / mrate
        latency = (arrive - t_inj) * 1000.0 - tgt
        level = float(env[pk] / (np.sum(chirp_mic ** 2) + 1e-12))
        return max(0.0, latency), level, snr, max(0.0, latency + tgt)


def _level_noise(rate: int) -> np.ndarray:
    """1.3 s of pink-ish noise, 150 Hz to 8 kHz: represents music better than a narrow tweet when judging loudness."""
    rng = np.random.default_rng(11)
    n = int(1.3 * rate)
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1.0 / rate)
    spec *= 1.0 / np.sqrt(np.maximum(f, 20.0))                       # 1/f power = pink
    spec[(f < 150) | (f > 8000)] = 0
    y = np.fft.irfft(spec, n)
    y *= np.hanning(n) ** 0.25                                        # gentle fade in/out
    return (y / (np.sqrt(np.mean(y ** 2)) + 1e-12) * 0.10).astype(np.float32)


def _chirp(rate: int, seconds: float = 0.0) -> np.ndarray:
    """Measurement signal for the automatic speaker match: three different rising bird tweets. Wide-band, so the
    microphone can pin down arrival time to well under a millisecond, but it sounds like a bird, not a siren."""
    gap = np.zeros(int(0.04 * rate), dtype=np.float32)
    y = np.concatenate([_chirp_note(rate, 2400, 4400, 0.14), gap, _chirp_note(rate, 3000, 5600, 0.12), gap,
                        _chirp_note(rate, 2700, 6200, 0.16)])
    return y / (np.abs(y).max() + 1e-9)


def _chirp_note(rate: int, f0: float, f1: float, dur: float, vibrato: float = 0.0, vib_hz: float = 38.0) -> np.ndarray:
    """One bird 'tweet': a quick pitch glide with a little warble and a soft attack / decay."""
    n = int(dur * rate)
    t = np.arange(n) / rate
    f = f0 + (f1 - f0) * (t / dur) ** 0.8 + vibrato * np.sin(2 * np.pi * vib_hz * t)
    phase = 2 * np.pi * np.cumsum(f) / rate
    y = np.sin(phase) + 0.28 * np.sin(2 * phase)             # fundamental + a touch of 2nd harmonic = bird-like
    env = np.sin(np.pi * np.clip(t / dur, 0, 1)) ** 1.5       # smooth rise and fall, no clicks
    return (y * env).astype(np.float32)


def _test_burst(rate: int) -> np.ndarray:
    """A short bird song: tweet, tweet, tweet, then a trill. Pleasant, and easy to tell which speaker it came from."""
    gap = lambda s_: np.zeros(int(s_ * rate), dtype=np.float32)  # noqa: E731
    parts = [
        _chirp_note(rate, 2600, 4200, 0.11), gap(0.09),
        _chirp_note(rate, 2900, 4600, 0.11), gap(0.09),
        _chirp_note(rate, 3200, 5000, 0.13), gap(0.16),
    ]
    for k in range(7):                                         # trill
        parts += [_chirp_note(rate, 3600 + 60 * k, 4300 + 60 * k, 0.045, vibrato=120), gap(0.025)]
    y = np.concatenate(parts)
    return (y / (np.abs(y).max() + 1e-9) * 0.35).astype(np.float32)


def _click_train(rate: int) -> np.ndarray:
    """Eight short, soft bird peeps, 0.8 s apart (sharp onset, so a late speaker is easy to hear as a double peep)."""
    n = int(0.06 * rate)
    t = np.arange(n) / rate
    f = 3000 + 1500 * (t / 0.06)
    peep = (np.sin(2 * np.pi * np.cumsum(f) / rate) * np.exp(-t * 55)).astype(np.float32)
    peep[: int(0.002 * rate)] *= np.linspace(0, 1, int(0.002 * rate)).astype(np.float32)   # 2 ms fade-in: no click
    out = np.zeros(int(8 * 0.8 * rate), dtype=np.float32)
    for k in range(8):
        i = int(k * 0.8 * rate)
        out[i:i + n] += peep * 0.55
    return out
