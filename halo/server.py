from __future__ import annotations

import asyncio
import json
import os
import statistics
import time
import threading
from pathlib import Path

from fastapi import Body, FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse

from .dsp import enabled_speakers
from .engine import Engine, _coinit, list_devices

ROOT = Path(__file__).resolve().parent.parent
# Settings and calibration: next to the code when run from source, in %LOCALAPPDATA%\Halo Room when installed.
DATA = Path(os.environ.get("HALO_HOME") or ROOT)
DATA.mkdir(parents=True, exist_ok=True)
CONFIG_PATH = DATA / "config.json"
STATIC = ROOT / "static"


def default_config() -> dict:
    def spk(i, name, x, y, **kw):
        d = {"id": f"s{i}", "name": name, "device": "", "x": x, "y": y, "gain_db": 0.0, "trim_ms": 0.0,
             "latency_ms": 0.0, "small": False, "bass": False, "enabled": True,
             "measured_ms": None, "auto_gain_db": 0.0, "mute": False, "solo": False}
        d.update(kw)
        return d

    return {
        "mode": "immersive", "master_db": -3.0, "width": 1.0, "bass_mgmt": True, "crossover_hz": 100, "style": "off", "style_amt": 1.0, "stems_on": False, "stem_latency": "fast",
        "stem_gains": {"vocals": 1.0, "drums": 1.0, "bass": 1.0, "other": 1.0},
        "capture_device": "", "mic_device": "", "listener": {"x": 0.0, "y": 0.0},
        "auto_match": True, "memory": {}, "stage": 0.0, "orbit_dps": 0.0, "master_mute": False,
        "speakers": [spk(1, "Front Left", -2.5, 2.5), spk(2, "Front Right", 2.5, 2.5),
                     spk(3, "Rear Left", -2.5, -2.5), spk(4, "Rear Right", 2.5, -2.5)],
    }


def load_config() -> dict:
    try:
        return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return default_config()


def save_config(cfg: dict) -> None:
    CONFIG_PATH.write_text(json.dumps(cfg, indent=2), encoding="utf-8")


def _topology(cfg: dict):
    return (cfg.get("capture_device"), cfg.get("video_sync", True), tuple(sorted((s["id"], s.get("device", "")) for s in enabled_speakers(cfg))))


app = FastAPI(title="Halo Room")
engine = Engine()
CFG = load_config()
calib = {"busy": False, "message": "", "results": None}


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/state")
def state():
    return {"config": CFG, "devices": list_devices(), "status": engine.status()}


@app.get("/api/devices")
def devices():
    return list_devices()


MEM_FIELDS = ("name", "x", "y", "gain_db", "trim_ms", "latency_ms", "small", "bass", "measured_ms", "auto_gain_db")


@app.put("/api/config")
def put_config(cfg: dict = Body(...)):
    global CFG
    restart = engine.running and _topology(cfg) != _topology(CFG)
    old_dev = {x["id"]: x.get("device", "") for x in CFG["speakers"]}
    memory = cfg.setdefault("memory", CFG.get("memory", {}))
    cfg.setdefault("auto_match", CFG.get("auto_match", True))
    cfg.setdefault("video_sync", CFG.get("video_sync", True))
    cfg["lead_cal"] = CFG.get("lead_cal")           # measured here, never by the page
    restored = []
    for x in cfg["speakers"]:
        dev = x.get("device", "")
        if dev and old_dev.get(x["id"], "") != dev:
            if dev in memory:                      # a device we know: bring back its place and tuning
                x.update({k: v for k, v in memory[dev].items() if k in MEM_FIELDS})
                restored.append(x["id"])
            else:                                  # brand-new device: it must be measured
                x["measured_ms"], x["auto_gain_db"], x["trim_ms"] = None, 0.0, 0.0
    for x in cfg["speakers"]:                      # remember every assigned device's settings
        if x.get("device"):
            memory[x["device"]] = {k: x.get(k) for k in MEM_FIELDS}
    CFG = cfg
    save_config(cfg)
    try:
        if restart:
            _start_room()
        else:
            engine.update(cfg)
            _apply_lead_volume()
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, str(e))
    return {"ok": True, "restored": restored, "config": cfg if restored else None}


@app.post("/api/start")
def start():
    try:
        try:
            _start_room()
        except Exception:  # noqa: BLE001  Windows was still switching outputs: one more try
            time.sleep(1.5)
            _start_room()
    except Exception as e:  # noqa: BLE001
        engine.stop()
        raise HTTPException(400, str(e))
    return engine.status()


@app.post("/api/stop")
def stop():
    engine.stop()
    _end_video_sync()
    _mute_source(False)
    return {"ok": True}


# ----------------------------------------------------------------------------- video sync (lead speaker)
# Windows tells every player (YouTube, Netflix, games, VLC) how late the speaker it plays to is, and they hold the
# picture back by that much. So the slowest speaker becomes Windows' own output ("lead"): players compensate for it,
# and Halo Room listens to that output and delays the faster speakers to land together with it. One speaker = Windows
# plays to it directly, exactly like earbuds.
LEAD: dict = {"device": None, "prev_db": None, "changed_default": False}


def _available_speakers() -> list:
    avail = {_norm(o["name"]) for o in list_devices(max_age=0)["outputs"]}
    return [s for s in enabled_speakers(CFG) if s.get("device") and _norm(s["device"]) in avail]


def _pick_lead(avail: list) -> dict | None:
    if not avail:
        return None
    lc = CFG.get("lead_cal") or {}
    for s in avail:                                   # keep the last lead while it is around: its timing is known
        if s["device"] == lc.get("lead"):
            return s
    return max(avail, key=lambda s: s.get("measured_ms") or 0.0)   # slowest known speaker


def _start_room() -> None:
    from .defaults import use_output
    lead = _pick_lead(_available_speakers()) if CFG.get("video_sync", True) else None
    if lead is not None:
        if LEAD["device"] and LEAD["device"] != lead["device"]:
            _end_video_sync(restore_default=False)
        use_output(lead["device"])
        LEAD.update(device=lead["device"], changed_default=True)
        time.sleep(0.4)                               # let Windows move the apps over
    else:
        _end_video_sync()
    engine.start(CFG)
    for _ in range(3):                                # Windows can take a moment to switch its default output
        if not LEAD["device"] or _norm(engine.cap_name) == _norm(LEAD["device"]):
            break
        time.sleep(1.0)
        engine.start(CFG)
    _apply_lead_volume()
    _mute_source(True)
    schedule_auto_sync()


def _lead_endpoint():
    from .defaults import endpoint
    return endpoint(LEAD["device"]) if LEAD["device"] else None


def _lead_cfg() -> dict | None:
    return next((s for s in CFG["speakers"] if s.get("device") == LEAD["device"]), None)


def _apply_lead_volume(state: str = "normal") -> None:
    """The lead plays Windows' sound itself, so our volume slider and its mute act on its Windows volume."""
    if not LEAD["device"] or engine.lead_id is None:
        return
    try:
        d = _lead_endpoint()
        if d is None:
            return
        ev = d.EndpointVolume
        if LEAD["prev_db"] is None:
            LEAD["prev_db"] = float(ev.GetMasterVolumeLevel())
        lo, hi, _ = ev.GetVolumeRange()
        sp = _lead_cfg() or {}
        if state == "measure":
            db, mute = -6.0, False
        else:
            db = float(CFG.get("master_db", 0.0)) + float(sp.get("gain_db", 0.0)) + float(sp.get("auto_gain_db", 0.0))
            mute = state == "muted" or bool(CFG.get("master_mute")) or bool(sp.get("mute")) or (
                any(s.get("solo") for s in enabled_speakers(CFG)) and not sp.get("solo"))
        ev.SetMasterVolumeLevel(max(lo, min(hi, db)), None)
        ev.SetMute(int(mute), None)
    except Exception:  # noqa: BLE001
        pass


def _end_video_sync(restore_default: bool = True) -> None:
    from .defaults import use_builtin_speakers
    try:
        d = _lead_endpoint()
        if d is not None:
            if LEAD["prev_db"] is not None:
                d.EndpointVolume.SetMasterVolumeLevel(LEAD["prev_db"], None)
            d.EndpointVolume.SetMute(0, None)
    except Exception:  # noqa: BLE001
        pass
    changed = LEAD["changed_default"]
    if restore_default and changed:
        try:
            use_builtin_speakers()
        except Exception:  # noqa: BLE001
            pass
        changed = False
    LEAD.update(device=None, prev_db=None, changed_default=changed)


def run_lead_sync(quick: bool) -> None:
    """Time the lead and every follower through the real player path; set each follower's delay to match."""
    if calib["busy"] or engine.lead_id is None or not engine.outs:
        return
    calib.update(busy=True, message=("Checking that the speakers are in sync…" if quick else
                                     "Matching speakers to the main one — pause any music, keep the room quiet…"),
                 results=None)
    relead = False
    try:
        lead = _lead_cfg()
        names = {s["id"]: s["name"] for s in CFG["speakers"]}
        spread, tail = 0.0, ""
        best = None                                       # (spread, timing that was playing when it was measured)
        for attempt in range(3):
            res = engine.measure_lead_paths(CFG.get("mic_device", ""), lead["device"], _apply_lead_volume,
                                            lambda m: calib.update(message=m), reps=2)
            L = res.get("lead")
            if L is None:
                calib.update(message=f"{lead['name']} was not heard. Turn it up, keep the room quiet, then press "
                                     "Match speakers now.")
                return
            lc = CFG.get("lead_cal") or {}
            playing = json.loads(json.dumps(lc)) if lc else None
            delays = dict(lc.get("delays") or {}) if lc.get("lead") == lead["device"] else {}
            off, missing = {}, []
            for sid in list(engine.outs):
                if res.get(sid) is None:
                    missing.append(names.get(sid, sid))
                    continue
                off[sid] = L - res[sid]                   # positive: the follower is early, add that much delay
                delays[sid] = round(float(delays.get(sid, 0.0)) + off[sid], 1)
            lead["measured_ms"] = round(L, 1)
            slower = [sid for sid, v in delays.items() if v < -8.0 and sid in off]
            if slower:
                # a follower is slower than the lead even with no added delay: it has to be the lead instead
                sid = min(slower, key=lambda k: delays[k])
                sp = next(s for s in CFG["speakers"] if s["id"] == sid)
                sp["measured_ms"] = round(L - delays[sid], 1)
                CFG["lead_cal"] = None
                save_config(CFG)
                calib.update(message=f"{sp['name']} is the slowest speaker, so it becomes the main one…")
                relead = True
                return
            spread = max([abs(v) for v in off.values()] + [0.0])
            if playing and playing.get("lead") == lead["device"] and not missing and (best is None or spread < best[0]):
                best = (spread, playing)
            CFG["lead_cal"] = {"lead": lead["device"], "delays": {k: max(0.0, v) for k, v in delays.items()}}
            save_config(CFG)
            engine.update(CFG)
            tail = f" · {', '.join(missing)} not heard" if missing else ""
            if spread <= 8.0 and not missing:
                calib.update(message=f"In sync ✓ {lead['name']} leads, others within {spread:.0f} ms. "
                                     "Videos in any player stay lip-synced.")
                return
            if attempt < 2:
                calib.update(message=f"Adjusting (off by {spread:.0f} ms){tail}…")
                time.sleep(0.5)
        if best is not None and best[0] < spread:          # never leave a worse timing behind than we found
            CFG["lead_cal"], spread = best[1], best[0]
            save_config(CFG)
            engine.update(CFG)
        calib.update(message=f"Close, but off by {spread:.0f} ms{tail}. Press Match speakers now to retry.")
    except Exception as e:  # noqa: BLE001
        calib.update(message=f"Error: {e}")
    finally:
        calib["busy"] = False
        if relead:
            threading.Thread(target=_start_room, daemon=True).start()


# The laptop speakers are what Windows plays to and what we listen to. Left audible they play every sound ~0.4 s
# before the Bluetooth speakers, which is heard as an echo. Muting them does not silence the capture (tested), so
# mute them while the room runs and put them back afterwards.
_SRC_MUTE_FILE = DATA / ".source_mute.json"   # survives a killed console window, so the next run can restore


def _load_src_mute() -> dict:
    try:
        return json.loads(_SRC_MUTE_FILE.read_text())
    except Exception:  # noqa: BLE001
        return {}


_SRC_MUTE: dict = _load_src_mute()          # device name -> mute state before we touched it


def _save_src_mute() -> None:
    try:
        if _SRC_MUTE:
            _SRC_MUTE_FILE.write_text(json.dumps(_SRC_MUTE))
        elif _SRC_MUTE_FILE.exists():
            _SRC_MUTE_FILE.unlink()
    except Exception:  # noqa: BLE001
        pass


def _source_endpoint():
    import comtypes
    _coinit()
    from pycaw.pycaw import AudioUtilities
    from .engine import _AUDIO_LOCK
    name = engine.cap_name.replace(" [Loopback]", "").strip()
    if not name or any(_norm(name) == _norm(s.get("device", "")) for s in enabled_speakers(CFG)):
        return None, name
    with _AUDIO_LOCK:
        devs = list(AudioUtilities.GetAllDevices())
    d = next((d for d in devs if "Active" in str(d.state) and _norm(d.FriendlyName or "") == _norm(name)), None)
    return (d.EndpointVolume if d else None), name


def _mute_source(on: bool) -> None:
    if not CFG.get("mute_source", True):
        return
    try:
        if on:
            ev, name = _source_endpoint()
            if ev is None:
                return
            _SRC_MUTE.setdefault(name, bool(ev.GetMute()))
            _save_src_mute()
            ev.SetMute(1, None)
        else:
            for name, was in list(_SRC_MUTE.items()):
                import comtypes
                _coinit()
                from pycaw.pycaw import AudioUtilities
                for d in AudioUtilities.GetAllDevices():
                    if "Active" in str(d.state) and _norm(d.FriendlyName or "") == _norm(name):
                        d.EndpointVolume.SetMute(int(was), None)
                del _SRC_MUTE[name]
            _save_src_mute()
    except Exception:  # noqa: BLE001
        pass


import atexit  # noqa: E402
atexit.register(lambda: (_end_video_sync(), _mute_source(False)))


@app.post("/api/test/{sid}")
def test(sid: str):
    if not engine.test(sid):
        raise HTTPException(400, "Start the engine first (speaker not active)")
    return {"ok": True}


@app.post("/api/test_all")
def test_all():
    if not engine.running or not engine.test_sync():
        raise HTTPException(400, "Start the engine first")
    return {"ok": True}


def run_match() -> None:
    """Measure every speaker with the microphone, align timing, level-match, then verify and refine."""
    global CFG
    import math
    if calib["busy"]:
        return
    calib.update(busy=True, message="Matching speakers — keep the room quiet (about 20 s)…", results=None)
    try:
        mic = CFG.get("mic_device", "")
        res = engine.calibrate(mic, lambda m: calib.update(message=m), reps=2)
        good = {k: v for k, v in res.items() if v.get("ok")}
        if len(good) < 1:
            calib.update(message="No speaker was heard. Raise speaker volumes, move the microphone closer, "
                                 "and make sure the room is quiet.", results=res)
            return
        med = statistics.median(v["level"] for v in good.values())
        for sp in CFG["speakers"]:
            r = good.get(sp["id"])
            if r:
                sp["measured_ms"] = round(r["latency_ms"], 1)
                # loudness from a laptop mic is not what you hear at your seat: opt-in only
                sp["auto_gain_db"] = (round(max(-9.0, min(9.0, 20 * math.log10(med / r["level"]))), 1)
                                      if CFG.get("auto_level", False) else 0.0)
                sp["trim_ms"] = 0.0
        save_config(CFG)
        engine.update(CFG)

        spread = 0.0
        for attempt in range(2):                      # verify: all speakers should now arrive together
            calib.update(message=f"Verifying alignment (pass {attempt + 1})…")
            chk = {k: v for k, v in engine.calibrate(mic, lambda m: None, reps=1).items() if v.get("ok")}
            if len(chk) < 2:
                break
            arr = {k: v["arrival_ms"] for k, v in chk.items()}
            spread = max(arr.values()) - min(arr.values())
            if spread <= 6.0:
                break
            top = max(arr.values())
            for sp in CFG["speakers"]:
                if sp["id"] in arr:                    # earlier speakers get a little more delay
                    sp["trim_ms"] = round(min(500.0, sp.get("trim_ms", 0.0) + (top - arr[sp["id"]])), 1)
            save_config(CFG)
            engine.update(CFG)
        names = {sp["id"]: sp["name"] for sp in CFG["speakers"]}
        detail = ", ".join(f"{names[k]} {v['latency_ms']:.0f} ms" for k, v in good.items())
        tail = f" · aligned within {spread:.0f} ms" if len(good) > 1 else ""
        calib.update(results=res, message=f"Matched ✓ {detail}{tail}")
    except Exception as e:  # noqa: BLE001
        calib.update(message=f"Error: {e}")
    finally:
        calib["busy"] = False


def schedule_auto_sync() -> None:
    """Whenever speakers are (re)created: verify the sync, and re-measure if it drifted or is unknown."""
    if not CFG.get("auto_match", True):
        return

    def work():
        time.sleep(3.0)                                   # let the Bluetooth streams settle
        if engine.lead_id is not None:
            if engine.running and engine.outs and not calib["busy"]:
                run_lead_sync(quick=True)
            elif engine.running and not engine.outs:
                calib.update(message="One speaker: Windows plays to it directly, and players handle its delay ✓")
            return
        live = [x for x in enabled_speakers(CFG) if x["id"] in engine.outs]
        if not engine.running or len(live) < 2 or calib["busy"]:
            return
        if all(x.get("measured_ms") is not None for x in live):
            # Quick check: one chirp per speaker. A small drift is corrected from this same check, so a reconnect
            # costs a few seconds instead of the full 20-second match.
            calib.update(busy=True, message="Checking that the speakers are in sync…")
            try:
                for attempt in range(3):
                    chk = {k: v for k, v in engine.calibrate(CFG.get("mic_device", ""), lambda m: None,
                                                             reps=1).items() if v.get("ok")}
                    if len(chk) != len(live):
                        break                             # a speaker was not heard: full match below
                    arr = {k: v["arrival_ms"] for k, v in chk.items()}
                    spread = max(arr.values()) - min(arr.values())
                    if spread <= 8.0:
                        calib.update(message=f"In sync ✓ (within {spread:.0f} ms)")
                        return
                    if attempt == 2:
                        break
                    calib.update(message=f"Speakers drifted {spread:.0f} ms apart, correcting…")
                    for sp in CFG["speakers"]:            # the stored delay changed: take the new one
                        if sp["id"] in chk:
                            sp["measured_ms"] = round(chk[sp["id"]]["latency_ms"], 1)
                            sp["trim_ms"] = 0.0
                    save_config(CFG)
                    engine.update(CFG)
                    time.sleep(0.5)
            except Exception:  # noqa: BLE001
                pass
            finally:
                calib["busy"] = False
        run_match()                                       # unknown or not fixable quickly: measure everything again

    threading.Thread(target=work, daemon=True).start()


def _needs_match() -> bool:
    live = [s for s in enabled_speakers(CFG) if s["id"] in engine.outs]
    return len(live) >= 1 and any(s.get("measured_ms") is None for s in live)


def run_level_match() -> None:
    """Closed loop: measure each speaker's loudness at the microphone, correct, measure again until they agree."""
    global CFG
    if calib["busy"]:
        return
    calib.update(busy=True, message="Matching volumes — keep the room quiet, laptop at your seat…", results=None)
    try:
        if not engine.running:
            engine.start(CFG)
            time.sleep(2.5)
        CFG["level_cal"] = True                      # the measurement already contains distance: drop the map correction
        save_config(CFG)
        engine.update(CFG)
        mic = CFG.get("mic_device", "")
        names = {x["id"]: x["name"] for x in CFG["speakers"]}
        spread, last = None, {}
        for attempt in range(3):
            res = engine.measure_levels(mic, lambda m: calib.update(message=m), reps=3 if attempt == 0 else 2)
            good = {k: v for k, v in res.items() if v.get("ok")}
            if len(good) < len(res) or len(good) < 2:
                bad = [f"{names.get(k, k)} (heard {v.get('heard', 0)} of {3 if attempt == 0 else 2} bursts)"
                       for k, v in res.items() if not v.get("ok")]
                calib.update(message=f"Could not hear {', '.join(bad) or 'the speakers'} clearly. Raise the speaker volumes, "
                                     "move the laptop to your seat, and keep the room quiet.")
                return
            levels = {k: v["level_db"] for k, v in good.items()}
            mean_db = sum(levels.values()) / len(levels)
            spread = max(levels.values()) - min(levels.values())
            last = levels
            noise_db = max(v.get("spread_db", 0.0) for v in good.values())
            calib.update(message=f"Pass {attempt + 1}: speakers differ by {spread:.1f} dB (measurement scatter {noise_db:.1f} dB)")
            if spread <= 0.8 or attempt == 2:
                break
            for x in CFG["speakers"]:
                if x["id"] in levels:
                    x["auto_gain_db"] = round(max(-18.0, min(12.0, x.get("auto_gain_db", 0.0) + (mean_db - levels[x["id"]]))), 1)
            top = max(x.get("auto_gain_db", 0.0) for x in CFG["speakers"] if x["id"] in levels)
            if top > 0:                               # keep headroom: only ever turn the louder speakers down
                for x in CFG["speakers"]:
                    if x["id"] in levels:
                        x["auto_gain_db"] = round(x["auto_gain_db"] - top, 1)
            save_config(CFG)
            engine.update(CFG)
        detail = ", ".join(f"{names[x['id']]} {x.get('auto_gain_db', 0):+.1f} dB" for x in CFG["speakers"] if x["id"] in last)
        calib.update(message=f"Volumes matched ✓ within {spread:.1f} dB at the microphone ({detail})")
    except Exception as e:  # noqa: BLE001
        calib.update(message=f"Error: {e}")
    finally:
        calib["busy"] = False


@app.post("/api/calibrate_level")
def calibrate_level():
    if calib["busy"]:
        raise HTTPException(400, "Matching is already running")
    threading.Thread(target=run_level_match, daemon=True).start()
    return {"ok": True}


@app.post("/api/calibrate")
def calibrate():
    if not engine.running:
        raise HTTPException(400, "Start the engine first")
    if calib["busy"]:
        raise HTTPException(400, "Matching is already running")
    target = (lambda: run_lead_sync(quick=False)) if engine.lead_id is not None else run_match
    threading.Thread(target=target, daemon=True).start()
    return {"ok": True}


@app.post("/api/calibrate/clear")
def clear_calibration():
    for s in CFG["speakers"]:
        s["measured_ms"] = None
        s["auto_gain_db"] = 0.0
    CFG["level_cal"] = False
    save_config(CFG)
    engine.update(CFG) if engine.running else None
    return {"ok": True, "config": CFG}


@app.websocket("/ws")
async def ws(sock: WebSocket):
    await sock.accept()
    try:
        while True:
            await sock.send_json({"status": engine.status(), "calib": calib, "config_speakers": [
                {"id": s["id"], "measured_ms": s.get("measured_ms"), "auto_gain_db": s.get("auto_gain_db")}
                for s in CFG["speakers"]]})
            await asyncio.sleep(0.1)
    except (WebSocketDisconnect, RuntimeError):
        pass


# ----------------------------------------------------------------------------- Bluetooth
from . import bt  # noqa: E402


def _bt(fn, *a):
    try:
        return fn(*a)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, f"Bluetooth error: {e}")


@app.post("/api/bt/scan")
def bt_scan(seconds: float = 6.0):
    return _bt(bt.scan, min(max(seconds, 0), 20))


@app.post("/api/bt/find_new")
def bt_find_new():
    if engine.running:
        engine.stop()                      # speakers are about to be paused: stop streaming first
    return _bt(bt.find_new, True, 12)


@app.post("/api/bt/auto_pair")
def bt_auto_pair(body: dict = Body(...)):
    if engine.running:
        engine.stop()
    return _bt(bt.auto_pair, str(body.get("name", "")), float(body.get("minutes", 3.0)))


@app.post("/api/bt/pair")
def bt_pair(body: dict = Body(...)):
    r = _bt(bt.pair, body["id"])
    if r["ok"]:
        _bt(bt.connect, body["id"], True)
    return r


@app.post("/api/bt/connect")
def bt_connect(body: dict = Body(...)):
    return _bt(bt.connect, body["id"], True)


@app.post("/api/bt/disconnect")
def bt_disconnect(body: dict = Body(...)):
    return _bt(bt.connect, body["id"], False)


@app.post("/api/bt/forget")
def bt_forget(body: dict = Body(...)):
    return _bt(bt.forget, body["id"])



# ----------------------------------------------------------------------------- hot-plug watchdog
import time  # noqa: E402

from .engine import _norm  # noqa: E402


def _watchdog() -> None:
    """Speakers that lose power / get unplugged drop out of the mix; when they return they rejoin."""
    while True:
        time.sleep(3)
        try:
            if not engine.running or calib["busy"]:
                continue
            devs = list_devices()
            avail = {_norm(o["name"]) for o in devs["outputs"]}
            if LEAD["device"]:
                if _norm(LEAD["device"]) not in avail:          # the main speaker went away: pick a new one
                    _start_room()
                    continue
                if _norm(devs.get("default_output", "")) != _norm(LEAD["device"]):
                    from .defaults import use_output            # a speaker that just connected grabbed Windows' output
                    use_output(LEAD["device"])
            wanted = {_norm(x["device"]) for x in enabled_speakers(CFG) if x.get("device")}
            wanted = {w for w in wanted if w in avail and w not in engine.skipped}
            active = {_norm(o.dev["name"]) for o in engine.outs.values()}
            if wanted != active:
                _start_room()
        except Exception:  # noqa: BLE001
            pass


threading.Thread(target=_watchdog, name="halo-watchdog", daemon=True).start()



# ----------------------------------------------------------------------------- unified device volumes
def _device_volumes(level: float | None = None) -> list:
    """Windows' own volume for each speaker device (they usually differ). Optionally set them all equal."""
    import comtypes
    from .engine import _AUDIO_LOCK
    _coinit()
    from pycaw.pycaw import AudioUtilities
    names = {_norm(x["device"]) for x in CFG["speakers"] if x.get("device")}
    out = []
    with _AUDIO_LOCK:
        devs = list(AudioUtilities.GetAllDevices())
    for d in devs:
        if "Active" not in str(d.state) or _norm(d.FriendlyName) not in names:
            continue
        ev = d.EndpointVolume
        if level is not None:
            ev.SetMasterVolumeLevelScalar(float(level), None)
            ev.SetMute(0, None)
        out.append({"device": d.FriendlyName, "volume": float(ev.GetMasterVolumeLevelScalar()),
                    "muted": bool(ev.GetMute())})
    return out


@app.get("/api/device_volumes")
def device_volumes():
    try:
        return {"volumes": _device_volumes()}
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, str(e))


@app.post("/api/unify_volumes")
def unify_volumes(body: dict = Body(...)):
    level = max(0.05, min(1.0, float(body.get("level", 0.8))))
    try:
        return {"volumes": _device_volumes(level)}
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, str(e))



# ----------------------------------------------------------------------------- lip-sync video launcher
import os  # noqa: E402
import subprocess  # noqa: E402

VLC_PATHS = [r"C:\Program Files\VideoLAN\VLC\vlc.exe", r"C:\Program Files (x86)\VideoLAN\VLC\vlc.exe"]


@app.post("/api/play_video")
def play_video(body: dict = Body(...)):
    target = str(body.get("path", "")).strip().strip('"')
    if not (target.lower().startswith(("http://", "https://")) or os.path.isfile(target)):
        raise HTTPException(400, "File not found. Paste the full path of a video file, or an http(s) link.")
    vlc = next((p for p in VLC_PATHS if os.path.isfile(p)), None)
    if not vlc:
        raise HTTPException(400, "VLC is not installed. Install VLC, or set your player's audio delay by hand.")
    if not engine.running:
        raise HTTPException(400, "Press Start first, so the app knows how far behind the sound is.")
    lat = int(round(engine.room_latency_ms))
    # negative = play the audio earlier, i.e. effectively delay the picture to meet the (late) speakers
    subprocess.Popen([vlc, f"--audio-desync=-{lat}", target])
    return {"ok": True, "audio_desync_ms": -lat}



# ----------------------------------------------------------------------------- put Windows' output back on the laptop
@app.post("/api/use_laptop_speakers")
def use_laptop_speakers():
    from . import engine as _eng
    from .defaults import use_builtin_speakers
    try:
        name = use_builtin_speakers()
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, f"Could not switch the Windows output: {e}")
    _eng._DEV_CACHE["v"] = None
    return {"ok": True, "name": name}


@app.post("/api/measure_levels")
def measure_levels_api(reps: int = 1):
    """Diagnostic: loudness of each speaker at the microphone. Changes nothing."""
    if not engine.running:
        engine.start(CFG)
        time.sleep(2.5)
    names = {x["id"]: x["name"] for x in CFG["speakers"]}
    res = engine.measure_levels(CFG.get("mic_device", ""), lambda m: None, reps=max(2, min(reps, 4)))
    return {names.get(k, k): v for k, v in res.items()}


# ----------------------------------------------------------------------------- desktop app hooks
APP_HOOKS: dict = {"show": None}     # set by the desktop launcher: bring its window to the front


@app.post("/api/app/show")
def app_show():
    """A second launch of the app asks the running one to show its window instead of starting twice."""
    if APP_HOOKS["show"]:
        APP_HOOKS["show"]()
        return {"ok": True}
    return {"ok": False}


def shutdown() -> None:
    """Quit from the desktop app: stop the room and put Windows' sound settings back as they were."""
    try:
        engine.stop()
    finally:
        _end_video_sync()
        _mute_source(False)


@app.get("/api/ping")
def ping():
    """Cheap liveness check for the desktop launcher (no device enumeration)."""
    return {"app": "halo-room"}
