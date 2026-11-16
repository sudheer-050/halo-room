"""Bluetooth inside the app: scan, pair, connect, disconnect, forget (Windows WinRT)."""
from __future__ import annotations

import asyncio
import ctypes
import re
import struct
import threading
import time

from winrt.windows.devices.bluetooth import BluetoothCacheMode, BluetoothDevice
from winrt.windows.foundation import IPropertyValue
from winrt.windows.devices.enumeration import (
    DeviceInformation, DeviceInformationKind, DevicePairingKinds, DevicePairingProtectionLevel,
    DevicePairingResultStatus, DeviceUnpairingResultStatus,
)

A2DP_SINK = "{0000110B-0000-1000-8000-00805F9B34FB}"

_loop = asyncio.new_event_loop()
threading.Thread(target=_loop.run_forever, name="halo-bt", daemon=True).start()


def _run(coro, timeout=60):
    return asyncio.run_coroutine_threadsafe(coro, _loop).result(timeout)


AQS = 'System.Devices.Aep.ProtocolId:="{e0cbf06c-cd8b-4647-bb8a-263b43f0f974}"'
PROPS = ["System.Devices.Aep.IsPaired", "System.Devices.Aep.IsConnected", "System.Devices.Aep.CanPair",
         "System.Devices.Aep.Bluetooth.Cod.Major", "System.Devices.Aep.Bluetooth.Cod.Minor"]
_NOT_AUDIO_MINOR = set(range(0x0B, 0x12))  # VCR, cameras, video monitors/conferencing, gaming


def _ub(o):
    """Unbox a WinRT property value."""
    import warnings
    if o is None:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for getter in ("get_boolean", "get_uint32", "get_uint16", "get_uint8", "get_string"):
            try:
                return getattr(IPropertyValue._from(o), getter)()
            except Exception:  # noqa: BLE001
                continue
    return None


def _is_audio(rec: dict) -> bool:
    major = rec.get("major")
    if major is None:
        return True            # unknown class: let the user decide
    if major != 4:             # 4 = audio/video
        return False
    return rec.get("minor") not in _NOT_AUDIO_MINOR


async def _paired_list() -> list:
    return list(await DeviceInformation.find_all_async_aqs_filter(
        BluetoothDevice.get_device_selector_from_pairing_state(True)))


async def _reachable(dev_id: str, timeout: float) -> bool:
    """True if a saved device answers right now (powered on, in range)."""
    async def go():
        bd = await BluetoothDevice.from_id_async(dev_id)
        r = await bd.get_rfcomm_services_async(BluetoothCacheMode.UNCACHED)
        # "success with zero services" also happens for absent devices, so only real records count
        return r.error.name == "SUCCESS" and len(r.services) > 0

    task = asyncio.ensure_future(go())
    done, _ = await asyncio.wait({task}, timeout=timeout)  # don't await cancellation: WinRT calls cancel slowly
    if task not in done:
        return False
    exc = task.exception()
    return exc is None and task.result() is True


async def _scan(seconds: float) -> dict:
    """Only devices that are actually available: connected now, answering now, or discovered nearby."""
    paired = await _paired_list()
    result: dict = {}
    pending_probe = []
    for d in paired:
        connected = False
        try:
            bd = await BluetoothDevice.from_id_async(d.id)
            connected = bd is not None and int(bd.connection_status) == 1
        except Exception:  # noqa: BLE001
            pass
        rec = {"id": d.id, "name": d.name, "paired": True, "connected": connected,
               "state": "connected" if connected else "saved"}
        if connected or seconds <= 0:
            result[d.id] = rec
        else:
            pending_probe.append(rec)
    if seconds <= 0:
        return {"devices": list(result.values()), "hidden": 0}

    # nearby discovery (finds unpaired speakers that are in pairing mode)
    found: dict = {}
    watcher = DeviceInformation.create_watcher(AQS, PROPS, DeviceInformationKind.ASSOCIATION_ENDPOINT)

    def added(_, d):
        props = {k: _ub(v) for k, v in d.properties.items()}
        if props.get("System.Devices.Aep.IsPaired") or not d.name:
            return
        if re.fullmatch(r"[0-9A-Fa-f:\-]{17}", d.name):
            return
        found[d.id] = {"id": d.id, "name": d.name, "paired": False, "connected": False,
                       "major": props.get("System.Devices.Aep.Bluetooth.Cod.Major"),
                       "minor": props.get("System.Devices.Aep.Bluetooth.Cod.Minor")}

    watcher.add_added(added)
    watcher.start()
    probe_t = max(4.0, seconds)
    oks = await asyncio.gather(*[_reachable(r["id"], probe_t) for r in pending_probe])
    watcher.stop()

    for rec, ok in zip(pending_probe, oks):
        rec["state"] = "available" if ok else "saved"
        result[rec["id"]] = rec
    for fid, rec in found.items():
        if fid not in result and _is_audio(rec):
            result[fid] = {"id": fid, "name": rec["name"], "paired": False, "connected": False, "state": "new"}
    for rec in result.values():
        rec.setdefault("state", "connected" if rec["connected"] else "saved")
    order = {"connected": 0, "available": 1, "new": 2, "saved": 3}
    out = sorted(result.values(), key=lambda v: (order[v["state"]], v["name"].lower()))
    return {"devices": out, "hidden": 0}


def scan(seconds: float = 8.0) -> dict:
    return _run(_scan(seconds), timeout=seconds + 40)


async def _pair(dev_id: str) -> dict:
    """Pair entirely inside the app (no Windows dialog): auto-accept the pairing ceremony."""
    d = await DeviceInformation.create_from_id_async(dev_id)
    if d.pairing.is_paired:
        return {"ok": True, "message": "Already paired"}
    if not d.pairing.can_pair:
        return {"ok": False, "message": "Not in pairing mode (hold the speaker's Bluetooth button, then search again)"}
    cp = d.pairing.custom

    def requested(_, args):
        if args.pairing_kind == DevicePairingKinds.PROVIDE_PIN:
            args.accept("0000")        # legacy speakers/headsets
        else:
            args.accept()

    cp.add_pairing_requested(requested)
    kinds = (DevicePairingKinds.CONFIRM_ONLY | DevicePairingKinds.CONFIRM_PIN_MATCH |
             DevicePairingKinds.DISPLAY_PIN | DevicePairingKinds.PROVIDE_PIN)
    r = await cp.pair_async(kinds, DevicePairingProtectionLevel.DEFAULT)
    if r.status in (DevicePairingResultStatus.PAIRED, DevicePairingResultStatus.ALREADY_PAIRED):
        return {"ok": True, "message": "Paired"}
    return {"ok": False, "message": f"Pairing failed: {r.status.name.replace('_', ' ').lower()}"}


def pair(dev_id: str) -> dict:
    return _run(_pair(dev_id))


async def _forget(dev_id: str) -> dict:
    d = await DeviceInformation.create_from_id_async(dev_id)
    r = await d.pairing.unpair_async()
    ok = r.status in (DeviceUnpairingResultStatus.UNPAIRED, DeviceUnpairingResultStatus.ALREADY_UNPAIRED)
    return {"ok": ok, "message": "Forgotten" if ok else f"Failed: {r.status.name}"}


def forget(dev_id: str) -> dict:
    return _run(_forget(dev_id))


# ----- connect / disconnect: toggle the A2DP service through bthprops.cpl ------------------
class _GUID(ctypes.Structure):
    _fields_ = [("a", ctypes.c_uint32), ("b", ctypes.c_uint16), ("c", ctypes.c_uint16), ("d", ctypes.c_ubyte * 8)]


class _SYSTEMTIME(ctypes.Structure):
    _fields_ = [(n, ctypes.c_ushort) for n in
                ("y", "mo", "dow", "d", "h", "mi", "s", "ms")]


class _BTDEVINFO(ctypes.Structure):
    _fields_ = [("dwSize", ctypes.c_uint32), ("Address", ctypes.c_uint64), ("ulClassofDevice", ctypes.c_uint32),
                ("fConnected", ctypes.c_int), ("fRemembered", ctypes.c_int), ("fAuthenticated", ctypes.c_int),
                ("stLastSeen", _SYSTEMTIME), ("stLastUsed", _SYSTEMTIME), ("szName", ctypes.c_wchar * 248)]


def _guid(s: str) -> _GUID:
    import uuid
    u = uuid.UUID(s)
    b = u.bytes
    g = _GUID()
    g.a, g.b, g.c = struct.unpack(">IHH", b[:6] + b[6:8])
    for i in range(8):
        g.d[i] = b[8 + i]
    return g


def _set_a2dp(address: str, enable: bool) -> bool:
    bt = ctypes.WinDLL("bthprops.cpl")
    info = _BTDEVINFO()
    info.dwSize = ctypes.sizeof(_BTDEVINFO)
    info.Address = int(address.replace(":", "").replace("-", ""), 16)
    # refresh device record
    bt.BluetoothGetDeviceInfo(None, ctypes.byref(info))
    flag = 1 if enable else 0  # BLUETOOTH_SERVICE_ENABLE / DISABLE
    guid = _guid(A2DP_SINK)
    # toggle off->on forces a fresh connection even if Windows thinks it's connected
    if enable:
        bt.BluetoothSetServiceState(None, ctypes.byref(info), ctypes.byref(guid), 0)
        time.sleep(0.4)
    rc = bt.BluetoothSetServiceState(None, ctypes.byref(info), ctypes.byref(guid), flag)
    return rc == 0


async def _address_of(dev_id: str) -> str:
    d = await DeviceInformation.create_from_id_async(dev_id)
    bd = await BluetoothDevice.from_id_async(dev_id)
    if bd is not None:
        return ":".join(f"{(bd.bluetooth_address >> s) & 0xFF:02X}" for s in range(40, -8, -8))
    return ""


def connect(dev_id: str, enable: bool = True) -> dict:
    addr = _run(_address_of(dev_id))
    if not addr:
        return {"ok": False, "message": "Could not resolve the device address"}
    ok = _set_a2dp(addr, enable)
    return {"ok": ok, "message": ("Connecting…" if enable else "Disconnected") if ok else "Windows refused (is the speaker on and in range?)"}



# ----------------------------------------------------------------------------- discovery of NEW devices
# Windows cannot discover new Bluetooth devices reliably while the radio is streaming audio to others, so the
# search pauses the connected speakers, runs a classic inquiry, then reconnects them.
class _SEARCH(ctypes.Structure):
    _fields_ = [("dwSize", ctypes.c_uint32), ("fReturnAuthenticated", ctypes.c_int), ("fReturnRemembered", ctypes.c_int),
                ("fReturnUnknown", ctypes.c_int), ("fReturnConnected", ctypes.c_int), ("fIssueInquiry", ctypes.c_int),
                ("cTimeoutMultiplier", ctypes.c_ubyte), ("hRadio", ctypes.c_void_p)]


def _inquiry(mult: int = 12) -> list[dict]:
    dll = ctypes.WinDLL("bthprops.cpl")
    dll.BluetoothFindFirstDevice.restype = ctypes.c_void_p
    dll.BluetoothFindFirstDevice.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    dll.BluetoothFindNextDevice.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    dll.BluetoothFindNextDevice.restype = ctypes.c_int
    dll.BluetoothFindDeviceClose.argtypes = [ctypes.c_void_p]
    p = _SEARCH()
    p.dwSize = ctypes.sizeof(_SEARCH)
    p.fReturnAuthenticated = p.fReturnRemembered = p.fReturnUnknown = p.fReturnConnected = p.fIssueInquiry = 1
    p.cTimeoutMultiplier = mult
    info = _BTDEVINFO()
    info.dwSize = ctypes.sizeof(_BTDEVINFO)
    out: list[dict] = []
    h = dll.BluetoothFindFirstDevice(ctypes.byref(p), ctypes.byref(info))
    if h:
        while True:
            out.append({"name": info.szName, "address": int(info.Address), "paired": bool(info.fAuthenticated),
                        "connected": bool(info.fConnected), "cod": int(info.ulClassofDevice)})
            if not dll.BluetoothFindNextDevice(h, ctypes.byref(info)):
                break
        dll.BluetoothFindDeviceClose(h)
    return out


def _is_audio_cod(cod: int) -> bool:
    major, minor = (cod >> 8) & 0x1F, (cod >> 2) & 0x3F
    return major == 4 and minor not in _NOT_AUDIO_MINOR


async def _id_from_address(addr: int) -> str:
    bd = await BluetoothDevice.from_bluetooth_address_async(addr)
    return bd.device_id if bd is not None else ""


def find_new(pause: bool = True, mult: int = 12) -> dict:
    """Pause connected speakers, search for new audio devices, reconnect the speakers."""
    paused = [d for d in scan(0)["devices"] if d["connected"]] if pause else []
    for d in paused:
        connect(d["id"], False)
    time.sleep(3.0)
    try:
        found = _inquiry(mult)
    finally:
        for d in paused:
            try:
                connect(d["id"], True)
            except Exception:  # noqa: BLE001
                pass
    out = []
    for r in found:
        if r["paired"] or not r["name"] or not _is_audio_cod(r["cod"]):
            continue
        dev_id = _run(_id_from_address(r["address"]))
        if dev_id:
            out.append({"id": dev_id, "name": r["name"], "paired": False, "connected": False, "state": "new"})
    return {"devices": out, "paused": [d["name"] for d in paused]}



def auto_pair(name_part: str, minutes: float = 3.0) -> dict:
    """Hands-free: wait for a speaker whose name contains `name_part` to appear in pairing mode, pair it, bring up its
    stereo audio, and reconnect the speakers that were paused for the search."""
    from .engine import list_devices

    key = name_part.strip().lower()
    known = scan(0)["devices"]
    for d in known:                       # a stale saved pairing hides the device from a new search: start clean
        if key in d["name"].lower() and d["paired"] and not d["connected"]:
            try:
                forget(d["id"])
            except Exception:  # noqa: BLE001
                pass
    paused = [d for d in known if d["connected"] and key not in d["name"].lower()]
    for d in paused:
        connect(d["id"], False)
    time.sleep(3.0)
    result: dict = {"ok": False, "message": f"'{name_part}' did not appear. Put it in pairing mode and try again."}
    try:
        target = None
        end = time.time() + minutes * 60
        while time.time() < end and target is None:
            for r in _inquiry(10):
                if key in (r["name"] or "").lower() and not r["paired"]:
                    target = r
                    break
        if target is not None:
            dev_id = _run(_id_from_address(target["address"]))
            res = pair(dev_id) if dev_id else {"ok": False, "message": "Could not resolve the device"}
            if not res["ok"]:
                result = {"ok": False, "message": res["message"]}
            else:
                for attempt in range(3):               # bring up the stereo (A2DP) link
                    connect(dev_id, True)
                    for _ in range(8):
                        time.sleep(2.5)
                        out = [o["name"] for o in list_devices()["outputs"] if key in o["name"].lower() and not o["hands_free"]]
                        if out:
                            result = {"ok": True, "message": "Paired and ready", "output": out[0], "name": target["name"]}
                            break
                    if result["ok"]:
                        break
                if not result["ok"]:
                    result = {"ok": False, "message": "Paired, but Windows did not create an audio output for it",
                              "name": target["name"]}
    finally:
        for d in paused:
            try:
                connect(d["id"], True)
            except Exception:  # noqa: BLE001
                pass
    return result
