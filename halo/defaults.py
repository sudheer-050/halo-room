"""Switch Windows' default playback device (what apps play to) from inside the app.

Bluetooth speakers grab the default output every time they connect, which makes Halo Room capture its own speaker.
This puts the default back on the laptop's built-in speakers, which Halo Room listens to.
"""
from __future__ import annotations

from ctypes import POINTER, c_int, c_wchar_p

import comtypes
from comtypes import COMMETHOD, GUID, HRESULT, IUnknown

from .engine import _AUDIO_LOCK


class IPolicyConfig(IUnknown):
    """Undocumented but long-stable Windows interface; only SetDefaultEndpoint is ever called."""
    _iid_ = GUID("{F8679F50-850A-41CF-9C72-430F290290C8}")
    _methods_ = tuple(COMMETHOD([], HRESULT, f"_unused{i}") for i in range(10)) + (
        COMMETHOD([], HRESULT, "SetDefaultEndpoint", (["in"], c_wchar_p, "wszDeviceId"), (["in"], c_int, "role")),
        COMMETHOD([], HRESULT, "SetEndpointVisibility"),
    )


CLSID_POLICY_CONFIG = GUID("{870AF99C-171D-4F9E-AF0D-E63DF40C2BC9}")


def builtin_speakers() -> dict | None:
    """The active built-in (Realtek/Intel) speaker endpoint: {'id': ..., 'name': ...}."""
    from pycaw.pycaw import AudioUtilities

    comtypes.CoInitialize()
    with _AUDIO_LOCK:
        devs = list(AudioUtilities.GetAllDevices())
    for d in devs:
        pr = d.properties or {}
        if ("Active" in str(d.state) and pr.get("{A45C254E-DF1C-4EFD-8020-67D146A850E0} 24") in ("INTELAUDIO", "HDAUDIO")
                and pr.get("{1DA5D803-D492-4EDD-8C23-E0C0FFEE7F0E} 0") == 1):      # form factor 1 = speakers
            return {"id": d.id, "name": d.FriendlyName}
    return None


def use_builtin_speakers() -> str:
    dev = builtin_speakers()
    if dev is None:
        raise RuntimeError("Could not find the laptop's built-in speakers")
    _set_default(dev["id"])
    return dev["name"]


def _set_default(dev_id: str) -> None:
    comtypes.CoInitialize()
    with _AUDIO_LOCK:
        cfg = comtypes.CoCreateInstance(CLSID_POLICY_CONFIG, IPolicyConfig, comtypes.CLSCTX_ALL)
        for role in (0, 1, 2):                      # console, multimedia, communications
            cfg.SetDefaultEndpoint(dev_id, role)


def endpoint(name: str):
    """The active Windows playback endpoint with this friendly name (pycaw device), or None."""
    from pycaw.pycaw import AudioUtilities

    comtypes.CoInitialize()
    with _AUDIO_LOCK:
        devs = list(AudioUtilities.GetAllDevices())
    key = name.replace(" [Loopback]", "").strip().lower()
    return next((d for d in devs if "Active" in str(d.state) and (d.FriendlyName or "").strip().lower() == key), None)


def use_output(name: str) -> str:
    """Make this speaker Windows' default output, so every app plays to it and is told its real delay."""
    d = endpoint(name)
    if d is None:
        raise RuntimeError(f"Speaker not found: {name}")
    _set_default(d.id)
    return d.FriendlyName
