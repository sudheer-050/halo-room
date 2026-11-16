"""Spatial renderer: any input (stereo / 5.1 / 7.1) -> N speakers placed anywhere in a room.

Pipeline per block:
  1. build virtual sources (FL, FR, C, SL, SR ...) from the input; for plain stereo an
     "immersive" upmix derives a centre and decorrelated surround channels
  2. pan every virtual source over the real speakers by their angle around the listener
  3. bass management (small speakers are high-passed, their lows go to bass speakers)
  4. master gain + soft limiter
"""
from __future__ import annotations

import math

import numpy as np
from scipy import signal

SPEED_OF_SOUND = 343.0  # m/s


# ----------------------------------------------------------------------------- helpers
def _lr4(kind: str, fc: float, rate: int) -> np.ndarray:
    """Linkwitz-Riley 4th order = two cascaded 2nd-order Butterworths."""
    b = signal.butter(2, min(fc, rate / 2 - 100) / (rate / 2), kind, output="sos")
    return np.vstack([b, b])


class _Filter:
    def __init__(self, sos: np.ndarray):
        self.sos = sos
        self.zi = np.zeros((sos.shape[0], 2))

    def __call__(self, x: np.ndarray) -> np.ndarray:
        y, self.zi = signal.sosfilt(self.sos, x, zi=self.zi)
        return y


class _Delay:
    def __init__(self, n: int):
        self.n = n
        self.buf = np.zeros(n, dtype=np.float64)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if self.n == 0:
            return x
        full = np.concatenate([self.buf, x])
        self.buf = full[-self.n:]
        return full[: len(x)]


class _APChain:
    """Schroeder all-pass chain: flat magnitude, scrambled phase. Decorrelates a signal so that several
    copies of it can be sent to the same speaker without comb-filter colouring."""

    def __init__(self, delays: list[int], g: float = 0.6):
        self.stages = []
        for D in delays:
            D = max(1, int(D))
            b = np.zeros(D + 1)
            b[0], b[-1] = -g, 1.0
            a = np.zeros(D + 1)
            a[0], a[-1] = 1.0, -g
            self.stages.append((b, a, np.zeros(D)))

    def __call__(self, x: np.ndarray) -> np.ndarray:
        for i, (b, a, zi) in enumerate(self.stages):
            x, zi = signal.lfilter(b, a, x, zi=zi)
            self.stages[i] = (b, a, zi)
        return x


_AP_SETS = {
    "sl": (9.7, 3.1, 1.1), "sr": (11.3, 3.7, 1.3), "bl": (13.1, 4.3, 1.7), "br": (14.9, 4.7, 1.9),
    "hfl": (5.3, 2.3), "hfr": (6.1, 2.9), "hbl": (15.7, 5.3), "hbr": (17.3, 5.9),
}


def _wrap(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0


def enabled_speakers(cfg: dict) -> list[dict]:
    return [s for s in cfg["speakers"] if s.get("enabled", True)]


def geometry(cfg: dict, spk: dict) -> tuple[float, float]:
    """(distance in m, angle in degrees; 0 = straight ahead, + = to the right)."""
    lx, ly = cfg["listener"]["x"], cfg["listener"]["y"]
    dx, dy = spk["x"] - lx, spk["y"] - ly
    d = math.hypot(dx, dy)
    ang = math.degrees(math.atan2(dx, dy)) if d > 0.05 else 0.0
    return d, ang


def compute_totals(cfg: dict, speakers: list[dict]) -> list[float]:
    """How late each speaker's sound reaches the listener on its own (Bluetooth + air), in ms.
    Uses the microphone measurement when *all* speakers were measured, else geometry + manual latency."""
    measured = bool(speakers) and all(s.get("measured_ms") is not None for s in speakers)
    totals = []
    for s in speakers:
        if measured:
            totals.append(float(s["measured_ms"]))
        else:
            d, _ = geometry(cfg, s)
            totals.append(d / SPEED_OF_SOUND * 1000.0 + float(s.get("latency_ms", 0.0)))
    return totals


def compute_delays_ms(cfg: dict, speakers: list[dict]) -> list[float]:
    """Per-speaker extra delay so every speaker's sound lands at the listener together."""
    if not speakers:
        return []
    totals = compute_totals(cfg, speakers)
    top = max(totals)
    return [min(9000.0, max(0.0, top - t + float(s.get("trim_ms", 0.0)))) for t, s in zip(totals, speakers)]


# ----------------------------------------------------------------------------- sound styles (tone shaping)
# Each style is a few EQ bands (kind, Hz, dB, Q) plus a stereo-width factor and how strongly to cut the centre
# vocal band. They only retune the existing sound: no instruments are added or replaced.
STYLES: dict = {
    "off":          {"eq": [], "side": 1.0, "vocal_cut": 0.0},
    "edm":          {"eq": [("ls", 80, 6.0, .7), ("pk", 320, -2.5, 1.0), ("pk", 3500, 1.5, 1.0), ("hs", 8000, 4.0, .7)],
                     "side": 1.25, "vocal_cut": 0.0, "harm": 0.6},
    "pop":          {"eq": [("ls", 100, 2.5, .7), ("pk", 400, -1.0, 1.0), ("pk", 3000, 1.5, 1.0), ("hs", 9000, 3.0, .7)],
                     "side": 1.1, "vocal_cut": 0.0, "harm": 0.2},
    "acoustic":     {"eq": [("ls", 100, -3.0, .7), ("pk", 250, 2.0, .9), ("pk", 3000, 2.0, 1.0), ("hs", 10000, 1.5, .7)],
                     "side": 1.0, "vocal_cut": 0.0},
    "country":      {"eq": [("ls", 100, -2.0, .7), ("pk", 250, 1.5, .9), ("pk", 2500, 3.0, 1.1), ("hs", 8000, 2.0, .7)],
                     "side": 1.0, "vocal_cut": 0.0},
    "electric":     {"eq": [("ls", 100, 1.5, .7), ("pk", 400, -2.0, 1.0), ("pk", 2500, 4.0, 1.0), ("hs", 6000, 2.0, .7)],
                     "side": 1.15, "vocal_cut": 0.0, "drive": 0.3},
    "calm":         {"eq": [("ls", 120, 1.5, .7), ("pk", 250, 2.0, .9), ("pk", 3500, -2.0, 1.0), ("hs", 5500, -4.5, .7)],
                     "side": 0.9, "vocal_cut": 0.0, "squash": 1.0},
    "instrumental": {"eq": [], "side": 1.0, "vocal_cut": 1.0},
}


def _biquad(kind: str, f0: float, gain_db: float, q: float, rate: int) -> np.ndarray:
    """RBJ audio-EQ-cookbook biquad as one SOS row."""
    A = 10 ** (gain_db / 40.0)
    w = 2 * math.pi * min(f0, rate / 2 - 200) / rate
    cw, sw = math.cos(w), math.sin(w)
    al = sw / (2 * q)
    if kind == "pk":
        b = [1 + al * A, -2 * cw, 1 - al * A]
        a = [1 + al / A, -2 * cw, 1 - al / A]
    else:
        sq = 2 * math.sqrt(A) * al
        if kind == "ls":
            b = [A * ((A + 1) - (A - 1) * cw + sq), 2 * A * ((A - 1) - (A + 1) * cw), A * ((A + 1) - (A - 1) * cw - sq)]
            a = [(A + 1) + (A - 1) * cw + sq, -2 * ((A - 1) + (A + 1) * cw), (A + 1) + (A - 1) * cw - sq]
        else:  # "hs"
            b = [A * ((A + 1) + (A - 1) * cw + sq), -2 * A * ((A - 1) + (A + 1) * cw), A * ((A + 1) + (A - 1) * cw - sq)]
            a = [(A + 1) - (A - 1) * cw + sq, 2 * ((A - 1) - (A + 1) * cw), (A + 1) - (A - 1) * cw - sq]
    return np.array([[b[0] / a[0], b[1] / a[0], b[2] / a[0], 1.0, a[1] / a[0], a[2] / a[0]]])


# ----------------------------------------------------------------------------- renderer
class Renderer:
    def __init__(self) -> None:
        self.rate = 48000
        self._filters: dict = {}
        self._delays: dict = {}
        self.spk_ids: list[str] = []
        self.G = np.zeros((0, 0))
        self.src_names: list[str] = []
        self.mode = "immersive"
        self.n_in = 2
        self.width = 1.0
        self.master = 1.0
        self.small: list[int] = []
        self.bass: list[int] = []
        self.bass_on = False
        self.xover = 100.0
        self.stage = 0.0
        self.orbit = 0.0
        self._phase = 0.0
        self.spk_ang: list[float] = []
        self.user_gain = np.ones(0)
        self.dist_gain = np.ones(0)
        self.ct_left = 0
        self._vcache: dict = {}
        self._iirs: dict = {}
        self.style = "off"
        self.style_amt = 1.0
        self._style_f: dict = {}

    # ------------------------------------------------------------------ configuration
    def configure(self, cfg: dict, active: list[dict], rate: int, n_in: int) -> None:
        self.rate, self.n_in = rate, n_in
        self.mode = cfg.get("mode", "immersive")
        self.width = float(cfg.get("width", 1.0))
        self.master = 0.0 if cfg.get("master_mute") else 10 ** (float(cfg.get("master_db", 0.0)) / 20.0)
        self.stage = max(0.0, min(1.0, float(cfg.get("stage", 0.0))))
        st = str(cfg.get("style", "off"))
        self.style = st if st in STYLES else "off"
        self.style_amt = max(0.0, min(2.0, float(cfg.get("style_amt", 1.0))))
        self._style_f = {}
        self.orbit = float(cfg.get("orbit_dps", 0.0))
        self.xover = float(cfg.get("crossover_hz", 100.0))
        self.spk_ids = [s["id"] for s in active]
        n = len(active)

        self.small = [i for i, s in enumerate(active) if s.get("small")]
        self.bass = [i for i, s in enumerate(active) if s.get("bass")]
        self.bass_on = bool(cfg.get("bass_mgmt", True)) and bool(self.bass)

        self.src_names, angles = self._source_layout()
        geo = [geometry(cfg, s) for s in active]
        dmax = max([g[0] for g in geo] + [0.5])
        solo = any(s.get("solo") for s in active)
        user_gain = np.array(
            [0.0 if (s.get("mute") or (solo and not s.get("solo")))
             else 10 ** ((float(s.get("gain_db", 0)) + float(s.get("auto_gain_db", 0))) / 20.0) for s in active]
        )
        # nearer speakers are turned down so the room sounds level from the listener's chair
        dist_gain = np.array([min(1.0, max(0.35, g[0] / dmax)) for g in geo])
        if cfg.get("level_cal") or cfg.get("live_balance"):          # volumes were measured at the listening spot: that already includes distance
            dist_gain = np.ones(n)
        self.spk_ang = [g[1] for g in geo]
        self.user_gain, self.dist_gain = user_gain, dist_gain
        self.ct_left = int(np.argmin([s_["x"] for s_ in active])) if n else 0
        self._vcache = {}

        G = np.zeros((n, len(self.src_names)))
        if self.mode == "stereo" and n:
            # true stereo: every speaker left of the listener plays L only, right of the listener plays R only
            lx = cfg["listener"]["x"]
            side = [s_["x"] - lx for s_ in active]
            left = [i for i, dx in enumerate(side) if dx < -0.15]
            right = [i for i, dx in enumerate(side) if dx > 0.15]
            mid = [i for i, dx in enumerate(side) if -0.15 <= dx <= 0.15]
            for i in left:
                G[i, 0] = 1.0 / math.sqrt(len(left))
            for i in right:
                G[i, 1] = 1.0 / math.sqrt(len(right))
            for i in mid:
                G[i, 0] = G[i, 1] = 0.707
            if not left and not right and mid:       # everything dead centre: plain stereo to each
                for i in mid:
                    G[i, 0] = G[i, 1] = 0.707
            self.G = G * (user_gain * dist_gain)[:, None]
            return
        for j, ang in enumerate(angles):
            if n == 0:
                break
            if ang is None:  # mono / non-directional: everyone equal
                G[:, j] = 1.0 / math.sqrt(n)
                continue
            g = np.array([max(0.0, math.cos(math.radians(_wrap(geo[i][1] - ang)))) ** 2 for i in range(n)])
            power = float((g ** 2).sum())
            G[:, j] = g / math.sqrt(max(power, 0.25))
        self.G = G * (user_gain * dist_gain)[:, None]

    def _source_layout(self) -> tuple[list[str], list]:
        if self.mode == "mono":
            return ["M"], [None]
        if self.mode == "stereo" or self.n_in < 6:
            if self.mode == "stereo":
                return ["FL", "FR"], [-30, 30]
            return ["FL", "FR", "C", "SL", "SR"], [-30, 30, 0, -110, 110]
        if self.n_in >= 8:
            return ["FL", "FR", "C", "BL", "BR", "SL", "SR"], [-30, 30, 0, -150, 150, -90, 90]
        return ["FL", "FR", "C", "SL", "SR"], [-30, 30, 0, -110, 110]

    def speaker_gain(self, i: int) -> float:
        """Total linear gain applied to speaker i (user + automatic + distance)."""
        return float(self.user_gain[i] * self.dist_gain[i]) if i < len(self.user_gain) else 1.0

    # ------------------------------------------------------------------ state helpers
    def _f(self, key, factory):
        f = self._filters.get(key)
        if f is None or f[0] != self.xover:
            f = (self.xover, _Filter(factory()))
            self._filters[key] = f
        return f[1]

    def _d(self, key, ms: float) -> _Delay:
        n = int(ms * self.rate / 1000)
        d = self._delays.get(key)
        if d is None or d.n != n:
            d = _Delay(n)
            self._delays[key] = d
        return d

    # ------------------------------------------------------------------ sources
    def _sources(self, x: np.ndarray):
        """Return (matrix of sources aligned to self.src_names, discrete LFE or None)."""
        x = x.astype(np.float64)
        n = x.shape[1]
        lfe = None
        n_in = x.shape[0]

        if self.mode == "mono":
            idx = [c for c in range(n_in) if not (n_in >= 6 and c == 3)]
            return x[idx].mean(axis=0, keepdims=True), None

        # multichannel input in "stereo" mode: fold down
        if n_in > 2 and self.mode == "stereo":
            c = x[2] * 0.707 if n_in > 2 else 0
            L = x[0] + c + (x[4] * 0.707 if n_in > 4 else 0) + (x[6] * 0.707 if n_in > 6 else 0)
            R = x[1] + c + (x[5] * 0.707 if n_in > 5 else 0) + (x[7] * 0.707 if n_in > 7 else 0)
            return np.stack([L, R]) * 0.6, None

        if n_in >= 6:  # discrete 5.1 / 7.1, Windows order FL FR FC LFE BL BR [SL SR]
            lfe = x[3]
            if n_in >= 8:
                rows = [x[0], x[1], x[2], x[4], x[5], x[6], x[7]]
            else:
                rows = [x[0], x[1], x[2], x[4], x[5]]
            return np.stack(rows), lfe

        if n_in == 1:
            x = np.vstack([x[0], x[0]])
        L, R = x[0], x[1]
        if self.mode == "stereo":
            return np.stack([L, R]), None

        # ---- immersive upmix from stereo -------------------------------------------
        M = 0.5 * (L + R)
        S = 0.5 * (L - R)
        w = self.width
        hp = self._f(("amb_hp",), lambda: _lr4("high", 150.0, self.rate))
        hp2 = self._f(("amb_hp2",), lambda: _lr4("high", 150.0, self.rate))
        sl = self._d("sl", 11.0)(hp(w * (0.9 * S + 0.45 * L)))
        sr = self._d("sr", 17.0)(hp2(w * (-0.9 * S + 0.45 * R)))
        c = 0.35 * M
        return np.stack([L, R, c, sl, sr]), None

    # ------------------------------------------------------------------ main entry
    def _apply_style(self, x: np.ndarray) -> np.ndarray:
        spec = STYLES.get(self.style)
        if not spec or self.style == "off" or self.style_amt <= 0:
            return x
        amt = self.style_amt
        key = (self.style, round(amt, 2), self.rate, x.shape[0])
        if self._style_f.get("key") != key:
            boost = 3.5                                     # the table is the mild version; this makes the change obvious
            sos = [_biquad(k, f, g * amt * boost, q, self.rate) for k, f, g, q in spec["eq"]]
            peak = max([g * amt * boost for _, _, g, _ in spec["eq"]] + [0.0])
            comp = 10 ** (-0.2 * peak / 20.0)               # headroom so the boost does not hit the limiter
            sos = np.vstack(sos) if sos else None
            self._style_f = {"key": key,
                             "eq": [_Filter(sos.copy()) for _ in range(x.shape[0])] if sos is not None else [],
                             "comp": comp,
                             "lp": [_Filter(signal.butter(2, 150 / (self.rate / 2), "low", output="sos")) for _ in range(x.shape[0])],
                             "bp": [_Filter(signal.butter(2, [110 / (self.rate / 2), 450 / (self.rate / 2)], "band", output="sos")) for _ in range(x.shape[0])],
                             "vb": _Filter(signal.butter(2, [300 / (self.rate / 2), 3400 / (self.rate / 2)], "band", output="sos"))}
        sf = self._style_f
        y = x.astype(np.float64, copy=True)
        for c, f in enumerate(sf["eq"]):
            y[c] = f(y[c])
        harm = spec.get("harm", 0.0) * amt
        if harm > 0:                                       # small speakers cannot play deep bass: add its harmonics so it is heard
            for c in range(min(2, y.shape[0])):
                low = sf["lp"][c](y[c])
                y[c] += harm * 3.0 * sf["bp"][c](np.tanh(5.0 * low))
        drv = spec.get("drive", 0.0) * amt
        if drv > 0:                                        # warm, crunchy edge for guitars
            for c in range(min(2, y.shape[0])):
                y[c] = (1 - min(drv, 1.0)) * y[c] + min(drv, 1.0) * np.tanh(2.2 * y[c]) / 1.6
        if x.shape[0] >= 2:
            side_g = 1.0 + (spec["side"] - 1.0) * amt * 3.5
            if abs(side_g - 1.0) > 1e-3:
                m, sd = (y[0] + y[1]) / 2, (y[0] - y[1]) / 2
                y[0], y[1] = m + sd * side_g, m - sd * side_g
            vc = min(1.0, spec["vocal_cut"] * amt)
            if vc > 0:
                vb = sf["vb"]((y[0] + y[1]) / 2)          # the voice lives in the centre, 300 Hz - 3.4 kHz
                y[0] -= vc * vb
                y[1] -= vc * vb
                if y.shape[0] >= 6:                       # 5.1 / 7.1: the dialogue channel carries the voice
                    y[2] *= 1.0 - 0.85 * vc
        sq = spec.get("squash", 0.0) * amt
        if sq > 0:                                         # even out loud hits and drum punches so it stays soft and steady
            thr, ratio = 0.07 / max(sq, 0.3), 1.0 + 3.0 * min(sq, 1.5)
            n = y.shape[1]
            rms = float(np.sqrt(np.mean(y[: min(2, y.shape[0])] ** 2))) + 1e-9
            blk = n / self.rate
            coef = math.exp(-blk / (0.4 if rms < sf.get("env", 0.0) else 0.002))   # instant attack, slow release
            env = coef * sf.get("env", 0.0) + (1 - coef) * rms
            sf["env"] = env
            g = (thr / env) ** (1.0 - 1.0 / ratio) if env > thr else 1.0
            g0 = sf.get("g", 1.0)
            ramp = np.full(n, g) if g < g0 else g0 + (g - g0) * np.linspace(0.0, 1.0, n)   # drop at once, recover smoothly
            y *= ramp[None, :] * (1.0 + 0.35 * min(sq, 1.0))
            sf["g"] = g
        y *= sf["comp"]
        return y

    def process(self, x: np.ndarray) -> np.ndarray:
        """x: (channels, frames) float -> (n_speakers, frames) float32."""
        x = self._apply_style(x)
        n = x.shape[1]
        if not self.spk_ids:
            return np.zeros((0, n), dtype=np.float32)
        if self.mode == "surround360":
            src, angs, lfe = self._sources360(x)
            Y = self._G360(angs) @ src
        else:
            src, lfe = self._sources(x)
            # G may have more/less columns than the source if input channel count changed
            if src.shape[0] != self.G.shape[1]:
                return np.zeros((len(self.spk_ids), n), dtype=np.float32)
            Y = self.G @ src

        if self.bass_on:
            bus = np.zeros(n)
            for i in self.small:
                sid = self.spk_ids[i]
                lo = self._f(("lp", sid), lambda: _lr4("low", self.xover, self.rate))(Y[i])
                Y[i] = self._f(("hp", sid), lambda: _lr4("high", self.xover, self.rate))(Y[i])
                bus += lo
            if lfe is not None:
                bus += 1.4 * lfe
            for i in self.bass:
                Y[i] += bus / len(self.bass)
        elif lfe is not None:  # discrete LFE but no designated bass speaker
            full = [i for i in range(len(self.spk_ids)) if i not in self.small] or list(range(len(self.spk_ids)))
            for i in full:
                Y[i] += lfe / math.sqrt(len(full))

        if self.stage > 0 and len(self.spk_ids) == 2 and self.mode != "mono":
            Y = self._ctc(Y)          # two speakers: widen the stage beyond the speakers
        Y *= self.master
        # soft limiter: transparent below 0.8, smoothly squashes the rest
        a = np.abs(Y)
        over = a > 0.8
        if over.any():
            Y[over] = np.sign(Y[over]) * (0.8 + 0.2 * np.tanh((a[over] - 0.8) / 0.2))
        return Y.astype(np.float32)

    # ------------------------------------------------------------------ 360 / 3D mode
    def _vbap(self, theta: float) -> np.ndarray:
        """Vector-base amplitude panning over the real speaker angles (any layout)."""
        ang = self.spk_ang
        n = len(ang)
        out = np.zeros(n)
        if n == 0:
            return out
        r = math.radians
        p = np.array([math.sin(r(theta)), math.cos(r(theta))])
        U = [np.array([math.sin(r(a)), math.cos(r(a))]) for a in ang]
        best = None
        for i in range(n):
            for j in range(i + 1, n):
                M = np.array([U[i], U[j]]).T
                if abs(np.linalg.det(M)) < 0.08:       # nearly opposite / same direction: no stable pair
                    continue
                g = np.linalg.solve(M, p)
                if g[0] >= -1e-9 and g[1] >= -1e-9:
                    gap = abs(_wrap(ang[i] - ang[j]))
                    if best is None or gap < best[0]:
                        best = (gap, i, j, g)
        if best:
            _, i, j, g = best
            g = g / (np.linalg.norm(g) + 1e-12)
            out[i], out[j] = g[0], g[1]
            return out
        d = np.array([abs(_wrap(a - theta)) for a in ang])   # source outside every pair: nearest speaker(s)
        k = np.argsort(d)[:2]
        if n == 1 or d[k[1]] - d[k[0]] > 40:
            out[k[0]] = 1.0
        else:
            out[k[0]] = out[k[1]] = 0.707
        return out

    def _ap(self, key: str, ms: float = 5.0) -> "_APChain":
        k = ("ap", key, self.rate)
        ch = self._delays.get(k)
        if ch is None:
            ch = _APChain([m * self.rate / 1000.0 for m in _AP_SETS.get(key, (ms,))])
            self._delays[k] = ch
        return ch

    def _G360(self, angs: list) -> np.ndarray:
        key = tuple(round(a, 1) if a is not None else None for a in angs)
        G = self._vcache.get(key)
        if G is None:
            cols = [self._vbap(a) for a in angs]
            G = np.stack(cols, axis=1) * (self.user_gain * self.dist_gain)[:, None]
            if len(self._vcache) > 400:
                self._vcache.clear()
            self._vcache[key] = G
        return G

    def _pinna(self, key: str, v: np.ndarray) -> np.ndarray:
        """Height cue: lift around 6-9.5 kHz like sound arriving from above."""
        sos = signal.butter(2, [6000 / (self.rate / 2), 9500 / (self.rate / 2)], "band", output="sos")
        bp = self._f(("pinna", key), lambda: sos)
        return v + 0.8 * bp(v)

    def _sources360(self, x: np.ndarray):
        """Virtual sound bed all around (and above) the listener, built from whatever comes in."""
        x = x.astype(np.float64)
        n = x.shape[1]
        n_in = x.shape[0]
        w = self.width
        r = self.rate
        lp = lambda key: self._f((key,), lambda: signal.butter(2, 8000 / (r / 2), "low", output="sos"))  # noqa: E731
        hp = lambda key: self._f((key,), lambda: _lr4("high", 150.0, r))  # noqa: E731
        d = self._ap
        lfe = None
        if n_in >= 6:
            lfe = x[3]
            L, R, C = x[0], x[1], x[2]
            SL, SR = x[4], x[5]
            if n_in >= 8:
                BL, BR, SL, SR = x[4], x[5], x[6], x[7]
            else:
                BL = BR = None
            base = [L, R, C, SL, SR]
            base_ang = [-30, 30, 0, -90 if n_in >= 8 else -110, 90 if n_in >= 8 else 110]
            if BL is not None:
                base += [BL, BR]
                base_ang += [-150, 150]
            hfl = self._pinna("a", d("hfl", 5.0)(w * 0.25 * L))
            hfr = self._pinna("b", d("hfr", 7.0)(w * 0.25 * R))
            hbl = self._pinna("c", d("hbl", 23.0)(hp("h1")(w * 0.3 * SL)))
            hbr = self._pinna("d", d("hbr", 31.0)(hp("h2")(w * 0.3 * SR)))
            rows = base + [hfl, hfr, hbl, hbr]
            angs = base_ang + [-45, 45, -135, 135]
            rot = [False] * 3 + [True] * (len(rows) - 3)
        else:
            if n_in == 1:
                x = np.vstack([x[0], x[0]])
            L, R = x[0], x[1]
            M, S = 0.5 * (L + R), 0.5 * (L - R)
            sl = d("sl", 11.0)(hp("hp1")(w * (0.9 * S + 0.3 * L)))
            sr = d("sr", 17.0)(hp("hp2")(w * (-0.9 * S + 0.3 * R)))
            bl = d("bl", 29.0)(lp("lp1")(w * 0.8 * (0.5 * L + 0.3 * S)))
            br = d("br", 37.0)(lp("lp2")(w * 0.8 * (0.5 * R - 0.3 * S)))
            hfl = self._pinna("a", d("hfl", 5.0)(w * 0.7 * (0.35 * L + 0.15 * M)))
            hfr = self._pinna("b", d("hfr", 7.0)(w * 0.7 * (0.35 * R + 0.15 * M)))
            hbl = self._pinna("c", d("hbl", 23.0)(hp("h1")(w * 0.7 * (0.4 * S + 0.2 * L))))
            hbr = self._pinna("d", d("hbr", 31.0)(hp("h2")(w * 0.7 * (-0.4 * S + 0.2 * R))))
            rows = [L, R, 0.35 * M, sl, sr, bl, br, hfl, hfr, hbl, hbr]
            angs = [-30, 30, 0, -100, 100, -150, 150, -45, 45, -135, 135]
            rot = [False] * 3 + [True] * 8
        # slow "orbit": the surround/height field circles around the listener
        if self.orbit:
            self._phase = (self._phase + self.orbit * n / r) % 360.0
        angs = [_wrap(a + (self._phase if rt else 0.0)) for a, rt in zip(angs, rot)]
        return np.stack(rows), angs, lfe

    # ------------------------------------------------------------------ 2-speaker stage widening
    def _ctc(self, Y: np.ndarray) -> np.ndarray:
        """Crosstalk cancellation (RACE-style): each speaker sends a delayed, inverted copy toward the
        opposite ear's path, so two speakers image beyond their own positions."""
        d = max(1, int(round(0.00025 * self.rate)))
        g = 0.65 * self.stage
        li = self.ct_left
        ri = 1 - li
        a = np.zeros(2 * d + 1)
        a[0], a[-1] = 1.0, -g * g
        b_dir = np.array([1.0])
        b_x = np.zeros(d + 1)
        b_x[-1] = -g

        def run(key, b, x):
            zi = self._iirs.get(key)
            if zi is None or zi[0] != (d, g):
                zi = ((d, g), np.zeros(max(len(a), len(b)) - 1))
            y, z = signal.lfilter(b, a, x, zi=zi[1])
            self._iirs[key] = ((d, g), z)
            return y

        l, r = Y[li].astype(np.float64), Y[ri].astype(np.float64)
        out = np.empty_like(Y, dtype=np.float64)
        out[li] = run("ll", b_dir, l) + run("lr", b_x, r)
        out[ri] = run("rr", b_dir, r) + run("rl", b_x, l)
        return out
