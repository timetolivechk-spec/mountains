"""Звук на 2:01 — меняется по планам; всплески синхронны с кругами на воде."""
import numpy as np
from scipy.signal import butter, sosfilt, fftconvolve
from scipy.io import wavfile

SR = 48000
NSH, SD, XF = 8, 16.0, 1.0
DUR = NSH * SD - (NSH - 1) * XF            # 121 с
N = int(SR * DUR); t = np.arange(N) / SR
rng = np.random.default_rng(77)
START = [k * (SD - XF) for k in range(NSH)]
# уровни по планам: птицы, вода, ветер
LV = [(1.0, 1.0, 0.7), (0.45, 0.25, 1.6), (0.9, 1.4, 0.6), (0.5, 0.35, 1.5),
      (0.9, 0.8, 0.8), (1.25, 0.6, 0.7), (0.8, 0.6, 1.0), (1.0, 1.0, 0.8)]


def level_curve(j):
    pts_t = [s + SD / 2 for s in START]; pts_v = [lv[j] for lv in LV]
    return np.interp(t, pts_t, pts_v)


def bp(x, lo, hi, o=2): return sosfilt(butter(o, [lo, hi], btype="band", fs=SR, output="sos"), x)
def lp(x, f, o=2): return sosfilt(butter(o, f, btype="low", fs=SR, output="sos"), x)
def pink(n):
    f = np.fft.rfft(rng.standard_normal(n)); k = np.arange(len(f)); k[0] = 1
    return np.fft.irfft(f / np.sqrt(k), n)
def norm(x): return x / (np.abs(x).max() + 1e-9)


L = np.zeros(N); R = np.zeros(N)


def place(sig, start, pan, gain, bufL=None, bufR=None):
    bufL = L if bufL is None else bufL; bufR = R if bufR is None else bufR
    i0 = int(start * SR)
    if i0 >= N or i0 < 0: return
    n = min(len(sig), N - i0)
    bufL[i0:i0 + n] += sig[:n] * gain * np.cos((pan + 1) * np.pi / 4)
    bufR[i0:i0 + n] += sig[:n] * gain * np.sin((pan + 1) * np.pi / 4)


def note(dur, f0, f1, shape="arc", vib=0.02, harm=0.12):
    n = int(dur * SR); x = np.linspace(0, 1, n)
    f = f0 + (f1 - f0) * (np.sin(np.pi * x) if shape == "arc" else x ** 1.5 if shape == "up" else 1 - (1 - x) ** 1.5)
    if shape == "down": f = f1 + (f0 - f1) * (1 - x) ** 1.5
    f = f * (1 + vib * np.sin(2 * np.pi * rng.uniform(35, 70) * x * dur))
    ph = 2 * np.pi * np.cumsum(f) / SR
    return np.sin(np.pi * x) ** 1.4 * (np.sin(ph) + harm * np.sin(2 * ph + 0.3))


def warble(k):
    out = []
    base = rng.uniform(2300, 3300)
    for _ in range(k):
        f0 = base * rng.uniform(0.85, 1.25)
        out += [note(rng.uniform(0.06, 0.16), f0, f0 * rng.uniform(0.8, 1.35), rng.choice(["arc", "up", "down"])),
                np.zeros(int(rng.uniform(0.025, 0.07) * SR))]
    return np.concatenate(out)


def trill(dur, fa, fb, rate):
    out = []; k = int(dur * rate)
    for i in range(k):
        f = fa + (fb - fa) * i / max(k - 1, 1)
        out += [note(0.6 / rate, f * 1.08, f * 0.9, "down", 0.01, 0.05), np.zeros(int(0.4 / rate * SR))]
    s = np.concatenate(out); return s * np.linspace(0.6, 1, len(s))


def whistle():
    return np.concatenate([note(0.32, 3950, 4050, "arc", .004, .03), np.zeros(int(.09 * SR)), note(0.36, 3420, 3380, "arc", .004, .03)])


# --- птицы: события по всей длине, плотность по планам ---
bird_lv = level_curve(0)
BL = np.zeros(N); BR = np.zeros(N)
tt = 0.4
while tt < DUR - 1:
    lv = float(np.interp(tt, t[::480], bird_lv[::480]))
    kind = rng.choice(["warble", "trill", "whistle"], p=[0.55, 0.3, 0.15])
    if kind == "warble": s = warble(rng.integers(4, 8)); g = 0.22
    elif kind == "trill": s = trill(rng.uniform(0.8, 1.3), rng.uniform(4800, 5600), rng.uniform(3300, 3900), rng.uniform(12, 17)); g = 0.11
    else: s = whistle(); g = 0.09
    place(s, tt, rng.uniform(-0.8, 0.8), g * lv * rng.uniform(0.6, 1.0), BL, BR)
    tt += rng.uniform(0.9, 2.4) / max(lv, 0.3)
far = np.zeros(N); tt = 0.2
while tt < DUR - 1:
    s = warble(rng.integers(3, 5)); i0 = int(tt * SR); n = min(len(s), N - i0)
    far[i0:i0 + n] += s[:n] * rng.uniform(0.3, 0.6); tt += rng.uniform(0.7, 1.6)
far = lp(far, 3600) * 0.05 * bird_lv
BL += far; BR += np.roll(far, int(0.37 * SR)) * 0.8


def ir(seed):
    r = np.random.default_rng(seed); n = int(1.6 * SR); x = np.arange(n) / SR
    h = lp(r.standard_normal(n) * np.exp(-x / 0.17), 6000)
    for d, g in ((0.11, 0.25), (0.23, 0.18), (0.41, 0.12)): h[int(d * SR)] += g
    h[0] = 1.0; return h / np.sqrt((h ** 2).sum())


L += 0.75 * BL + 0.38 * fftconvolve(BL, ir(1))[:N]
R += 0.75 * BR + 0.38 * fftconvolve(BR, ir(2))[:N]

# --- вода ---
WL = np.zeros(N); WR = np.zeros(N); tt = 0.15
while tt < DUR:
    n = int(rng.uniform(0.35, 0.8) * SR); x = np.arange(n) / SR
    b = bp(rng.standard_normal(n), 180, rng.uniform(900, 1600)) * np.clip(x / 0.04, 0, 1) * np.exp(-x / rng.uniform(0.12, 0.25))
    b += 0.25 * np.sin(2 * np.pi * rng.uniform(220, 420) * x * (1 + 0.6 * x)) * np.exp(-x / 0.06) * np.clip(x / 0.005, 0, 1)
    place(b, tt, rng.uniform(-0.8, 0.8), rng.uniform(0.5, 1.0), WL, WR); tt += rng.uniform(0.5, 1.4)
bed = lp(pink(N), 500) * 0.25
wl = level_curve(1)
WL = 0.09 * norm(WL + bed) * wl; WR = 0.09 * norm(WR + np.roll(bed, 977)) * wl


def plop():
    n = int(0.5 * SR); x = np.arange(n) / SR
    f = 320 + 900 * (1 - np.exp(-x / 0.025))
    s = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-x / 0.05)
    s += 0.6 * bp(rng.standard_normal(n), 400, 3000) * np.exp(-x / 0.03)
    s += 0.3 * bp(rng.standard_normal(n), 300, 1500) * np.exp(-((x - 0.12) / 0.05) ** 2)
    return s * np.clip(x / 0.004, 0, 1)


# круги на воде в post2.py: план 0 — 1.2 и 5.0 с, план 2 — 2.0 и 9.0 с, план 6 — 4.0 с (далеко)
for sh, t0, pan, g in ((0, 1.2, .25, .10), (0, 5.0, -.3, .075), (2, 2.0, .2, .11), (2, 9.0, -.35, .08), (6, 4.0, .3, .035)):
    s = plop(); s = s + 0.5 * fftconvolve(s, ir(3))[:len(s)]
    place(s, START[sh] + t0, pan, g, WL, WR)

# --- ветер ---
sw = 0.55 + 0.45 * np.sin(2 * np.pi * 0.11 * t - 1.0) * np.sin(2 * np.pi * 0.047 * t + 0.4)
wv = level_curve(2)
WiL = 0.045 * norm(bp(pink(N), 250, 2500)) * sw * wv
WiR = 0.045 * norm(bp(pink(N), 250, 2500)) * sw[::-1] * wv
# в полёте — низкий гул воздуха
air = 0.03 * norm(lp(pink(N), 300)) * np.clip(level_curve(2) - 1.0, 0, 1)

mix = np.stack([L + WL + WiL + air, R + WR + WiR + air], 1)
mix = sosfilt(butter(1, 40, btype="high", fs=SR, output="sos"), mix, axis=0)
fade = np.minimum(1, np.minimum(t / 1.2, (DUR - t) / 1.6)).clip(0, 1) ** 1.5
mix *= fade[:, None]
mix = mix / np.abs(mix).max() * 0.70
wavfile.write("nature2.wav", SR, (mix * 32767).astype(np.int16))
print("ok", DUR, mix.shape)
