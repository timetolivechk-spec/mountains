"""Звуки природы: птицы, плеск воды, ветер, всплески рыбы (синхронно с кругами на воде)."""
import numpy as np
from scipy.signal import butter, sosfilt, fftconvolve
from scipy.io import wavfile

SR, DUR = 48000, 10.0
N = int(SR * DUR)
rng = np.random.default_rng(7)
t = np.arange(N) / SR


def bp(x, lo, hi, order=2):
    return sosfilt(butter(order, [lo, hi], btype="band", fs=SR, output="sos"), x)


def lp(x, f, order=2):
    return sosfilt(butter(order, f, btype="low", fs=SR, output="sos"), x)


def pink(n):
    w = rng.standard_normal(n)
    f = np.fft.rfft(w); k = np.arange(len(f)); k[0] = 1
    return np.fft.irfft(f / np.sqrt(k), n)


def norm(x):
    return x / (np.abs(x).max() + 1e-9)


L = np.zeros(N); Rch = np.zeros(N)


def place(sig, start, pan, gain):
    i0 = int(start * SR)
    if i0 >= N:
        return
    n = min(len(sig), N - i0)
    l = np.cos((pan + 1) * np.pi / 4); r = np.sin((pan + 1) * np.pi / 4)
    L[i0:i0 + n] += sig[:n] * gain * l
    Rch[i0:i0 + n] += sig[:n] * gain * r


# ---------- птицы ----------
def note(dur, f0, f1, shape="arc", vib=0.02, harm=0.12):
    n = int(dur * SR); x = np.linspace(0, 1, n)
    if shape == "arc":
        f = f0 + (f1 - f0) * np.sin(np.pi * x)
    elif shape == "up":
        f = f0 + (f1 - f0) * x ** 1.5
    else:
        f = f1 + (f0 - f1) * (1 - x) ** 1.5
    f = f * (1 + vib * np.sin(2 * np.pi * rng.uniform(35, 70) * x * dur))
    ph = 2 * np.pi * np.cumsum(f) / SR
    env = np.sin(np.pi * x) ** 1.4
    return env * (np.sin(ph) + harm * np.sin(2 * ph + 0.3))


def warble(n_notes):
    out = []
    for _ in range(n_notes):
        f0 = rng.uniform(2300, 3600)
        out.append(note(rng.uniform(0.06, 0.16), f0, f0 * rng.uniform(0.8, 1.35), rng.choice(["arc", "up", "down"])))
        out.append(np.zeros(int(rng.uniform(0.025, 0.07) * SR)))
    return np.concatenate(out)


def trill(dur, fa, fb, rate):
    out = []; k = int(dur * rate)
    for i in range(k):
        f = fa + (fb - fa) * i / max(k - 1, 1)
        out.append(note(0.6 / rate, f * 1.08, f * 0.9, "down", vib=0.01, harm=0.05))
        out.append(np.zeros(int(0.4 / rate * SR)))
    sig = np.concatenate(out)
    return sig * np.linspace(0.6, 1.0, len(sig))


def whistle():
    a = note(0.32, 3950, 4050, "arc", vib=0.004, harm=0.03)
    b = note(0.36, 3420, 3380, "arc", vib=0.004, harm=0.03)
    return np.concatenate([a, np.zeros(int(0.09 * SR)), b])


# певчая птица рядом (слева), трель справа, посвист вдали
for st in (0.5, 3.1, 6.4, 8.9):
    place(warble(rng.integers(5, 8)), st + rng.uniform(-0.1, 0.1), -0.45, 0.22)
for st in (1.6, 5.2, 8.3):
    place(trill(rng.uniform(0.9, 1.3), 5200, 3600, rng.uniform(13, 17)), st, 0.55, 0.11)
for st in (2.4, 7.2):
    place(whistle(), st, 0.15, 0.09)
# далёкие птицы — тише и глуше
far = np.zeros(N)
for st in np.arange(0.2, 9.6, 1.1):
    s = warble(rng.integers(3, 5))
    i0 = int((st + rng.uniform(0, 0.6)) * SR); n = min(len(s), N - i0)
    far[i0:i0 + n] += s[:n] * rng.uniform(0.3, 0.6)
far = lp(far, 3800) * 0.05
place(far, 0, -0.1, 1.0)
far2 = np.roll(far, int(0.37 * SR))
place(far2, 0, 0.7, 0.8)

# ---------- реверберация (открытое пространство, эхо от склонов) ----------
def ir(seed):
    r = np.random.default_rng(seed)
    n = int(1.8 * SR); x = np.arange(n) / SR
    h = r.standard_normal(n) * np.exp(-x / 0.17)
    h = lp(h, 6000)
    for d, g in ((0.11, 0.25), (0.23, 0.18), (0.41, 0.12)):     # отражения от гор
        h[int(d * SR)] += g
    h[0] = 1.0
    return h / np.sqrt((h ** 2).sum())

wetL = fftconvolve(L, ir(1))[:N]; wetR = fftconvolve(Rch, ir(2))[:N]
birdsL = 0.75 * L + 0.38 * wetL
birdsR = 0.75 * Rch + 0.38 * wetR

# ---------- вода: мягкий плеск у берега ----------
waterL = np.zeros(N); waterR = np.zeros(N)
tt = 0.15
while tt < DUR:
    n = int(rng.uniform(0.35, 0.8) * SR)
    x = np.arange(n) / SR
    burst = bp(rng.standard_normal(n), 180, rng.uniform(900, 1600)) * np.clip(x / 0.04, 0, 1) * np.exp(-x / rng.uniform(0.12, 0.25))
    # «булькающая» составляющая
    burst += 0.25 * np.sin(2 * np.pi * rng.uniform(220, 420) * x * (1 + 0.6 * x)) * np.exp(-x / 0.06)
    pan = rng.uniform(-0.8, 0.8); g = rng.uniform(0.5, 1.0)
    i0 = int(tt * SR); m = min(n, N - i0)
    waterL[i0:i0 + m] += burst[:m] * g * np.cos((pan + 1) * np.pi / 4)
    waterR[i0:i0 + m] += burst[:m] * g * np.sin((pan + 1) * np.pi / 4)
    tt += rng.uniform(0.5, 1.4)
bed = lp(pink(N), 500) * 0.25
waterL = 0.09 * norm(waterL + bed); waterR = 0.09 * norm(waterR + np.roll(bed, 977))

# всплески рыбы — в моменты появления кругов на воде (1.2 с и 5.0 с)
def plop():
    n = int(0.5 * SR); x = np.arange(n) / SR
    f = 320 + 900 * (1 - np.exp(-x / 0.025))
    s = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-x / 0.05)
    s += 0.6 * bp(rng.standard_normal(n), 400, 3000) * np.exp(-x / 0.03)
    s += 0.3 * bp(rng.standard_normal(n), 300, 1500) * np.exp(-((x - 0.12) / 0.05) ** 2)
    s *= np.clip(x / 0.004, 0, 1)
    return s
for st, pan, g in ((1.2, 0.25, 0.10), (5.0, -0.3, 0.075)):
    s = plop(); i0 = int(st * SR); m = min(len(s), N - i0)
    sl = fftconvolve(s, ir(3))[:len(s)] * 0.5 + s
    waterL[i0:i0 + m] += sl[:m] * g * np.cos((pan + 1) * np.pi / 4)
    waterR[i0:i0 + m] += sl[:m] * g * np.sin((pan + 1) * np.pi / 4)

# ---------- ветер ----------
swell = 0.55 + 0.45 * np.sin(2 * np.pi * 0.11 * t - 1.0) * np.sin(2 * np.pi * 0.047 * t + 0.4)
windL = bp(pink(N), 250, 2500) * swell; windR = bp(pink(N), 250, 2500) * swell[::-1]
windL = 0.045 * norm(windL); windR = 0.045 * norm(windR)

mixL = birdsL + waterL + windL
mixR = birdsR + waterR + windR
mix = np.stack([mixL, mixR], 1)
mix = sosfilt(butter(1, 40, btype="high", fs=SR, output="sos"), mix, axis=0)
fade = np.minimum(1, np.minimum(t / 0.6, (DUR - t) / 1.0)).clip(0, 1) ** 1.5
mix *= fade[:, None]
mix = mix / np.abs(mix).max() * 0.70          # пик около −3 дБ
wavfile.write("nature.wav", SR, (mix * 32767).astype(np.int16))
print("ok", mix.shape)
