"""Звук 2-минутного фильма из реальных полевых записей (CC0) + тихий синтетический плеск у берега.
Слои меняются по планам: рассвет → вершина → у воды → полёт → через озеро → лес → золото → финал.
Источники (CC0): Blanket birds — kvgarlic (freesound 156826); BigSoundBank (Joseph Sardin):
birds s1440, wind-in-trees s1450, mountain stream s2754; woodpecker — AlanCat (freesound 389304);
stream — gluckose (freesound 333987)."""
import subprocess
import numpy as np
from scipy.signal import butter, sosfilt, fftconvolve
from scipy.io import wavfile

SR = 48000
DUR = 121.0
N = int(DUR * SR)
t = np.arange(N) / SR
rng = np.random.default_rng(7)
SFX = "/home/claude/nature/sfx/"


def rd(p):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", p, "-f", "f32le", "-ac", "2", "-ar", str(SR), "-"],
                         capture_output=True).stdout
    return np.frombuffer(raw, np.float32).reshape(-1, 2).astype(np.float64)


def filt(x, kind, f, o=2):
    return sosfilt(butter(o, f, btype=kind, fs=SR, output="sos"), x, axis=0)


def loop_to(x, n, start=0.0, xf=4.0):
    """Длинная подложка без слышимого шва: куски из разных мест записи, равномощный кроссфейд."""
    k = int(xf * SR); out = np.zeros((n, 2)); pos = 0
    s = int(start * SR) % (len(x) - 2 * k)
    fin = np.sin(np.linspace(0, np.pi / 2, k))[:, None]; fout = np.cos(np.linspace(0, np.pi / 2, k))[:, None]
    first = True
    while True:
        seg = x[s:].copy()
        if not first:
            seg[:k] *= fin
        last = pos + len(seg) >= n
        if not last:
            seg[-k:] *= fout
        e = min(n, pos + len(seg)); out[pos:e] += seg[:e - pos]
        if last:
            return out
        pos = e - k; first = False
        s = int(rng.uniform(0.05, 0.45) * len(x))


def rms_norm(x, db):
    return x / (np.sqrt((x ** 2).mean()) + 1e-12) * 10 ** (db / 20)


def env(levels_db, ramp=2.6):
    """Громкость слоя по планам: план k — [15k, 15k+16] с; плавные переходы на стыках."""
    cr = np.arange(0, DUR + 0.01, 0.01)
    lv = np.full(len(cr), float(levels_db[0]))
    for k in range(1, 8):
        b = 15.0 * k + 0.5
        u = np.clip((cr - (b - ramp / 2)) / ramp, 0, 1); u = u * u * (3 - 2 * u)
        lv = lv + (levels_db[k] - levels_db[k - 1]) * u
    g = 10 ** (lv / 20) * (np.array(levels_db) > -90).max()
    g = np.where(lv < -80, 0, g)
    return np.interp(t, cr, g)[:, None]


def reverb(x, dur=1.8, tone=5000, seed=1, wet=0.3):
    r = np.random.default_rng(seed); n = int(dur * SR); tt = np.arange(n) / SR
    ir = r.standard_normal((n, 2)) * np.exp(-tt / (dur / 6.9))[:, None]
    ir = filt(ir, "low", tone); ir[0] += 0.0
    ir /= np.sqrt((ir ** 2).sum(0))
    y = np.stack([fftconvolve(x[:, c], ir[:, c])[:len(x)] for c in range(2)], 1)
    return x * (1 - wet) + y * wet * 2.2


# ---------------- реальные записи ----------------
birds = rd(SFX + "blanket_birds.ogg")                       # весенний хор, 44.1 кГц, CC0
birds = filt(birds, "high", 900, 2)
birds = loop_to(birds, N, start=3.0)
birds = rms_norm(birds, -20)

far = rd(SFX + "bsb_birds.mp3")                             # лес вдалеке
far = filt(filt(far, "high", 700), "low", 5200)
far = reverb(loop_to(far, N, start=20.0), 2.2, 4500, 2, 0.45)
far = rms_norm(far, -20)

wt = rd(SFX + "bsb_wind-in-trees.mp3")                      # ветер в кронах
wt = filt(wt, "high", 110)
wt = loop_to(wt, N, start=5.0, xf=6.0)
wt = rms_norm(wt, -20)

air = rd(SFX + "blanket_wind.ogg")                          # открытый ветер (воздушные планы)
air = filt(filt(air, "low", 1200), "high", 60)
air = loop_to(air, N, start=1.0, xf=3.0)
air = rms_norm(air, -20)

river = rd(SFX + "bsb_river.mp3")                           # далёкий горный ручей
river = filt(filt(river, "low", 2200, 3), "high", 160)
river = reverb(loop_to(river, N, start=10.0), 1.6, 3000, 3, 0.4)
river = rms_norm(river, -20)

trick = rd(SFX + "blanket_stream.ogg")                      # шорох воды у камней
trick = filt(filt(trick, "low", 2600, 2), "high", 250)
trick = loop_to(trick, N, start=30.0)
trick = rms_norm(trick, -20)


# ---------------- плеск у берега (мягкий синтез) ----------------
def lap():
    n = int(rng.uniform(0.7, 1.3) * SR); x = np.arange(n) / SR
    slap = filt(rng.standard_normal(n), "band", [rng.uniform(250, 400), rng.uniform(1600, 2800)])
    slap *= np.clip(x / 0.018, 0, 1) * np.exp(-x / rng.uniform(0.07, 0.16))
    wash = filt(rng.standard_normal(n), "band", [140, rng.uniform(700, 1000)])
    wash *= np.exp(-((x - rng.uniform(0.18, 0.3)) / rng.uniform(0.15, 0.25)) ** 2) * 0.55
    s = slap + wash
    for _ in range(rng.integers(1, 4)):                     # бульканье
        t0 = rng.uniform(0.04, 0.35); f0 = rng.uniform(450, 1100); m = x >= t0; xx = x[m] - t0
        s[m] += 0.18 * np.sin(2 * np.pi * f0 * xx * (1 + 3.0 * xx)) * np.exp(-xx / rng.uniform(0.012, 0.03))
    return s * np.hanning(n) ** 0.15


laps = np.zeros((N, 2)); tt_ = 0.4
while tt_ < DUR - 2:
    for j in range(rng.integers(2, 5)):                     # группа волн
        s = lap(); a = int(tt_ * SR); pan = rng.uniform(-0.6, 0.6); g = rng.uniform(0.5, 1.0) * (0.85 ** j)
        e = min(N, a + len(s))
        laps[a:e, 0] += s[:e - a] * g * (1 - pan) * 0.7; laps[a:e, 1] += s[:e - a] * g * (1 + pan) * 0.7
        tt_ += rng.uniform(0.45, 1.0)
    tt_ += rng.uniform(2.0, 5.5)
laps = reverb(laps, 0.9, 6000, 4, 0.2)
laps = rms_norm(laps, -20)

# ---------------- события ----------------
wp = rd(SFX + "bsb_woodpecker.mp3")
ev = np.zeros((N, 2))
for (src0, src1, at, g) in ((0.2, 2.2, 78.6, 1.0), (7.8, 9.9, 86.2, 0.8)):   # дятел вдалеке (план «лес»)
    seg = wp[int(src0 * SR):int(src1 * SR)] * np.hanning(int((src1 - src0) * SR))[:, None] ** 0.1
    seg = filt(seg, "low", 3000); a = int(at * SR)
    ev[a:a + len(seg)] += seg * g
ev = reverb(ev, 2.4, 3500, 5, 0.55)
ev = rms_norm(ev, -20) if np.abs(ev).max() > 0 else ev

# ---------------- микс по планам ----------------
#             рассвет вершина у_воды полёт через лес золото финал
L_BIRDS = [-14, -11, -9, -17, -7, -5, -9, -10]
L_FAR   = [-20, -18, -17, -15, -15, -13, -15, -19]
L_WT    = [-32, -28, -33, -24, -29, -23, -24, -32]
L_AIR   = [-99, -99, -99, -25, -99, -99, -29, -99]
L_RIVER = [-32, -31, -34, -27, -30, -31, -28, -34]
L_TRICK = [-33, -37, -27, -99, -33, -99, -99, -33]
L_LAPS  = [-19, -24, -12, -99, -19, -99, -99, -19]

dawn = np.clip(0.35 + 0.65 * t / 14.0, 0, 1)[:, None] ** 1.2     # хор нарастает с рассветом
dawn = np.where(t[:, None] > 14.0, 1.0, dawn)
mix = (birds * env(L_BIRDS) * dawn + far * env(L_FAR) + wt * env(L_WT) + air * env(L_AIR)
       + river * env(L_RIVER) + trick * env(L_TRICK) + laps * env(L_LAPS) + ev * 10 ** (-19 / 20))
mix = filt(mix, "high", 30, 2)
fade = np.minimum(1, np.minimum(t / 2.0, (DUR - t) / 3.0)).clip(0, 1) ** 1.5
mix *= fade[:, None]
mix = mix / np.abs(mix).max() * 10 ** (-1.0 / 20)
wavfile.write("/home/claude/nature/nature3.wav", SR, (mix * 32767).astype(np.int16))
print("ok", mix.shape, "rms dB", round(20 * np.log10(np.sqrt((mix ** 2).mean())), 1))
