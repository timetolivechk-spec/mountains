"""Аниматор планов: python3 post2.py <shot_idx> <out.mp4> [preview_t1,t2,...]
Параллакс по глубине (обратная проекция с итерациями), небо по высоте солнца, облака,
туман-слой с отражением, рябь, птицы, свечение, ГРИП у воды, грейдинг."""
import sys, math, subprocess, os, time
import numpy as np
import cv2
sys.path.insert(0, "/home/claude/nature")
from shots import SHOTS, SUN_AZ

cv2.setNumThreads(1)
SI = int(sys.argv[1]); OUT = sys.argv[2]
PREVIEW = [float(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else None
SH = SHOTS[SI]; NAME = SH["name"]
OW, OH = int(os.environ.get("P2_OW", 2560)), int(os.environ.get("P2_OH", 1440))
FPS, DUR = 30, 16.0
rng = np.random.default_rng(100 + SI)
HERO = "/home/claude/nature/hero"
f32 = np.float32


def load(p):
    a = cv2.imread(p, cv2.IMREAD_UNCHANGED)
    a = a.astype(f32) / (65535.0 if a.dtype == np.uint16 else 255.0)
    return np.ascontiguousarray(a[..., [2, 1, 0, 3]] if a.shape[2] == 4 else a[..., ::-1])


def smooth(a, b, t):
    t = np.clip((t - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


beauty = load(os.environ.get("P2_BEAUTY", f"{HERO}/{NAME}_beauty.png"))
HS, WS = beauty.shape[:2]
data = load(os.environ.get("P2_DATA", f"{HERO}/{NAME}_data.png"))
dd = data[..., :3]
dl = np.where(dd <= 0.04045, dd / 12.92, ((dd + 0.055) / 1.055) ** 2.4).astype(f32)
DIST = dl[..., 0] * 30000.0
ZS_ = float(os.environ.get("P2_ZS", 6000)); ZW = dl[..., 1] * ZS_ - 50.0
REFL = np.clip(dl[..., 2], 0, 1)
ALPHA = data[..., 3]
oldsky = cv2.resize(load(os.environ.get("P2_SKY", f"{HERO}/{NAME}_sky.png")), (WS, HS), interpolation=cv2.INTER_LINEAR)
del data, dd

# ---------- камеры ----------
LENS = SH["lens"]; CROP_S = float(os.environ.get("P2_CROP", SH["crop"]))
FS = (LENS / CROP_S) / 36.0 * WS                  # фокус исходника, px
F0 = LENS / 36.0 * OW                             # фокус вывода при zoom=1, px
C0 = np.array(SH["pos"], np.float64)
EL = SH["el"]
# Движение камеры как у операторов: непрерывный медленный проезд/наезд/панорама.
# d — смещение за план (м, мир), yaw/pitch — (начало, конец) относительно базовых, z — зум (начало, конец)
MOVES = [
    dict(d=(10, 40, 0.6),  yaw=(0.0, 0.0),   pitch=(-0.2, 0.6), z=(1.00, 1.11)),   # рассвет: наезд + подъём взгляда
    dict(d=(0, 0, 0),      yaw=(0.6, -0.4),  pitch=(-0.9, 1.0), z=(1.06, 1.20)),   # вершина: панорама вверх по склону + наезд
    dict(d=(5, 0, 0.3),    yaw=(0.0, -1.5),  pitch=(0.0, 0.0),  z=(1.10, 1.00)),   # у воды: слайдер вправо + отъезд
    dict(d=(3, 12, 1),     yaw=(0.0, 1.2),   pitch=(0.0, -0.6), z=(1.00, 1.07)),   # полёт: дрон вперёд
    dict(d=(0, 0, 0),      yaw=(-1.5, 1.8),  pitch=(0.0, 0.0),  z=(1.14, 1.02)),   # через озеро: панорама + отъезд
    dict(d=(6, 0, 0),      yaw=(-0.7, 0.7),  pitch=(0.0, 0.0),  z=(1.08, 1.14)),   # лес: проводка вдоль склона
    dict(d=(-2, 15, 1.5),  yaw=(-1.2, 1.2),  pitch=(0.0, -0.5), z=(1.00, 1.05)),   # золото: облёт
    dict(d=(0, -25, 0.4),  yaw=(0.0, 0.0),   pitch=(-0.3, 0.8), z=(1.16, 1.00)),   # финал: отъезд
][SI]
DRIFT_PH = rng.uniform(0, 2 * np.pi, 4)


def rotm(yaw_deg, pitch_deg):
    ax = math.radians(90 + pitch_deg); az = math.radians(-yaw_deg)
    Rx = np.array([[1, 0, 0], [0, math.cos(ax), -math.sin(ax)], [0, math.sin(ax), math.cos(ax)]])
    Rz = np.array([[math.cos(az), -math.sin(az), 0], [math.sin(az), math.cos(az), 0], [0, 0, 1]])
    return Rz @ Rx


RS = rotm(SH["yaw"], SH["pitch"])
jj, ii = np.meshgrid(np.arange(WS, dtype=f32) + 0.5, np.arange(HS, dtype=f32) + 0.5)


def dirs_from(u, v, W_, H_, f, R):
    vc = np.stack([u - W_ / 2, H_ / 2 - v, np.full_like(u, -f)], -1)
    d = vc @ R.T.astype(f32)
    return d / np.linalg.norm(d, axis=-1, keepdims=True)


DS = dirs_from(jj, ii, WS, HS, FS, RS)
HC0 = C0[2]

# ---------- классы пикселей исходника ----------
W_SKY = np.clip(1 - ALPHA, 0, 1)
W_WT = np.clip(REFL, 0, 1)                                   # вода, отражающая рельеф
W_WS = np.clip(ALPHA - REFL, 0, 1) * (DIST < 2.0)            # вода, отражающая небо
W_T = np.clip(ALPHA - W_WT - W_WS, 0, 1)                     # рельеф напрямую

# глубина для параллакса (вдоль луча)
dz = DS[..., 2]
Lp = (-ZW - HC0) / np.minimum(dz, -1e-5)                     # мнимая точка отражения
DEPTH = np.full((HS, WS), 1e7, f32)
DEPTH = np.where(W_T > 0.5, DIST, DEPTH)
DEPTH = np.where((W_WT > 0.5) & (dz < 0), np.clip(Lp, 1, 1e7), DEPTH).astype(f32)
DEPTH_NEAR = cv2.erode(DEPTH, np.ones((25, 25), np.uint8))   # ближайшая поверхность в окрестности

# ---------- небо по высоте солнца ----------
ANTI = SUN_AZ + 180
belt_k = float(np.clip(1.15 - EL / 8.0, 0.12, 1.0))
shadow_k = float(np.clip(1.0 - EL / 3.0, 0, 1))


def sky_shape(d):
    e = np.degrees(np.arcsin(np.clip(d[..., 2], -1, 1)))
    az = np.degrees(np.arctan2(d[..., 0], d[..., 1]))
    da = np.radians(((az - ANTI + 180) % 360) - 180)
    pink = 0.55 + 0.45 * np.cos(da)
    top = np.array([0.27, 0.40, 0.68], f32); mid = np.array([0.58, 0.68, 0.86], f32)
    belt = np.array([0.98, 0.78, 0.76], f32); shad = np.array([0.55, 0.59, 0.76], f32)
    t = smooth(6, 58, e)[..., None]
    col = mid * (1 - t) + top * t
    b = (pink * np.exp(-((e - 7.5 - 0.6 * EL) / 6.5) ** 2) * 0.8 * belt_k)[..., None]
    col = col * (1 - b) + belt * b
    s = ((1 - smooth(0.3, 3.5, e)) * 0.7 * shadow_k)[..., None]
    col = col * (1 - s) + shad * s
    ds = np.radians(((az - SUN_AZ + 180) % 360) - 180)
    ang = np.degrees(np.arccos(np.clip(np.cos(ds) * np.cos(np.radians(e - EL)), -1, 1)))
    col += (np.exp(-ang / 40.0) * (0.22 + 0.03 * EL) * (1 - smooth(2, 30, e)))[..., None] * np.array([1.0, 0.75, 0.55], f32)
    return col.astype(f32)


MD = DS * np.array([1, 1, -1], f32)
shape = sky_shape(DS); shape_m = sky_shape(MD)
# яркость — как у неба Blender (экспозиция плана), цвет — наш
skymask = W_SKY > 0.9
lum = lambda x: x @ np.array([0.2126, 0.7152, 0.0722], f32)
k_l = float(np.median(lum(oldsky[skymask])) / max(np.median(lum(shape[skymask])), 1e-3)) if skymask.sum() > 1000 else 1.0
k_l = float(np.clip(k_l, 0.55, 1.15))
NEWSKY = shape * k_l; NEWSKY_M = shape_m * k_l
mc = MD @ RS.astype(f32)
MAPX = (WS / 2 + F0 * mc[..., 0] / np.minimum(-mc[..., 2], -1e-4) * -1).astype(f32)
MAPX = (WS / 2 + FS * mc[..., 0] / np.maximum(-mc[..., 2], 1e-4)).astype(f32)
MAPY = (HS / 2 - FS * mc[..., 1] / np.maximum(-mc[..., 2], 1e-4)).astype(f32)
OLD_M = cv2.remap(oldsky, MAPX, np.clip(MAPY, 0, HS - 1), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
img = beauty * (1 + W_SKY[..., None] * (NEWSKY / np.maximum(oldsky, 0.03) - 1))
img = img * (1 + W_WS[..., None] * (NEWSKY_M / np.maximum(OLD_M, 0.03) - 1))
REFLK = np.clip(lum(img) / np.maximum(lum(NEWSKY_M), 1e-3), 0, 1).astype(f32)   # сила отражения неба

# дымка
dh = DS.copy(); dh[..., 2] = math.sin(math.radians(1.8))
HAZE = sky_shape(dh / np.linalg.norm(dh, axis=-1, keepdims=True)) * k_l * 1.02
fog = (1 - np.exp(-DIST / 15000.0)) * (0.45 + 0.55 * np.exp(-np.maximum(ZW, 0) / 2600.0))
fogw = (fog * np.clip(W_T + W_WT, 0, 1) * 0.9)[..., None]
img = img * (1 - fogw) + HAZE * fogw
alpen = (smooth(1700, 3600, ZW) * np.clip(W_T + W_WT, 0, 1))[..., None] * float(np.clip(1.2 - EL / 10, 0.3, 1))
img = img * (1 + alpen * np.array([0.08, -0.03, -0.015], f32))
# смягчаем линию дальнего берега (только для низких камер)
if HC0 < 10:
    hz = HS / 2 + FS * math.tan(math.radians(SH["pitch"]))
    bl = cv2.GaussianBlur(img, (1, 9), sigmaX=0.1, sigmaY=2.5)
    w_ = (np.exp(-(((np.arange(HS, dtype=f32) + 0.5) - hz) / 3.5) ** 2) * 0.85)[:, None, None]
    img = img * (1 - w_) + bl * w_ * 0.97
img = np.ascontiguousarray(img.astype(f32))
_sk = img[W_SKY > 0.9]
HZC = (np.median(_sk, 0) if len(_sk) > 1000 else np.array([0.75, 0.72, 0.80], f32)).astype(f32); del _sk
for _n in ("beauty", "oldsky", "OLD_M", "shape", "shape_m", "NEWSKY", "NEWSKY_M", "HAZE", "fog", "fogw", "alpen", "dh", "Lp", "MAPX", "MAPY", "mc", "MD"):
    globals().pop(_n, None)

# стопка каналов для варпа (линейная интерполяция)
STACK = np.dstack([W_SKY, W_WS, W_WT, W_T, REFLK, ZW / 1000.0]).astype(f32)
WATERW = np.clip(W_WS + W_WT, 0, 1).astype(f32)

# ---------- текстуры ----------
def spectral(n, m, beta, sx=1.0, sy=1.0, seed=0):
    r = np.random.default_rng(seed)
    ky = np.fft.fftfreq(n)[:, None] * sy; kx = np.fft.rfftfreq(m)[None, :] * sx
    k = np.sqrt(kx ** 2 + ky ** 2); k[0, 0] = 1
    amp = k ** (-beta / 2); amp[0, 0] = 0
    f = np.fft.irfft2(amp * np.exp(1j * r.random((n, m // 2 + 1)) * 2 * np.pi), s=(n, m))
    return ((f - f.mean()) / f.std()).astype(f32)


CT = 2048
cl = spectral(CT, CT, 3.2, 0.35, 1.0, 3) + 0.35 * spectral(CT, CT, 2.2, 0.5, 1.0, 4)
cl = (cl - cl.min()) / (cl.max() - cl.min())
cover = 0.52 + 0.03 * SI
CL_D = smooth(cover, cover + 0.28, cl).astype(f32)
CL_L = np.clip(0.55 + 6.0 * (cl - np.roll(cl, (6, 10), (0, 1))), 0, 1).astype(f32)
CL_M = 70000.0 / CT
MT = 2048
mist_t = spectral(MT, MT, 2.6, 1.0, 1.0, 8)
mist_t2 = spectral(MT, MT, 2.2, 1.0, 1.0, 9)
MIST_M = 3.0                                     # м на тексель (тайл ~6 км)
# туман: экспоненциальный по высоте слой у воды (плотность у поверхности, высота слоя, м)
MIST_RHO, MIST_H = {0: (0.00050, 16), 1: (0.0, 1), 2: (0.00045, 14), 3: (0.0008, 22), 4: (0.00038, 16),
                    5: (0.00042, 18), 6: (0.0007, 20), 7: (0.00028, 14)}[SI]
MIST_SEG = np.array([0, 15, 40, 100, 250, 600, 1500, 3500, 8000, 20000], np.float64)
MIST_COL = np.array([0.90, 0.84, 0.86], f32) * (1 + 0.04 * EL) * np.array([1.0, 1.0 + 0.008 * EL, 1.0 + 0.012 * EL], f32)
MIST_COL = ((0.55 * HZC + 0.45 * MIST_COL) * 0.93).astype(f32)

# ---------- вода: медленная зыбь + пятна ряби от ветра ----------
TH_W = math.radians(25.0)                                   # направление ветра (мир)
SW_LAM = np.array([7.0, 10.5, 15.0], f32); SW_TH = TH_W + np.radians([0.0, 22.0, -17.0])
SW_AMP = np.array([0.0030, 0.0028, 0.0024], f32); SW_PH = rng.uniform(0, 2 * np.pi, 3)
RP_LAM = np.exp(rng.uniform(np.log(0.22), np.log(1.4), 6)).astype(f32)
RP_TH = TH_W + np.radians(rng.normal(0, 30, 6)); RP_PH = rng.uniform(0, 2 * np.pi, 6)
RP_AMP = (0.006 * (RP_LAM / 0.6) ** 0.25).astype(f32)
PT = 1024
patch_t = spectral(PT, PT, 3.0, 1.0, 1.0, 21) + 0.35 * spectral(PT, PT, 2.4, 1.0, 1.0, 22)
patch_t = ((patch_t - patch_t.mean()) / patch_t.std()).astype(f32)
PATCH_M = 2.2                                               # м на тексель
COVER = {0: 0.10, 1: 0.10, 2: 0.18, 3: 0.24, 4: 0.28, 5: 0.25, 6: 0.32, 7: 0.20}[SI]
P_THR = float(np.quantile(patch_t, 1 - COVER))

# ---------- птицы: редко и по-разному ----------
# s2: один ворон парит у склона; s5: пара уток низко над дальней водой. В остальных планах птиц нет.
BIRDS = {1: [dict(x=lambda t: 0.62 - 0.012 * t, y=lambda t: 0.30 + 0.035 * math.sin(0.33 * t + 0.4),
                  span=10.5, flaps=[(2.6, 3.5), (9.4, 10.0)], fr=3.2, col=(0.10, 0.10, 0.12))],
         4: [dict(x=lambda t: 0.18 + 0.026 * t, y=lambda t: 0.505 + 0.0015 * math.sin(1.7 * t),
                  span=5.0, flaps=[(0, 99)], fr=6.0, col=(0.12, 0.12, 0.14)),
             dict(x=lambda t: 0.148 + 0.0262 * t, y=lambda t: 0.512 + 0.0015 * math.sin(1.9 * t + 1),
                  span=4.6, flaps=[(0, 99)], fr=6.3, col=(0.12, 0.12, 0.14))]}.get(SI, [])

# ---------- грейдинг по времени суток ----------
GR = {0: (1.18, 0.88, 1.06), 1: (1.08, 0.94, 1.05), 2: (1.10, 0.92, 1.06), 3: (1.08, 0.95, 1.06),
      4: (1.06, 0.95, 1.07), 5: (1.06, 0.96, 1.06), 6: (1.04, 0.97, 1.07), 7: (1.03, 0.98, 1.06)}[SI]

yo, xo = np.meshgrid(np.arange(OH, dtype=f32) + 0.5, np.arange(OW, dtype=f32) + 0.5, indexing="ij")
EDGE_T = (np.clip((OH - 0.5 - yo) / 60.0, 0, 1) * np.clip((yo - 0.5) / 20.0, 0, 1) * np.clip(np.minimum(xo, OW - xo) / 30.0, 0, 1))[..., None].astype(f32)
VIG = (1 - 0.2 * (((xo - OW / 2) / (OW * 0.62)) ** 2 + ((yo - OH / 2) / (OH * 0.75)) ** 2)).clip(0.6, 1)[..., None].astype(f32)


def cam_at(t):
    u = t / DUR
    p = 0.65 * u + 0.35 * u * u * (3 - 2 * u)                 # движение без остановок, с мягким разгоном
    C = C0 + np.array(MOVES["d"], np.float64) * p
    a, b, c, d = DRIFT_PH                                     # едва заметный «живой» дрейф стабилизатора
    dy = 0.020 * math.sin(2 * math.pi * 0.071 * t + a) + 0.010 * math.sin(2 * math.pi * 0.163 * t + b)
    dp = 0.014 * math.sin(2 * math.pi * 0.089 * t + c) + 0.007 * math.sin(2 * math.pi * 0.191 * t + d)
    yw = MOVES["yaw"][0] + (MOVES["yaw"][1] - MOVES["yaw"][0]) * p
    pt = MOVES["pitch"][0] + (MOVES["pitch"][1] - MOVES["pitch"][0]) * p
    R = rotm(SH["yaw"] + yw + dy, SH["pitch"] + pt + dp)
    z = MOVES["z"][0] + (MOVES["z"][1] - MOVES["z"][0]) * p
    return C, R, F0 * z


def proj(P, C, R, f, W_, H_):
    v = (P - C.astype(f32)) @ R.astype(f32)
    w = np.maximum(-v[..., 2], 1e-3)
    return W_ / 2 + f * v[..., 0] / w, H_ / 2 - f * v[..., 1] / w


xh, yh = xo[::2, ::2] + 0.5, yo[::2, ::2] + 0.5          # центры блоков 2×2


def warp_maps(C, R, f, xg=None, yg=None):
    """Для каждого пикселя вывода — координаты в исходнике (итерации по глубине)."""
    xg = xo if xg is None else xg; yg = yo if yg is None else yg
    dt = dirs_from(xg, yg, OW, OH, f, R)
    us, vs = proj(C0.astype(f32) + dt * 1e7, C0, RS, FS, WS, HS)       # как будто бесконечно далеко
    us, vs = np.clip(us, -64, WS + 64).astype(f32), np.clip(vs, -64, HS + 64).astype(f32)
    if np.allclose(C, C0):
        return us, vs, dt                                               # чистый поворот/зум — точно
    k = FS / f

    def iterate(us, vs, dmap, n):
        for i in range(n):
            dep = cv2.remap(dmap if i == 0 else DEPTH, us, vs, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
            dsrc = dirs_from(us, vs, WS, HS, FS, RS)
            P = C0.astype(f32) + dsrc * dep[..., None]
            ut, vt = proj(P, C, R, f, OW, OH)
            us = np.clip(us + (xg - ut) * k, -64, WS + 64).astype(f32); vs = np.clip(vs + (yg - vt) * k, -64, HS + 64).astype(f32)
        dep = cv2.remap(DEPTH, us, vs, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
        P = C0.astype(f32) + dirs_from(us, vs, WS, HS, FS, RS) * dep[..., None]
        ut, vt = proj(P, C, R, f, OW, OH)
        return us, vs, dep, np.hypot(ut - xg, vt - yg)

    ua, va, da, ea = iterate(us, vs, DEPTH, 3)                          # фон
    ub, vb, db, eb = iterate(ua, va, DEPTH_NEAR, 3)                     # ближний план
    wtb = cv2.remap(W_T, ub, vb, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
    pick = (((eb < 1.0) & (db < da * 0.9)) | ((ea >= 1.0) & (eb < ea))) & (wtb > 0.5)  # z-тест только для рельефа
    uu = np.where(pick, ub, ua); vv = np.where(pick, vb, va)
    bad = (ea > 3.0) & (eb > 3.0)
    DBG.update(pick=pick, ea=ea, eb=eb, bad=bad)
    return np.where(bad, us, uu).astype(f32), np.where(bad, vs, vv).astype(f32), dt


DBG = {}


def make_frame(t):
    C, R, f = cam_at(t)
    ush, vsh, dth = warp_maps(C, R, f, xh, yh)
    us = cv2.resize(ush, (OW, OH), interpolation=cv2.INTER_LINEAR) - 0.0
    vs = cv2.resize(vsh, (OW, OH), interpolation=cv2.INTER_LINEAR)
    dt = cv2.resize(dth, (OW, OH), interpolation=cv2.INTER_LINEAR)
    fr = cv2.remap(img, us, vs, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    sth = cv2.remap(STACK, ush, vsh, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    w_water = cv2.remap(WATERW, us, vs, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    disth = cv2.remap(DIST, ush, vsh, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT)
    dzt = dt[..., 2]
    hc = float(C[2])
    # облака и их отражение
    drift = f32(9.0 * t + 40 * SI)
    w_sky_h, w_ws_h, reflk_h = sth[..., 0], sth[..., 1], sth[..., 4]
    cacc = np.zeros((OH // 2, OW // 2, 3), f32); aacc = np.zeros((OH // 2, OW // 2), f32)
    for dd_, wvis in ((dth, w_sky_h), (dth * np.array([1, 1, -1], f32), w_ws_h * reflk_h)):
        if float(wvis.max()) < 0.01:
            continue
        tt = 4200.0 / np.maximum(dd_[..., 2], 0.004)
        u = ((C[0] + dd_[..., 0] * tt + drift) / CL_M) % CT
        v = ((C[1] + dd_[..., 1] * tt + 0.4 * drift) / CL_M) % CT
        fade = np.exp(-tt / 60000.0) * smooth(0.4, 3.0, np.degrees(np.arcsin(np.clip(np.abs(dd_[..., 2]), 0, 1))))
        dens = cv2.remap(CL_D, u.astype(f32), v.astype(f32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        lit = cv2.remap(CL_L, u.astype(f32), v.astype(f32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        ccol = (np.array([0.70, 0.65, 0.78], f32) * (1 - lit[..., None]) + np.array([1.0, 0.84, 0.80], f32) * lit[..., None]) * (0.9 + 0.012 * EL)
        a = dens * fade * wvis * 0.85
        cacc += ccol * a[..., None]; aacc += a
    if float(aacc.max()) > 0.005:
        A = cv2.resize(aacc, (OW, OH), interpolation=cv2.INTER_LINEAR)[..., None]
        Cc = cv2.resize(cacc, (OW, OH), interpolation=cv2.INTER_LINEAR)
        fr = fr * (1 - A) + Cc
    # туман: экспоненциальный по высоте слой, интеграл вдоль луча по фиксированным отрезкам
    zoom = f / F0
    if MIST_RHO > 0:
        d2 = dth; dz2 = d2[..., 2]
        wat2 = sth[..., 1] + sth[..., 2]; sky2 = sth[..., 0]
        hitw = -hc / np.minimum(dz2, -1e-5)
        hit = np.where(wat2 > 0.5, np.where(dz2 < 0, hitw, 2e4), np.where(sky2 > 0.5, 2e4, disth))
        hit = np.minimum(hit, 2e4).astype(f32)
        sdz = np.where(np.abs(dz2) < 1e-6, 1e-6, dz2)
        hit = cv2.erode(hit, np.ones((3, 7), np.uint8))                  # без «просветов» между стволами
        wx, wy = 1.1 * t * math.cos(TH_W), 1.1 * t * math.sin(TH_W)
        low = hc < 2.5 * MIST_H

        def mdens(sn):
            sn = np.asarray(sn, f32)
            zz = np.maximum(f32(hc) + dz2 * sn, 0)
            mx = (f32(C[0] - wx) + d2[..., 0] * sn + 9.0 * zz) / f32(MIST_M); my = (f32(C[1] - wy) + d2[..., 1] * sn - 5.0 * zz) / f32(MIST_M)
            n1 = cv2.remap(mist_t, (mx % MT).astype(f32), (my % MT).astype(f32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
            n2 = cv2.remap(mist_t2, ((mx * 2.3 + 300 + 0.4 * t) % MT).astype(f32), ((my * 2.3 + 700 + 3.0 * zz / MIST_M) % MT).astype(f32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
            return np.clip(0.55 + 0.5 * n1 + 0.25 * n2, 0.0, 2.2)

        if not low:                                                         # сверху: слой у самой воды
            s_c = np.clip((hc - 0.6 * MIST_H) / np.maximum(-dz2, 1e-4), 0, hit)
            dens_c = mdens(s_c)
        tau = np.zeros(dz2.shape, f32)
        for a_, b_ in zip(MIST_SEG[:-1], MIST_SEG[1:]):
            a2 = np.minimum(a_, hit); b2 = np.minimum(b_, hit)
            seg = b2 - a2
            if float(seg.max()) <= 0:
                continue
            za = np.maximum(hc + dz2 * a2, 0); zb = np.maximum(hc + dz2 * b2, 0)
            ea_ = np.exp(-za / MIST_H); eb_ = np.exp(-zb / MIST_H)
            integ = np.where(np.abs(dz2) > 2e-3, MIST_H / sdz * (ea_ - eb_), 0.5 * (ea_ + eb_) * seg)
            integ = np.clip(integ, 0, None) * (seg > 0)
            mid = 0.5 * (a_ + b_)
            near_k = float(smooth(25, 350, mid)) if hc < 10 else 1.0
            dens = mdens(np.minimum(mid, np.maximum(hit, a_))) if low else dens_c
            tau += (MIST_RHO * near_k) * dens * integ
        tau = cv2.GaussianBlur(tau, (0, 0), sigmaX=2.5, sigmaY=1.6)
        # отражение тумана в воде (луч после отражения снова проходит слой)
        sin_e = np.clip(-dz2, 0.012, 1)
        hx = (C[0] + d2[..., 0] * np.minimum(hitw, 2e4) - wx) / MIST_M; hy = (C[1] + d2[..., 1] * np.minimum(hitw, 2e4) - wy) / MIST_M
        nh_ = cv2.remap(mist_t, (hx % MT).astype(f32), (hy % MT).astype(f32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        nh_ = cv2.GaussianBlur(nh_, (0, 0), sigmaX=2.0, sigmaY=1.6)
        tau_r = MIST_RHO * MIST_H / sin_e * np.clip(0.55 + 0.5 * nh_, 0, 2.2) * (wat2 > 0.5) * (dz2 < 0)
        mr = np.clip((1 - np.exp(-np.clip(tau_r, 0, 6))) * np.clip(sth[..., 4] + sth[..., 2], 0, 1) * 0.8, 0, 0.45)
        ma = np.clip(1 - np.exp(-np.clip(tau, 0, 8)), 0, 0.8)
        mr = cv2.resize(mr.astype(f32), (OW, OH), interpolation=cv2.INTER_LINEAR)[..., None]
        ma = cv2.resize(ma.astype(f32), (OW, OH), interpolation=cv2.INTER_LINEAR)[..., None]
        DBG.update(ma=ma, mr=mr)
        fr = fr * (1 - mr) + MIST_COL * mr
        fr = fr * (1 - ma) + MIST_COL * ma
    # вода: медленная зыбь везде + рябь в пятнах ветра; мелкая неразличимая рябь — вертикальное размытие отражений
    wm = w_water > 0.5
    DBG.update(w_water=w_water, wclass=sth.copy())
    idx = np.flatnonzero(wm & (dzt < -1e-4))
    if os.environ.get('P3_NORIP'):
        idx = idx[:0]
    if idx.size:
        dzh = np.minimum(dth[..., 2], -1e-4); twh = hc / -dzh
        pu = ((C[0] + dth[..., 0] * twh - 1.6 * t * math.cos(TH_W)) / PATCH_M) % PT
        pv = ((C[1] + dth[..., 1] * twh - 1.6 * t * math.sin(TH_W)) / PATCH_M) % PT
        ph_ = cv2.remap(patch_t, pu.astype(f32), pv.astype(f32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        rough = smooth(P_THR - 0.45, P_THR + 0.55, ph_).astype(f32)
        rough = cv2.resize(rough, (OW, OH), interpolation=cv2.INTER_LINEAR).reshape(-1)[idx]
        dtf = dt.reshape(-1, 3)[idx]
        tw = (hc / -dtf[:, 2]).astype(f32)
        wpx = (C[0] + dtf[:, 0] * tw).astype(f32); wpy = (C[1] + dtf[:, 1] * tw).astype(f32)
        sin_e = -dtf[:, 2]
        mdep = (hc / (f * sin_e ** 2)).astype(f32); mlat = (tw / f).astype(f32)
        nh = np.maximum(np.hypot(dtf[:, 0], dtf[:, 1]), 1e-6)
        vhx, vhy = dtf[:, 0] / nh, dtf[:, 1] / nh
        sx = np.zeros_like(wpx); sy = np.zeros_like(wpx)
        rr = 0.10 + 0.90 * rough
        for lam_, th_, am_, ph0, kind in [(SW_LAM[i], SW_TH[i], SW_AMP[i], SW_PH[i], 0) for i in range(3)] + \
                                        [(RP_LAM[i], RP_TH[i], RP_AMP[i], RP_PH[i], 1) for i in range(6)]:
            kx, ky = math.cos(th_), math.sin(th_)
            pxl = lam_ / np.sqrt((kx * vhy - ky * vhx) ** 2 * mlat ** 2 + (kx * vhx + ky * vhy) ** 2 * mdep ** 2 + 1e-12)
            aa = np.clip((pxl - 3) / 6, 0, 1)
            om = math.sqrt(9.81 * 2 * math.pi / lam_ + 0.074 / 1000 * (2 * math.pi / lam_) ** 3)
            amp_ = am_ * aa * (rr if kind else 1.0)
            amp_ = np.minimum(amp_, pxl / (100.0 * f))         # без складок: сумма наклонов смещения < 1
            c = amp_ * np.cos(f32(2 * np.pi / lam_) * (f32(kx) * wpx + f32(ky) * wpy) - f32((om * t - ph0) % (2 * np.pi)))
            sx += c * kx; sy += c * ky
        s_al = sx * vhx + sy * vhy; s_lt = -sx * vhy + sy * vhx
        # поле смещений сглаживаем по горизонтали: в перспективе рябь видна как горизонтальные полосы
        DXY = np.zeros((OH * OW, 3), f32)
        DXY[idx, 0] = 2 * f * s_lt * sin_e; DXY[idx, 1] = 2 * f * s_al; DXY[idx, 2] = s_al * 4.0
        DXY = cv2.resize(DXY.reshape(OH, OW, 3), (OW // 2, OH // 2), interpolation=cv2.INTER_AREA)
        DXY = cv2.resize(cv2.GaussianBlur(DXY, (0, 0), sigmaX=3.0 * zoom, sigmaY=0.4), (OW, OH), interpolation=cv2.INTER_LINEAR)
        if os.environ.get('P3_NODISP'):
            DXY = DXY * 0
        DXY = DXY * EDGE_T                                       # у краёв кадра смещения нет
        mxs = xo - 0.5 + DXY[..., 0]; mys = yo - 0.5 + DXY[..., 1]
        fr = cv2.remap(fr, mxs.astype(f32), mys.astype(f32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        fr = fr * (1 + DXY[..., 2:3])
        # неразличимая рябь вдали: матовое пятно — отражение размыто по вертикали и светлее (больше неба)
        wb = np.zeros(OH * OW, f32)
        wb[idx] = (rough * (0.5 + 0.5 * np.clip((tw - 15) / 120, 0, 1))).astype(f32)
        wb = cv2.resize(wb.reshape(OH, OW), (OW // 4, OH // 4), interpolation=cv2.INTER_AREA)
        wb = cv2.resize(cv2.GaussianBlur(wb, (0, 0), 3.5), (OW, OH), interpolation=cv2.INTER_LINEAR)[..., None]
        if os.environ.get('P3_NOBLUR'):
            wb = wb * 0
        frh = cv2.resize(fr, (OW // 2, OH // 2), interpolation=cv2.INTER_AREA)
        b1 = cv2.resize(cv2.GaussianBlur(frh, (0, 0), sigmaX=0.75 + 0.75 * zoom, sigmaY=3 * zoom), (OW, OH), interpolation=cv2.INTER_LINEAR)
        b2 = cv2.resize(cv2.GaussianBlur(frh, (0, 0), sigmaX=1.5 + 1.0 * zoom, sigmaY=7 * zoom), (OW, OH), interpolation=cv2.INTER_LINEAR)
        fr = fr * (1 - np.clip(wb * 1.0, 0, 0.55)) + b1 * np.clip(wb * 1.0, 0, 0.55)
        fr = fr * (1 - wb * 0.3) + b2 * (wb * 0.3)
        fr = fr + wb * 0.10 * (HZC - fr)
    # глубина резкости у самой воды (низкие камеры)
    if hc < 2:
        near_w = np.zeros(OH * OW, f32)
        if idx.size:
            near_w[idx] = np.clip((25.0 - tw) / 20.0, 0, 1).astype(f32)
        near_w = cv2.GaussianBlur(near_w.reshape(OH, OW), (0, 0), 6)[..., None]
        fr = fr * (1 - near_w) + cv2.GaussianBlur(fr, (0, 0), 4.0) * near_w
    # птицы (редко, у каждого плана свои)
    if BIRDS:
        for B in BIRDS:
            over = np.zeros((OH, OW), np.uint8)
            x = B["x"](t) * OW; y = B["y"](t) * OH
            span = B["span"] * zoom
            flapping = any(a0 <= t < a1 for a0, a1 in B["flaps"])
            a_ = 0.55 * math.sin(2 * math.pi * B["fr"] * t) if flapping else -0.12 + 0.03 * math.sin(1.3 * t)
            ty = y - span * 0.42 * a_; my_ = y - span * 0.12 - span * 0.25 * a_
            pts = np.array([[x - span, ty], [x - span * .45, my_], [x, y], [x + span * .45, my_], [x + span, ty],
                            [x + span * .45, my_ + span * .09], [x, y + span * .12], [x - span * .45, my_ + span * .09]], np.float32)
            cv2.fillPoly(over, [np.round(pts * 16).astype(np.int32)], 255, cv2.LINE_AA, shift=4)
            a2_ = (over.astype(f32) / 255.0 * 0.85)[..., None]
            fr = fr * (1 - a2_) + np.array(B["col"], f32) * a2_
    # свечение ярких мест (снег)
    small = cv2.resize(fr, (OW // 4, OH // 4), interpolation=cv2.INTER_AREA)
    hi = np.clip(small - 0.72, 0, None)
    glow = cv2.GaussianBlur(hi, (0, 0), 10) * 0.55 + cv2.GaussianBlur(hi, (0, 0), 30) * 0.35
    fr = fr + cv2.resize(glow, (OW, OH), interpolation=cv2.INTER_LINEAR) * np.array([1.0, 0.93, 0.9], f32)
    amt = 0.15 + 0.7 * max(zoom - 1.0, 0)
    fr = fr + amt * (fr - cv2.GaussianBlur(fr, (0, 0), 1.1))
    # грейдинг
    gain, gam, sat = GR
    x = np.clip(fr * gain, 0, 1.2)
    x = np.clip(x, 0, 1) ** gam
    x = x + 0.09 * (x - x * x) * (2 * x - 0.75)
    m = x.mean(-1, keepdims=True); x = m + (x - m) * sat
    x = x * np.array([1.012, 1.0, 0.988], f32) * VIG
    # затемнение в начале фильма и в конце
    if SI == 0:
        x = x * float(np.clip(t / 1.2, 0, 1) ** 1.3)
    if SI == len(SHOTS) - 1:
        x = x * float(np.clip((DUR - t) / 1.6, 0, 1) ** 1.3)
    return np.clip(x, 0, 1)


if os.environ.get("P3_CHECK"):
    for t in np.arange(0, DUR + 0.01, 2.0):
        C, R, f = cam_at(t); u_, v_, _ = warp_maps(C, R, f, xh, yh)
        print(f"t={t:4.1f} out-of-frame {(((u_ < 0) | (u_ > WS) | (v_ < 0) | (v_ > HS)).mean() * 100):.2f}%", flush=True)
    sys.exit(0)
if PREVIEW:
    for t in PREVIEW:
        t0 = time.time(); fr = make_frame(t)
        cv2.imwrite(f"{OUT}_{t:04.1f}.jpg", (fr[..., ::-1] * 255 + 0.5).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 92])
        print(f"frame {t} {time.time() - t0:.2f}s", flush=True)
else:
    tmp = OUT[:-4] + ".part.mp4"
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{OW}x{OH}",
                           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "15",
                           "-pix_fmt", "yuv420p", "-threads", "1", tmp], stdin=subprocess.PIPE)
    n = int(DUR * FPS); t0 = time.time()
    for k in range(n):
        fr = make_frame(k / FPS) * 255 + rng.random((OH, OW, 3), dtype=f32) - 0.5
        ff.stdin.write(np.clip(fr + 0.5, 0, 255).astype(np.uint8).tobytes())
        if k % 30 == 0:
            print(f"{NAME} frame {k}/{n} {time.time() - t0:.0f}s", flush=True)
    ff.stdin.close(); ff.wait()
    if ff.returncode == 0:
        os.replace(tmp, OUT); print("done", OUT, flush=True)
