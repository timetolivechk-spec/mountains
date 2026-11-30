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
MV = SH["move"]
EL = SH["el"]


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
mist_t = spectral(MT, MT, 2.8, 0.35, 1.0, 8)
mist_t = np.clip(0.8 + 0.5 * mist_t, 0.08, 1.9).astype(f32)
MIST_M = 6000.0 / MT
MIST = {0: (1.0, 0.00013), 1: (0.0, 0.0), 2: (1.0, 0.00013), 3: (0.8, 0.00009), 4: (0.7, 0.00008),
        5: (1.0, 0.00011), 6: (0.45, 0.00006), 7: (0.4, 0.00005)}[SI]
MIST_COL = np.array([0.90, 0.84, 0.86], f32) * (1 + 0.04 * EL) * np.array([1.0, 1.0 + 0.008 * EL, 1.0 + 0.012 * EL], f32)
HM = 85.0

# ---------- рябь ----------
NW = 9
lam = np.exp(rng.uniform(np.log(0.35), np.log(4.5), NW)).astype(f32)
th = np.radians(20 + rng.normal(0, 38, NW))
amp = (0.0022 * (lam / 1.0) ** 0.25).astype(f32)
phs = rng.uniform(0, 2 * np.pi, NW)
omg = np.sqrt(9.81 * 2 * np.pi / lam)
RINGS = {0: [(14, 38, 1.2), (-22, 62, 5.0)], 2: [(6, 22, 2.0), (-14, 40, 9.0)], 6: [(30, 260, 4.0)]}.get(SI, [])
RINGS = [(C0[0] + a, C0[1] + b, t0) for a, b, t0 in RINGS]

# ---------- птицы (экранные координаты) ----------
BIRDS = {0: (0.05, 0.20, 0.032, 1), 2: (0.70, 0.16, -0.028, 1), 4: (0.10, 0.18, 0.030, 1), 6: (0.12, 0.22, 0.026, 1), 7: (0.85, 0.24, -0.020, 1)}.get(SI)

# ---------- грейдинг по времени суток ----------
GR = {0: (1.18, 0.88, 1.06), 1: (1.08, 0.94, 1.05), 2: (1.10, 0.92, 1.06), 3: (1.08, 0.95, 1.06),
      4: (1.06, 0.95, 1.07), 5: (1.06, 0.96, 1.06), 6: (1.04, 0.97, 1.07), 7: (1.03, 0.98, 1.06)}[SI]

yo, xo = np.meshgrid(np.arange(OH, dtype=f32) + 0.5, np.arange(OW, dtype=f32) + 0.5, indexing="ij")
VIG = (1 - 0.2 * (((xo - OW / 2) / (OW * 0.62)) ** 2 + ((yo - OH / 2) / (OH * 0.75)) ** 2)).clip(0.6, 1)[..., None].astype(f32)


def cam_at(t):
    p = t / DUR; p = p * p * (3 - 2 * p)
    C = C0 + np.array(MV["d"], np.float64) * p
    R = rotm(SH["yaw"] + MV["yaw"] * p, SH["pitch"] + MV["pitch"] * p)
    z = MV["z0"] + (MV["z1"] - MV["z0"]) * p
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
    us, vs = us.astype(f32), vs.astype(f32)
    for _ in range(3):
        dep = cv2.remap(DEPTH, us, vs, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
        dsrc = dirs_from(us, vs, WS, HS, FS, RS)
        P = C0.astype(f32) + dsrc * dep[..., None]
        ut, vt = proj(P, C, R, f, OW, OH)
        k = FS / f
        us = (us + (xg - ut) * k).astype(f32); vs = (vs + (yg - vt) * k).astype(f32)
    return us, vs, dt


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
    # туман-слой над водой: путь луча внутри слоя (с отражением)
    if MIST[0] > 0:
        h2, w2 = OH // 2, OW // 2
        d2 = dth; dist2 = disth
        wat2 = sth[..., 1] + sth[..., 2]; sky2 = sth[..., 0]
        dz2 = d2[..., 2]
        sdz = np.where(np.abs(dz2) < 1e-5, 1e-5, dz2)
        s_a = (0 - hc) / sdz; s_b = (HM - hc) / sdz
        s0 = np.maximum(np.minimum(s_a, s_b), 0); s1 = np.maximum(s_a, s_b)
        s1 = np.where(dz2 > 0, np.where(hc < HM, s_b, s1), s1)
        s0 = np.where((dz2 > 0) & (hc < HM), 0, s0)
        hit = np.where(wat2 > 0.5, np.where(dz2 < 0, -hc / np.minimum(dz2, -1e-5), 1e9),
                       np.where(sky2 > 0.5, 1e9, dist2))
        near = 700.0 if hc < 10 else 0.0
        L = np.clip(np.minimum(s1, hit) - np.maximum(s0, near), 0, 12000)
        up = np.where(wat2 > 0.5, np.clip(HM / np.maximum(-dz2, 1e-4), 0, 12000), 0) * (hc < HM)
        L = L + up * 0.8
        mid = np.clip((np.maximum(s0, near) + np.minimum(s1, hit)) * 0.5, 0, 20000)
        mx = (C[0] + d2[..., 0] * mid - 1.6 * t * 30) / MIST_M; my = (C[1] + d2[..., 1] * mid) / (MIST_M * 2.5)
        n1 = cv2.remap(mist_t, (mx % MT).astype(f32), (my % MT).astype(f32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        n2 = cv2.remap(mist_t, ((mx * 2.7 + 400) % MT).astype(f32), ((my * 1.9 + 100) % MT).astype(f32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        ma = np.clip((1 - np.exp(-MIST[1] * L)) * MIST[0] * (0.6 * n1 + 0.4 * n2), 0, 0.6)
        ma = cv2.resize(ma.astype(f32), (OW, OH), interpolation=cv2.INTER_LINEAR)[..., None]
        fr = fr * (1 - ma) + MIST_COL * ma
    # рябь на воде (геометрия текущей камеры)
    wm = w_water > 0.5
    idx = np.flatnonzero(wm & (dzt < -1e-4))
    if idx.size:
        dtf = dt.reshape(-1, 3)[idx]
        tw = hc / -dtf[:, 2]
        wpx = C[0] + dtf[:, 0] * tw; wpy = C[1] + dtf[:, 1] * tw
        sin_e = -dtf[:, 2]
        mdep = hc / (f * sin_e ** 2); mlat = tw / f
        nh = np.maximum(np.hypot(dtf[:, 0], dtf[:, 1]), 1e-6)
        vhx, vhy = dtf[:, 0] / nh, dtf[:, 1] / nh
        calm = (np.exp(-tw / 900.0) * 0.8 + 0.2 * np.exp(-tw / 4000.0)) * (1.0 if hc < 20 else 0.6)
        sx = np.zeros_like(wpx); sy = np.zeros_like(wpx)
        for i in range(NW):
            kx, ky = math.cos(th[i]), math.sin(th[i])
            pxl = lam[i] / np.sqrt((kx * vhy - ky * vhx) ** 2 * mlat ** 2 + (kx * vhx + ky * vhy) ** 2 * mdep ** 2 + 1e-12)
            aa = np.clip((pxl - 4) / 8, 0, 1)
            c = amp[i] * aa * np.cos(2 * np.pi / lam[i] * (kx * wpx + ky * wpy) - omg[i] * t + phs[i])
            sx += c * kx; sy += c * ky
        for (cx, cy, t0) in RINGS:
            if t < t0:
                continue
            rr = np.hypot(wpx - cx, wpy - cy) + 1e-3
            Rr = 0.9 * (t - t0) + 0.2
            env = np.exp(-((rr - Rr) / 0.9) ** 2) * 0.05 / np.sqrt(1 + Rr) * math.exp(-(t - t0) / 6.0)
            aa = np.clip((0.75 / np.maximum(mdep, 1e-6) - 3) / 6, 0, 1)
            dh_ = env * np.cos(2 * np.pi * (rr - Rr) / 0.75) * aa
            sx += dh_ * (wpx - cx) / rr; sy += dh_ * (wpy - cy) / rr
        sx *= calm; sy *= calm
        s_al = sx * vhx + sy * vhy; s_lt = -sx * vhy + sy * vhx
        mxs = xo.copy() - 0.5; mys = yo.copy() - 0.5
        mxf = mxs.reshape(-1); myf = mys.reshape(-1)
        hz = OH / 2 + f * math.tan(math.asin(float(np.clip(-R[2, 2] if False else 0, -1, 1))))  # не используется
        mxf[idx] += (2 * f * s_lt * sin_e).astype(f32)
        myf[idx] += (f * s_al).astype(f32)
        # не берём пиксели выше кромки воды
        fr = cv2.remap(fr, mxs, mys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        sh = np.zeros(OH * OW, f32); sh[idx] = (s_al * 9.0).astype(f32)
        fr = fr * (1 + sh.reshape(OH, OW)[..., None])
    # глубина резкости у самой воды (низкие камеры)
    if hc < 2:
        near_w = np.zeros(OH * OW, f32)
        if idx.size:
            near_w[idx] = np.clip((25.0 - tw) / 20.0, 0, 1).astype(f32)
        near_w = cv2.GaussianBlur(near_w.reshape(OH, OW), (0, 0), 6)[..., None]
        fr = fr * (1 - near_w) + cv2.GaussianBlur(fr, (0, 0), 4.0) * near_w
    # птицы
    if BIRDS:
        bx0, by0, spd, _ = BIRDS
        over = np.zeros((OH, OW), np.uint8)
        for (ox, oy, sz, ph) in [(0, 0, 1, 0), (-0.035, 0.018, .9, 1.3), (-0.06, -0.012, .85, 2.1), (-0.085, 0.03, .8, .7), (-0.11, 0.004, .78, 2.8)]:
            x = (bx0 + spd * t + ox * np.sign(spd)) * OW
            y = (by0 + oy + 0.006 * math.sin(0.6 * t + ph) - 0.003 * t) * OH
            span = 31 * sz
            flap = math.sin(2 * math.pi * 2.6 * t + ph); glide = 0.5 + 0.5 * math.sin(0.9 * t + ph)
            a_ = 0.55 * flap * (1 - 0.7 * glide)
            ty = y - span * 0.42 * a_; my_ = y - span * 0.12 - span * 0.25 * a_
            pts = np.array([[x - span, ty], [x - span * .45, my_], [x, y], [x + span * .45, my_], [x + span, ty],
                            [x + span * .45, my_ + span * .09], [x, y + span * .1], [x - span * .45, my_ + span * .09]], np.float32)
            cv2.fillPoly(over, [np.round(pts * 16).astype(np.int32)], 255, cv2.LINE_AA, shift=4)
        a_ = (over.astype(f32) / 255.0 * 0.8)[..., None]
        fr = fr * (1 - a_) + np.array([0.19, 0.18, 0.23], f32) * a_
    # свечение ярких мест (снег)
    small = cv2.resize(fr, (OW // 4, OH // 4), interpolation=cv2.INTER_AREA)
    hi = np.clip(small - 0.72, 0, None)
    glow = cv2.GaussianBlur(hi, (0, 0), 10) * 0.55 + cv2.GaussianBlur(hi, (0, 0), 30) * 0.35
    fr = fr + cv2.resize(glow, (OW, OH), interpolation=cv2.INTER_LINEAR) * np.array([1.0, 0.93, 0.9], f32)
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
