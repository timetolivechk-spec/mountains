"""Оживление кадра: небо и облака, дымка, туман над водой, рябь, птицы, наезд камеры.
Режимы:
  python3 post.py preview <beauty> <data> <sky> <crop> <out_prefix> <t1,t2,...>   — отдельные кадры PNG
  python3 post.py video   <beauty> <data> <sky> <crop> <out.mp4> <frame0> <frame1> — кусок видео 4K
"""
import sys, math, subprocess
import numpy as np
import cv2
from PIL import Image

MODE, BEAUTY, DATA, SKY, CROP = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], float(sys.argv[5])
FPS, DUR = 30, 10.0
rng = np.random.default_rng(21)

# ---------------- загрузка ----------------
def load16(p, mode=cv2.IMREAD_UNCHANGED):
    a = cv2.imread(p, mode)
    a = a.astype(np.float32) / (65535.0 if a.dtype == np.uint16 else 255.0)
    if a.ndim == 3:
        a = a[..., [2, 1, 0, 3]] if a.shape[2] == 4 else a[..., ::-1]
    return np.ascontiguousarray(a)

beauty = load16(BEAUTY)[..., :3]
H0, W0 = beauty.shape[:2]
data = load16(DATA)
dd = data[..., :3]
dlin = np.where(dd <= 0.04045, dd / 12.92, ((dd + 0.055) / 1.055) ** 2.4)   # обратно в линейные
DIST = dlin[..., 0] * 30000.0
ZW = dlin[..., 1] * 4000.0 - 50.0
REFL = np.clip(dlin[..., 2], 0, 1)          # доля луча, отражённого водой и попавшего в рельеф
ALPHA = data[..., 3]
oldsky = cv2.resize(load16(SKY)[..., :3], (W0, H0), interpolation=cv2.INTER_CUBIC)

# ---------------- камера ----------------
LENS = 26.0 / CROP
F = LENS / 36.0 * W0
PITCH, YAW = math.radians(4.0), math.radians(-1.0)
CAMP = np.array([-60.0, 380.0, 3.6])
ax = math.radians(90) + PITCH
Rx = np.array([[1, 0, 0], [0, math.cos(ax), -math.sin(ax)], [0, math.sin(ax), math.cos(ax)]])
Rz = np.array([[math.cos(YAW), -math.sin(YAW), 0], [math.sin(YAW), math.cos(YAW), 0], [0, 0, 1]])
R = Rz @ Rx
jj, ii = np.meshgrid(np.arange(W0, dtype=np.float32) + 0.5, np.arange(H0, dtype=np.float32) + 0.5)
vc = np.stack([jj - W0 / 2, H0 / 2 - ii, np.full_like(jj, -F)], -1)
DIR = vc @ R.T.astype(np.float32)
DIR /= np.linalg.norm(DIR, axis=-1, keepdims=True)
DZ = DIR[..., 2]
HORIZON = H0 / 2 + F * math.tan(PITCH)

# зеркальное направление для воды и его проекция в кадр
MDIR = DIR * np.array([1, 1, -1], np.float32)
mc = MDIR @ R.astype(np.float32)               # обратно в систему камеры
MAPX = (W0 / 2 + F * mc[..., 0] / -mc[..., 2]).astype(np.float32)
MAPY = (H0 / 2 - F * mc[..., 1] / -mc[..., 2]).astype(np.float32)

WATER = (DZ < 0).astype(np.float32)          # ниже горизонта — вода
SKYF = np.clip(1 - ALPHA, 0, 1) * (1 - WATER)                 # прямое небо
WSKYF = np.clip(ALPHA - REFL, 0, 1) * WATER                   # вода, отражающая небо
TERR_DIRECT = np.clip(ALPHA, 0, 1) * (1 - WATER)


def smooth(a, b, t):
    t = np.clip((t - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


# ---------------- новое небо: рассветный «пояс Венеры» ----------------
SUN_AZ, SUN_EL = -128.0, 3.6
ANTI_AZ = SUN_AZ + 180


def sky_color(d):
    e = np.degrees(np.arcsin(np.clip(d[..., 2], -1, 1)))
    az = np.degrees(np.arctan2(d[..., 0], d[..., 1]))
    da = np.radians(((az - ANTI_AZ + 180) % 360) - 180)
    pink = 0.55 + 0.45 * np.cos(da)
    top = np.array([0.26, 0.39, 0.66], np.float32)
    midc = np.array([0.56, 0.66, 0.84], np.float32)
    belt = np.array([0.97, 0.78, 0.76], np.float32)
    shadow = np.array([0.56, 0.60, 0.75], np.float32)
    t = smooth(6, 58, e)[..., None]
    col = midc * (1 - t) + top * t
    b = (pink * np.exp(-((e - 7.5) / 6.0) ** 2) * 0.78)[..., None]
    col = col * (1 - b) + belt * b
    s = ((1 - smooth(0.3, 3.5, e)) * 0.75)[..., None]
    col = col * (1 - s) + shadow * s
    # тёплое свечение со стороны солнца (слева, за кадром)
    ds = np.radians(((az - SUN_AZ + 180) % 360) - 180)
    ang = np.degrees(np.arccos(np.clip(np.cos(ds) * np.cos(np.radians(e - SUN_EL)), -1, 1)))
    col += (np.exp(-ang / 38.0) * 0.30 * (1 - smooth(2, 25, e)))[..., None] * np.array([1.0, 0.72, 0.52], np.float32)
    return col.astype(np.float32)


NEWSKY = sky_color(DIR)
NEWSKY_M = sky_color(MDIR)
OLD_M = cv2.remap(oldsky, MAPX, np.clip(MAPY, 0, H0 - 1), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
ratio = NEWSKY / np.maximum(oldsky, 0.05)
ratio_m = NEWSKY_M / np.maximum(OLD_M, 0.05)
img = beauty * (1 + SKYF[..., None] * (ratio - 1))
img = img * (1 + WSKYF[..., None] * (ratio_m - 1))

# смягчаем линию дальнего берега
_bl = cv2.GaussianBlur(img, (1, 11), sigmaX=0.1, sigmaY=3.0)
_w = np.exp(-(((np.arange(H0, dtype=np.float32) + 0.5) - HORIZON) / 4.0) ** 2)[:, None, None] * 0.9
img = img * (1 - _w) + _bl * _w * 0.96

# Френель воды (для отражения облаков)
FRES = (0.02 + 0.98 * (1 - np.abs(DZ)) ** 5).astype(np.float32) * WATER

# ---------------- дымка (воздушная перспектива) ----------------
dirh = DIR.copy(); dirh[..., 2] = math.sin(math.radians(1.8))
HAZE = sky_color(dirh / np.linalg.norm(dirh, axis=-1, keepdims=True)) * 1.02
fog = (1 - np.exp(-DIST / 15000.0)) * (0.45 + 0.55 * np.exp(-np.maximum(ZW, 0) / 2600.0))
fogw = fog * np.clip(TERR_DIRECT + REFL * WATER, 0, 1) * 0.92
alpen = (smooth(1700, 3600, ZW) * np.clip(TERR_DIRECT + REFL * WATER, 0, 1))[..., None]
img = img * (1 + alpen * np.array([0.07, -0.03, -0.015], np.float32))
img = img * (1 - fogw[..., None]) + HAZE * fogw[..., None]

# ---------------- текстуры облаков и тумана (спектральный шум, бесшовный) ----------------
def spectral(n, m, beta, sx=1.0, sy=1.0, seed=0):
    r = np.random.default_rng(seed)
    ky = np.fft.fftfreq(n)[:, None] * sy
    kx = np.fft.rfftfreq(m)[None, :] * sx
    k = np.sqrt(kx ** 2 + ky ** 2); k[0, 0] = 1
    amp = k ** (-beta / 2); amp[0, 0] = 0
    ph = r.random((n, m // 2 + 1)) * 2 * np.pi
    f = np.fft.irfft2(amp * np.exp(1j * ph), s=(n, m))
    f = (f - f.mean()) / f.std()
    return f.astype(np.float32)


CT = 2048
cl = spectral(CT, CT, 3.2, sx=0.35, sy=1.0, seed=3) + 0.35 * spectral(CT, CT, 2.2, sx=0.5, sy=1.0, seed=4)
cl = (cl - cl.min()) / (cl.max() - cl.min())
CL_DENS = smooth(0.52, 0.80, cl)
# освещённость облака со стороны солнца
shift = np.roll(cl, (6, 10), axis=(0, 1))
CL_LIT = np.clip(0.55 + 6.0 * (cl - shift), 0, 1)
CL_M = 70000.0 / CT                 # метров на тексель

HC = 4200.0
def cloud_uv(d):
    t = HC / np.maximum(d[..., 2], 0.004)
    px = d[..., 0] * t; py = d[..., 1] * t
    return px, py, t

CPX, CPY, CT_ = cloud_uv(DIR)
MCPX, MCPY, MCT_ = cloud_uv(MDIR)
CFADE = np.exp(-CT_ / 60000.0) * smooth(0.4, 3.0, np.degrees(np.arcsin(np.clip(DZ, -1, 1))))
MCFADE = np.exp(-MCT_ / 60000.0) * smooth(0.4, 3.0, np.degrees(np.arcsin(np.clip(-DZ, -1, 1))))
CVIS = (SKYF * CFADE).astype(np.float32)
MCVIS = (WSKYF * MCFADE * FRES / np.maximum(FRES.max(), 1e-3)).astype(np.float32)
# сила отражения облаков в воде — по яркости отражённого неба
MCVIS = (WSKYF * MCFADE * np.clip(img.mean(-1) / np.maximum(NEWSKY_M.mean(-1), 1e-3), 0, 1)).astype(np.float32)

# туман: текстура в координатах (азимут, высота над горизонтом)
MT_W, MT_H = 4096, 768
mist_tex = spectral(MT_H, MT_W, 3.0, sx=0.32, sy=1.0, seed=8)
mist_tex = np.clip(0.8 + 0.45 * mist_tex, 0.1, 1.8).astype(np.float32)
AZ = np.degrees(np.arctan2(DIR[..., 0], DIR[..., 1])).astype(np.float32)
EABS = np.degrees(np.arcsin(np.abs(DZ))).astype(np.float32)
MU = ((AZ + 70) / 140 * MT_W).astype(np.float32)
MV = (EABS / 10.0 * MT_H).astype(np.float32)
HM, HCAM, D0, SIG = 90.0, CAMP[2], 900.0, 0.00010
Lray = (HM - HCAM) / np.maximum(np.sin(np.radians(EABS)), 1e-4)
hit = np.where((TERR_DIRECT + REFL * WATER) > 0.5, DIST, 1e9)
L = np.clip(np.minimum(Lray, hit) - D0, 0, 9000)
MIST_BASE = (1 - np.exp(-SIG * L)).astype(np.float32)
MIST_COL = np.array([0.88, 0.85, 0.89], np.float32)

# ---------------- рябь на воде ----------------
tw = HCAM / np.maximum(-DZ, 1e-4)
WPX = (CAMP[0] + DIR[..., 0] * tw).astype(np.float32)
WPY = (CAMP[1] + DIR[..., 1] * tw).astype(np.float32)
sin_e = np.maximum(-DZ, 1e-4)
M_DEPTH = HCAM / (F * sin_e ** 2)             # метров на пиксель вглубь
M_LAT = tw / F
view_h = DIR[..., :2] / np.maximum(np.linalg.norm(DIR[..., :2], axis=-1, keepdims=True), 1e-6)
calm = np.exp(-tw / 900.0) * 0.8 + 0.2 * np.exp(-tw / 4000.0)
wmask = WATER > 0.5
idx = np.nonzero(wmask.ravel())[0]
wpx, wpy = WPX.ravel()[idx], WPY.ravel()[idx]
mdep, mlat = M_DEPTH.ravel()[idx], M_LAT.ravel()[idx]
vhx, vhy = view_h[..., 0].ravel()[idx], view_h[..., 1].ravel()[idx]
calmv = calm.ravel()[idx].astype(np.float32)
sinv = sin_e.ravel()[idx]
NW = 9
lam = np.exp(rng.uniform(np.log(0.35), np.log(4.5), NW))
th = np.radians(20 + rng.normal(0, 38, NW))
amp = 0.0022 * (lam / 1.0) ** 0.25
ph = rng.uniform(0, 2 * np.pi, NW)
omega = np.sqrt(9.81 * 2 * np.pi / lam)
RINGS = [(CAMP[0] + 14, CAMP[1] + 38, 1.2), (CAMP[0] - 22, CAMP[1] + 62, 5.0)]


def ripple_offsets(t):
    sx = np.zeros_like(wpx); sy = np.zeros_like(wpx)
    for i in range(NW):
        kx, ky = math.cos(th[i]), math.sin(th[i])
        # антиалиасинг: волна не короче ~4 пикселей на экране
        pxlen = lam[i] / np.sqrt((kx * vhy - ky * vhx) ** 2 * mlat ** 2 + (kx * vhx + ky * vhy) ** 2 * mdep ** 2 + 1e-12)
        aa = np.clip((pxlen - 4) / 8, 0, 1)
        c = amp[i] * aa * np.cos(2 * np.pi / lam[i] * (kx * wpx + ky * wpy) - omega[i] * t + ph[i])
        sx += c * kx; sy += c * ky
    for (cx, cy, t0) in RINGS:
        if t < t0:
            continue
        rr = np.hypot(wpx - cx, wpy - cy) + 1e-3
        Rr = 0.9 * (t - t0) + 0.2
        lr = 0.75
        env = np.exp(-((rr - Rr) / 0.9) ** 2) * 0.05 / np.sqrt(1 + Rr) * math.exp(-(t - t0) / 6.0)
        pxlen = lr / np.maximum(mdep, 1e-6)
        aa = np.clip((pxlen - 3) / 6, 0, 1)
        dh = env * np.cos(2 * np.pi * (rr - Rr) / lr) * aa
        sx += dh * (wpx - cx) / rr; sy += dh * (wpy - cy) / rr
    sx *= calmv; sy *= calmv
    s_along = sx * vhx + sy * vhy
    s_lat = -sx * vhy + sy * vhx
    dy = 2 * F * s_along * 0.5
    dx = 2 * F * s_lat * sinv
    return dx.astype(np.float32), dy.astype(np.float32), s_along.astype(np.float32)


BASEX, BASEY = jj - 0.5, ii - 0.5
HROW = HORIZON + 2
NSM_MEAN = NEWSKY_M.mean(-1, keepdims=True)
CPX, CPY, MCPX, MCPY = (a.astype(np.float32) for a in (CPX, CPY, MCPX, MCPY))
import gc
for _n in ["vc", "mc", "DIR", "MDIR", "DZ", "dlin", "dd", "data", "oldsky", "OLD_M", "ratio", "ratio_m", "beauty",
           "NEWSKY", "NEWSKY_M", "HAZE", "dirh", "fog", "fogw", "alpen", "Lray", "hit", "L", "tw", "WPX", "WPY", "sin_e",
           "M_DEPTH", "M_LAT", "view_h", "calm", "CT_", "MCT_", "CFADE", "MCFADE", "AZ", "EABS", "jj", "ii", "FRES",
           "SKYF", "WSKYF", "TERR_DIRECT", "DIST", "ZW", "REFL", "ALPHA", "WATER", "MAPX", "MAPY", "wmask", "cl", "shift"]:
    globals().pop(_n, None)
gc.collect()


def birds_layer(frame, t, scale):
    """Стая из 6 птиц летит слева направо в верхней части неба."""
    Hh, Ww = frame.shape[:2]
    over = np.zeros((Hh, Ww), np.uint8)
    flock = [(0.0, 0.0, 1.0, 0.0), (-0.035, 0.018, 0.9, 1.3), (-0.06, -0.012, 0.85, 2.1),
             (-0.085, 0.03, 0.8, 0.7), (-0.11, 0.004, 0.78, 2.8), (-0.13, 0.04, 0.7, 1.9)]
    for (ox, oy, sz, phase) in flock:
        x = (0.05 + 0.032 * t + ox) * Ww
        y = (0.20 + oy + 0.006 * math.sin(0.6 * t + phase) - 0.004 * t) * Hh
        span = 46 * sz * scale
        flap = math.sin(2 * math.pi * 2.6 * t + phase)
        glide = 0.5 + 0.5 * math.sin(0.9 * t + phase)
        a = (0.55 * flap) * (1 - 0.7 * glide)
        tipy = y - span * 0.42 * a
        midy = y - span * 0.12 - span * 0.25 * a
        pts = np.array([[x - span, tipy], [x - span * 0.45, midy], [x, y], [x + span * 0.45, midy],
                        [x + span, tipy], [x + span * 0.45, midy + span * 0.09], [x, y + span * 0.10],
                        [x - span * 0.45, midy + span * 0.09]], np.float32)
        cv2.fillPoly(over, [np.round(pts * 16).astype(np.int32)], 255, cv2.LINE_AA, shift=4)
    a = (over.astype(np.float32) / 255.0 * 0.82)[..., None]
    col = np.array([0.20, 0.19, 0.24], np.float32)
    return frame * (1 - a) + col * a


def grade(x):
    # мягкий контраст, тёплые света, лёгкая виньетка
    x = np.clip(x, 0, 1)
    x = x + 0.10 * (x - x * x) * (2 * x - 0.7)
    m = x.mean(-1, keepdims=True)
    x = m + (x - m) * 1.08
    x = x * np.array([1.015, 1.0, 0.985], np.float32)
    return x


VIG = None


def make_frame(t, out_w=3840, out_h=2160):
    global VIG
    f = img.copy()
    # облака (+ их отражение)
    drift = np.float32(9.0 * t)
    u = (CPX + drift) / CL_M % CT; v = (CPY + 0.4 * drift) / CL_M % CT
    dens = cv2.remap(CL_DENS, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    lit = cv2.remap(CL_LIT, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    ccol = (np.array([0.70, 0.64, 0.78], np.float32) * (1 - lit[..., None]) + np.array([1.0, 0.82, 0.78], np.float32) * lit[..., None])
    ca = (dens * CVIS * 0.85)[..., None]
    f = f * (1 - ca) + ccol * ca
    um = (MCPX + drift) / CL_M % CT; vm = (MCPY + 0.4 * drift) / CL_M % CT
    densm = cv2.remap(CL_DENS, um.astype(np.float32), vm.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    litm = cv2.remap(CL_LIT, um.astype(np.float32), vm.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    ccolm = (np.array([0.70, 0.64, 0.78], np.float32) * (1 - litm[..., None]) + np.array([1.0, 0.82, 0.78], np.float32) * litm[..., None])
    cam_ = (densm * MCVIS * 0.85)[..., None]
    f = f * (1 - cam_) + ccolm * (cam_ * np.clip(f.mean(-1, keepdims=True) / np.maximum(NSM_MEAN, 1e-3), 0, 1))
    # туман над водой, медленно плывёт вправо
    mu = (MU - 26.0 * t) % MT_W
    mv = np.clip(MV + 0.0, 0, MT_H - 1)
    mt = cv2.remap(mist_tex, mu.astype(np.float32), mv.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    mt2 = cv2.remap(mist_tex, ((MU * 2.3 + 41.0 * t) % MT_W).astype(np.float32), np.clip(MV * 1.7 + 200, 0, MT_H - 1).astype(np.float32),
                    cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    ma = np.clip(MIST_BASE * (0.6 * mt + 0.4 * mt2), 0, 0.6)[..., None]
    f = f * (1 - ma) + MIST_COL * ma
    # рябь: искажаем отражение
    dx, dy, sl = ripple_offsets(t)
    mx = BASEX.copy(); my = BASEY.copy()
    mxf = mx.ravel(); myf = my.ravel()
    mxf[idx] += dx; myf[idx] = np.maximum(myf[idx] + dy, HROW)
    f = cv2.remap(f, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    sh = np.zeros(H0 * W0, np.float32); sh[idx] = sl * 9.0
    f = f * (1 + sh.reshape(H0, W0)[..., None])
    # наезд камеры: плавно, с замедлением на концах
    p = t / DUR
    p = p * p * (3 - 2 * p)
    s0 = out_w / W0
    s = s0 + (1.0 - s0) * p
    cx, cy = W0 / 2, H0 * 0.49
    M = np.array([[s, 0, out_w / 2 - s * cx], [0, s, out_h / 2 - s * cy]], np.float32)
    f = cv2.warpAffine(f, M, (out_w, out_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    f = birds_layer(f, t, out_w / 3840)
    f = grade(f)
    if VIG is None:
        yy, xx = np.mgrid[0:out_h, 0:out_w].astype(np.float32)
        VIG = (1 - 0.22 * (((xx - out_w / 2) / (out_w * 0.62)) ** 2 + ((yy - out_h / 2) / (out_h * 0.75)) ** 2)).clip(0.6, 1)[..., None]
    f = f * VIG
    return np.clip(f, 0, 1)


if MODE == "preview":
    prefix = sys.argv[6]
    for ts in sys.argv[7].split(","):
        t = float(ts)
        fr = make_frame(t, int(round(W0 / CROP / 2)) * 2, int(round(H0 / CROP / 2)) * 2)
        Image.fromarray((fr * 255 + 0.5).astype(np.uint8)).save(f"{prefix}_{t:04.1f}.png")
        print("saved", t)
elif MODE == "video":
    out, f0, f1 = sys.argv[6], int(sys.argv[7]), int(sys.argv[8])
    tmp = out[:-4] + ".part.mp4"
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                           "-s", "3840x2160", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast",
                           "-crf", "18", "-maxrate", "60M", "-bufsize", "120M", "-pix_fmt", "yuv420p", "-x264-params", "keyint=60",
                           "-movflags", "+faststart", tmp], stdin=subprocess.PIPE)
    for k in range(f0, f1):
        fr = make_frame(k / FPS)
        tk = k / FPS
        fr = fr * float(np.clip(min(tk / 0.6, (DUR - tk) / 1.0), 0, 1) ** 1.3)
        # дизеринг перед 8 битами — без полос на градиенте неба
        fr = fr * 255 + rng.random(fr.shape, dtype=np.float32) - 0.5
        ff.stdin.write(np.clip(fr + 0.5, 0, 255).astype(np.uint8).tobytes())
        if k % 15 == 0:
            print("frame", k, flush=True)
    ff.stdin.close(); ff.wait()
    if ff.returncode == 0:
        import os; os.replace(tmp, out)
        print("done", out)
