"""Рельеф: горное озеро в окружении леса, за ним — заснеженный хребет.
Сохраняет сетку высот, цвета вершин и позиции деревьев в terrain.npz."""
import numpy as np
from scipy.interpolate import RegularGridInterpolator

rng = np.random.default_rng(3)


def make_perlin(seed):
    r = np.random.default_rng(seed)
    perm = r.permutation(256)
    perm = np.concatenate([perm, perm]).astype(np.int64)
    ang = r.random(256) * 2 * np.pi
    gx, gy = np.cos(ang), np.sin(ang)

    def noise(x, y):
        xi = np.floor(x).astype(np.int64); yi = np.floor(y).astype(np.int64)
        xf = x - xi; yf = y - yi
        xi &= 255; yi &= 255
        x1 = (xi + 1) & 255; y1 = (yi + 1) & 255

        def g(ix, iy, dx, dy):
            h = perm[perm[ix] + iy]
            return gx[h] * dx + gy[h] * dy
        u = xf ** 3 * (xf * (xf * 6 - 15) + 10)
        v = yf ** 3 * (yf * (yf * 6 - 15) + 10)
        n00 = g(xi, yi, xf, yf); n10 = g(x1, yi, xf - 1, yf)
        n01 = g(xi, y1, xf, yf - 1); n11 = g(x1, y1, xf - 1, yf - 1)
        a = n00 + u * (n10 - n00); b = n01 + u * (n11 - n01)
        return (a + v * (b - a)) * 1.4
    return noise


NOISES = [make_perlin(s) for s in range(12)]


def fbm(x, y, octaves=6, lac=2.03, gain=0.5, seed=0):
    tot = np.zeros_like(x); amp = 1.0; norm = 0
    c, s = np.cos(0.7), np.sin(0.7)
    for i in range(octaves):
        tot += amp * NOISES[(seed + i) % 12](x, y)
        norm += amp; amp *= gain
        x, y = (x * c - y * s) * lac + 13.1, (x * s + y * c) * lac + 7.7
    return tot / norm


def ridged(x, y, octaves=8, seed=4):
    tot = np.zeros_like(x); amp = 0.5; w = np.ones_like(x); norm = 0
    c, s = np.cos(0.5), np.sin(0.5)
    for i in range(octaves):
        n = 1 - np.abs(NOISES[(seed + i) % 12](x, y))
        n = n * n * w
        w = np.clip(n * 1.6, 0, 1)
        tot += n * amp; norm += amp; amp *= 0.5
        x, y = (x * c - y * s) * 2.07 + 3.3, (x * s + y * c) * 2.07 + 9.1
    return tot / norm


def smooth(a, b, t):
    t = np.clip((t - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


# ---- неравномерная сетка: плотнее у камеры ----
NU, NV = 1500, 1500
u = np.linspace(-1, 1, NU)
v = np.linspace(0, 1, NV)
XS = 14000 * np.sign(u) * np.abs(u) ** 1.35
YS = -800 + 24000 * v ** 1.5
X, Y = np.meshgrid(XS, YS)          # форма (NV, NU)


def height(X, Y):
    wx = 0.10 * fbm(X / 3000 + 2, Y / 3000, 4, seed=1)
    wy = 0.10 * fbm(X / 3000, Y / 3000 + 5, 4, seed=2)
    r = np.sqrt(((X - 150) / 1550) ** 2 + ((Y - 2900) / 2600) ** 2) + wx + wy
    lake = smooth(0.95, 1.75, r)                     # 0 — озеро, 1 — суша
    hills = 260 + 330 * fbm(X / 2200, Y / 2200, 6, seed=3)       # лесистые холмы у воды
    # главный хребет за озером и боковые массивы
    rid = ridged(X / 6800 + wx * 3, Y / 6800 + wy * 3, 9)
    big = 0.6 + 0.5 * fbm(X / 12000, Y / 12000, 3, seed=6)
    back = smooth(6500, 12500, Y + 0.25 * np.abs(X))
    side = smooth(2600, 7500, np.abs(X)) * smooth(-500, 3000, Y)
    mount = (2600 * rid ** 1.35 * big) * np.clip(back + 0.7 * side, 0, 1.25)
    # средний лесистый хребет — второй план
    rid2 = ridged(X / 3000 + 7, Y / 3000 + 3, 7, seed=6)
    mid = 950 * rid2 ** 1.2 * smooth(5200, 6800, Y) * smooth(10500, 8000, Y)
    # главная вершина — пирамида со снегом
    rp = np.sqrt(((X - 500) / 1.0) ** 2 + ((Y - 14000) / 1.15) ** 2)
    det = ridged(X / 2100 + 3, Y / 2100 + 1, 7, seed=2)
    hero = 4900 * np.clip(1 - rp / 6800, 0, 1) ** 1.6 * (0.70 + 0.38 * det)
    mount = np.maximum(mount, hero) + mid * 0.6 + 0.4 * np.minimum(mid, mount + mid)
    # холм слева на переднем плане — «рамка» из деревьев
    fg = 150 * np.exp(-(((X + 430) / 300) ** 2 + ((Y - 1150) / 380) ** 2))
    fg2 = 160 * np.exp(-(((X - 1500) / 700) ** 2 + ((Y - 1500) / 900) ** 2))
    land = hills * smooth(0, 1, lake) + mount + fg + fg2
    H = -22 * (1 - lake) + lake * land
    # пологий берег
    H = np.where(H > 0, H, H)
    return H, lake


H, LAKE = height(X, Y)
print("высоты: min %.0f max %.0f" % (H.min(), H.max()))

# ---- нормали (неравномерная сетка) ----
dHdx = np.gradient(H, XS, axis=1)
dHdy = np.gradient(H, YS, axis=0)
nz = 1 / np.sqrt(1 + dHdx ** 2 + dHdy ** 2)

# ---- цвета вершин ----
nfine = fbm(X / 180, Y / 180, 4, seed=7)
nmid = fbm(X / 900, Y / 900, 4, seed=8)
tree_line = 1450 + 260 * nmid
snow_line = 1950 + 320 * fbm(X / 1500, Y / 1500, 5, seed=9)

forest = np.array([0.020, 0.040, 0.020])
meadow = np.array([0.10, 0.12, 0.05])
rock = np.array([0.17, 0.155, 0.14])
rock2 = np.array([0.11, 0.10, 0.095])
snow = np.array([0.86, 0.88, 0.92])
gravel = np.array([0.075, 0.07, 0.06])
under = np.array([0.05, 0.06, 0.05])

f_forest = smooth(tree_line + 120, tree_line - 120, H) * smooth(0.55, 0.7, nz)
f_meadow = (1 - f_forest) * smooth(tree_line + 450, tree_line + 50, H) * smooth(0.6, 0.8, nz)
f_snow = smooth(snow_line - 150, snow_line + 150, H) * smooth(0.36, 0.56, nz)
f_snow = np.maximum(f_snow, smooth(snow_line + 400, snow_line + 800, H) * smooth(0.2, 0.35, nz))

rockc = rock[None, None] * (1 - 0.5 * (nfine[..., None] + 0.5)) + rock2[None, None] * 0.5 * (nfine[..., None] + 0.5)
col = rockc.copy()
col = col * (1 - f_meadow[..., None]) + meadow * (0.8 + 0.4 * nfine[..., None]) * f_meadow[..., None]
col = col * (1 - f_forest[..., None]) + forest * (0.75 + 0.5 * nfine[..., None]) * f_forest[..., None]
col = col * (1 - f_snow[..., None]) + snow * (0.93 + 0.07 * nfine[..., None]) * f_snow[..., None]
f_beach = smooth(4, 0.5, H) * smooth(-3, 0.5, H)
col = col * (1 - f_beach[..., None]) + gravel * f_beach[..., None]
col = np.where((H < -1)[..., None], under, col)
rough = 0.85 - 0.45 * f_snow

# ---- деревья ----
interp = RegularGridInterpolator((YS, XS), H, bounds_error=False, fill_value=-100)
interp_nz = RegularGridInterpolator((YS, XS), nz, bounds_error=False, fill_value=0)
interp_tl = RegularGridInterpolator((YS, XS), tree_line, bounds_error=False, fill_value=0)
CAM = np.array([0.0, 380.0])
trees = []
want = 80000
batch = 400000
while sum(len(t) for t in trees) < want:
    # плотность ~ 1/расстояние: рядом густо, вдали реже
    d = 120 + 7500 * rng.random(batch) ** 1.6
    a = np.radians(rng.uniform(-48, 48, batch))
    px = CAM[0] + d * np.sin(a); py = CAM[1] + d * np.cos(a)
    pts = np.column_stack([py, px])
    h = interp(pts); n_ = interp_nz(pts); tl = interp_tl(pts)
    ok = (h > 1.2) & (n_ > 0.62) & (h < tl - 60 * rng.random(batch))
    # поляны
    gl = fbm(px / 260, py / 260, 3, seed=10)
    ok &= gl > -0.25
    sel = np.nonzero(ok)[0]
    trees.append(np.column_stack([px[sel], py[sel], h[sel] - 1.0]))
trees = np.vstack(trees)[:want]
print("деревьев:", len(trees))

np.savez_compressed("terrain.npz", XS=XS, YS=YS, H=H.astype(np.float32),
                    col=col.astype(np.float32), rough=rough.astype(np.float32),
                    trees=trees.astype(np.float32))
