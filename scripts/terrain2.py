"""Этап 1: точки scatter для леса по всей долине (рельеф — из terrain.npz).
Пишет trees2.npz: позиции, поворот, масштаб, вариант."""
import numpy as np
from scipy.interpolate import RegularGridInterpolator
import importlib.util

spec = importlib.util.spec_from_file_location("t", "terrain.py")
D = np.load("terrain.npz")
XS, YS, H = D["XS"], D["YS"], D["H"]
rng = np.random.default_rng(42)

# нормали и линия леса — пересчёт на той же сетке
dHdx = np.gradient(H, XS, axis=1); dHdy = np.gradient(H, YS, axis=0)
NZ = 1 / np.sqrt(1 + dHdx ** 2 + dHdy ** 2)
fH = RegularGridInterpolator((YS, XS), H, bounds_error=False, fill_value=-100)
fN = RegularGridInterpolator((YS, XS), NZ, bounds_error=False, fill_value=0)


def vnoise(x, y, scale, seed):
    """Гладкий шум для полян и линии леса."""
    r = np.random.default_rng(seed)
    g = r.random((64, 64))
    from scipy.ndimage import map_coordinates, gaussian_filter
    g = gaussian_filter(g, 1.5, mode="wrap")
    g = (g - g.mean()) / g.std()
    return map_coordinates(g, [(y / scale) % 64, (x / scale) % 64], order=1, mode="grid-wrap")


SP = 13.0                                           # шаг сетки, м
xs = np.arange(-7500, 7500, SP); ys = np.arange(-1400, 10500, SP)
gx, gy = np.meshgrid(xs, ys)
px = (gx + rng.uniform(-0.45, 0.45, gx.shape) * SP).ravel()
py = (gy + rng.uniform(-0.45, 0.45, gy.shape) * SP).ravel()
pts = np.column_stack([py, px])
h = fH(pts); nz = fN(pts)
tree_line = 1450 + 260 * vnoise(px, py, 900, 1) * 0.6
glade = vnoise(px, py, 220, 2)
ok = (h > 1.2) & (nz > 0.5) & (h < tree_line - 40 * rng.random(len(h))) & (glade > -1.8)
# у линии леса — реже
ok &= rng.random(len(h)) < np.clip((tree_line - h) / 250, 0.15, 1.0)
px, py, h, tl = px[ok], py[ok], h[ok], tree_line[ok]
n = len(px)
# рост: ниже — выше деревья, к линии леса мельче
alt = np.clip(h / np.maximum(tl, 1), 0, 1)
height = rng.uniform(16, 32, n) * (1.05 - 0.55 * alt ** 1.5)
# подрост: каждое ~4-е место — молодая ель рядом
young = rng.random(n) < 0.0
yx = px[young] + rng.uniform(-5, 5, young.sum()); yy = py[young] + rng.uniform(-5, 5, young.sum())
yh = fH(np.column_stack([yy, yx]))
yok = yh > 1.0
px = np.concatenate([px, yx[yok]]); py = np.concatenate([py, yy[yok]])
h = np.concatenate([h, yh[yok]])
height = np.concatenate([height, rng.uniform(3, 9, yok.sum())])
n = len(px)
width = rng.uniform(0.85, 1.15, n)
rot = np.column_stack([rng.normal(0, 0.03, n), rng.normal(0, 0.03, n), rng.uniform(0, 2 * np.pi, n)])
# базовые модели имеют высоту 1 → масштаб = высота
scl = np.column_stack([height * width, height * width, height])
variant = rng.integers(0, 4, n)
pos = np.column_stack([px, py, h - 0.6])
np.savez_compressed("trees2.npz", pos=pos.astype(np.float32), rot=rot.astype(np.float32),
                    scl=scl.astype(np.float32), variant=variant.astype(np.int32))
print("instances:", n)
