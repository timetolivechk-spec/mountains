"""Кадр «Галактика доказательства»: каждая лемма — звезда, связи — нити света.
Рисуется процедурно, без генеративных моделей изображений."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter, zoom
from PIL import Image, ImageDraw, ImageFont

rng = np.random.default_rng(11)
W, H = 1920, 1080
CX, CY = 1010, 575          # центр — финальная теорема
TILT = 0.46                 # наклон диска (перспектива)
ROT = -0.22                 # поворот диска

img = np.zeros((H, W, 3), np.float64)


def to_screen(x, y):
    c, s = np.cos(ROT), np.sin(ROT)
    X = CX + x * c - y * s
    Y = CY + (x * s + y * c) * TILT
    return X, Y


def splat(X, Y, rgb, w):
    """Аддитивно кладёт точки (субпиксельно, билинейно) в буфер."""
    X = np.asarray(X); Y = np.asarray(Y)
    x0 = np.floor(X).astype(int); y0 = np.floor(Y).astype(int)
    fx = X - x0; fy = Y - y0
    rgb = np.broadcast_to(np.asarray(rgb, float), (len(X), 3)) if np.ndim(rgb) == 1 else rgb
    w = np.broadcast_to(w, X.shape)
    for dx, dy, ww in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)),
                       (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
        xi = x0 + dx; yi = y0 + dy
        ok = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
        flat = yi[ok] * W + xi[ok]
        wt = (w * ww)[ok]
        for ch in range(3):
            img[..., ch].flat[:] += np.bincount(flat, weights=wt * rgb[ok, ch], minlength=W * H)


def lines(P, Q, rgb, w, step=0.7):
    """Рисует отрезки P->Q аддитивно; rgb и w — по отрезку."""
    L = np.hypot(*(Q - P).T)
    n = np.maximum(2, np.ceil(L / step).astype(int))
    seg = np.repeat(np.arange(len(P)), n)
    t = np.concatenate([np.linspace(0, 1, k) for k in n])
    pts = P[seg] + (Q[seg] - P[seg]) * t[:, None]
    ww = w[seg] * step
    splat(pts[:, 0], pts[:, 1], rgb[seg], ww)


# ---------- фон: глубокий космос и туманность ----------
yy, xx = np.mgrid[0:H, 0:W]
neb = zoom(gaussian_filter(rng.random((H // 8, W // 8)), 6), 8, order=1)[:H, :W]
neb2 = zoom(gaussian_filter(rng.random((H // 8, W // 8)), 12), 8, order=1)[:H, :W]
neb = (neb - neb.min()) / (neb.max() - neb.min())
neb2 = (neb2 - neb2.min()) / (neb2.max() - neb2.min())
img += 0.035 * np.dstack([0.35 + 0.0 * neb, 0.25 * neb, 0.9 * neb]) * neb[..., None] ** 2
img += 0.03 * np.dstack([0.9 * neb2, 0.2 * neb2, 0.6 * neb2]) * neb2[..., None] ** 3
img[...] += np.dstack([0.004, 0.006, 0.016])

# далёкие звёзды
ns = 2600
splat(rng.random(ns) * W, rng.random(ns) * H,
      np.column_stack([np.full(ns, 0.85), np.full(ns, 0.9), np.ones(ns)]),
      rng.lognormal(-2.6, 0.9, ns))

# ---------- граф лемм ----------
N = 34000
d = rng.random(N) ** 0.55                   # 0 — центр (теорема), 1 — край (аксиомы)
r = 30 + 1000 * d
ARMS = 4
arm = rng.integers(0, ARMS, N)
theta = arm * 2 * np.pi / ARMS + 1.55 * np.log(r / 30) + rng.normal(0, 0.22, N) * (0.35 + 0.9 * d)
diffuse = rng.random(N) < 0.22
theta[diffuse] = rng.random(diffuse.sum()) * 2 * np.pi
x = r * np.cos(theta) + rng.normal(0, 7, N)
y = r * np.sin(theta) + rng.normal(0, 7, N)
r = np.hypot(x, y)

# центральная вершина — теорема
x = np.append(x, 0.0); y = np.append(y, 0.0); r = np.append(r, 0.0); d = np.append(d, 0.0)
C = N
pts = np.column_stack([x, y])
tree = cKDTree(pts)
dist, idx = tree.query(pts, k=24)

parents = []
for slot in range(2):
    cand = idx[:, 1:]
    ok = (r[cand] < r[:, None] - 3) & (dist[:, 1:] < 95)
    if slot == 1:
        ok[np.arange(len(ok)), first_choice] = False
    has = ok.any(1)
    choice = ok.argmax(1)
    if slot == 0:
        first_choice = choice.copy()
        first_has = has.copy()
    keep = has & ((slot == 0) | (rng.random(len(has)) < 0.55))
    parents.append((np.nonzero(keep)[0], cand[np.nonzero(keep)[0], choice[keep]]))

# всё, что совсем рядом с центром, — прямо в теорему
near = np.nonzero((r < 90) & (r > 0))[0]
parents.append((near, np.full(len(near), C)))

src = np.concatenate([p[0] for p in parents])
dst = np.concatenate([p[1] for p in parents])
SX, SY = to_screen(x, y)
P = np.column_stack([SX[src], SY[src]])
Q = np.column_stack([SX[dst], SY[dst]])

dd = d[src]
cyan = np.array([0.30, 0.62, 1.00]); violet = np.array([0.62, 0.36, 1.00]); teal = np.array([0.25, 0.95, 0.85])
mix = rng.random(len(src))
ecol = (np.outer(1 - dd, cyan) * 0.6 + np.outer(dd, violet) * 0.6
        + np.outer(mix < 0.12, teal) * 0.5)
ecol = ecol / ecol.max(1, keepdims=True)
ew = 0.055 * rng.lognormal(0, 0.7, len(src)) * (1.5 - dd)
lines(P, Q, ecol, ew)

# сами леммы-звёзды
nw = 0.32 * rng.lognormal(0, 0.8, N + 1) * (1.3 - 0.7 * d)
ncol = np.column_stack([1.0 - 0.35 * d, 0.88 - 0.2 * d, 0.70 + 0.3 * d])
splat(SX, SY, ncol, nw)
# немного крупных «ключевых лемм»
big = rng.random(N + 1) < 0.012
splat(SX[big], SY[big], np.tile([1.0, 0.85, 0.55], (big.sum(), 1)), 6 * rng.random(big.sum()) + 2)

# ---------- золотые цепочки ключевых шагов (вдоль рукавов) ----------
def arm_chain(a, wobble, rmax):
    rs = np.arange(rmax, 45, -16.0)
    th = a * 2 * np.pi / ARMS + 1.55 * np.log(rs / 30) + wobble + 0.05 * np.sin(rs / 37)
    ideal = np.column_stack([rs * np.cos(th), rs * np.sin(th)])
    _, j = tree.query(ideal)
    seq = [j[0]]
    for v in j[1:]:
        if v != seq[-1]:
            seq.append(v)
    seq.append(C)
    return np.array(seq)


def catmull(Pt, m=8):
    P = np.vstack([Pt[0], Pt, Pt[-1]])
    out = []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        t = np.linspace(0, 1, m, endpoint=False)[:, None]
        out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2
                          + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    out.append(P[-2][None])
    return np.vstack(out)


chains = []
for a, wob, rmax in [(0, 0.06, 1000), (1, -0.08, 900), (2, 0.04, 980), (3, -0.03, 860),
                     (0, -0.16, 700), (2, 0.15, 640)]:
    chains.append(arm_chain(a, wob, rmax))

# главная цепочка — та, у которой внешний конец лучше всего виден в кадре
def visible_len(ch):
    return np.sum((SX[ch] > 60) & (SX[ch] < W - 60) & (SY[ch] > 180) & (SY[ch] < H - 120))
main = max(chains[:4], key=visible_len)

for ch in chains:
    curve = catmull(np.column_stack([SX[ch], SY[ch]]))
    k = len(curve) - 1
    tt = np.linspace(0, 1, k)
    is_main = ch is main
    width_gain = (0.55 + 1.2 * tt ** 1.5) * (1.0 if is_main else 0.5)
    gold = np.column_stack([np.ones(k), 0.62 + 0.18 * tt, 0.25 + 0.25 * tt])
    lines(curve[:-1], curve[1:], gold, 0.9 * width_gain, step=0.5)
    # бусины-леммы на пути
    splat(SX[ch], SY[ch], np.tile([1.0, 0.85, 0.55], (len(ch), 1)),
          np.linspace(2.5, 9, len(ch)) * (1.0 if is_main else 0.5))

# ---------- финальная теорема: сияние + анаморфная вспышка ----------
dx = xx - CX; dy = yy - CY
rr2 = dx ** 2 + dy ** 2
core = (30 * np.exp(-rr2 / (2 * 2.5 ** 2)) + 4 * np.exp(-rr2 / (2 * 10 ** 2))
        + 0.9 * np.exp(-rr2 / (2 * 40 ** 2)) + 0.22 * np.exp(-rr2 / (2 * 130 ** 2)))
img += core[..., None] * np.array([1.0, 0.80, 0.50])
streak = 0.9 * np.exp(-dy ** 2 / (2 * 1.3 ** 2)) * np.exp(-np.abs(dx) / 260)
img += streak[..., None] * np.array([0.65, 0.80, 1.0])
streak2 = 0.35 * np.exp(-dx ** 2 / (2 * 1.4 ** 2)) * np.exp(-np.abs(dy) / 140)
img += streak2[..., None] * np.array([1.0, 0.85, 0.6])

# ---------- свечение (bloom) и тон-маппинг ----------
bloom = (0.55 * gaussian_filter(img, (2.2, 2.2, 0)) + 0.35 * gaussian_filter(img, (9, 9, 0))
         + 0.25 * gaussian_filter(img, (36, 36, 0)))
out = img + bloom
out = 1 - np.exp(-out * 1.35)
# лёгкая виньетка
vig = 1 - 0.55 * (((xx - W / 2) / (W / 1.6)) ** 2 + ((yy - H / 2) / (H / 1.25)) ** 2)
out *= np.clip(vig, 0, 1)[..., None]
out = np.clip(out, 0, 1) ** (1 / 1.15)
# зерно плёнки
out += rng.normal(0, 0.008, out.shape)
frame = Image.fromarray((np.clip(out, 0, 1) * 255).astype(np.uint8))

# ---------- подписи ----------
dr = ImageDraw.Draw(frame)
F = "/usr/share/fonts/truetype/dejavu/"
f_lab = ImageFont.truetype(F + "DejaVuSans.ttf", 19)
f_small = ImageFont.truetype(F + "DejaVuSans-ExtraLight.ttf", 22)
f_title = ImageFont.truetype(F + "DejaVuSans-ExtraLight.ttf", 30)
f_big = ImageFont.truetype(F + "DejaVuSerif.ttf", 40)


def spaced(xy, text, font, fill, spacing):
    x0, y0 = xy
    for ch in text:
        dr.text((x0, y0), ch, font=font, fill=fill)
        x0 += dr.textlength(ch, font=font) + spacing


spaced((70, 62), "ГАЛАКТИКА ДОКАЗАТЕЛЬСТВА", f_title, (225, 232, 255), 7)
dr.line([(72, 110), (330, 110)], fill=(255, 190, 110), width=1)
dr.text((72, 122), "Великая теорема Ферма · 13 000 000 строк Lean", font=f_small, fill=(185, 195, 225))

# формула под центром
formula = "aⁿ + bⁿ ≠ cⁿ"
tw = dr.textlength(formula, font=f_big)
dr.text((CX - tw / 2 + 2, CY + 92), formula, font=f_big, fill=(20, 14, 30))
dr.text((CX - tw / 2, CY + 90), formula, font=f_big, fill=(255, 232, 190))

# метки этапов вдоль главной цепочки
labels = [(0.06, "аксиомы Lean"), (0.38, "кривая Фрея"), (0.62, "теорема Рибета"),
          (0.83, "модулярность (Уайлс)")]
n_main = len(main)
vis = [j for j in main[:-1] if 80 < SX[j] < W - 80 and 190 < SY[j] < H - 130]
for frac, text in labels:
    j = vis[min(len(vis) - 1, int(frac * len(vis)))]
    px, py = SX[j], SY[j]
    vx, vy = px - CX, (py - CY) / TILT
    nrm = np.hypot(vx, vy) + 1e-9
    vx, vy = vx / nrm, vy / nrm
    reach = 70 if nrm > 250 else 150          # у ядра — уводим подпись дальше от свечения
    ax, ay = px + vx * reach, py + vy * reach * 0.8
    tw_ = dr.textlength(text, font=f_lab)
    tx = ax + 8 if vx >= 0 else ax - tw_ - 8
    ty = ay - 12
    dr.ellipse([px - 7, py - 7, px + 7, py + 7], outline=(255, 205, 130), width=1)
    dr.line([(px + vx * 8, py + vy * 8), (ax, ay)], fill=(255, 205, 130), width=1)
    dr.text((tx + 1, ty + 1), text, font=f_lab, fill=(10, 8, 20))
    dr.text((tx, ty), text, font=f_lab, fill=(255, 225, 180))

# нижняя строка — счётчик, как в кадре видео
hud = "лемм на экране: 34 000   ·   связей: {:,}   ·   финальная теорема: 1".format(len(src)).replace(",", " ")
dr.text((72, H - 64), hud, font=f_small, fill=(150, 165, 205))

frame.save("/home/claude/galaktika_dokazatelstva.png", optimize=True)
print("chains:", [len(c) for c in chains], "edges:", len(src))
