"""Собирает 3D-сцену в Blender и сохраняет scene.blend."""
import bpy, bmesh, math
import numpy as np

D = np.load("terrain.npz")
XS, YS, H = D["XS"], D["YS"], D["H"]
COL, ROUGH, TREES = D["col"], D["rough"], D["trees"]
rng = np.random.default_rng(5)

for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)
scene = bpy.context.scene


def mesh_from_arrays(name, verts, tris_or_quads):
    me = bpy.data.meshes.new(name)
    nv = len(verts); faces = tris_or_quads; nf, k = faces.shape
    me.vertices.add(nv)
    me.vertices.foreach_set("co", verts.astype(np.float32).ravel())
    me.loops.add(nf * k)
    me.loops.foreach_set("vertex_index", faces.astype(np.int32).ravel())
    me.polygons.add(nf)
    me.polygons.foreach_set("loop_start", (np.arange(nf, dtype=np.int32) * k))
    me.update(calc_edges=True)
    me.validate(clean_customdata=False)
    return me


# ---------- рельеф ----------
NV, NU = H.shape
Xg, Yg = np.meshgrid(XS, YS)
verts = np.column_stack([Xg.ravel(), Yg.ravel(), H.ravel()])
ii = np.arange(NV * NU).reshape(NV, NU)
quads = np.stack([ii[:-1, :-1], ii[:-1, 1:], ii[1:, 1:], ii[1:, :-1]], -1).reshape(-1, 4)
me = mesh_from_arrays("terrain", verts, quads)
ca = me.color_attributes.new("col", "FLOAT_COLOR", "POINT")
rgba = np.concatenate([COL.reshape(-1, 3), np.ones((NV * NU, 1))], 1).astype(np.float32)
ca.data.foreach_set("color", rgba.ravel())
ra = me.attributes.new("rough", "FLOAT", "POINT")
ra.data.foreach_set("value", ROUGH.ravel().astype(np.float32))
me.shade_smooth()
terrain = bpy.data.objects.new("terrain", me)
scene.collection.objects.link(terrain)

# ---------- ели ----------
T = len(TREES)
h = rng.uniform(15, 31, T) * np.where(np.hypot(TREES[:, 0], TREES[:, 1] - 380) < 2500, 1.0, 1.15)
w = rng.uniform(0.19, 0.26, T)
th = rng.uniform(0, 2 * np.pi, T)
K, R = 5, 8
k = np.arange(K)[None, :, None]
j = np.arange(R)[None, None, :]
hh = h[:, None, None]
zb = hh * (0.08 + 0.17 * k)
za = zb + hh * (0.42 - 0.03 * k)
rk = (w[:, None, None] * hh) * (1 - 0.17 * k)
ang = th[:, None, None] + j * 2 * np.pi / R + 0.3 * k
rad = rk * np.where(j % 2 == 0, 1.0, 0.68) * rng.uniform(0.85, 1.15, (T, K, R))
ring = np.stack([rad * np.cos(ang), rad * np.sin(ang),
                 zb - np.where(j % 2 == 0, 0.04, 0.0) * hh + 0 * ang], -1)
apex = np.stack([np.zeros((T, K, 1)), np.zeros((T, K, 1)), za], -1)
tv = np.concatenate([apex, ring], 2)                       # (T, K, R+1, 3)
tv = tv + TREES[:, None, None, :]
tverts = tv.reshape(-1, 3)
base = (np.arange(T * K) * (R + 1))[:, None]
jj = np.arange(R)[None, :]
tris = np.stack([np.broadcast_to(base, (T * K, R)), base + 1 + jj, base + 1 + (jj + 1) % R], -1).reshape(-1, 3)
tme = mesh_from_arrays("trees", tverts, tris)
# цвет: вариации зелёного, нижние ярусы темнее
greens = np.array([[0.018, 0.040, 0.020], [0.025, 0.045, 0.018], [0.016, 0.034, 0.028], [0.030, 0.042, 0.016]])
tc = greens[rng.integers(0, 4, T)] * rng.uniform(0.7, 1.3, (T, 1))
shade = np.concatenate([np.full((K, 1), 1.0), np.ones((K, R))], 1) * (0.55 + 0.12 * np.arange(K))[:, None]
vcol = tc[:, None, None, :] * shade[None, :, :, None]
vcol = np.concatenate([vcol.reshape(-1, 3), np.ones((T * K * (R + 1), 1))], 1).astype(np.float32)
tca = tme.color_attributes.new("tcol", "FLOAT_COLOR", "POINT")
tca.data.foreach_set("color", vcol.ravel())
trees = bpy.data.objects.new("trees", tme)
scene.collection.objects.link(trees)

# ---------- вода ----------
wme = mesh_from_arrays("water", np.array([[-30000, -3000, 0], [30000, -3000, 0], [30000, 40000, 0], [-30000, 40000, 0]]),
                       np.array([[0, 1, 2, 3]]))
water = bpy.data.objects.new("water", wme)
scene.collection.objects.link(water)


# ---------- материалы ----------
def principled_mat(name, attr_col, attr_rough=None, rough=0.8, bump=0.0, bump_scale=0.05):
    m = bpy.data.materials.new(name); m.use_nodes = True
    nt = m.node_tree; P = nt.nodes["Principled BSDF"]
    a = nt.nodes.new("ShaderNodeAttribute"); a.attribute_name = attr_col
    # мелкая вариация яркости
    n = nt.nodes.new("ShaderNodeTexNoise"); n.inputs["Scale"].default_value = 0.03
    n.inputs["Detail"].default_value = 8
    tc = nt.nodes.new("ShaderNodeTexCoord")
    nt.links.new(tc.outputs["Object"], n.inputs["Vector"])
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs["To Min"].default_value = 0.8; mr.inputs["To Max"].default_value = 1.2
    nt.links.new(n.outputs["Fac"], mr.inputs["Value"])
    mul = nt.nodes.new("ShaderNodeMix"); mul.data_type = "RGBA"; mul.blend_type = "MULTIPLY"
    mul.inputs["Factor"].default_value = 1.0
    nt.links.new(a.outputs["Color"], mul.inputs[6])
    nt.links.new(mr.outputs["Result"], mul.inputs[7])
    nt.links.new(mul.outputs[2], P.inputs["Base Color"])
    if attr_rough:
        r = nt.nodes.new("ShaderNodeAttribute"); r.attribute_name = attr_rough
        nt.links.new(r.outputs["Fac"], P.inputs["Roughness"])
    else:
        P.inputs["Roughness"].default_value = rough
    if bump > 0:
        n2 = nt.nodes.new("ShaderNodeTexNoise"); n2.inputs["Scale"].default_value = bump_scale
        n2.inputs["Detail"].default_value = 12; n2.inputs["Roughness"].default_value = 0.65
        nt.links.new(tc.outputs["Object"], n2.inputs["Vector"])
        b = nt.nodes.new("ShaderNodeBump"); b.inputs["Strength"].default_value = bump
        b.inputs["Distance"].default_value = 8.0
        nt.links.new(n2.outputs["Fac"], b.inputs["Height"])
        nt.links.new(b.outputs["Normal"], P.inputs["Normal"])
    return m


terrain.data.materials.append(principled_mat("terrain", "col", "rough", bump=0.6, bump_scale=0.012))
trees.data.materials.append(principled_mat("trees", "tcol", rough=0.85))

wm = bpy.data.materials.new("water"); wm.use_nodes = True
P = wm.node_tree.nodes["Principled BSDF"]
P.inputs["Base Color"].default_value = (0.004, 0.010, 0.011, 1)
P.inputs["Roughness"].default_value = 0.0
P.inputs["IOR"].default_value = 1.333
water.data.materials.append(wm)

# ---------- данные-материал (для прохода с глубиной) ----------
dm = bpy.data.materials.new("data"); dm.use_nodes = True
nt = dm.node_tree
for n_ in list(nt.nodes):
    if n_.type != "OUTPUT_MATERIAL":
        nt.nodes.remove(n_)
out = nt.nodes["Material Output"]
cam_d = nt.nodes.new("ShaderNodeCameraData")
geo = nt.nodes.new("ShaderNodeNewGeometry")
sep = nt.nodes.new("ShaderNodeSeparateXYZ")
lp = nt.nodes.new("ShaderNodeLightPath")
nt.links.new(geo.outputs["Position"], sep.inputs[0])
d1 = nt.nodes.new("ShaderNodeMath"); d1.operation = "DIVIDE"; d1.inputs[1].default_value = 30000
nt.links.new(cam_d.outputs["View Distance"], d1.inputs[0])
z1 = nt.nodes.new("ShaderNodeMath"); z1.operation = "MULTIPLY_ADD"
z1.inputs[1].default_value = 1 / 4000; z1.inputs[2].default_value = 50 / 4000
nt.links.new(sep.outputs["Z"], z1.inputs[0])
inv = nt.nodes.new("ShaderNodeMath"); inv.operation = "SUBTRACT"; inv.inputs[0].default_value = 1.0
nt.links.new(lp.outputs["Is Camera Ray"], inv.inputs[1])
comb = nt.nodes.new("ShaderNodeCombineXYZ")
nt.links.new(d1.outputs[0], comb.inputs[0]); nt.links.new(z1.outputs[0], comb.inputs[1]); nt.links.new(inv.outputs[0], comb.inputs[2])
em = nt.nodes.new("ShaderNodeEmission")
nt.links.new(comb.outputs[0], em.inputs["Color"])
nt.links.new(em.outputs[0], out.inputs["Surface"])

mirror = bpy.data.materials.new("mirror"); mirror.use_nodes = True
Pm = mirror.node_tree.nodes["Principled BSDF"]
Pm.inputs["Base Color"].default_value = (1, 1, 1, 1)
Pm.inputs["Metallic"].default_value = 1.0
Pm.inputs["Roughness"].default_value = 0.0

# ---------- небо и солнце ----------
world = bpy.data.worlds.new("sky"); scene.world = world; world.use_nodes = True
wn = world.node_tree
sky = wn.nodes.new("ShaderNodeTexSky"); sky.name = "Sky"
sky.sky_type = "MULTIPLE_SCATTERING"
sky.sun_disc = False
wn.links.new(sky.outputs[0], wn.nodes["Background"].inputs[0])

sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
scene.collection.objects.link(sun)
sun.data.angle = math.radians(0.8)

cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
scene.collection.objects.link(cam); scene.camera = cam
cam.data.sensor_width = 36
cam.data.clip_start = 0.5; cam.data.clip_end = 60000

dm.use_fake_user = True; mirror.use_fake_user = True
bpy.ops.wm.save_as_mainfile(filepath="/home/claude/nature/scene.blend")
print("saved; tree verts:", len(tverts), "terrain verts:", len(verts))
