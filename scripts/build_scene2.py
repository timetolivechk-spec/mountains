"""Этап 2: сцена с лесом на Geometry Nodes (instancing), сохраняет scene2.blend."""
import bpy, math
import numpy as np

D = np.load("terrain.npz")
XS, YS, H = D["XS"], D["YS"], D["H"]
COL, ROUGH = D["col"], D["rough"]
TR = np.load("trees2.npz")
rng = np.random.default_rng(9)

for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)
scene = bpy.context.scene


def mesh_from_arrays(name, verts, faces):
    me = bpy.data.meshes.new(name)
    nv = len(verts); nf, k = faces.shape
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
ca.data.foreach_set("color", np.concatenate([COL.reshape(-1, 3), np.ones((NV * NU, 1))], 1).astype(np.float32).ravel())
ra = me.attributes.new("rough", "FLOAT", "POINT")
ra.data.foreach_set("value", ROUGH.ravel().astype(np.float32))
me.shade_smooth()
terrain = bpy.data.objects.new("terrain", me)
scene.collection.objects.link(terrain)


# ---------- варианты ели (высота 1, основание в 0) ----------
def spruce(seed):
    r = np.random.default_rng(seed)
    V, Fc, Fb, shade = [], [], [], []

    def add(vs, fs, sh, bark=False):
        base = len(V)
        V.extend(vs); shade.extend(sh)
        (Fb if bark else Fc).extend([[base + a, base + b, base + c] for a, b, c in fs])
    # ствол
    ring = [(0.013 * math.cos(a), 0.013 * math.sin(a), z) for z in (0.0, 0.92) for a in np.linspace(0, 2 * np.pi, 6, endpoint=False)]
    fs = []
    for k in range(6):
        a, b = k, (k + 1) % 6
        fs += [[a, b, b + 6], [a, b + 6, a + 6]]
    add(ring, fs, [0.5] * 12, bark=True)
    # плотное ядро — неровные конусы
    for t in range(6):
        zb = 0.10 + 0.145 * t; za = zb + 0.30 - 0.02 * t
        rk = 0.21 * (1 - 0.15 * t) * r.uniform(0.85, 1.1)
        n = 9
        ang = r.uniform(0, 6.28) + np.arange(n) * 2 * np.pi / n
        rad = rk * np.where(np.arange(n) % 2 == 0, 1.0, 0.7) * r.uniform(0.85, 1.15, n)
        vs = [(0, 0, za)] + [(rad[i] * math.cos(ang[i]), rad[i] * math.sin(ang[i]), zb - 0.03 * (i % 2 == 0)) for i in range(n)]
        add(vs, [[0, 1 + i, 1 + (i + 1) % n] for i in range(n)], [0.55 + 0.05 * t] + [0.45] * n)
    # ветви-мутовки: вытянутые пластины, свисающие вниз — даёт колючий силуэт
    for w in range(15):
        z0 = 0.12 + 0.055 * w + r.uniform(-0.01, 0.01)
        if z0 > 0.95:
            break
        L = (0.30 * (1 - z0) ** 0.85 + 0.025) * r.uniform(0.85, 1.15)
        nb = r.integers(6, 9)
        for b in range(nb):
            phi = r.uniform(0, 6.28)
            cx, cy = math.cos(phi), math.sin(phi)
            px, py = -cy, cx
            Lb = L * r.uniform(0.75, 1.1)
            wd = 0.16 * Lb
            droop = r.uniform(0.25, 0.45) * Lb
            p0 = (0.01 * cx, 0.01 * cy, z0)
            pm1 = (0.5 * Lb * cx + wd * px, 0.5 * Lb * cy + wd * py, z0 - 0.35 * droop)
            pm2 = (0.5 * Lb * cx - wd * px, 0.5 * Lb * cy - wd * py, z0 - 0.35 * droop)
            pt = (Lb * cx, Lb * cy, z0 - droop)
            pc = (0.5 * Lb * cx, 0.5 * Lb * cy, z0 - 0.25 * droop + 0.02 * Lb)   # «хребет» ветки
            add([p0, pm1, pt, pm2, pc], [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]], [0.75, 0.9, 1.0, 0.9, 0.85])
    V = np.array(V, np.float32); Fc = np.array(Fc); Fb = np.array(Fb)
    F = np.vstack([Fc, Fb])
    me = mesh_from_arrays(f"spruce_{seed}", V, F)
    mi = np.concatenate([np.zeros(len(Fc), np.int32), np.ones(len(Fb), np.int32)])
    me.polygons.foreach_set("material_index", mi)
    at = me.attributes.new("shade", "FLOAT", "POINT")
    at.data.foreach_set("value", np.array(shade, np.float32))
    return me


coll = bpy.data.collections.new("tree_variants")
scene.collection.children.link(coll)
variants = []
for s in range(4):
    ob = bpy.data.objects.new(f"spruce_{s}", spruce(100 + s))
    ob.location = (0, 0, -8000)          # прячем исходники под землю
    coll.objects.link(ob)
    variants.append(ob)

# ---------- точки scatter + Geometry Nodes ----------
pos, rot, scl, var = TR["pos"], TR["rot"], TR["scl"], TR["variant"]
pme = bpy.data.meshes.new("tree_points")
pme.vertices.add(len(pos))
pme.vertices.foreach_set("co", pos.ravel())
a = pme.attributes.new("rot", "FLOAT_VECTOR", "POINT"); a.data.foreach_set("vector", rot.ravel())
a = pme.attributes.new("scl", "FLOAT_VECTOR", "POINT"); a.data.foreach_set("vector", scl.ravel())
a = pme.attributes.new("variant", "INT", "POINT"); a.data.foreach_set("value", var.ravel())
forest = bpy.data.objects.new("forest", pme)
scene.collection.objects.link(forest)

ng = bpy.data.node_groups.new("TreeScatter", "GeometryNodeTree")
ng.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
N_ = ng.nodes; L_ = ng.links
gi = N_.new("NodeGroupInput"); go = N_.new("NodeGroupOutput")
iop = N_.new("GeometryNodeInstanceOnPoints")
ci = N_.new("GeometryNodeCollectionInfo")
ci.inputs["Collection"].default_value = coll
ci.inputs["Separate Children"].default_value = True
ci.inputs["Reset Children"].default_value = True
nv_ = N_.new("GeometryNodeInputNamedAttribute"); nv_.data_type = "INT"; nv_.inputs["Name"].default_value = "variant"
nr_ = N_.new("GeometryNodeInputNamedAttribute"); nr_.data_type = "FLOAT_VECTOR"; nr_.inputs["Name"].default_value = "rot"
ns_ = N_.new("GeometryNodeInputNamedAttribute"); ns_.data_type = "FLOAT_VECTOR"; ns_.inputs["Name"].default_value = "scl"
e2r = N_.new("FunctionNodeEulerToRotation")
L_.new(gi.outputs[0], iop.inputs["Points"])
L_.new(ci.outputs[0], iop.inputs["Instance"])
iop.inputs["Pick Instance"].default_value = True
L_.new(nv_.outputs["Attribute"], iop.inputs["Instance Index"])
L_.new(nr_.outputs["Attribute"], e2r.inputs[0])
L_.new(e2r.outputs[0], iop.inputs["Rotation"])
L_.new(ns_.outputs["Attribute"], iop.inputs["Scale"])
L_.new(iop.outputs["Instances"], go.inputs[0])
mod = forest.modifiers.new("scatter", "NODES"); mod.node_group = ng

# ---------- материалы ----------
def terrain_mat():
    m = bpy.data.materials.new("terrain"); m.use_nodes = True
    nt = m.node_tree; P = nt.nodes["Principled BSDF"]
    tc = nt.nodes.new("ShaderNodeTexCoord")
    a = nt.nodes.new("ShaderNodeAttribute"); a.attribute_name = "col"
    # крупные пятна (лишайник, осыпи) + мелкая вариация
    n1 = nt.nodes.new("ShaderNodeTexNoise"); n1.inputs["Scale"].default_value = 0.0025; n1.inputs["Detail"].default_value = 6
    n2 = nt.nodes.new("ShaderNodeTexNoise"); n2.inputs["Scale"].default_value = 0.03; n2.inputs["Detail"].default_value = 10
    for n_ in (n1, n2):
        nt.links.new(tc.outputs["Object"], n_.inputs["Vector"])
    m1 = nt.nodes.new("ShaderNodeMapRange"); m1.inputs["To Min"].default_value = 0.75; m1.inputs["To Max"].default_value = 1.25
    m2 = nt.nodes.new("ShaderNodeMapRange"); m2.inputs["To Min"].default_value = 0.85; m2.inputs["To Max"].default_value = 1.15
    nt.links.new(n1.outputs["Fac"], m1.inputs["Value"]); nt.links.new(n2.outputs["Fac"], m2.inputs["Value"])
    mm = nt.nodes.new("ShaderNodeMath"); mm.operation = "MULTIPLY"
    nt.links.new(m1.outputs["Result"], mm.inputs[0]); nt.links.new(m2.outputs["Result"], mm.inputs[1])
    mul = nt.nodes.new("ShaderNodeMix"); mul.data_type = "RGBA"; mul.blend_type = "MULTIPLY"
    mul.inputs["Factor"].default_value = 1.0
    nt.links.new(a.outputs["Color"], mul.inputs[6]); nt.links.new(mm.outputs[0], mul.inputs[7])
    nt.links.new(mul.outputs[2], P.inputs["Base Color"])
    r = nt.nodes.new("ShaderNodeAttribute"); r.attribute_name = "rough"
    nt.links.new(r.outputs["Fac"], P.inputs["Roughness"])
    # рельеф скал: два масштаба
    b1 = nt.nodes.new("ShaderNodeTexNoise"); b1.inputs["Scale"].default_value = 0.012; b1.inputs["Detail"].default_value = 12
    b1.inputs["Roughness"].default_value = 0.65
    nt.links.new(tc.outputs["Object"], b1.inputs["Vector"])
    v1 = nt.nodes.new("ShaderNodeTexVoronoi"); v1.inputs["Scale"].default_value = 0.02
    nt.links.new(tc.outputs["Object"], v1.inputs["Vector"])
    add = nt.nodes.new("ShaderNodeMath"); add.operation = "ADD"
    nt.links.new(b1.outputs["Fac"], add.inputs[0]); nt.links.new(v1.outputs["Distance"], add.inputs[1])
    bp_ = nt.nodes.new("ShaderNodeBump"); bp_.inputs["Strength"].default_value = 0.55; bp_.inputs["Distance"].default_value = 10.0
    nt.links.new(add.outputs[0], bp_.inputs["Height"])
    nt.links.new(bp_.outputs["Normal"], P.inputs["Normal"])
    return m


def foliage_mat():
    m = bpy.data.materials.new("foliage"); m.use_nodes = True
    nt = m.node_tree; P = nt.nodes["Principled BSDF"]
    oi = nt.nodes.new("ShaderNodeObjectInfo")
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (0.015, 0.032, 0.018, 1)
    ramp.color_ramp.elements[1].color = (0.034, 0.050, 0.020, 1)
    nt.links.new(oi.outputs["Random"], ramp.inputs["Fac"])
    sh = nt.nodes.new("ShaderNodeAttribute"); sh.attribute_name = "shade"
    mul = nt.nodes.new("ShaderNodeMix"); mul.data_type = "RGBA"; mul.blend_type = "MULTIPLY"
    mul.inputs["Factor"].default_value = 1.0
    nt.links.new(ramp.outputs["Color"], mul.inputs[6]); nt.links.new(sh.outputs["Fac"], mul.inputs[7])
    nt.links.new(mul.outputs[2], P.inputs["Base Color"])
    P.inputs["Roughness"].default_value = 0.75
    try:
        P.inputs["Subsurface Weight"].default_value = 0.08
    except KeyError:
        pass
    return m


def bark_mat():
    m = bpy.data.materials.new("bark"); m.use_nodes = True
    P = m.node_tree.nodes["Principled BSDF"]
    P.inputs["Base Color"].default_value = (0.035, 0.025, 0.018, 1); P.inputs["Roughness"].default_value = 0.9
    return m


terrain.data.materials.append(terrain_mat())
fol, brk = foliage_mat(), bark_mat()
for ob in variants:
    ob.data.materials.append(fol); ob.data.materials.append(brk)

# вода
wme = mesh_from_arrays("water", np.array([[-30000, -6000, 0], [30000, -6000, 0], [30000, 40000, 0], [-30000, 40000, 0]]),
                       np.array([[0, 1, 2, 3]]))
water = bpy.data.objects.new("water", wme); scene.collection.objects.link(water)
wm = bpy.data.materials.new("water"); wm.use_nodes = True
P = wm.node_tree.nodes["Principled BSDF"]
P.inputs["Base Color"].default_value = (0.004, 0.010, 0.011, 1)
P.inputs["Roughness"].default_value = 0.0; P.inputs["IOR"].default_value = 1.333
water.data.materials.append(wm)

# служебные материалы для прохода глубины
dm = bpy.data.materials.new("data"); dm.use_nodes = True
nt = dm.node_tree
for n_ in list(nt.nodes):
    if n_.type != "OUTPUT_MATERIAL":
        nt.nodes.remove(n_)
out = nt.nodes["Material Output"]
cam_d = nt.nodes.new("ShaderNodeCameraData"); geo = nt.nodes.new("ShaderNodeNewGeometry")
sep = nt.nodes.new("ShaderNodeSeparateXYZ"); lp = nt.nodes.new("ShaderNodeLightPath")
nt.links.new(geo.outputs["Position"], sep.inputs[0])
d1 = nt.nodes.new("ShaderNodeMath"); d1.operation = "DIVIDE"; d1.inputs[1].default_value = 30000
nt.links.new(cam_d.outputs["View Distance"], d1.inputs[0])
z1 = nt.nodes.new("ShaderNodeMath"); z1.operation = "MULTIPLY_ADD"
z1.inputs[1].default_value = 1 / 6000; z1.inputs[2].default_value = 50 / 6000
nt.links.new(sep.outputs["Z"], z1.inputs[0])
inv = nt.nodes.new("ShaderNodeMath"); inv.operation = "SUBTRACT"; inv.inputs[0].default_value = 1.0
nt.links.new(lp.outputs["Is Camera Ray"], inv.inputs[1])
comb = nt.nodes.new("ShaderNodeCombineXYZ")
nt.links.new(d1.outputs[0], comb.inputs[0]); nt.links.new(z1.outputs[0], comb.inputs[1]); nt.links.new(inv.outputs[0], comb.inputs[2])
em = nt.nodes.new("ShaderNodeEmission")
nt.links.new(comb.outputs[0], em.inputs["Color"]); nt.links.new(em.outputs[0], out.inputs["Surface"])
dm.use_fake_user = True
mirror = bpy.data.materials.new("mirror"); mirror.use_nodes = True
Pm = mirror.node_tree.nodes["Principled BSDF"]
Pm.inputs["Base Color"].default_value = (1, 1, 1, 1); Pm.inputs["Metallic"].default_value = 1.0
Pm.inputs["Roughness"].default_value = 0.0
mirror.use_fake_user = True

# небо, солнце, камера
world = bpy.data.worlds.new("sky"); scene.world = world; world.use_nodes = True
wn = world.node_tree
sky = wn.nodes.new("ShaderNodeTexSky"); sky.name = "Sky"; sky.sky_type = "MULTIPLE_SCATTERING"; sky.sun_disc = False
wn.links.new(sky.outputs[0], wn.nodes["Background"].inputs[0])
sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN")); scene.collection.objects.link(sun)
sun.data.angle = math.radians(0.8)
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); scene.collection.objects.link(cam); scene.camera = cam
cam.data.sensor_width = 36; cam.data.clip_start = 0.3; cam.data.clip_end = 60000

bpy.ops.wm.save_as_mainfile(filepath="/home/claude/nature/scene2.blend")
print("saved scene2; instances:", len(pos), "variant verts:", [len(o.data.vertices) for o in variants])
