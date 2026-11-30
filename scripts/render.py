"""Рендер сцены: python3 render.py <pass: beauty|data|sky> <width> <height> <spp> <out.png>
Параметры камеры и света — здесь, чтобы подбирать композицию без пересборки сцены."""
import sys, math, time
import bpy

PASS, W, H, SPP, OUT = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
CROP = float(sys.argv[6]) if len(sys.argv) > 6 else 1.0   # >1 — запас поля для наезда камеры

bpy.ops.wm.open_mainfile(filepath="/home/claude/nature/scene.blend")
S = bpy.context.scene
cam = S.objects["cam"]; sun = S.objects["sun"]

# --- камера: низко над водой, смотрит на хребет ---
cam.location = (-60, 380, 3.6)
cam.rotation_euler = (math.radians(90 + 4.0), 0, math.radians(-1.0))
cam.data.lens = 26 / CROP          # шире на величину запаса

# --- солнце: низко, слева-спереди ---
SUN_EL, SUN_AZ = 3.6, -128.0       # азимут от +Y к +X: минус — влево, |>90| — за спиной
sky = S.world.node_tree.nodes["Sky"]
sky.sun_elevation = math.radians(SUN_EL)
sky.sun_rotation = math.radians(SUN_AZ)
S.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.3
sun.rotation_euler = (math.radians(90 - SUN_EL), 0, math.radians(180 - SUN_AZ))
sun.data.energy = 8.5
sun.data.color = (1.0, 0.55, 0.36)

S.render.engine = "CYCLES"
S.cycles.device = "CPU"
S.render.resolution_x, S.render.resolution_y = W, H
S.render.resolution_percentage = 100
S.cycles.samples = SPP
S.cycles.use_adaptive_sampling = True
S.cycles.adaptive_threshold = 0.03
S.cycles.max_bounces = 6
S.cycles.diffuse_bounces = 3; S.cycles.glossy_bounces = 3
S.cycles.transmission_bounces = 0; S.cycles.volume_bounces = 0
S.cycles.caustics_reflective = False; S.cycles.caustics_refractive = False
S.render.image_settings.file_format = "PNG"
S.render.image_settings.color_depth = "16"
S.render.filepath = OUT

if PASS == "beauty" or PASS == "sky":
    S.cycles.use_denoising = True
    try:
        S.cycles.denoiser = "OPENIMAGEDENOISE"
    except Exception as e:
        print("denoiser:", e)
    S.view_settings.view_transform = "AgX"
    try:
        S.view_settings.look = "AgX - Base Contrast"
    except Exception as e:
        print("look:", e)
    S.view_settings.exposure = float(sys.argv[7]) if len(sys.argv) > 7 else 0.0
    S.render.image_settings.color_mode = "RGB"
    if PASS == "sky":
        for n in ("terrain", "trees", "water"):
            S.objects[n].hide_render = True
elif PASS == "data":
    S.cycles.use_denoising = False
    S.view_settings.view_transform = "Standard"
    S.view_settings.look = "None"
    S.view_settings.exposure = 0.0
    S.render.film_transparent = True
    S.cycles.pixel_filter_type = "BOX"
    S.cycles.filter_width = 1.0
    S.cycles.use_adaptive_sampling = False
    S.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.0
    S.objects["sun"].hide_render = True
    S.render.image_settings.color_mode = "RGBA"
    data = bpy.data.materials["data"]; mirror = bpy.data.materials["mirror"]
    try:
        data.emission_sampling = "NONE"
    except Exception as e:
        data.cycles.emission_sampling = "NONE"
    S.objects["terrain"].data.materials[0] = data
    S.objects["trees"].data.materials[0] = data
    S.objects["water"].data.materials[0] = mirror

t = time.time()
bpy.ops.render.render(write_still=True)
print("RENDER_TIME %.1f s" % (time.time() - t))
