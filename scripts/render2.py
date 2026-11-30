"""Рендер планов: python3 render2.py <beauty|data|sky> <W> <H> <spp> <shots: 0,1,..> <outdir> [crop]
Все планы — в одной сессии с persistent data: лес строится один раз."""
import sys, time
import bpy
sys.path.insert(0, "/home/claude/nature")
from shots import SHOTS, apply, CROP

PASS, W, H, SPP = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
IDS = [int(x) for x in sys.argv[5].split(",")]
OUTDIR = sys.argv[6]
crop = float(sys.argv[7]) if len(sys.argv) > 7 else None

bpy.ops.wm.open_mainfile(filepath="/home/claude/nature/scene2.blend")
S = bpy.context.scene
S.render.engine = "CYCLES"; S.cycles.device = "CPU"
S.render.resolution_x, S.render.resolution_y = W, H; S.render.resolution_percentage = 100
S.render.use_persistent_data = True
S.cycles.use_auto_tile = True; S.cycles.tile_size = 1024
S.cycles.denoising_prefilter = "FAST"
S.cycles.samples = SPP
S.cycles.use_adaptive_sampling = True; S.cycles.adaptive_threshold = 0.03
S.cycles.max_bounces = 6; S.cycles.diffuse_bounces = 3; S.cycles.glossy_bounces = 3
S.cycles.transmission_bounces = 0; S.cycles.volume_bounces = 0
S.cycles.caustics_reflective = False; S.cycles.caustics_refractive = False
S.render.image_settings.file_format = "PNG"; S.render.image_settings.color_depth = "16"

if PASS in ("beauty", "sky"):
    S.cycles.use_denoising = True
    S.cycles.denoiser = "OPENIMAGEDENOISE"
    S.view_settings.view_transform = "AgX"
    try:
        S.view_settings.look = "AgX - Base Contrast"
    except Exception:
        pass
    S.render.image_settings.color_mode = "RGB"
    if PASS == "sky":
        for n in ("terrain", "forest", "water"):
            S.objects[n].hide_render = True
else:
    S.cycles.use_denoising = False
    S.view_settings.view_transform = "Standard"; S.view_settings.look = "None"
    S.render.film_transparent = True
    S.cycles.pixel_filter_type = "BOX"; S.cycles.filter_width = 1.0
    S.cycles.use_adaptive_sampling = False
    S.objects["sun"].hide_render = True
    S.render.image_settings.color_mode = "RGBA"
    data = bpy.data.materials["data"]; mirror = bpy.data.materials["mirror"]
    data.cycles.emission_sampling = "NONE"
    S.objects["terrain"].data.materials[0] = data
    for ob in bpy.data.collections["tree_variants"].objects:
        ob.data.materials[0] = data; ob.data.materials[1] = data
    S.objects["water"].data.materials[0] = mirror

for i in IDS:
    sh = SHOTS[i]
    apply(S, sh, crop)
    if W == 0:
        c = sh.get("crop", CROP)
        S.render.resolution_x = int(round(2560 * c / 2)) * 2; S.render.resolution_y = int(round(1440 * c / 2)) * 2
    if PASS == "data":
        S.view_settings.exposure = 0.0
        S.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.0
    S.render.filepath = f"{OUTDIR}/{sh['name']}_{PASS}.png"
    t = time.time()
    bpy.ops.render.render(write_still=True)
    print(f"RENDER {sh['name']} {PASS} {time.time() - t:.1f} s", flush=True)
