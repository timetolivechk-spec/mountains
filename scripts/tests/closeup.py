import sys, math, bpy
sys.path.insert(0, "/home/claude/nature")
from shots import apply
bpy.ops.wm.open_mainfile(filepath="/home/claude/nature/scene2.blend")
S = bpy.context.scene
S.render.engine = "CYCLES"; S.cycles.samples = 16; S.cycles.use_denoising = True
S.render.resolution_x, S.render.resolution_y = 640, 360
S.view_settings.view_transform = "AgX"
apply(S, dict(pos=(400, 4300, 40), yaw=-20, pitch=6, lens=35, el=12, energy=10, color=(1, .8, .65), exp=0.3), 1.0)
S.render.filepath = "/home/claude/nature/test/closeup.png"
bpy.ops.render.render(write_still=True)
