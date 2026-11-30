import bpy, math, numpy as np
from PIL import Image
s = bpy.context.scene
for o in list(bpy.data.objects): bpy.data.objects.remove(o)
s.render.engine = 'CYCLES'; s.cycles.samples = 2; s.cycles.use_denoising = False
s.render.resolution_x = 64; s.render.resolution_y = 64
s.view_settings.view_transform = 'Standard'; s.view_settings.exposure = -9
w = bpy.data.worlds.new('w'); s.world = w; w.use_nodes = True
nt = w.node_tree; sky = nt.nodes.new('ShaderNodeTexSky'); sky.sky_type = 'MULTIPLE_SCATTERING'
sky.sun_elevation = math.radians(5); sky.sun_rotation = math.radians(90); sky.sun_disc = False
nt.links.new(sky.outputs[0], nt.nodes['Background'].inputs[0])
cam = bpy.data.objects.new('cam', bpy.data.cameras.new('cam')); s.collection.objects.link(cam); s.camera = cam
res = {}
for name, zr in [('+Y', 0), ('+X', -90), ('-X', 90), ('-Y', 180)]:
    cam.rotation_euler = (math.radians(90), 0, math.radians(zr))
    s.render.filepath = f'/home/claude/nature/d{name}.png'
    bpy.ops.render.render(write_still=True)
    res[name] = np.asarray(Image.open(s.render.filepath).convert('L')).mean()
print('SKY rot=+90:', res)
# лампа: куда светит при моей формуле для AZ=+90
AZ, EL = 90, 5
sun = bpy.data.objects.new('sun', bpy.data.lights.new('sun', 'SUN')); s.collection.objects.link(sun)
sun.rotation_euler = (math.radians(90 - EL), 0, math.radians(180 + AZ))
import mathutils
d = sun.rotation_euler.to_matrix() @ mathutils.Vector((0, 0, -1))
print('LAMP light travels toward', [round(c, 2) for c in d], '=> sun is at', [round(-c, 2) for c in d])
