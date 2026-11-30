import bpy, math, numpy as np
s = bpy.context.scene
for o in list(bpy.data.objects): bpy.data.objects.remove(o)
s.render.engine = 'CYCLES'; s.cycles.samples = 4; s.cycles.use_denoising = False
s.render.resolution_x = 360; s.render.resolution_y = 180
cam = bpy.data.objects.new('cam', bpy.data.cameras.new('cam'))
s.collection.objects.link(cam); s.camera = cam
cam.data.type = 'PANO'; cam.data.panorama_type = 'EQUIRECTANGULAR'
cam.rotation_euler = (math.radians(90), 0, 0)   # смотрит в +Y
w = bpy.data.worlds.new('w'); s.world = w; w.use_nodes = True
nt = w.node_tree; sky = nt.nodes.new('ShaderNodeTexSky'); sky.sky_type = 'MULTIPLE_SCATTERING'
sky.sun_elevation = math.radians(10); sky.sun_rotation = math.radians(90); sky.sun_disc = True
nt.links.new(sky.outputs[0], nt.nodes['Background'].inputs[0])
s.view_settings.view_transform = 'Standard'; s.view_settings.exposure = -9
s.render.filepath = '/home/claude/nature/sky0.png'
bpy.ops.render.render(write_still=True)
from PIL import Image
a = np.asarray(Image.open('/home/claude/nature/sky0.png').convert('L')).astype(float)
y, x = np.unravel_index(a.argmax(), a.shape)
print('brightest at x=%d of %d (center=forward +Y), y=%d' % (x, a.shape[1], y), 'max', a.max(), 'mean', a.mean())
