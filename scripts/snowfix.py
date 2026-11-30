"""Этап реализма: мелкий рельеф и чёткая граница снега в материале рельефа. Перезаписывает scene2.blend."""
import bpy
bpy.ops.wm.open_mainfile(filepath="/home/claude/nature/scene2.blend")
m = bpy.data.materials["terrain"]; nt = m.node_tree; N = nt.nodes; L = nt.links
attr = next(n for n in N if n.type == "ATTRIBUTE" and n.attribute_name == "col")
mul = next(n for n in N if n.type == "MIX" and n.blend_type == "MULTIPLY")
bump = next(n for n in N if n.type == "BUMP")
tc = next(n for n in N if n.type == "TEX_COORD")
# шум мелкого масштаба для границы снега и рельефа
n3 = N.new("ShaderNodeTexNoise"); n3.inputs["Scale"].default_value = 0.06; n3.inputs["Detail"].default_value = 10
n3.inputs["Roughness"].default_value = 0.6
n4 = N.new("ShaderNodeTexNoise"); n4.inputs["Scale"].default_value = 0.25; n4.inputs["Detail"].default_value = 8
for n_ in (n3, n4):
    L.new(tc.outputs["Object"], n_.inputs["Vector"])
bw = N.new("ShaderNodeRGBToBW"); L.new(attr.outputs["Color"], bw.inputs[0])
off = N.new("ShaderNodeMath"); off.operation = "MULTIPLY_ADD"
off.inputs[1].default_value = 0.35; off.inputs[2].default_value = -0.175
L.new(n3.outputs["Fac"], off.inputs[0])
add = N.new("ShaderNodeMath"); add.operation = "ADD"
L.new(bw.outputs[0], add.inputs[0]); L.new(off.outputs[0], add.inputs[1])
mr = N.new("ShaderNodeMapRange"); mr.inputs["From Min"].default_value = 0.40; mr.inputs["From Max"].default_value = 0.50
mr.clamp = True
L.new(add.outputs[0], mr.inputs["Value"])
mix = N.new("ShaderNodeMix"); mix.data_type = "RGBA"
L.new(mr.outputs["Result"], mix.inputs["Factor"])
L.new(attr.outputs["Color"], mix.inputs[6])
mix.inputs[7].default_value = (0.88, 0.90, 0.94, 1.0)
L.new(mix.outputs[2], mul.inputs[6])
# рельеф: прибавляем мелкие масштабы к существующей высоте
old_h = bump.inputs["Height"].links[0].from_socket
h1 = N.new("ShaderNodeMath"); h1.operation = "MULTIPLY_ADD"; h1.inputs[1].default_value = 0.55
L.new(n3.outputs["Fac"], h1.inputs[0]); L.new(old_h, h1.inputs[2])
h2 = N.new("ShaderNodeMath"); h2.operation = "MULTIPLY_ADD"; h2.inputs[1].default_value = 0.30
L.new(n4.outputs["Fac"], h2.inputs[0]); L.new(h1.outputs[0], h2.inputs[2])
L.new(h2.outputs[0], bump.inputs["Height"])
bump.inputs["Strength"].default_value = 0.7
bpy.ops.wm.save_as_mainfile(filepath="/home/claude/nature/scene2.blend")
print("snowfix ok")
