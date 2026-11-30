"""Камеры и солнце по планам. Используется рендером и анимацией."""
import math

SUN_AZ = -128.0
# pos, yaw (град, + вправо), pitch (град, + вверх), lens (мм), sun_el, sun_energy, sun_color, exposure
SHOTS = [
    dict(name="s1_rassvet",   pos=(-60, 380, 3.6),     yaw=-1.0,  pitch=4.0,  lens=26,  el=1.0, energy=5.5, color=(1.0, 0.42, 0.30), exp=0.55, crop=1.06, move=dict(d=(0, 12, 0), yaw=0.0, pitch=0.0, z0=1.00, z1=1.035)),
    dict(name="s2_vershina",  pos=(0, 300, 6.0),       yaw=2.1,   pitch=15.0, lens=70, el=2.2, energy=7.0, color=(1.0, 0.48, 0.33), exp=0.35, crop=1.10, move=dict(d=(0, 0, 0), yaw=0.0, pitch=-1.0, z0=1.00, z1=1.04)),
    dict(name="s3_u_vody",    pos=(200, 1600, 0.7),    yaw=-6.0,  pitch=3.0,  lens=20,  el=3.2, energy=8.0, color=(1.0, 0.53, 0.36), exp=0.35, crop=1.06, move=dict(d=(4.5, 0, 0), yaw=0.0, pitch=0.0, z0=1.00, z1=1.03)),
    dict(name="s4_polet",     pos=(-900, -700, 260),   yaw=14.0,  pitch=-6.5, lens=24,  el=4.5, energy=8.5, color=(1.0, 0.58, 0.40), exp=0.3, crop=1.06, move=dict(d=(6, 24, -4), yaw=0.0, pitch=0.0, z0=1.00, z1=1.00)),
    dict(name="s5_cherez",    pos=(-1300, 2600, 4.0),  yaw=48.0,  pitch=3.0,  lens=35,  el=5.5, energy=9.0, color=(1.0, 0.62, 0.43), exp=0.3, crop=1.10, move=dict(d=(0, 0, 0), yaw=1.6, pitch=0.0, z0=1.00, z1=1.02)),
    dict(name="s6_les",       pos=(-200, 600, 5.0),    yaw=4.0,   pitch=1.6,  lens=85,  el=6.5, energy=9.5, color=(1.0, 0.66, 0.47), exp=0.25, crop=1.06, move=dict(d=(15, 0, 0), yaw=0.0, pitch=0.0, z0=1.00, z1=1.02)),
    dict(name="s7_zoloto",    pos=(900, 900, 60.0),    yaw=-3.0,  pitch=-2.0, lens=24,  el=8.5, energy=10.5, color=(1.0, 0.72, 0.53), exp=0.15, crop=1.06, move=dict(d=(-1.5, 30, -6), yaw=0.0, pitch=0.0, z0=1.00, z1=1.00)),
    dict(name="s8_final",     pos=(-60, 380, 3.6),     yaw=-1.0,  pitch=4.0,  lens=22,  el=10.0, energy=11.0, color=(1.0, 0.76, 0.58), exp=0.1, crop=1.08, move=dict(d=(0, -6, 0), yaw=0.0, pitch=0.0, z0=1.045, z1=1.00)),
]
CROP = 1.06


def apply(S, shot, crop=None):
    crop = crop or shot.get("crop", CROP)
    cam = S.objects["cam"]; sun = S.objects["sun"]
    cam.location = shot["pos"]
    cam.rotation_euler = (math.radians(90 + shot["pitch"]), 0, math.radians(-shot["yaw"]))
    cam.data.lens = shot["lens"] / crop
    sky = S.world.node_tree.nodes["Sky"]
    sky.sun_elevation = math.radians(shot["el"]); sky.sun_rotation = math.radians(SUN_AZ)
    S.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.3
    sun.rotation_euler = (math.radians(90 - shot["el"]), 0, math.radians(180 - SUN_AZ))
    sun.data.energy = shot["energy"]; sun.data.color = shot["color"]
    S.view_settings.exposure = shot["exp"]
