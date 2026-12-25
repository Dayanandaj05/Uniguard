"""blender -b -P scripts/synth/smoke.py -- ASSETS BVH OUT.png : one person, one motion, one picture."""
import random
import sys
from pathlib import Path

import bpy
from mathutils import Quaternion, Vector

sys.path.insert(0, str(Path(__file__).parent))
import human  # noqa: E402

assets, bvh, out = sys.argv[sys.argv.index("--") + 1:][:3]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.preferences.addon_enable(module="bl_ext.user_default.mpfb")
rng = random.Random(3)
scene = bpy.context.scene
source, start, end = human.load_motion(bvh)
frames = [start + int(i * (end - start) / 5) for i in range(6)]
data = human.samples(source, frames)
for i, sample in enumerate(data):  # six poses side by side, one person each
    rig, _ = human.create(assets, rng, f"p{i}")
    rt = human.Retarget(rig, source)
    rt.apply(1, sample, sample["hips"], Vector((i * 1.2 - 3, 0, 0)), Quaternion((1, 0, 0, 0)))
source.hide_render = True
bpy.ops.mesh.primitive_plane_add(size=30)
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
scene.collection.objects.link(cam)
cam.location = (0, -8, 3)
cam.rotation_euler = (1.33, 0, 0)
cam.data.lens = 40
scene.camera = cam
sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
sun.data.energy, sun.rotation_euler = 3, (0.7, 0.3, 0)
scene.collection.objects.link(sun)
scene.world = bpy.data.worlds.new("w")
scene.world.color = (0.3, 0.3, 0.32)
scene.render.engine = "BLENDER_EEVEE"
scene.render.resolution_x, scene.render.resolution_y = 1280, 480
scene.render.filepath = out
bpy.ops.render.render(write_still=True)
