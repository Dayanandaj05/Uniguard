"""Blender: render short CCTV-like clips with exact ground truth. SIMULATED footage.

    blender -b -P scripts/synth/scene.py -- --assets DIR --bvh DIR --out DIR --kinds left,removed --n 10 [--start 0]

Each clip is a room seen by a fixed camera, one adult made with MPFB, moved by CMU motion capture, and a JSON file
with what happened and when: person and object boxes per frame, the floor zone as drawn on the picture, and the true
events. Everything random comes from the clip number, so a clip can be rendered again exactly.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
import sys
from pathlib import Path

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Quaternion, Vector

sys.path.insert(0, str(Path(__file__).parent))
import human  # noqa: E402

FPS, MOCAP_FPS, W, H = 8, 120, 640, 360
MOTIONS = {"walk": "07_01", "pick": "69_70", "cry": "79_72", "face": "22_03", "stand": "69_70"}


def material(name: str, rgb, rough: float = 0.8, noise: float = 0.0, scale: float = 4.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nodes, links = m.node_tree.nodes, m.node_tree.links
    shader = nodes["Principled BSDF"]
    shader.inputs["Base Color"].default_value = (*rgb, 1)
    shader.inputs["Roughness"].default_value = rough
    if noise:
        tex, ramp, coord = nodes.new("ShaderNodeTexNoise"), nodes.new("ShaderNodeValToRGB"), nodes.new("ShaderNodeTexCoord")
        tex.inputs["Scale"].default_value = scale
        tex.inputs["Detail"].default_value = 8
        ramp.color_ramp.elements[0].color = (*[c * (1 - noise) for c in rgb], 1)
        ramp.color_ramp.elements[1].color = (*[min(c * (1 + noise), 1) for c in rgb], 1)
        ramp.color_ramp.elements[0].position, ramp.color_ramp.elements[1].position = 0.35, 0.65
        links.new(coord.outputs["Object"], tex.inputs["Vector"])
        links.new(tex.outputs["Fac"], ramp.inputs["Fac"])
        links.new(ramp.outputs["Color"], shader.inputs["Base Color"])
    return m


def box(name: str, size, at, mat, bevel: float = 0.02):
    bpy.ops.mesh.primitive_cube_add(size=1, location=at)
    o = bpy.context.object
    o.name = name
    o.scale = size
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    if bevel:
        mod = o.modifiers.new("bevel", "BEVEL")
        mod.width, mod.segments = bevel, 2
    o.data.materials.append(mat)
    return o


def shade(rng, lo=0.05, hi=0.6):
    return tuple(rng.uniform(lo, hi) for _ in range(3))


def room(rng: random.Random):
    bpy.ops.mesh.primitive_plane_add(size=40)
    bpy.context.object.data.materials.append(material("floor", shade(rng, 0.15, 0.55), rng.uniform(0.3, 0.9), 0.25, rng.uniform(1, 6)))
    wall = material("wall", shade(rng, 0.3, 0.8), 0.9, 0.08, 1.0)
    box("back", (20, 0.2, 4), (0, 6.5, 2), wall, 0)
    box("side", (0.2, 20, 4), (rng.choice((-6.0, 6.0)), 0, 2), wall, 0)
    for i in range(rng.randint(2, 6)):  # furniture, kept to the back and sides so the floor in front stays walkable
        x = rng.choice((-1, 1)) * rng.uniform(2.8, 5.0) if i % 2 else rng.uniform(-5, 5)
        y = rng.uniform(-1, 4) if i % 2 else rng.uniform(4.5, 5.8)
        box(f"furniture{i}", (rng.uniform(0.4, 1.6), rng.uniform(0.3, 0.8), rng.uniform(0.4, 1.8)), (x, y, 0.45),
            material(f"f{i}", shade(rng), 0.6, 0.15))
    scene = bpy.context.scene
    scene.world = bpy.data.worlds.new("w")
    scene.world.use_nodes = True
    bg = scene.world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0.75, 0.78, 0.85, 1)
    bg.inputs["Strength"].default_value = rng.uniform(0.35, 0.9)
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    sun.data.energy = rng.uniform(1.0, 3.0)
    sun.data.angle = 0.3
    sun.rotation_euler = (rng.uniform(0.2, 0.9), rng.uniform(-0.6, 0.6), rng.uniform(-3, 3))
    scene.collection.objects.link(sun)


def camera(rng: random.Random):
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    bpy.context.scene.collection.objects.link(cam)
    cam.location = (rng.uniform(-1.5, 1.5), rng.uniform(-6.5, -5.0), rng.uniform(2.4, 3.6))
    aim = Vector((rng.uniform(-0.4, 0.4), rng.uniform(0.4, 1.6), 0.6))
    cam.rotation_euler = (aim - cam.location).to_track_quat("-Z", "Y").to_euler()
    cam.data.lens = rng.uniform(24, 34)
    bpy.context.scene.camera = cam
    return cam


def on_screen(cam, points) -> list[float] | None:
    """Pixel box around world points, clipped to the picture; None if outside it."""
    scene = bpy.context.scene
    uv = [world_to_camera_view(scene, cam, p) for p in points]
    uv = [(u.x * W, (1 - u.y) * H) for u in uv if u.z > 0]
    if not uv:
        return None
    x0, x1 = max(min(u[0] for u in uv), 0), min(max(u[0] for u in uv), W)
    y0, y1 = max(min(u[1] for u in uv), 0), min(max(u[1] for u in uv), H)
    return [round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)] if x1 - x0 > 2 and y1 - y0 > 2 else None


def corners(obj):
    return [obj.matrix_world @ Vector(c) for c in obj.bound_box]


class Actor:
    """One person and the motions they can perform, posed frame by frame."""

    def __init__(self, rng, assets: str, bvh: str, names) -> None:
        self.rig, self.meshes = human.create(assets, rng)
        self.clips, self.sources = {}, {}
        for name in names:
            source, start, end = human.load_motion(f"{bvh}/{MOTIONS[name]}.bvh")
            source.hide_render = True
            frames = list(range(start + 2, end, 3))  # 40 samples a second, skipping the T-pose at the start
            self.clips[name] = human.samples(source, frames)
            self.sources[name] = source
        self.retarget = {n: human.Retarget(self.rig, s) for n, s in self.sources.items()}
        self.frame = 0
        if "walk" in self.clips:
            walk = self.clips["walk"]
            path = walk[-1]["hips"] - walk[0]["hips"]
            self.walk_heading = math.atan2(path.y, path.x)
            self.walk_speed = path.xy.length * self.retarget["walk"].scale / (len(walk) / 40)
            # one stride: the later frame whose pose is closest to the first
            def gap(i):
                return sum(walk[0]["rot"][b].rotation_difference(walk[i]["rot"][b]).angle for b in ("LeftUpLeg", "RightUpLeg", "LeftLeg", "RightLeg"))
            self.period = min(range(30, min(70, len(walk))), key=gap)

    def walk(self, t: int, distance: float, at: Vector, heading: float) -> None:
        """Mid-walk pose after `distance` metres, standing at `at` and facing `heading` (no foot sliding)."""
        metres = self.walk_speed * self.period / 40
        sample = self.clips["walk"][int((distance % metres) / metres * self.period)]
        turn = Quaternion((0, 0, 1), heading - self.walk_heading)
        self.retarget["walk"].apply(t, sample, sample["hips"], at, turn)

    def play(self, t: int, name: str, index: int, at: Vector, heading: float) -> None:
        clip = self.clips[name]
        sample = clip[index % len(clip)]
        forward = sample["rot"]["Hips"] @ Vector((0, -1, 0))
        first = clip[0]["rot"]["Hips"] @ Vector((0, -1, 0))
        turn = Quaternion((0, 0, 1), heading - math.atan2(first.y, first.x))
        self.retarget[name].apply(t, sample, sample["hips"], at, turn)
        del forward

    def tip(self, t: int, angle: float, axis: Vector, feet: Vector) -> None:
        """Turn the whole posed body about the feet (90 degrees lies it on the floor) and keep it on the floor."""
        rig = self.rig
        tilt = Quaternion(axis, angle)
        rig.rotation_quaternion = tilt @ rig.rotation_quaternion
        rig.location = feet + tilt @ (rig.location - feet)
        bpy.context.view_layer.update()
        low = min(min((rig.matrix_world @ p.head).z, (rig.matrix_world @ p.tail).z) for p in rig.pose.bones)
        rig.location.z += max(0.07 - low, 0.0)
        rig.keyframe_insert("location", frame=t)
        rig.keyframe_insert("rotation_quaternion", frame=t)

    def joints(self):
        return [self.rig.matrix_world @ p for b in self.rig.pose.bones for p in (b.head, b.tail)]

    def hand(self) -> Vector:
        return self.rig.matrix_world @ self.rig.pose.bones["RightHand"].tail


def a_bag(rng):
    mat = material("bag", rng.choice([(0.02, 0.02, 0.02), (0.25, 0.02, 0.02), (0.02, 0.05, 0.2), (0.2, 0.1, 0.04), (0.5, 0.35, 0.05)]), 0.7, 0.2, 10)
    size = (rng.uniform(0.35, 0.55), rng.uniform(0.18, 0.3), rng.uniform(0.3, 0.45))
    body = box("object", size, (0, 0, size[2] / 2), mat, 0.07)
    bpy.ops.mesh.primitive_torus_add(major_radius=size[0] * 0.22, minor_radius=0.015, rotation=(math.pi / 2, 0, 0))
    handle = bpy.context.object
    handle.parent = body
    handle.location = (0, 0, size[2] / 2)
    handle.data.materials.append(mat)
    return body, size


def put(obj, at: Vector, t: int) -> None:
    obj.location = at
    obj.keyframe_insert("location", frame=t)


def hold_keys(obj) -> None:
    """Keys hold until the next one: interpolated, a bag set down would slide to where it is later picked up."""
    for layer in obj.animation_data.action.layers:
        for strip in layer.strips:
            for bag in strip.channelbags:
                for curve in bag.fcurves:
                    for key in curve.keyframe_points:
                        key.interpolation = "CONSTANT"


def show(obj, visible: bool, t: int) -> None:
    for o in [obj, *obj.children_recursive]:
        o.hide_render = not visible
        o.keyframe_insert("hide_render", frame=t)


def route(rng) -> tuple[Vector, Vector, Vector]:
    """Where someone comes from, the spot they visit, and where they leave."""
    spot = Vector((rng.uniform(-1.8, 1.8), rng.uniform(-0.2, 2.6), 0))
    a, b = rng.sample((-6.0, 6.0), 2) if rng.random() < 0.7 else [rng.choice((-6.0, 6.0))] * 2
    return Vector((a, rng.uniform(-0.5, 3.5), 0)), spot, Vector((b, rng.uniform(-0.5, 3.5), 0))


def walking(start: Vector, end: Vector, speed: float):
    """Per-frame (distance, position, heading) along a straight walk."""
    step = end - start
    n = max(int(step.length / speed * FPS), 1)
    heading = math.atan2(step.y, step.x)
    return [(step.length * i / n, start + step * (i / n), heading) for i in range(n + 1)]


def build(kind: str, rng: random.Random, assets: str, bvh: str):
    """Animate one clip. Returns (number of frames, events, object, zone)."""
    needs = {"walk"} | {"left": {"pick"}, "pickup": {"pick"}, "removed": {"pick"}, "crouch": {"pick"}, "fall": {"pick"}, "liedown": {"pick"},
                        "face": {"cry"}, "loiter": {"cry"}}.get(kind, set())
    actor = Actor(rng, assets, bvh, sorted(needs))
    events, t = [], 1
    enter, spot, leave = route(rng)
    speed = actor.walk_speed
    obj = size = None
    half = rng.uniform(0.8, 1.3)
    zone = [spot + Vector((dx * half, dy * half, 0)) for dx, dy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    if kind in ("left", "pickup", "removed"):
        obj, size = a_bag(rng)
    rest = lambda: Vector((spot.x + 0.45, spot.y, size[2] / 2))
    quiet = int(rng.uniform(5, 8) * FPS)  # the empty scene the rules learn first
    if kind in ("fall", "liedown", "stroll"):
        quiet = 2
        enter = spot + (enter - spot).normalized() * rng.uniform(1.0, 2.5)  # already in the room

    def hold(t: int, frames: int) -> int:
        actor.rig.hide_render = False
        return t + frames

    def visible(flag: bool, t: int) -> None:
        for m in actor.meshes:
            m.hide_render = not flag
            m.keyframe_insert("hide_render", frame=t)

    def go(t: int, path, carry: bool) -> int:
        for distance, at, heading in path:
            actor.walk(t, distance, at, heading)
            if carry:
                put(obj, actor.hand() + Vector((0, 0, -size[2] / 2)), t)
            t += 1
        return t

    def bend(t: int, heading: float, change) -> int:
        """Crouch to the floor and rise (the lowest part of the motion); `change` happens at the bottom."""
        clip = actor.clips["pick"]
        low = min(range(len(clip)), key=lambda i: clip[i]["hips"].z)
        span = list(range(max(low - 60, 0), min(low + 60, len(clip)), 5))
        for i in span:
            actor.play(t, "pick", i, spot, heading)
            if change and i >= low:
                change(t)
                change = None
            elif kind in ("left", "pickup") and change:
                put(obj, actor.hand() + Vector((0, 0, -size[2] / 2)), t)
            t += 1
        return t

    def go_down(t: int, heading: float, seconds: float, still: float, sudden: bool) -> int:
        """A fall (fast, accelerating, knees giving way) or somebody lying down on purpose (slow, crouching first)."""
        clip = actor.clips["pick"]
        low = min(range(len(clip)), key=lambda i: clip[i]["hips"].z)
        side = rng.choice((0.0, math.pi / 2, -math.pi / 2, math.pi)) + rng.uniform(-0.3, 0.3)  # which way it goes
        axis = Vector((math.cos(heading + side + math.pi / 2), math.sin(heading + side + math.pi / 2), 0))
        bend_to = rng.uniform(0.1, 0.6) if sudden else rng.uniform(0.8, 1.0)
        n = max(int(seconds * FPS), 2)
        for i in range(1, n + 1 + int(still * FPS)):
            x = min(i / n, 1.0)
            actor.play(t, "pick", int((low - 60) + 60 * bend_to * min(x * (1 if sudden else 2), 1.0)), spot, heading)
            angle = math.radians(88) * (x * x if sudden else max(x * 2 - 1, 0.0))
            actor.tip(t, angle, axis, spot.copy())
            t += 1
        return t

    visible(False, 1)
    if kind == "removed":
        put(obj, rest(), 1)
        show(obj, True, 1)  # there from the first frame until somebody carries it off
    elif obj:
        show(obj, False, 1)
    t += quiet
    if kind in ("left", "pickup", "removed"):
        visible(True, t)
        if kind != "removed":
            show(obj, True, t)
        first = walking(enter, spot, speed)
        heading = first[-1][2]
        t = go(t, first, kind != "removed")
        if kind == "removed":
            t = bend(t, heading, lambda at: put(obj, actor.hand() + Vector((0, 0, -size[2] / 2)), at))
            taken = t
            t = go(t, walking(spot, leave, speed), True)
            visible(False, t)
            show(obj, False, t)
            events.append({"kind": "removed", "t": round(taken / FPS, 2)})
        else:
            t = bend(t, heading, lambda at: put(obj, rest(), at))
            away = walking(spot, leave, speed)
            t = go(t, away, False)
            visible(False, t)
            gone = t
            if kind == "left":
                events.append({"kind": "left", "t": round(gone / FPS, 2)})
            else:  # they come back for it well before the alert time: no event
                t += int(rng.uniform(3, 6) * FPS)
                visible(True, t)
                back = walking(leave, spot, speed)
                t = go(t, back, False)
                t = bend(t, back[-1][2], lambda at: put(obj, actor.hand() + Vector((0, 0, -size[2] / 2)), at))
                t = go(t, walking(spot, enter, speed), True)
                visible(False, t)
                show(obj, False, t)
        t += int(24 * FPS)
    else:
        visible(True, t)
        first = walking(enter, spot, speed)
        heading = -math.pi / 2 + rng.uniform(-0.8, 0.8)  # towards the camera
        if kind == "pass":  # straight through, never near the zone
            y = spot.y + rng.choice((-1, 1)) * (half + rng.uniform(0.6, 1.2))
            t = go(t, walking(Vector((enter.x, y, 0)), Vector((-enter.x, y, 0)), speed), False)
        else:
            t = go(t, first, False)
            if kind in ("fall", "liedown"):
                start = t
                seconds = rng.uniform(0.5, 1.2) if kind == "fall" else rng.uniform(3.0, 5.0)
                t = go_down(t, first[-1][2], seconds, rng.uniform(3, 5), kind == "fall")
                events.append({"kind": kind, "t": round(start / FPS, 2), "end": round(t / FPS, 2)})
                t += FPS
                return t, events, actor, obj, zone
            if kind == "crouch":
                start = t
                t = bend(t, heading, None)
                events.append({"kind": "crouch", "t": round(start / FPS, 2), "end": round(t / FPS, 2)})
            if kind in ("face", "loiter"):
                seconds = rng.uniform(16, 22) if kind == "loiter" else rng.uniform(5, 9)
                start = t
                for i in range(int(seconds * FPS)):
                    actor.play(t, "cry", 40 + i * 5, spot, heading)
                    t += 1
                if kind == "face":
                    events.append({"kind": "face", "t": round(start / FPS, 2), "end": round(t / FPS, 2)})
            if kind == "visit":  # in and straight out again
                pass
            t = go(t, walking(spot, leave, speed), False)
        visible(False, t)
        t += FPS * 4
    return t, events, actor, obj, zone


def render(kind: str, number: int, args) -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.preferences.addon_enable(module="bl_ext.user_default.mpfb")
    rng = random.Random(number)
    scene = bpy.context.scene
    room(rng)
    cam = camera(rng)
    n, events, actor, obj, zone = build(kind, rng, args.assets, args.bvh)
    if obj:
        hold_keys(obj)
    scene.render.engine = "BLENDER_EEVEE"
    scene.eevee.taa_render_samples = 8
    scene.render.resolution_x, scene.render.resolution_y = W, H
    scene.render.image_settings.file_format = "JPEG"
    scene.render.image_settings.quality = 85
    frames = Path(args.out) / f"_{number}"
    frames.mkdir(parents=True, exist_ok=True)
    rows = []
    for f in range(1, n):
        scene.frame_set(f)
        bpy.context.view_layer.update()
        person = None if actor.meshes[0].hide_render else on_screen(cam, actor.joints())
        thing = on_screen(cam, corners(obj)) if obj and not obj.hide_render else None
        rows.append({"t": round(f / FPS, 3), "person": person, "object": thing})
        scene.render.filepath = str(frames / f"{f:05d}.jpg")
        bpy.ops.render.render(write_still=True)
    stem = f"{kind}_{number:04d}"
    scene.frame_set(1)
    uv = [world_to_camera_view(scene, cam, p) for p in zone]
    polygon = [[round(min(max(u.x, 0), 1), 4), round(min(max(1 - u.y, 0), 1), 4)] for u in uv]
    subprocess.run(["/opt/homebrew/bin/ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", str(frames / "%05d.jpg"),
                    "-vf", "noise=alls=6:allf=t", "-c:v", "libx264", "-crf", "26", "-pix_fmt", "yuv420p",
                    str(Path(args.out) / f"{stem}.mp4")], check=True)
    for f in frames.iterdir():
        f.unlink()
    frames.rmdir()
    (Path(args.out) / f"{stem}.json").write_text(json.dumps(
        {"data_source": "SIMULATED (Blender, MPFB, CMU mocap)", "kind": kind, "seed": number, "fps": FPS,
         "size": [W, H], "zone": polygon, "events": events, "frames": rows}))
    print("DONE", stem, n, "frames", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", required=True)
    ap.add_argument("--bvh", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--kinds", required=True)
    ap.add_argument("--n", type=int, default=1, help="clips of each kind")
    ap.add_argument("--start", type=int, default=0)
    args = ap.parse_args(sys.argv[sys.argv.index("--") + 1:])
    Path(args.out).mkdir(parents=True, exist_ok=True)
    kinds = args.kinds.split(",")
    for i in range(args.start, args.start + args.n):
        for k, kind in enumerate(kinds):
            number = i * 20 + k
            if not (Path(args.out) / f"{kind}_{number:04d}.json").is_file():
                render(kind, number, args)


if __name__ == "__main__":
    main()
