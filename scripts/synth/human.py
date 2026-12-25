"""Blender side: an MPFB person on the CMU rig, driven by a CMU motion file.

The two skeletons share bone names but not rest poses, so each bone is given the source bone's world rotation after
first turning its own rest direction onto the source's. The hips follow the recorded path, scaled by leg length, and
every frame is lifted or lowered so the lowest foot or body joint rests on the floor (no floating, no sinking).
"""
from __future__ import annotations

import glob
import random

import bpy
from mathutils import Vector

FOOT_BONES = ("LeftFoot", "RightFoot", "LeftToeBase", "RightToeBase")


def _services():
    from bl_ext.user_default.mpfb.services.humanservice import HumanService
    from bl_ext.user_default.mpfb.services.targetservice import TargetService

    return HumanService, TargetService


def create(assets: str, rng: random.Random, name: str = "person"):
    """A random ADULT in ordinary clothes. Returns (armature, meshes)."""
    human, targets = _services()
    macro = targets.get_default_macro_info_dict()
    male = rng.random() < 0.5
    macro["gender"] = 1.0 if male else 0.0
    macro["age"] = rng.uniform(0.5, 0.85)  # MPFB: 0.5 is 25 years; never below, so never a minor
    for key in ("muscle", "weight", "height"):
        macro[key] = rng.uniform(0.3, 0.7)
    for k in macro["race"]:
        macro["race"][k] = rng.random()
    body = human.create_human(macro_detail_dict=macro, feet_on_ground=True)
    rig = human.add_builtin_rig(body, "cmu_mb", import_weights=True)
    skins = sorted(glob.glob(f"{assets}/skins/*_{'male' if male else 'female'}/*.mhmat"))
    skins = [s for s in skins if "young" in s or "middleage" in s or "old" in s]
    human.set_character_skin(rng.choice(skins), body, skin_type="GAMEENGINE", material_instances=False)
    sex = "male" if male else "female"
    clothes = sorted(glob.glob(f"{assets}/clothes/{sex}_*suit*/*.mhclo"))
    wear = [rng.choice(clothes), rng.choice(sorted(glob.glob(f"{assets}/clothes/shoes*/*.mhclo")))]
    hair = sorted(glob.glob(f"{assets}/hair/*/*.mhclo"))
    if hair:
        wear.append(rng.choice(hair))
    for item in wear:
        human.add_mhclo_asset(item, body, material_type="GAMEENGINE", subdiv_levels=0)
    rig.name = name
    return rig, [o for o in [body, *rig.children_recursive] if o.type == "MESH"]


def load_motion(path: str):
    before = set(bpy.data.objects)
    bpy.ops.import_anim.bvh(filepath=path, axis_forward="-Z", axis_up="Y", global_scale=0.056, rotate_mode="QUATERNION",
                            update_scene_fps=False, use_fps_scale=False)
    source = (set(bpy.data.objects) - before).pop()
    start, end = (int(v) for v in source.animation_data.action.frame_range)
    return source, start, end


def samples(source, frames: list[int]) -> list[dict]:
    """World rotation change of every source bone, and the hips position, at the given motion frames."""
    scene = bpy.context.scene
    rest = {b.name: (source.matrix_world @ b.matrix_local).to_quaternion() for b in source.data.bones}
    out = []
    for f in frames:
        scene.frame_set(f)
        bpy.context.view_layer.update()
        out.append({"rot": {p.name: (source.matrix_world @ p.matrix).to_quaternion() @ rest[p.name].inverted()
                            for p in source.pose.bones},
                    "hips": source.matrix_world @ source.pose.bones["Hips"].head,
                    "feet": min((source.matrix_world @ source.pose.bones[b].head).z for b in FOOT_BONES)})
    return out


def _rest_dir(rig, name: str) -> Vector:
    bone = rig.data.bones[name]
    return (bone.tail_local - bone.head_local).normalized()


class Retarget:
    def __init__(self, rig, source) -> None:
        self.rig = rig
        names = [b.name for b in rig.data.bones if b.name in source.data.bones]  # parents come before children
        self.names = names
        self.align = {n: _rest_dir(rig, n).rotation_difference(
            ((source.matrix_world @ source.data.bones[n].tail_local) - (source.matrix_world @ source.data.bones[n].head_local)).normalized())
            for n in names}
        hips_rig = rig.data.bones["Hips"].head_local.z - min(rig.data.bones[b].head_local.z for b in FOOT_BONES)
        hips_src = source.data.bones["Hips"].head_local  # the BVH rest pose has its hips at the origin
        low = min((source.data.bones[b].head_local for b in FOOT_BONES), key=lambda v: (v - hips_src).length * -1)
        self.scale = hips_rig / max((hips_src - low).length, 1e-3)
        self.ankle = min(rig.data.bones[b].head_local.z for b in FOOT_BONES)
        for p in rig.pose.bones:
            p.rotation_mode = "QUATERNION"

    def apply(self, frame: int, sample: dict, origin: Vector, offset: Vector, turn) -> None:
        """Key the rig at `frame`. `origin` is the motion's first hips position, `offset` where it starts in the room."""
        rig = self.rig
        world = {}
        for p in rig.pose.bones:
            rest = p.bone.matrix_local.to_quaternion()
            parent = p.parent
            carried = world[parent.name] @ parent.bone.matrix_local.to_quaternion().inverted() @ rest if parent else rest
            target = sample["rot"][p.name] @ self.align[p.name] @ rest if p.name in self.names else carried
            world[p.name] = target
            p.rotation_quaternion = carried.inverted() @ target
            p.keyframe_insert("rotation_quaternion", frame=frame)
        move = turn @ ((sample["hips"] - origin) * self.scale)
        rig.location = Vector((offset.x + move.x, offset.y + move.y, 0.0))
        rig.rotation_mode = "QUATERNION"
        rig.rotation_quaternion = turn
        bpy.context.view_layer.update()
        low = min(min((rig.matrix_world @ p.head).z, (rig.matrix_world @ p.tail).z) for p in rig.pose.bones)
        rig.location.z = self.ankle * 0.3 - low + max(sample["feet"] * self.scale - 0.25, 0.0)  # keep real jumps
        rig.keyframe_insert("location", frame=frame)
        rig.keyframe_insert("rotation_quaternion", frame=frame)
