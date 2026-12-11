"""Two free bodies on the SO-101 table. All task measurements are judge-only."""
from pathlib import Path

import mujoco
import numpy as np

from .env import TabletopEnv
from .layout import Layout


class KeyLockLayout(Layout):
    def arrange(self, rng):
        env = self.env
        env.task.reset()
        # Keep the ear to the left, and reserve headroom for the upright plug.
        for _ in range(100):
            seat = rng.uniform([.345, .195], [.375, .225])
            plug = rng.uniform([.455, .205], [.505, .255])
            s, p = rng.uniform(-15, 15, 2)
            angle = np.radians(s)
            ear = seat - .100 * np.array([np.cos(angle), np.sin(angle)])
            turn = s - 40 if s >= 0 else s + 40
            try:
                for side, xy, z, yaw in [
                    ("left", ear, .017, s), ("left", ear, .065, s),
                    ("right", plug, .043, p), ("right", plug, .080, p),
                    ("right", seat, .080, s), ("right", seat, .047, s),
                    ("right", seat, .047, turn), ("right", seat, .080, turn),
                ]:
                    env.arms[side].solve_top_down(self.local(side, xy, z), .2, yaw)
            except ValueError:
                continue
            for name, xy, yaw in (("socket", seat, s), ("plug", plug, p)):
                a = np.radians(yaw) / 2
                env.data.joint(name + "_free").qpos[:] = [*xy, 0, np.cos(a), 0, 0, np.sin(a)]
            return
        raise RuntimeError("No reachable KeyLock layout")


class KeyLock:
    dual = True
    model_file = Path(__file__).parent / "assets/so101/keylock.xml"
    prompt = "左臂固定蓝色锁座侧柄，右臂抓橙色插芯，对准插到底后转动 40°。左臂松开，右臂提起整件验锁，再放回桌面并松爪。"
    max_steps = 1500
    # Controller settling is independent of the five-tick assembly verdict.
    mechanical_settle_ticks = 3
    stable_ticks = 5
    stages = ("socket_held", "plug_grasped", "aligned", "inserted", "locked", "verified")

    def __init__(self, model):
        self.socket = model.body("socket").id
        self.plug = model.body("plug").id
        self.table = model.geom("table").id
        self.pins = {model.geom(n).id for n in ("pin_a", "pin_b")}
        self.grips = {"left": model.geom("ear").id, "right": model.geom("handle").id}
        self.roots = {model.body(side + "_base").id: side for side in self.grips}
        # Layout.clear calls its obstacle map "cubes". Include every collision part.
        self.cubes = {i: i for i, body in enumerate(model.geom_bodyid) if body in (self.socket, self.plug)}
        self.jaws = {}
        for i in range(model.ngeom):
            body = model.geom_bodyid[i]
            side = self.roots.get(model.body_rootid[body])
            if side is None:
                continue
            name = model.geom(i).name
            if model.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH:
                name = model.mesh(model.geom_dataid[i]).name
            name = name.removeprefix(side + "_")
            if name.startswith(("fixed_jaw_", "wrist_roll_follower_so101_gripper_part")):
                self.jaws[i] = "fixed"
            elif name.startswith(("moving_jaw_", "moving_jaw_so101_gripper_part")):
                self.jaws[i] = "moving"
        self.reset()

    def reset(self):
        self.reached = dict.fromkeys(self.stages, False)
        self.last_time = self.reference = None
        self.streak = self.lift_ticks = 0

    def contacts(self, model, data):
        fingers = {"left": set(), "right": set()}
        touching = set()
        supported = bearing = False
        force = np.empty(6)
        for i, c in enumerate(data.contact):
            a, b = map(int, c.geom)
            if a not in self.cubes and b not in self.cubes:
                continue
            mujoco.mj_contactForce(model, data, i, force)
            if force[0] <= 0:
                continue
            for part, other in ((a, b), (b, a)):
                if part not in self.cubes:
                    continue
                side = self.roots.get(model.body_rootid[model.geom_bodyid[other]])
                if side:
                    touching.add(side)
                    if part == self.grips[side] and other in self.jaws:
                        fingers[side].add(self.jaws[other])
                if model.geom_bodyid[part] == self.socket:
                    supported |= other == self.table
                    bearing |= other in self.pins
        return {side: len(v) == 2 for side, v in fingers.items()}, touching, supported, bearing

    def measure(self, model, data):
        seat, plug = data.body(self.socket), data.body(self.plug)
        base = seat.xmat.reshape(3, 3)
        rel = base.T @ (plug.xpos - seat.xpos) * 1000
        rot = base.T @ plug.xmat.reshape(3, 3)
        yaw = float((np.degrees(np.arctan2(rot[1, 0], rot[0, 0])) + 90) % 180 - 90)
        axial = float(27 - rel[2])
        radial = float(np.linalg.norm(rel[:2]))
        depth = max(0., axial) if radial <= 4 else 0.
        # Lowest point on the disk or the offset handle, not the socket origin.
        disk = seat.xpos[2] - .033 * np.linalg.norm(base[2, :2])
        ear = data.geom("ear")
        bottom = ear.xpos[2] - np.abs(base[2]) @ model.geom_size[ear.id]
        clearance = float(min(disk, bottom) * 1000)
        pinch, touching, supported, bearing = self.contacts(model, data)
        upright = bool(min(base[2, 2], rot[2, 2]) >= np.cos(np.radians(12)))
        aligned = upright and radial <= 4 and abs(yaw) <= 10 and -20 <= axial <= 1
        inserted = upright and radial <= 4 and 19 <= depth <= 24
        locked = inserted and 35 <= abs(yaw) <= 45
        lifted = locked and pinch["right"] and "left" not in touching and bearing and clearance >= 15
        quiet = all(np.linalg.norm(v[:3]) <= .012 and np.linalg.norm(v[3:]) <= .35
                    for v in (data.joint("socket_free").qvel, data.joint("plug_free").qvel))
        if self.last_time != data.time:
            self.last_time = data.time
            held = pinch["left"]
            tests = (held, held and pinch["right"] and plug.xpos[2] >= .010,
                     held and pinch["right"] and aligned, held and pinch["right"] and inserted,
                     held and pinch["right"] and locked)
            for stage, passed in zip(self.stages, tests):
                if not self.reached[stage] and not passed:
                    break
                self.reached[stage] = True
            if self.reached["locked"] and lifted:
                if self.reference is not None:
                    pos, orientation = self.reference
                    cosine = (np.trace(orientation.T @ rot) - 1) / 2
                    if np.linalg.norm(rel - pos) > 2.5 or cosine < np.cos(np.radians(3)):
                        self.lift_ticks = 0
                if self.lift_ticks == 0:
                    self.reference = (rel, rot)
                self.lift_ticks += 1
                self.reached["verified"] |= self.lift_ticks >= 3
            else:
                self.lift_ticks = 0
            done = self.reached["verified"] and locked and supported and not touching and quiet
            self.streak = self.streak + 1 if done else 0
        return dict(pinch=pinch, released=not touching, quiet=bool(quiet), stages=self.reached.copy(),
                    insert_depth_mm=depth, radial_offset_mm=radial, twist_deg=yaw,
                    socket_clearance_mm=clearance, plug_height_mm=float(plug.xpos[2] * 1000),
                    inserted=inserted, locked=locked,
                    lift_ticks=self.lift_ticks, stable_ticks=self.streak, success=self.streak >= self.stable_ticks)


class KeyLockEnv(TabletopEnv):
    """Reuse the standard dual-arm observation, reset and 10 Hz step contracts."""
    def __init__(self):
        super().__init__(KeyLock)
        self.layout = KeyLockLayout(self)
