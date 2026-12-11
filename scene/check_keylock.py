"""Privileged physical check. Read poses here only, execute through the stock arm primitives."""
import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from collection.recorder import save_json
from contracts import CONTROL_HZ
from control.vista import ArmExecutor
from scene.keylock import KeyLockEnv


def expert(env, obs, tick, *, turn=True):
    ex = ArmExecutor(env, obs, tick)
    ex.home()

    def pose(name):
        body = env.data.body(name)
        yaw = np.degrees(np.arctan2(body.xmat[3], body.xmat[0]))
        return body.xpos.copy(), yaw

    def issue(side, name, **args):
        if name != "observe":
            args["arm"] = side
        err = ex.execute(name, args)
        for _ in range(3):
            if err != "SETTLE_TIMEOUT":
                break
            err = ex.execute("observe", {})
        # ArmExecutor reports EPISODE_LIMIT on any terminal tick, including success.
        if err and not (err == "EPISODE_LIMIT" and ex.info["success"]):
            raise RuntimeError(f"{side} {name}: {err}")

    def move(side, xyz, yaw):
        arm = env.arms[side]
        goal = env.layout.local(side, xyz[:2], xyz[2])
        start = arm.local_tcp()
        count = max(1, int(np.ceil(np.max(abs(goal - start)) / .090)))
        for target in np.linspace(start, goal, count + 1)[1:]:
            dx, dy, dz = 1000 * (target - arm.local_tcp())
            issue(side, "move_by", dx_mm=dx, dy_mm=dy, dz_mm=dz, grasp_yaw_deg=yaw)

    def grasp_center(xy, yaw):
        axis = np.radians(yaw)
        return xy - .0025 * np.array([np.cos(axis), np.sin(axis)])

    def place(z, yaw):
        # Compensate the offset of the grasped shaft from the gripper frame.
        seat, _ = pose("socket")
        plug, angle = pose("plug")
        rotation = np.radians(yaw - angle)
        c, s = np.cos(rotation), np.sin(rotation)
        arm = env.arms["right"]
        offset = env.data.site_xpos[arm.pose_site] - plug
        xy = seat[:2] + np.array([[c, -s], [s, c]]) @ offset[:2]
        move("right", [*xy, z + offset[2]], yaw)

    _, s = pose("socket")
    ear = env.data.geom("ear").xpos.copy()
    ear[:2] = grasp_center(ear[:2], s)
    move("left", [*ear[:2], .065], s)
    move("left", [*ear[:2], .017], s)
    issue("left", "close_gripper")
    pos, p = pose("plug")
    pos[:2] = grasp_center(pos[:2], p)
    move("right", [*pos[:2], .080], p)
    move("right", [*pos[:2], .043], p)
    issue("right", "close_gripper")
    move("right", [*pos[:2], .080], p)
    _, s = pose("socket")
    # Re-centre just above the rim and again before the pins enter the slots.
    for z in (.036, .028, .023, .019, .0045):
        place(z, s)
    target = s
    if turn:
        target += -40 if s >= 0 else 40
        place(.0045, target)
    issue("left", "open_gripper")
    move("left", [*ear[:2], .065], s)
    site = env.arms["right"].pose_site
    start = env.data.site_xpos[site].copy()
    move("right", start + [0, 0, .033], target)
    issue("right", "observe")
    if not turn:
        # The negative control ends with the plug clear of the rim.
        return ex.info
    move("right", start, target)
    issue("right", "open_gripper")
    for _ in range(15):
        if ex.info["success"]:
            break
        issue("right", "observe")
    return ex.info


def check_keylock(seed, out, preview):
    # The external side view is for review only. It never enters the observation.
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [.374, .212, .052]
    camera.distance, camera.azimuth, camera.elevation = .285, -90, -24
    font = ImageFont.load_default(size=18)
    with KeyLockEnv() as env:
        for turn, label in ((True, "positive"), (False, "no_turn")):
            obs, initial = env.reset(seed=seed)
            rows = []
            writer = imageio_ffmpeg.write_frames(str(out / (label + ".mp4")), (1280, 960),
                                                fps=CONTROL_HZ, codec="libx264", output_params=["-threads", "1"])
            writer.send(None)

            def record(before, action, after, info):
                rows.append(dict(frame=after.frame_no, action=action.values if action else None, **info))
                renderer = env.arms["right"].renderer
                renderer.update_scene(env.data, camera=camera)
                image = Image.new("RGB", (1280, 960))
                for xy, frame in zip(((0, 0), (640, 0), (0, 480), (640, 480)),
                                     (renderer.render(), after.images["front"],
                                      after.images["left_wrist"], after.images["right_wrist"])):
                    image.paste(Image.fromarray(frame), xy)
                text = (f"{label}    tick {after.frame_no}    twist {info['twist_deg']:+.1f} deg    "
                        f"clearance {info['socket_clearance_mm']:.1f} mm    success {int(info['success'])}")
                ImageDraw.Draw(image).text((10, 8), text, font=font, fill="white", stroke_width=2, stroke_fill="black")
                writer.send(np.asarray(image))
                if preview:
                    preview.show(image)

            try:
                record(None, None, obs, initial)
                result = expert(env, obs, record, turn=turn)
            finally:
                writer.close()
                save_json(out / (label + ".json"), dict(seed=seed, ticks=rows))
            height = max(row["socket_clearance_mm"] for row in rows)
            print(label, "ticks", len(rows) - 1, "clearance (mm)", round(height, 2), result, flush=True)
            if turn and not result["success"]:
                raise AssertionError("KeyLock did not complete the ordered lift-and-return check")
            if not turn:
                extracted = any(row["stages"]["inserted"] and row["pinch"]["right"]
                                and row["plug_height_mm"] >= 30 for row in rows)
                if not extracted or height >= 15 or result["stages"]["locked"] or result["stages"]["verified"]:
                    raise AssertionError("Expected to extract the unturned plug without lifting the socket")
