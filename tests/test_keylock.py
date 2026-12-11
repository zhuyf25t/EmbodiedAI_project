import unittest
from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import numpy as np

from contracts import JointPositions
from control.vista import ArmExecutor, action_schemas
from scene.keylock import KeyLock, KeyLockEnv
from scene.tasks import TASKS


class SettlingTest(unittest.TestCase):
    def executor(self, task, *, perturb=None):
        dual = getattr(task, "dual", False)
        arms = ("left", "right") if dual else ("right",)
        goal = JointPositions((0.,) * (6 * len(arms)))
        tcp = dict.fromkeys(arms, (0., 0., 0.)) if dual else (0., 0., 0.)
        frames = []

        def sample(n):
            q = list(goal.values)
            if perturb:
                perturb(n, q)
            return SimpleNamespace(frame_no=n, state=JointPositions(tuple(q)), tcp_mm=tcp,
                                   images={"front": np.full((24, 24, 3), 255 * (n % 2), np.uint8)})

        def step(target):
            frames.append(target)
            return sample(len(frames)), 0., False, False, {"pinch": dict.fromkeys(arms, False)}

        env = SimpleNamespace(arm=SimpleNamespace(commanded_positions=lambda: goal), task=task,
                              arms=dict.fromkeys(arms), dual=dual, done=False, step=step)
        return ArmExecutor(env, sample(0), lambda *args: None)

    def test_only_keylock_can_settle_with_changing_images(self):
        for task in TASKS.values():
            with self.subTest(task=task.__name__):
                ex = self.executor(task)
                self.assertEqual(ex.execute("observe", {}), "SETTLE_TIMEOUT")
                with patch("control.vista.compare_images", return_value=True):
                    self.assertIsNone(ex.execute("observe", {}))
                self.assertEqual(ex.obs.frame_no, 22)
        ex = self.executor(KeyLock)
        with patch("control.vista.compare_images", side_effect=AssertionError("unexpected image check")):
            self.assertIsNone(ex.execute("observe", {}))
            self.assertEqual(ex.obs.frame_no, 3)
            self.assertEqual(ex.execute("close_gripper", {"arm": "right"}), "GRASP_NOT_CONFIRMED")
            self.assertEqual(ex._settle("move_by", ex.target, [4, 0, 0], "right"), "MOTION_BLOCKED")
            self.assertIsNone(ex.pending_hold)

    def test_mechanical_streak_restarts_on_either_arm(self):
        for index in (0, 5, 6, 11):
            with self.subTest(index=index):
                def perturb(n, q):
                    if n == 3:
                        q[index] = .01  # Still within goal tolerance, but moving.
                ex = self.executor(KeyLock, perturb=perturb)
                self.assertIsNone(ex.execute("observe", {}))
                self.assertEqual(ex.obs.frame_no, 7)

    def test_observe_description_is_task_local(self):
        default = action_schemas(True)
        mechanical = action_schemas(True, mechanical_settle_ticks=KeyLock.mechanical_settle_ticks)
        self.assertIn("3 拍", mechanical["observe"]["description"])
        self.assertIn("相机", default["observe"]["description"])
        self.assertEqual(default, action_schemas(True))


class KeyLockTest(unittest.TestCase):
    def test_reset_replays_layout_and_clears_progress(self):
        with KeyLockEnv() as env:
            obs, info = env.reset(seed=7)
            self.assertEqual(set(obs.images), {"front", "left_wrist", "right_wrist"})
            self.assertEqual(len(obs.state.values), 12)
            self.assertEqual(info["insert_depth_mm"], 0)
            initial = env.data.qpos.copy()
            env.task.reached["verified"] = True
            env.task.lift_ticks = 3
            _, again = env.reset(seed=7)
            np.testing.assert_allclose(env.data.qpos, initial)
            self.assertFalse(any(again["stages"].values()))
            self.assertEqual(again["lift_ticks"], 0)
            env.reset(seed=8)
            self.assertFalse(np.allclose(env.data.qpos[-14:], initial[-14:]))

    def test_entry_and_retention_are_collision_geometry(self):
        with KeyLockEnv() as env:
            model, data, task = env.model, env.data, env.task
            self.assertEqual(model.neq, 0)

            def probe(yaw, z):
                angle = np.radians(yaw) / 2
                x, y = data.joint("socket_free").qpos[:2]
                data.joint("plug_free").qpos[:] = [x, y, z, np.cos(angle), 0, 0, np.sin(angle)]
                mujoco.mj_forward(model, data)
                return any(set(model.geom_bodyid[c.geom]) == {task.socket, task.plug}
                           for c in data.contact if c.dist < 0)

            for z in np.linspace(.0045, .030, 12):
                self.assertFalse(probe(0, z))
            self.assertTrue(probe(90, .012))
            for sign in (-1, 1):
                for yaw in range(0, 41, 5):
                    self.assertFalse(probe(sign * yaw, .0045))
                # An assembled pose alone cannot pass the ordered bimanual check.
                info = task.measure(model, data)
                self.assertTrue(info["locked"])
                self.assertFalse(info["success"])
                self.assertFalse(any(info["stages"].values()))
                self.assertTrue(probe(sign * 40, .012))
