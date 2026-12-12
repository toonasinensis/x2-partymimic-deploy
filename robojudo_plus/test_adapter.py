"""Offline tests. Never instantiate hardware or ROS publishers."""

import unittest
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from .pipeline import ROOT, X2PartyPipeline, build_config
from .policy import PartyMimic, PartyMimicCfg


class AdapterTest(unittest.TestCase):
    def setUp(self):
        self.cfg = PartyMimicCfg.load(ROOT)
        self.actor = PartyMimic(self.cfg)
        self.state = SimpleNamespace(
            dof_pos=self.actor.get_init_dof_pos(),
            dof_vel=np.arange(29) * 0.01,
            base_ang_vel=np.array([0.5, -0.1, 0.7]),
            base_quat=Rotation.from_euler("z", 0.6).as_quat(),
        )

    def test_history_and_yaw(self):
        obs, _ = self.actor.get_observation(self.state, {})
        self.assertEqual(obs.shape, (950,))
        row = obs[-95:]
        np.testing.assert_array_equal(obs, np.tile(row, 10))
        np.testing.assert_allclose(row[:61], np.r_[self.state.dof_pos, self.state.dof_vel, self.state.base_ang_vel])
        target = Rotation.from_euler("z", self.cfg.ref_heading)
        measured = Rotation.from_quat(np.roll(row[61:65], -1))
        self.assertLess((target.inv() * measured).magnitude(), 1e-6)
        self.assertFalse(row[65:].any())
        action = self.actor.get_action(obs)
        obs2, _ = self.actor.get_observation(self.state, {})
        np.testing.assert_allclose(obs2[-30:-1] * self.cfg.scales, action, rtol=1e-6)
        self.assertEqual(obs2[-1], 1)
        self.actor.reset_alignment()
        np.testing.assert_array_equal(obs, self.actor.get_observation(self.state, {})[0])

    def test_last_frame(self):
        self.actor.frame = self.cfg.frames - 1
        obs, extra = self.actor.get_observation(self.state, {})
        self.assertEqual(extra["CALLBACK"], ["[MOTION_DONE]"])
        action = self.actor.get_action(obs)
        obs, _ = self.actor.get_observation(self.state, {})
        self.assertEqual(obs[-1], self.cfg.frames - 1)
        np.testing.assert_array_equal(self.actor.get_action(obs), action)

    def test_invalid_state(self):
        self.state.base_quat[:] = np.nan
        with self.assertRaises(FloatingPointError):
            self.actor.get_observation(self.state, {})

    def test_isolation(self):
        monitor = build_config("monitor")
        self.assertFalse(monitor.env.act)
        self.assertFalse(monitor.ctrl)
        real = build_config("real")
        self.assertFalse(real.env.head_joint_names)
        self.assertEqual(real.env.dof.joint_names, self.cfg.action_dof.joint_names)
        with self.assertRaises(RuntimeError):
            X2PartyPipeline.simulate_command(SimpleNamespace(cfg=real), "[RL_DEFAULT]")


if __name__ == "__main__":
    unittest.main()
