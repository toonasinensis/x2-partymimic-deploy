"""PartyMimic clip as a RoboJuDo-Plus motion policy."""

import json
from pathlib import Path

import numpy as np
from robojudo.config.x2.policy.x2_locomanipulation_policy_cfg import X2LocomanipulationObsDoF
from robojudo.policy import Policy, PolicyCfg, policy_registry
from robojudo.policy.onnx_runtime import create_onnx_session
from scipy.spatial.transform import Rotation


class PartyMimicCfg(PolicyCfg):
    policy_type: str = "PartyMimic"
    robot: str = "x2"
    disable_autoload: bool = True
    bundle: Path
    frames: int
    scales: list[float]
    initial_pose: list[float]
    ref_heading: float

    @property
    def policy_file(self):
        return str(self.bundle / "policy.onnx")

    @classmethod
    def load(cls, bundle: Path):
        cfg = json.loads((bundle / "motion_control.yaml").read_text())["rl_config"]
        dof = X2LocomanipulationObsDoF()
        names = dof.joint_names
        if (
            cfg["interface"] != "partymimic"
            or cfg["seq"] != names
            or cfg["action_seq"] != names
            or cfg["num_q"] != len(names)
            or cfg["num_actions"] != len(names)
            or cfg["num_obs"] != (3 * len(names) + 8) * cfg["frame_stack"]
            or cfg["dt"] != 0.02
            or cfg["frame_stack"] < 1
            or cfg["motion_frames"] < 1
        ):
            raise ValueError("Expected the 50 Hz X2 fixed-head joint order and history interface")
        with np.load(bundle / "sim_state.npz") as sim:
            pose = sim["initial_qpos"]
            if sim["reference_root"].shape != (cfg["motion_frames"], 3) or pose.shape != (7 + len(names),):
                raise ValueError("Reference and policy config disagree")
        gains = np.asarray([cfg[key] for key in ("action_scales", "kps", "kds", "default_dof_pos")])
        if (
            gains.shape != (4, len(names))
            or not np.isfinite(gains).all()
            or (gains[:3] <= 0).any()
            or not np.isfinite(pose).all()
        ):
            raise ValueError("Invalid action scales, joint gains or initial state")
        dof.default_pos, dof.stiffness, dof.damping = cfg["default_dof_pos"], cfg["kps"], cfg["kds"]
        return cls(
            bundle=bundle,
            frames=cfg["motion_frames"],
            history_length=cfg["frame_stack"],
            obs_dof=dof,
            action_dof=dof,
            scales=cfg["action_scales"],
            initial_pose=pose[7:].tolist(),
            ref_heading=heading(np.roll(pose[3:7], -1)),
        )


def heading(xyzw):
    forward = Rotation.from_quat(xyzw).as_matrix()[:, 0]
    return float(np.arctan2(forward[1], forward[0]))


@policy_registry.register
class PartyMimic(Policy):
    def __init__(self, cfg_policy, device="cpu"):
        super().__init__(cfg_policy, device)
        self.scales = np.asarray(cfg_policy.scales, dtype=np.float32)
        self.history = np.empty((self.history_length, 3 * self.num_dofs + 8), dtype=np.float32)
        self.session = create_onnx_session(cfg_policy.policy_file, cfg_policy, providers=["CPUExecutionProvider"])
        for tensors, name, size in [
            (self.session.get_inputs(), "obs", self.history.size),
            (self.session.get_outputs(), "actions", self.num_actions),
        ]:
            if (
                len(tensors) != 1
                or tensors[0].name != name
                or tensors[0].shape != [1, size]
                or tensors[0].type != "tensor(float)"
            ):
                raise ValueError(f"Unexpected ONNX {name} layout")
        self.reset()

    def reset(self):
        self.frame = 0
        self.last_action.fill(0)
        self.history.fill(0)
        self.alignment = None

    def reset_alignment(self, env_data=None):
        # Discard interpolation warmup. Align against the first active sensor packet.
        self.reset()

    def get_init_dof_pos(self):
        return np.array(self.cfg_policy.initial_pose)

    def get_observation(self, env_data, ctrl_data):
        q = np.asarray(env_data.base_quat)
        if not 0.95 <= np.linalg.norm(q) <= 1.05:
            raise FloatingPointError("Invalid IMU quaternion")
        if self.alignment is None:
            self.alignment = Rotation.from_euler("z", self.cfg_policy.ref_heading - heading(q))
        aligned = (self.alignment * Rotation.from_quat(q)).as_quat()
        row = np.concatenate(
            (
                env_data.dof_pos,
                env_data.dof_vel,
                env_data.base_ang_vel,
                np.roll(aligned, 1),
                self.last_action,
                [min(self.frame, self.cfg_policy.frames - 1)],
            )
        )
        if not np.isfinite(row).all():
            raise FloatingPointError("Invalid X2 observation")
        if self.frame == 0:
            self.history[:] = row
        else:
            self.history[:-1] = self.history[1:]
            self.history[-1] = row
        done = self.frame >= self.cfg_policy.frames - 1
        return self.history.reshape(-1).copy(), {"CALLBACK": ["[MOTION_DONE]"] if done else []}

    def get_action(self, obs):
        # Never advance the clip while RoboJuDo is preparing to leave mimic.
        if self.frame < self.cfg_policy.frames:
            action = self.session.run(["actions"], {"obs": obs[None]})[0][0]
            if not np.isfinite(action).all():
                raise FloatingPointError("Invalid PartyMimic action")
            self.last_action[:] = action
            self.frame += 1
        return self.last_action * self.scales

    def post_step_callback(self, commands=None):
        pass
