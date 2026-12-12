"""Export a PartyMimic X2 checkpoint and one reference clip for AimDK."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from partymimic import networks
from partymimic.kinematics import Kinematics
from partymimic.mdp import MDP, obs_dim
from partymimic.motion import CONTROL_DT, MotionLib
from partymimic.networks import Policy, policy_kwargs
from partymimic.robot import get_robot
from partymimic.rotations import mat_to_6d, mat_to_quat, quat_to_mat


ACTION_LIMIT = 20.0


class AimDKPolicy(torch.nn.Module):
    """Each history row holds q, qd, pelvis gyro and quaternion, last action, and clip frame."""

    def __init__(self, policy, motion, goals, default_q):
        super().__init__()
        self.policy = policy
        self.joints = default_q.numel()
        self.history = policy.hist
        self.row_width = 3 * self.joints + 8
        self.register_buffer("reference_rotation", motion.root_R)
        self.register_buffer("reference_goal", goals)
        self.register_buffer("default_q", default_q)

    def forward(self, obs):
        rows = obs.reshape(1, self.history, self.row_width)
        q, qd, gyro, quat, previous, frame = rows.split((self.joints, self.joints, 3, 4, self.joints, 1), -1)
        frame = frame.squeeze(-1).long().clamp(0, len(self.reference_goal) - 1)
        rotation = quat_to_mat(quat)
        relative = rotation.transpose(-1, -2) @ self.reference_rotation[frame]
        history = torch.cat((q - self.default_q, qd, gyro, -rotation[..., 2, :], previous, mat_to_6d(relative)), -1)
        return self.policy(history, self.reference_goal[frame[:, -1]]).clamp(-ACTION_LIMIT, ACTION_LIMIT)


@torch.inference_mode()
def export(checkpoint, reference, output, validation):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    args = saved["args"]
    if args["robot"] not in ("x2", "x2_fixed_head") or args["interface"] != "joint":
        raise ValueError("Expected an X2 checkpoint with the joint reference interface")
    robot = get_robot(args["robot"])
    if robot.sensing.imu is not None:
        raise ValueError("This exporter expects the raw pelvis observation")
    motion_dir = Path(args["motion_dir"]).resolve()
    index = reference / "motion_pack.json"
    clip = reference.name
    if index.is_file():
        meta = json.loads(index.read_text())
        if len(meta["paths"]) != 1 or len(meta["lengths"]) != 1:
            raise ValueError("Each AimDK policy embeds exactly one motion")
        if Path(meta.get("source_pack", reference)).resolve() != motion_dir or meta["robot"] != args["robot"]:
            raise ValueError("Reference pack must match the checkpoint training dataset and robot")
        clip = meta["paths"][0]
    elif not reference.is_file() or not reference.resolve().is_relative_to(motion_dir):
        raise ValueError(f"Choose a reference from the training motion directory {motion_dir}")
    networks.AMP_DTYPE = None
    kin = Kinematics(robot, "cpu")
    motion = MotionLib.from_dir(str(reference), robot, kin, "cpu", fk_mode="on_demand")
    motion.set_interface(args["interface"], robot.tracked_bodies)
    joints = robot.num_joints
    history = args["hist"]
    goal_frames = args["goal_frames"]
    policy = Policy(obs_dim(joints), motion.goal_dim(goal_frames), joints, hist=history,
                    enc_hidden=tuple(map(int, args["enc_hidden"].split(","))),
                    dec_hidden=tuple(map(int, args["dec_hidden"].split(","))),
                    **policy_kwargs(args, robot)).eval()
    policy.load_state_dict(saved["pi"])
    frames = torch.arange(motion.num_frames)
    goals = motion.goal(frames, goal_frames)
    q0 = torch.tensor(robot.default_joint_pos_list())
    model = AimDKPolicy(policy, motion, goals, q0).eval()

    # Independent reference path uses the training observation builder, including warm start and end padding.
    generator = torch.Generator().manual_seed(42)
    end = torch.linspace(0, motion.num_frames - 1, 128).long()
    f = (end[:, None] - torch.arange(history - 1, -1, -1)).clamp_min(0)
    p, rotation, v, w, q, qd = motion.ref_state(f)
    quat = mat_to_quat(rotation) + 0.015 * torch.randn((*f.shape, 4), generator=generator)
    rotation = quat_to_mat(quat)
    q = q + 0.04 * torch.randn(q.shape, generator=generator)
    previous = 0.3 * torch.randn(q.shape, generator=generator)
    gyro = (rotation.transpose(-1, -2) @ w.unsqueeze(-1)).squeeze(-1)
    mdp = MDP(kin, motion, q0, joints + 1, robot.sensing)
    obs = mdp.obs((p, rotation, v, w, q, qd), previous, torch.zeros((*f.shape, joints + 1)), f)
    raw = torch.cat((q, qd, gyro, quat, previous, f.unsqueeze(-1)), -1).flatten(1)
    expected = policy(obs, motion.goal(end, goal_frames)).clamp(-ACTION_LIMIT, ACTION_LIMIT)
    torch.testing.assert_close(torch.cat([model(row[None]) for row in raw]), expected, rtol=1e-4, atol=1e-4)

    output.mkdir(parents=True, exist_ok=True)
    validation.mkdir(parents=True, exist_ok=True)
    onnx = output / "policy.onnx"
    torch.onnx.export(model, (raw[:1],), onnx, input_names=["obs"], output_names=["actions"],
                      opset_version=17, dynamo=False)
    initial_qpos = torch.cat((motion.root_p[0], mat_to_quat(motion.root_R[0]), motion.q[0]))
    initial_qvel = torch.cat((motion.root_v[0], motion.root_w_local[0], motion.qd[0]))
    np.savez_compressed(output / "sim_state.npz", initial_qpos=initial_qpos.numpy(),
                        initial_qvel=initial_qvel.numpy(), reference_root=motion.root_p.numpy())
    np.savez_compressed(validation / "parity.npz", obs=raw.numpy(), actions=expected.numpy(),
                        initial_qpos=initial_qpos.numpy(), initial_qvel=initial_qvel.numpy(),
                        reference_root=motion.root_p.numpy())

    actuators = {act.target_names_expr[0]: act for act in robot.robot_cfg().articulation.actuators}
    names = list(robot.joint_names)
    rl = {
        "policy": {"path": "policy.onnx", "type": "onnx", "device": "cpu"},
        "interface": "partymimic", "seq": names, "action_seq": names,
        "num_q": joints, "num_actions": joints, "num_obs": raw.shape[1], "frame_stack": history,
        "motion_frames": motion.num_frames, "dt": CONTROL_DT,
        "default_dof_pos": q0.tolist(), "action_scales": robot.action_scale_list(),
        "kps": [actuators[name].stiffness for name in names],
        "kds": [actuators[name].damping for name in names],
    }
    config = {
        "rl_config": rl,
        "default_joints": {"joints": [
            {"name": name, "position": float(motion.q[0, i]), "kp": rl["kps"][i], "kd": rl["kds"][i]}
            for i, name in enumerate(names)
        ]},
    }
    # JSON is a YAML subset and is accepted by the official YAML-CPP config loader.
    (output / "motion_control.yaml").write_text(json.dumps(config, indent=2) + "\n")
    (output / "export.json").write_text(json.dumps({
        "checkpoint": checkpoint.name, "iteration": saved["iteration"],
        "robot": args["robot"], "reference_clip": clip, "joints": names,
        "input_shape": [1, raw.shape[1]], "output_shape": [1, joints],
        "pi_ref_skip": args.get("pi_ref_skip"), "weights": "pi (EMA)", "reference_frames": motion.num_frames,
        "reference_future_frames": goal_frames, "policy_dt": CONTROL_DT,
    }, indent=2) + "\n")
    print(f"Exported {onnx} from iteration {saved['iteration']} with {motion.num_frames} reference frames")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("validation", type=Path)
    options = parser.parse_args()
    export(options.checkpoint, options.reference, options.output, options.validation)
