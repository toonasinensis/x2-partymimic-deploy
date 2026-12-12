"""Run a PartyMimic ONNX bundle against the AimDK X2 MuJoCo scene, without ROS."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import time

import mujoco as mj
import numpy as np
import onnxruntime as ort


def load_scene(path, fixed_head):
    spec = mj.MjSpec.from_file(str(path))
    if fixed_head:
        # Keep both bodies and their inertias at zero neck angles.
        for item in [*spec.sensors, *spec.actuators, *spec.joints]:
            if item.name.endswith(("head_yaw_joint", "head_pitch_joint")):
                spec.delete(item)
    model = spec.compile()
    model.opt.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
    return model


def main(args):
    cfg = json.loads((args.bundle / "motion_control.yaml").read_text())["rl_config"]
    names, frames, history = cfg["seq"], cfg["motion_frames"], cfg["frame_stack"]
    joints = len(names)
    if cfg["interface"] != "partymimic" or names != cfg["action_seq"] or len(set(names)) != joints:
        raise ValueError("Unexpected control interface or joint order")
    with np.load(args.bundle / "sim_state.npz") as f:
        qpos, qvel, ref = f["initial_qpos"], f["initial_qvel"], f["reference_root"]
    if ref.shape != (frames, 3) or qpos.shape != (7 + joints,) or qvel.shape != (6 + joints,):
        raise ValueError("Incompatible initial state and motion configuration")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(args.bundle / cfg["policy"]["path"]), options,
                                   providers=["CPUExecutionProvider"])
    width = 3 * joints + 8
    if session.get_inputs()[0].shape != [1, history * width] or session.get_outputs()[0].shape != [1, joints]:
        raise ValueError("Model dimensions disagree with motion_control.yaml")
    model = load_scene(args.scene, "head_pitch_joint" not in names and not args.stock_head)
    data = mj.MjData(model)
    ids = np.array([model.joint(name).id for name in names])
    pos, vel = model.jnt_qposadr[ids], model.jnt_dofadr[ids]
    act = np.array([model.actuator("motor_" + name).id for name in names])
    np.testing.assert_array_equal(model.actuator_trnid[act, 0], ids)
    kp, kd = np.array(cfg["kps"]), np.array(cfg["kds"])
    neutral, scale = (np.asarray(cfg[k], dtype=np.float32) for k in ("default_dof_pos", "action_scales"))
    low, high = model.actuator_ctrlrange[act].T
    substeps = round(cfg["dt"] / model.opt.timestep)
    np.testing.assert_allclose(substeps * model.opt.timestep, cfg["dt"])
    viewer = nullcontext()
    if not args.headless:
        import mujoco.viewer
        viewer = mujoco.viewer.launch_passive(model, data)
    with viewer as window:
        if window:
            window.cam.lookat[:] = (ref[0] + ref[-1]) * 0.5
            window.cam.distance = max(3.0, np.linalg.norm(ref[0] - ref[-1]) * 1.15)
            window.cam.azimuth = 90
            window.cam.elevation = -14
        while True:
            mj.mj_resetData(model, data)
            data.qpos[:7], data.qpos[pos] = qpos[:7], qpos[7:]
            data.qvel[:6], data.qvel[vel] = qvel[:6], qvel[6:]
            mj.mj_forward(model, data)
            previous = np.zeros(joints, np.float32)
            rows = np.empty((history, width), dtype=np.float32)
            roots = []
            start = time.monotonic()
            for frame in range(frames):
                if window and not window.is_running():
                    return
                # Read sensors at the current state, including after the final physics substep.
                mj.mj_forward(model, data)
                row = np.concatenate((data.qpos[pos], data.qvel[vel], data.sensor("body-angular-velocity").data,
                                      data.sensor("body-orientation").data, previous, [frame]))
                if frame == 0:
                    rows[:] = row
                else:
                    rows[:-1] = rows[1:]
                    rows[-1] = row
                previous = session.run(["actions"], {"obs": rows.reshape(1, -1)})[0][0]
                if not np.isfinite(previous).all():
                    raise RuntimeError(f"Non-finite action at frame {frame}")
                target = neutral + scale * previous
                for _ in range(substeps):
                    torque = kp * (target - data.qpos[pos]) - kd * data.qvel[vel]
                    data.ctrl[act] = np.clip(torque, low, high)
                    mj.mj_step(model, data)
                if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
                    raise RuntimeError(f"Non-finite state at frame {frame}")
                roots.append(data.qpos[:3].copy())
                if window:
                    window.sync()
                    time.sleep(max(0, start + data.time - time.monotonic()))
            roots = np.array(roots)
            error = np.linalg.norm(roots[:-1, :2] - ref[1:, :2], axis=1)
            print(f"{frames} actions, {data.time:.2f} s, min pelvis Z {roots[:, 2].min():.3f} m, "
                  f"XY error over {len(error)} aligned frames: mean {error.mean():.3f} m, "
                  f"final {error[-1]:.3f} m, displacement {np.linalg.norm(roots[-1,:2]-ref[0,:2]):.3f} m",
                  flush=True)
            if args.once or args.headless:
                return


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("scene", type=Path)
    parser.add_argument("--once", action="store_true", help="Exit after the first clip")
    parser.add_argument("--headless", action="store_true", help="Run a single clip without rendering")
    parser.add_argument("--stock-head", action="store_true", help="Leave the SDK neck joints passive")
    main(parser.parse_args())
