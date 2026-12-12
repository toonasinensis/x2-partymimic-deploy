"""Run X2 through the RoboJuDo-Plus state machine. Simulation is the default."""

import argparse
import time
from contextlib import nullcontext

import numpy as np
from robojudo.pipeline.four_mode_pipeline import ControlMode

from .pipeline import ROOT, ModeJoystick, X2PartyPipeline, build_config
from .policy import PartyMimic


def simulate(p, headless):
    import mujoco.viewer

    env = p.env
    viewer = (
        nullcontext()
        if headless
        else mujoco.viewer.launch_passive(env.model, env.data, show_left_ui=False, show_right_ui=False)
    )
    start = int(round(2.8 / p.dt))
    mimic_steps = 0
    policy = p.policy_manager.policy_by_id(1).policy
    max_steps = start + policy.cfg_policy.frames + int(12 / p.dt)
    lowest = float("inf")
    peak_tilt = 0.0
    with viewer as v:
        if v:
            v.cam.lookat[:] = [3.0, 0.6, 0.7]
            v.cam.distance = 8.0
            v.cam.azimuth = 90
            v.cam.elevation = -12
            v.opt.geomgroup[3] = 0
        p.prepare()
        commands = {0: "[JOINT_DEFAULT]", p._joint_default_steps + 1: "[RL_DEFAULT]", start: "[POLICY_MIMIC]"}
        settled = 0
        for tick in range(max_steps):
            now = time.monotonic()
            if tick in commands:
                p.simulate_command(commands[tick])
            p.step()
            if p.mode == ControlMode.DAMPING_DEFAULT:
                raise RuntimeError(f"Protection tripped at step {tick}")
            pos = env.data.qpos[:3]
            if not np.isfinite(pos).all():
                raise RuntimeError("Non-finite base state")
            lowest = min(lowest, pos[2])
            peak_tilt = max(peak_tilt, p._robot_tilt())
            mimic_steps = max(mimic_steps, policy.frame)
            manager = p.policy_manager
            if (
                mimic_steps == policy.cfg_policy.frames
                and manager.current_policy_id == manager.policy_loco_id
                and manager.interp_state == manager.InterpState.IDLE
            ):
                settled += 1
                if settled * p.dt >= 3:
                    print(
                        f"PASS: {mimic_steps} motion frames, back in loco for 3s, "
                        f"min Z={lowest:.3f} m, peak tilt={np.degrees(peak_tilt):.1f} deg, "
                        f"final XY={pos[:2].round(3)}"
                    )
                    return
            if v:
                if not v.is_running():
                    return
                v.set_texts(
                    (
                        None,
                        mujoco.mjtGridPos.mjGRID_TOPLEFT,
                        f"X2  |  {p.mode.name}  |  {p.policy.name}\n"
                        f"PartyMimic  {mimic_steps}/{policy.cfg_policy.frames}",
                        "",
                    )
                )
                v.sync()
                time.sleep(max(0, now + p.dt - time.monotonic()))
    raise RuntimeError("Motion did not complete and return to locomotion")


def monitor(cfg, seconds):
    from robojudo.environment.agibot_cpp_env import AgiBotCppEnv, format_state_freshness_report

    if cfg.env.act:
        raise RuntimeError("Monitoring must never enable actuation")
    actor = PartyMimic(cfg.mimic_policies[0])
    env = AgiBotCppEnv(cfg.env)
    try:
        # The native self_check returns immediately for act=False.
        deadline = time.monotonic() + cfg.env.aimdk.startup_state_timeout
        while True:
            report = env.aimdk.get_state_freshness_report(cfg.env.aimdk.state_timeout)
            if report.required_streams_fresh:
                break
            if time.monotonic() > deadline:
                raise RuntimeError(format_state_freshness_report(report))
            time.sleep(actor.dt)
        for step in range(round(seconds * actor.freq)):
            start = time.monotonic()
            report = env.aimdk.get_state_freshness_report(cfg.env.aimdk.state_timeout)
            if not report.required_streams_fresh:
                raise RuntimeError(format_state_freshness_report(report))
            env.update()
            if actor.frame == actor.cfg_policy.frames:
                actor.reset()
            obs, _ = actor.get_observation(env.get_data(), {})
            target = actor.get_action(obs) + actor.default_pos
            if step % actor.freq == 0:
                print(
                    f"READ ONLY · {len(env.joint_names)} joints, "
                    f"IMU age {report.imu_age_sec * 1000:.1f} ms, "
                    f"max |target - q| {np.max(np.abs(target - env.dof_pos)):.3f} rad"
                )
            time.sleep(max(0, start + actor.dt - time.monotonic()))
        print("PASS: monitor only, no command publishers")
    finally:
        env.shutdown()


def check_joy(profile, seconds):
    # Only the joystick subscriber is constructed. No robot or command publisher.
    joystick = ModeJoystick(build_config("real", profile=profile).ctrl[0])
    try:
        end = time.monotonic() + seconds
        seen = False
        while time.monotonic() < end:
            data = joystick.get_data()
            if seen and not joystick.connected:
                raise RuntimeError("Lost /joy")
            if joystick.connected:
                if not seen:
                    print(f"Read-only /joy connected ({profile}). Press mode buttons.", flush=True)
                seen = True
                _, commands = joystick.process_triggers(data)
                if commands:
                    print("READ ONLY", *commands, flush=True)
            time.sleep(0.02)
        if not seen:
            raise RuntimeError("No fresh /joy")
    finally:
        joystick.close()


def run_real(p):
    p.prepare()
    deadline = time.monotonic()
    while not p.should_exit:
        p.step()
        deadline += p.dt
        now = time.monotonic()
        time.sleep(max(0, deadline - now))
        deadline = max(now, deadline)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["sim", "monitor", "joy", "real"], default="sim", nargs="?")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--seconds", type=int, default=10)
    parser.add_argument(
        "--profile",
        choices=["ps5_bluetooth_jetson", "ps5", "ps5_bluetooth", "xbox", "xbox_bluetooth"],
        default="ps5_bluetooth_jetson",
    )
    parser.add_argument("--enable-actuation", action="store_true")
    args = parser.parse_args()
    if (args.mode == "real") != args.enable_actuation:
        parser.error("Only real mode requires --enable-actuation. Use monitor for read-only checks.")
    if args.seconds <= 0 or (args.mode != "sim" and args.headless):
        parser.error("Use positive --seconds and only use --headless with sim")
    if args.mode == "joy":
        return check_joy(args.profile, args.seconds)
    cfg = build_config(args.mode, ROOT, args.profile)
    if args.mode == "monitor":
        return monitor(cfg, args.seconds)
    p = X2PartyPipeline(cfg)
    try:
        if args.mode == "sim":
            simulate(p, args.headless)
        else:
            run_real(p)
    except KeyboardInterrupt:
        print("Exiting")
    finally:
        try:
            if args.mode == "real":
                p.env.command_damping(cfg.default_damping)
        finally:
            p.env.shutdown()
            p.ctrl_manager.close()


if __name__ == "__main__":
    main()
