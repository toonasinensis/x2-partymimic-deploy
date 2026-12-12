"""X2 loco ↔ PartyMimic via the upstream four-mode pipeline."""

from pathlib import Path

import numpy as np
from robojudo.config.x2.env.x2_env_cfg import X2_ARM_JOINT_NAMES
from robojudo.config.x2.env.x2_mujuco_env_cfg import X2MujocoEnvCfg
from robojudo.config.x2.env.x2_real_env_cfg import X2AimdkCfg, X2RealEnvCfg
from robojudo.config.x2.pipeline.x2_loco_mimic_pipeline_cfg import X2LocomanipulationLocoMimicPipelineCfg
from robojudo.config.x2.policy.x2_locomanipulation_policy_cfg import (
    X2LocomanipulationObsDoF,
    X2LocomanipulationPolicyCfg,
)
from robojudo.controller import ctrl_registry
from robojudo.controller.ctrl_cfgs import RosJoystickCtrlCfg
from robojudo.controller.ros_joystick_ctrl import RosJoystickCtrl
from robojudo.pipeline.four_mode_pipeline import ControlMode
from robojudo.pipeline.x2_locomanipulation_loco_mimic_pipeline import X2LocomanipulationLocoMimicPipeline

from .policy import PartyMimicCfg

ROOT = Path(__file__).resolve().parents[1]
TRIGGERS = {
    "RB+A": "[PASSIVE_DEFAULT]",
    "RB+B": "[DAMPING_DEFAULT]",
    "RB+Y": "[JOINT_DEFAULT]",
    "RB+X": "[RL_DEFAULT]",
    "Back": "[POLICY_LOCO]",
    "Start": "[POLICY_MIMIC]",
}


@ctrl_registry.register
class ModeJoystick(RosJoystickCtrl):
    """Expose only mode buttons. Do not pass stick commands to either policy."""

    connected = False

    def get_data(self):
        data = super().get_data()
        self.connected = data["fresh"]
        return data


class X2Config(X2LocomanipulationLocoMimicPipelineCfg):
    joint_default_dof: X2LocomanipulationObsDoF = X2LocomanipulationObsDoF()


def build_config(mode="sim", bundle=ROOT, profile="ps5_bluetooth_jetson"):
    body = X2LocomanipulationObsDoF()
    common = dict(dof=body, forward_kinematic=None, update_with_fk=False, born_place_align=False)
    controllers = []
    if mode == "sim":
        env = X2MujocoEnvCfg(
            **common,
            headless=True,
            elastic_band={"active": False, "body_name": "torso_link"},
            sim_dt=0.001,
            sim_decimation=20,
        )
    elif mode in ("monitor", "real"):
        env = X2RealEnvCfg(
            **common,
            head_joint_names=[],
            act=mode == "real",
            odometry_type="NONE",
            aimdk=X2AimdkCfg(startup_state_timeout=10.0, publish_dt=0.002),
        )
        if mode == "real":
            controllers = [
                RosJoystickCtrlCfg(
                    ctrl_type="ModeJoystick", profile=profile, topic="/joy", timeout_s=0.5, triggers=TRIGGERS
                )
            ]
    else:
        raise ValueError(mode)
    arms = len(X2_ARM_JOINT_NAMES)
    return X2Config(
        env=env,
        ctrl=controllers,
        joint_default_duration=0.30 if mode == "sim" else 1.5,
        upper_dof_num=arms,
        upper_dof_pos_default=body.default_pos[-arms:],
        upper_dof_override_indices=list(range(-arms, 0)),
        do_safety_check=True,
        loco_policy=X2LocomanipulationPolicyCfg(policy_name="policy_fine_tune", command_status_interval_s=0.0),
        mimic_policies=[PartyMimicCfg.load(bundle)],
        recovery_policy=None,
    )


class X2PartyPipeline(X2LocomanipulationLocoMimicPipeline):
    def __init__(self, cfg):
        self._pending = []
        super().__init__(cfg)

    def simulate_command(self, command):
        if not self.cfg.env.is_sim:
            raise RuntimeError("Simulated input is disabled on hardware")
        self._pending.append(command)

    def _process_commands(self, commands):
        if self.cfg.env.is_sim:
            commands.extend(self._pending)
            self._pending.clear()
        elif self.cfg.env.act:
            joystick = self.ctrl_manager.controllers["ModeJoystick"].inst
            if not joystick.connected:
                commands.clear()
                if self.mode in (ControlMode.RL_DEFAULT, ControlMode.JOINT_DEFAULT):
                    self._force_damping("No fresh joystick")
                return
        if len(commands) > 1 and "[DAMPING_DEFAULT]" not in commands:
            commands.clear()
        if "[DAMPING_DEFAULT]" in commands:
            commands[:] = ["[DAMPING_DEFAULT]"]
        super()._process_commands(commands)

    def _safety_check_before_command(self):
        if self.mode in (ControlMode.RL_DEFAULT, ControlMode.JOINT_DEFAULT):
            q = self.env.base_quat
            if not 0.95 <= np.linalg.norm(q) <= 1.05 or not all(
                np.isfinite(v).all() for v in (self.env.dof_pos, self.env.dof_vel, self.env.base_ang_vel)
            ):
                raise FloatingPointError("Invalid IMU or joint state")
            if self.mode == ControlMode.JOINT_DEFAULT:
                from robojudo.pipeline.four_mode_pipeline import FALL_TILT_THRESHOLD_RAD

                if self._robot_tilt() > FALL_TILT_THRESHOLD_RAD:
                    raise FloatingPointError("Excessive tilt during pose preparation")
        super()._safety_check_before_command()

    def _send_policy_target(self, pd_target, hand_pose=None):
        # Apply the same hard position bounds as AgiBotCppEnv in simulation.
        limits = self.env.position_limits
        return super()._send_policy_target(np.clip(pd_target, *limits.T), hand_pose)
