import gymnasium as gym
import numpy as np

from robo_manip_baselines.common import GraspPhaseBase


class GraspPhase(GraspPhaseBase):
    def set_target(self):
        self.gripper_joint_pos = np.array([410.0])
        self.duration = 0.5  # [s]

    def check_transition(self):
        # Keep sending the open command until the user presses 'n'
        return self.op.key == ord("n")


class OperationRealXarm7Demo:
    env_id = "robo_manip_baselines/RealXarm7DemoEnv-v0"

    def __init__(self, robot_ip, camera_ids, gelsight_ids=None):
        self.robot_ip = robot_ip
        self.camera_ids = camera_ids
        self.gelsight_ids = gelsight_ids
        super().__init__()

    def setup_env(self, render_mode="human"):
        self.env = gym.make(
            self.env_id,
            robot_ip=self.robot_ip,
            camera_ids=self.camera_ids,
            gelsight_ids=self.gelsight_ids,
        )

    def get_pre_motion_phases(self):
        return [GraspPhase(self)]
