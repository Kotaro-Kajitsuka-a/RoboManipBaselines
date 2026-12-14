import numpy as np

from robo_manip_baselines.common import GraspPhaseBase

from .OperationRealXarm7DualSafeDemo import OperationRealXarm7DualSafeDemo


class GraspPhase(GraspPhaseBase):
    def set_target(self):
        self.gripper_joint_pos = np.array([119.0, 119.0])
        self.duration = 0.5


class OperationRealXarm7DualFixedGripperDemo(OperationRealXarm7DualSafeDemo):
    env_id = "robo_manip_baselines/RealXarm7DualFixedGripperDemoEnv-v0"
    grasp_phase_class = GraspPhase
