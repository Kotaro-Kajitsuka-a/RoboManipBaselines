from .RealXarm7DualSafeDemoEnv import RealXarm7DualSafeDemoEnv


class RealXarm7DualFixedGripperDemoEnv(RealXarm7DualSafeDemoEnv):
    """Safe dual xArm environment with both grippers fixed at 119."""

    initial_gripper_position = 119.0

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        for config in self.body_config_list:
            config.init_gripper_joint_pos = self.init_qpos[config.gripper_joint_idxes]

    def _set_action(self, action, duration=None, joint_vel_limit_scale=0.5, wait=False):
        action = action.copy()
        for config in self.body_config_list:
            action[config.gripper_joint_idxes] = self.initial_gripper_position
        super()._set_action(action, duration, joint_vel_limit_scale, wait)
