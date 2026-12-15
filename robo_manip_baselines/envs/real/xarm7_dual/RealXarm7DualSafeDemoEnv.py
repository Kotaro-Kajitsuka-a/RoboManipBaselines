import logging
import time

import numpy as np

from .RealXarm7DualDemoEnv import RealXarm7DualDemoEnv


class RealXarm7DualSafeDemoEnv(RealXarm7DualDemoEnv):
    def _reset_robot(self):
        self._report_joint_command_overwrites()
        arms = (("left", self.xarm_api_left), ("right", self.xarm_api_right))
        targets = {}
        try:
            for index, (name, arm) in enumerate(arms):
                joints = self.init_qpos[self.body_config_list[index].arm_joint_idxes]
                code, pose = arm.get_forward_kinematics(
                    joints.tolist(), input_is_radian=True, return_is_radian=False
                )
                self._check_xarm_code(name, "get_forward_kinematics", code)
                target = np.asarray(pose, dtype=float)
                if target.shape != (6,) or not np.isfinite(target).all():
                    raise ValueError(f"{name} arm invalid reset target: {pose}")
                targets[name] = target

            for name, arm in arms:
                self._check_xarm_code(
                    name,
                    "set_gripper_position",
                    arm.set_gripper_position(self.initial_gripper_position, wait=False),
                )
                self._check_xarm_code(name, "set_mode(7)", arm.set_mode(7))
                self._check_xarm_code(name, "set_state(0)", arm.set_state(0))
            time.sleep(0.2)

            deadline = time.monotonic() + 40.0
            while True:
                both_reached = True
                for name, arm in arms:
                    code, pose = arm.get_position(is_radian=False)
                    self._check_xarm_code(name, "get_position", code)
                    measured = np.asarray(pose, dtype=float)
                    if measured.shape != (6,) or not np.isfinite(measured).all():
                        raise ValueError(f"{name} arm invalid measured pose: {pose}")
                    error = targets[name] - measured
                    error[3:] = (error[3:] + 180.0) % 360.0 - 180.0
                    if (np.abs(error[:3]) < 10.0).all() and (
                        np.abs(error[3:]) < 1.0
                    ).all():
                        continue
                    if time.monotonic() >= deadline:
                        raise TimeoutError(
                            f"{name} arm reset exceeded 40 s: error (mm, deg)={error}"
                        )
                    both_reached = False
                    self._check_xarm_code(
                        name,
                        "set_position",
                        arm.set_position(
                            *targets[name], speed=30, is_radian=False, wait=False
                        ),
                    )
                if both_reached:
                    break
                time.sleep(0.005)

            for name, arm in arms:
                self._check_xarm_code(name, "set_mode(6)", arm.set_mode(6))
                self._check_xarm_code(name, "set_state(0)", arm.set_state(0))
            time.sleep(0.2)
        except (Exception, KeyboardInterrupt):
            for name, arm in arms:
                try:
                    self._check_xarm_code(name, "set_state(4)", arm.set_state(4))
                except Exception:
                    logging.exception("Failed to stop %s arm during reset", name)
            raise
