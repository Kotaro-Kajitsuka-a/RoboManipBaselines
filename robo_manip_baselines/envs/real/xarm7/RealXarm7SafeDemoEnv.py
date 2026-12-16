import logging
import time

import numpy as np

from .RealXarm7DemoEnv import RealXarm7DemoEnv


class RealXarm7SafeDemoEnv(RealXarm7DemoEnv):
    """Single-arm OpenDrawer environment with a mode-7 Cartesian reset."""

    has_ft_sensor = False
    collision_sensitivity = 5

    @staticmethod
    def _check_code(operation, code):
        if code != 0:
            raise RuntimeError(f"{operation} failed with xArm code {code}")

    @staticmethod
    def _pose(values):
        pose = np.asarray(values, dtype=float)
        if pose.shape != (6,) or not np.isfinite(pose).all():
            raise ValueError(f"Invalid xArm Cartesian pose: {values}")
        return pose

    def _reset_robot(self):
        arm = self.xarm_api
        try:
            code, pose = arm.get_forward_kinematics(
                self.init_qpos[:7].tolist(),
                input_is_radian=True,
                return_is_radian=False,
            )
            self._check_code("get_forward_kinematics", code)
            target = self._pose(pose)
            self._check_code(
                "set_gripper_position",
                arm.set_gripper_position(self.init_qpos[7], wait=False),
            )
            self._check_code("set_mode(7)", arm.set_mode(7))
            self._check_code("set_state(0)", arm.set_state(0))
            time.sleep(0.2)

            deadline = time.monotonic() + 40.0
            while True:
                code, pose = arm.get_position(is_radian=False)
                self._check_code("get_position", code)
                error = target - self._pose(pose)
                error[3:] = (error[3:] + 180.0) % 360.0 - 180.0
                if (np.abs(error[:3]) < 10.0).all() and (np.abs(error[3:]) < 1.0).all():
                    break
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"xArm reset exceeded 40 s: error={error}")
                self._check_code(
                    "set_position",
                    arm.set_position(*target, speed=30, is_radian=False, wait=False),
                )
                time.sleep(0.005)

            self._check_code("set_mode(6)", arm.set_mode(6))
            self._check_code("set_state(0)", arm.set_state(0))
            time.sleep(0.5)

            code, joint_states = arm.get_joint_states(is_radian=True)
            self._check_code("get_joint_states", code)
            joints = np.asarray(joint_states[0], dtype=float)
            if joints.shape != (7,) or not np.isfinite(joints).all():
                raise ValueError(f"Invalid xArm joint positions: {joints}")
            self.arm_joint_pos_actual = joints.copy()
            duration = 5.0
            joint_vel_limit_scale = 0.1
            max_delta = self.joint_vel_limit * joint_vel_limit_scale * duration
            if np.any(np.abs(self.init_qpos[:7] - joints) > max_delta):
                raise RuntimeError(
                    f"Joint reset target exceeds the velocity limit for {duration:g} s"
                )
            self._set_action(
                self.init_qpos.copy(),
                duration=duration,
                joint_vel_limit_scale=joint_vel_limit_scale,
                wait=True,
            )
        except (Exception, KeyboardInterrupt):
            try:
                self._check_code("set_state(4)", arm.set_state(4))
            except Exception:
                logging.exception("Failed to stop xArm during reset")
            raise
