import time

import numpy as np

from .RealXarm7SafeDemoEnv import RealXarm7SafeDemoEnv, SafeXarm7ArmManager


class AdmittanceXarm7ArmManager(SafeXarm7ArmManager):
    def inverse_kinematics(self):
        # Start IK from the measured joints, including displacement by admittance.
        self.arm_joint_pos = np.asarray(
            self.env.unwrapped.arm_joint_pos_actual, dtype=np.float64
        ).copy()
        self.forward_kinematics()
        super().inverse_kinematics()


class RealXarm7AdmittanceDemoEnv(RealXarm7SafeDemoEnv):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.body_config_list[0].BodyManagerClass = AdmittanceXarm7ArmManager
        time.sleep(0.2)
        self.setup_admittance_control()

    def _zero_ft_sensor(self):
        self._check_xarm_code("set_ft_sensor_mode", self.xarm_api.set_ft_sensor_mode(0))
        super()._zero_ft_sensor()
        self._check_xarm_code("set_ft_sensor_mode", self.xarm_api.set_ft_sensor_mode(1))

    # override
    def get_input_device_kwargs(self, input_device_name):
        if input_device_name not in (
            "spacemouse",
            "spacemouse_vel",
            "spacemouse_vel_all",
        ):
            raise ValueError(
                f"For admittance control, only 'spacemouse', 'spacemouse_vel' and 'spacemouse_vel_all' are supported. Requested config: {input_device_name}"
            )
        if input_device_name == "spacemouse":
            return {"pos_scale": 8e-3, "rpy_scale": 1e-2, "gripper_scale": 20.0}
        elif input_device_name in ("spacemouse_vel", "spacemouse_vel_all"):
            return {"pos_scale": 4e-2, "rpy_scale": 1e-1, "gripper_scale": 20.0}
        else:
            return super().get_input_device_kwargs(input_device_name)

    def setup_admittance_control(self):
        # Disable admittance while configuring its parameters.
        self._check_xarm_code("set_ft_sensor_mode", self.xarm_api.set_ft_sensor_mode(0))
        # set tool admittance parameters:
        K_pos = 400  #  x/y/z linear stiffness coefficient, range: 0 ~ 2000 (N/m)
        K_ori = 5  #  Rx/Ry/Rz rotational stiffness coefficient, range: 0 ~ 20 (Nm/rad)

        # Attention: for M and J, smaller value means less effort to drive the arm, but may also be less stable, please be careful.
        M = float(0.045)  #  x/y/z equivalent mass; range: 0.02 ~ 1 kg
        J = (
            M * 0.01
        )  #  Rx/Ry/Rz equivalent moment of inertia, range: 1e-4 ~ 0.01 (Kg*m^2)

        c_axis = [1, 1, 1, 1, 1, 1]  # set z axis as compliant axis
        ref_frame = 1  # 0 : base , 1 : tool # I set it as tool(EEF coodinate). This is just about frame. not compliance origin point.

        self._check_xarm_code(
            "set_ft_sensor_admittance_parameters",
            self.xarm_api.set_ft_sensor_admittance_parameters(
                [M, M, M, J, J, J], [K_pos, K_pos, K_pos, K_ori, K_ori, K_ori], [0] * 6
            ),
        )  # B(damping) is reserved, give zeros
        self._check_xarm_code(
            "set_ft_sensor_admittance_parameters",
            self.xarm_api.set_ft_sensor_admittance_parameters(ref_frame, c_axis),
        )
        # will overwrite previous sensor zero and payload configuration
        # self.xarm_api.set_ft_sensor_zero() # remove this if zero_offset and payload already identified & compensated!
        # Todo: in the super().__init__(), there is a line of self.xarm_api.set_ft_sensor_zero(). It might be better to remove it to avoid overwriting the admittance control configuration.
        time.sleep(0.2)  # wait for writing zero operation to take effect, do not remove

        self.xarm_api.clean_error()
        self.xarm_api.set_mode(6)
        self.xarm_api.set_state(0)
        self._check_xarm_code("set_ft_sensor_mode", self.xarm_api.set_ft_sensor_mode(1))
        self._check_xarm_code("set_state", self.xarm_api.set_state(0))
        print(f"[{self.__class__.__name__}] Enabled xArm7 admittance control.")

    def close(self):
        self.xarm_api.set_ft_sensor_mode(0)
        self.xarm_api.set_ft_sensor_enable(0)
        super().close()
