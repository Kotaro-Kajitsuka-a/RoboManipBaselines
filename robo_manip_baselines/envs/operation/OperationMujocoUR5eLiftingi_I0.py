import gymnasium as gym

from robo_manip_baselines.common import GraspPhaseBase


class GraspPhase(GraspPhaseBase):
    def set_target(self):
        self.set_target_open()


class OperationMujocoUR5eLiftingi_I0:
    env_id = "robo_manip_baselines/MujocoUR5eLiftingi_I0Env-v0"

    def set_additional_args(self, parser):
        super().set_additional_args(parser)
        parser.add_argument(
            "--camera_mode",
            choices=("all", "right_rgb"),
            default="all",
            help="Render all RGB and depth views or just the right RGB view.",
        )
        parser.add_argument(
            "--allow_out_of_range_world_idx",
            action="store_true",
            help="whether to allow world indexes outside the range assigned to this environment",
        )

    def setup_env(self, render_mode="human"):
        self.env = gym.make(
            self.env_id,
            render_mode=render_mode,
            rgb_only_camera="right" if self.args.camera_mode == "right_rgb" else None,
            allow_out_of_range_world_idx=self.args.allow_out_of_range_world_idx,
        )

    def get_pre_motion_phases(self):
        return [
            GraspPhase(self),
        ]
