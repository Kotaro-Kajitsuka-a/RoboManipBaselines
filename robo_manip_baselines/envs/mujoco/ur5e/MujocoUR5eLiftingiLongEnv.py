from .MujocoUR5eLiftingiEnvBase import MujocoUR5eLiftingiEnvBase


class MujocoUR5eLiftingiLongEnv(MujocoUR5eLiftingiEnvBase):
    metadata = MujocoUR5eLiftingiEnvBase.metadata.copy()

    def __init__(self, object_idx, **kwargs):
        self.xml_filename = f"env_ur5e_liftingi_I{object_idx}_long.xml"
        self.world_idx_range = range(100 * object_idx, 100 * (object_idx + 1))
        super().__init__(**kwargs)
