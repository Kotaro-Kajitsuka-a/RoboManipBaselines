import numpy as np
import torch

from robo_manip_baselines.common import (
    DataKey,
    DatasetBase,
    DpStyleDatasetMixin,
    RmbData,
    get_skipped_data_seq,
)

from .BoxAppearanceAug import augment_box_appearance, get_textures, load_box_masks


class DiffusionPolicyDataset(DatasetBase, DpStyleDatasetMixin):
    """Dataset to train diffusion policy."""

    def setup_variables(self):
        self.setup_dp_style_chunk()

        if self.model_meta_info["image"]["box_appearance_aug"]:
            get_textures()  # DataLoaderのworkerを作る前に用意して共有する
            self.box_masks_list = [
                load_box_masks(
                    filename,
                    self.model_meta_info["data"]["skip"],
                    self.model_meta_info["data"]["image_size"],
                )
                for filename in self.filenames
            ]

    def __len__(self):
        return len(self.chunk_info_list)

    def __getitem__(self, chunk_idx):
        skip = self.model_meta_info["data"]["skip"]
        horizon = self.model_meta_info["data"]["horizon"]
        image_size = self.model_meta_info["data"]["image_size"]
        episode_idx, start_time_idx = self.chunk_info_list[chunk_idx]

        with RmbData(
            self.filenames[episode_idx], self.enable_rmb_cache, image_size=image_size
        ) as rmb_data:
            episode_len = rmb_data[DataKey.TIME][::skip].shape[0]
            time_idxes = np.clip(
                np.arange(start_time_idx, start_time_idx + horizon), 0, episode_len - 1
            )

            # Load state
            if len(self.model_meta_info["state"]["keys"]) == 0:
                state = np.zeros(0, dtype=np.float64)
            else:
                state = np.concatenate(
                    [
                        get_skipped_data_seq(rmb_data[key][:], key, skip)[time_idxes]
                        for key in self.model_meta_info["state"]["keys"]
                    ],
                    axis=1,
                )

            # Load action
            action = np.concatenate(
                [
                    get_skipped_data_seq(rmb_data[key][:], key, skip)[time_idxes]
                    for key in self.model_meta_info["action"]["keys"]
                ],
                axis=1,
            )

            # Load images
            images = np.stack(
                [
                    rmb_data[DataKey.get_rgb_image_key(camera_name)][::skip][time_idxes]
                    for camera_name in self.model_meta_info["image"]["camera_names"]
                ],
                axis=0,
            )

        # Check image size
        current_h, current_w = images.shape[2:4]
        target_w, target_h = self.model_meta_info["data"]["image_size"]
        if (current_w, current_h) != (target_w, target_h):
            raise ValueError(
                f"[{self.__class__.__name__}] Image size mismatch: ({current_w}, {current_h}) != ({target_w}, {target_h})"
            )

        # Randomize appearance of the frames observed by the policy
        if self.model_meta_info["image"]["box_appearance_aug"]:
            n_obs_steps = self.model_meta_info["data"]["n_obs_steps"]
            masks = self.box_masks_list[episode_idx][time_idxes[:n_obs_steps]]
            rng = np.random.default_rng(torch.randint(2**63 - 1, (1,)).item())
            images[0, :n_obs_steps] = augment_box_appearance(
                images[0, :n_obs_steps], masks, rng
            )

        # Pre-convert data
        state, action, images = self.pre_convert_data(state, action, images)

        # Convert to tensor
        state_tensor = torch.tensor(state, dtype=torch.float32)
        action_tensor = torch.tensor(action, dtype=torch.float32)
        images_tensor = torch.tensor(images, dtype=torch.uint8)

        # Augment data
        state_tensor, action_tensor, images_tensor = self.augment_data(
            state_tensor, action_tensor, images_tensor
        )

        # Convert to data structure of policy input and output
        data = {"obs": {}, "action": action_tensor}
        if len(self.model_meta_info["state"]["keys"]) > 0:
            data["obs"]["state"] = state_tensor
        for camera_idx, camera_name in enumerate(
            self.model_meta_info["image"]["camera_names"]
        ):
            data["obs"][DataKey.get_rgb_image_key(camera_name)] = images_tensor[
                camera_idx
            ]

        return data

    def augment_data(self, state, action, images):
        state, action, images = super().augment_data(state, action, images)

        # Adjust to a range from -1 to 1 to match the original implementation
        images = images * 2.0 - 1.0

        return state, action, images
