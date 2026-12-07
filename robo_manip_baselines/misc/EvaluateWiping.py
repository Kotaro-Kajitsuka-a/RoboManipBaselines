import argparse

import numpy as np

from robo_manip_baselines.common import RmbData, find_rmb_files

PRESSURE_SENSOR_KEY = "main_pressure_sensor"


def parse_argument():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "path",
        type=str,
        help="path to data (*.hdf5 or *.rmb) or directory containing them",
    )
    parser.add_argument(
        "--pressure_sensor_key",
        type=str,
        default=PRESSURE_SENSOR_KEY,
        help="data key of the recorded pressure sensor",
    )
    return parser.parse_args()


class EvaluateWiping:
    def __init__(self, path, pressure_sensor_key=PRESSURE_SENSOR_KEY):
        self.path = path
        self.pressure_sensor_key = pressure_sensor_key

    def run(self):
        rmb_path_list = find_rmb_files(self.path)
        if not rmb_path_list:
            raise ValueError(f"No RMB data files found in: {self.path}")

        sum_score_all_epis = 0.0

        for rmb_path in rmb_path_list:
            print(f"[{self.__class__.__name__}] Open {rmb_path}")
            with RmbData(rmb_path) as rmb_data:
                if self.pressure_sensor_key not in rmb_data.keys():
                    raise KeyError(
                        f"Pressure sensor key '{self.pressure_sensor_key}' "
                        f"was not found in {rmb_path}"
                    )

                matrices = np.asarray(rmb_data[self.pressure_sensor_key][:])
                if matrices.ndim != 3 or len(matrices) == 0:
                    raise ValueError(
                        f"Expected '{self.pressure_sensor_key}' in {rmb_path} "
                        "to contain a non-empty sequence of 2D matrices."
                    )

                maximum_values = np.max(matrices, axis=0)

                # Evaludation Metrix ###########################
                maximum_values_in_valid_area = maximum_values[:, 6:]
                raw_score_all_cells = 0.0
                for row in maximum_values_in_valid_area:
                    for j in row:
                        raw_score = np.clip(j, 0, 20.0)
                        norm_score = raw_score / 20.0
                        raw_score_all_cells += norm_score
                norm_score_all_cells = raw_score_all_cells / 416.0

                sum_score_all_epis += norm_score_all_cells
                ################################################

        score = sum_score_all_epis / len(rmb_path_list)
        print(f"score:{score}")


if __name__ == "__main__":
    EvaluateWiping(**vars(parse_argument())).run()
