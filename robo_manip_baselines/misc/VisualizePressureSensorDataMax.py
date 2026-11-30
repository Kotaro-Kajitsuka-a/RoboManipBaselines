import argparse

import cv2
import numpy as np

from robo_manip_baselines.common import DataManager

PRESSURE_SENSOR_KEY = "main_pressure_sensor"
CELL_SIZE = 50


def draw_values(image, values):
    rows, columns = values.shape
    image = cv2.resize(
        image,
        (columns * CELL_SIZE, rows * CELL_SIZE),
        interpolation=cv2.INTER_NEAREST,
    )

    for row in range(rows):
        for column in range(columns):
            value = values[row, column]
            text = f"{value:g}"

            text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
            x = column * CELL_SIZE + (CELL_SIZE - text_size[0]) // 2
            y = row * CELL_SIZE + (CELL_SIZE + text_size[1]) // 2

            cell_color = image[
                row * CELL_SIZE + CELL_SIZE // 2,
                column * CELL_SIZE + CELL_SIZE // 2,
            ]
            text_color = (0, 0, 0) if np.mean(cell_color) > 140 else (255, 255, 255)

            cv2.putText(
                image,
                text,
                (x, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                text_color,
                1,
                cv2.LINE_AA,
            )

    return image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("rmb_filename")
    args = parser.parse_args()

    data_manager = DataManager(env=None)
    data_manager.load_data(
        args.rmb_filename,
        load_keys=[PRESSURE_SENSOR_KEY],
    )

    matrices = np.asarray(data_manager.get_data_seq(PRESSURE_SENSOR_KEY))
    if matrices.ndim != 3 or len(matrices) == 0:
        raise ValueError(
            f"Expected '{PRESSURE_SENSOR_KEY}' to contain "
            "a non-empty sequence of 2D matrices."
        )

    maximum_values = np.max(matrices, axis=0)[::-1, :]
    color_image = cv2.applyColorMap(
        np.clip(maximum_values, 0, 255).astype(np.uint8),
        cv2.COLORMAP_TURBO,
    )
    display_image = draw_values(color_image, maximum_values)

    window_name = "Maximum pressure per cell"
    cv2.imshow(window_name, display_image)
    print("Press Q or Esc to quit.")

    while True:
        key = cv2.waitKey(30) & 0xFF
        if key in (ord("q"), 27):
            break
        if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
