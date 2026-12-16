"""OpenDrawer: compare measured panels and a base-Y driven slide model.

Run from the repository root. SPACE freezes the display, Q or ESC exits.
"""

import argparse

import cabinet_marker_detection as markers
import cv2
import numpy as np

reconstruct = markers.reconstruct_inner_panel


class SlideDetector:
    def __init__(self, camera_matrix, distortion):
        self.K = camera_matrix
        self.dist = distortion
        self.base = np.loadtxt(markers.BASE_CENTER_T_PATH)
        small = cv2.aruco.getPredefinedDictionary(markers.SMALL_BOARD_DICT_ID)
        big = cv2.aruco.getPredefinedDictionary(markers.BIG_ARUCO_DICT_ID)
        self.boards = [
            (
                cv2.aruco.ArucoDetector(big),
                markers.build_big_board(big),
                markers.estimate_big_board_outer_pose,
            ),
            (
                cv2.aruco.ArucoDetector(small),
                markers.build_small_board(small),
                markers.estimate_small_board_pose,
            ),
        ]

    def detect(self, gray):
        poses = []
        for detector, board, estimate in self.boards:
            corners, ids, _ = detector.detectMarkers(gray)
            rvec, tvec = estimate(corners, ids, board, self.K, self.dist)
            if rvec is None or tvec is None:
                return None
            poses.append(self.base @ markers.transform_from_rvec_tvec(rvec, tvec))
        return poses


def main():
    import pyrealsense2 as rs

    parser = argparse.ArgumentParser(description=__doc__)
    markers.add_opening_args(parser)
    parser.add_argument("--frames", type=int, help="Headless measurement over N frames")
    args = parser.parse_args()
    if args.frames is not None and args.frames < 1:
        parser.error("--frames must be positive")

    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_device(markers.USE_SERIAL)
    config.enable_stream(
        rs.stream.color, markers.RES_W, markers.RES_H, rs.format.bgr8, markers.FPS
    )
    profile = pipeline.start(config)
    try:
        intr = (
            profile.get_stream(rs.stream.color)
            .as_video_stream_profile()
            .get_intrinsics()
        )
        K = np.float32([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1]])
        dist = np.float32(intr.coeffs[:5])
        detector = SlideDetector(K, dist)
        cam_from_base = np.linalg.inv(detector.base)
        print(
            f"Camera {markers.USE_SERIAL} | base Y | calibration range ~2-150 mm"
            f" | correction {args.opening_correction} | bias {args.opening_bias_mm} mm"
        )
        samples = []
        count = 0
        window = "OpenDrawer - measured vs reconstructed"
        if args.frames is None:
            cv2.namedWindow(window, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(window, 1120, 630)
        while args.frames is None or count < args.frames:
            frame = pipeline.wait_for_frames().get_color_frame()
            if not frame:
                continue
            count += 1
            image = np.asanyarray(frame.get_data())
            poses = detector.detect(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
            lines = ["Waiting for both boards"]
            if poses is not None:
                outer, inner = poses
                try:
                    fitted, raw, corrected = reconstruct(
                        outer,
                        inner,
                        opening_correction=args.opening_correction,
                        opening_bias_mm=args.opening_bias_mm,
                    )
                except ValueError as error:
                    lines = [str(error)]
                else:
                    lines = [
                        f"Opening   raw {raw * 1000:+.1f} mm    corrected {corrected * 1000:+.1f} mm"
                    ]
                    if args.frames:
                        samples.append([raw * 1000, corrected * 1000])
                    for label, pose in [
                        ("Outer", outer),
                        ("Measured", inner),
                        ("Reconstructed", fitted),
                    ]:
                        xyz = pose[:3, 3] * 1000
                        lines.append(f"{label} base XYZ (mm) {xyz.round(1)}")
                        if args.frames is None:
                            cam_pose = cam_from_base @ pose
                            rvec = cv2.Rodrigues(cam_pose[:3, :3])[0]
                            tvec = cam_pose[:3, 3]
                            if label == "Measured":
                                uv, _ = cv2.projectPoints(
                                    np.zeros((1, 3)), rvec, tvec, K, dist
                                )
                                cv2.circle(
                                    image,
                                    tuple(np.rint(uv[0, 0]).astype(int)),
                                    9,
                                    (255, 0, 255),
                                    3,
                                )
                            else:
                                cv2.drawFrameAxes(image, K, dist, rvec, tvec, 0.05)
                    lines.append(
                        "Magenta: measured inner center   Axes: outer and reconstructed inner"
                    )
            if count == 1 or count % 15 == 0:
                print(" | ".join(lines), flush=True)
            if args.frames is None:
                cv2.rectangle(
                    image,
                    (0, 0),
                    (image.shape[1], len(lines) * 36 + 12),
                    (30, 30, 30),
                    -1,
                )
                for i, line in enumerate(lines):
                    cv2.putText(
                        image,
                        line,
                        (15, 32 + i * 36),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.85,
                        (255, 255, 255),
                        2,
                    )
                cv2.imshow(window, image)
                key = cv2.waitKey(1) & 0xFF
                if key == 32:
                    key = cv2.waitKey(0) & 0xFF
                if (
                    key in (27, ord("q"))
                    or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1
                ):
                    break
        if args.frames:
            if not samples:
                raise SystemExit("No valid marker pair")
            print(
                f"{len(samples)}/{count} valid | mean raw, corrected (mm): {np.mean(samples, axis=0).round(2)}"
            )
    finally:
        pipeline.stop()
        if args.frames is None:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
