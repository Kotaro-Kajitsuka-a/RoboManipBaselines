from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from cv2 import aruco

BIG_MARKER_LENGTH_M = 0.02940
BIG_MARKER_SEPARATION_M = 0.0050
BIG_MARKERS_X = 5
BIG_MARKERS_Y = 7
BIG_ARUCO_DICT_ID = aruco.DICT_4X4_50
BIG_BOARD_W_M = (
    BIG_MARKERS_X * BIG_MARKER_LENGTH_M + (BIG_MARKERS_X - 1) * BIG_MARKER_SEPARATION_M
)
BIG_BOARD_H_M = (
    BIG_MARKERS_Y * BIG_MARKER_LENGTH_M + (BIG_MARKERS_Y - 1) * BIG_MARKER_SEPARATION_M
)
BIG_PANEL_Z_OFFSET_M = 0.003
BIG_BOARD_RZ_OFFSET_RAD = np.deg2rad(90.0)

SMALL_BOARD_DICT_ID = aruco.DICT_5X5_250
SMALL_BOARD_MARKER_IDS = [100, 101, 102]
SMALL_BOARD_MARKER_LENGTH_M = 0.0287
SMALL_BOARD_MARKER_GAP_M = 0.005
SMALL_BOARD_W_M = SMALL_BOARD_MARKER_LENGTH_M * len(
    SMALL_BOARD_MARKER_IDS
) + SMALL_BOARD_MARKER_GAP_M * (len(SMALL_BOARD_MARKER_IDS) - 1)
SMALL_BOARD_H_M = SMALL_BOARD_MARKER_LENGTH_M
SMALL_BOARD_TARGET_Y_OFFSET_M = -0.0825
SMALL_BOARD_TARGET_RY_OFFSET_RAD = np.deg2rad(-90.0)

BASE_CENTER_T_PATH = Path("robo_manip_baselines/calib/base_center_T_oblique_1217.calib")
RES_W, RES_H, FPS = 1920, 1080, 30
USE_SERIAL = "314422070401"


# ManiSkill panel 6 relative to roof panel 1, after the drawer settles.
CLOSED_X_M = -0.1665
PANEL_Z_M = -0.07025
# 2026-12-16, 075 / 1213, 1920x1080. Equal-weight linear fit at
# ~2, 50, 100, 150 mm. Raw means in mm: (-11.110825 + -7.736868) / 2,
# 38.708922, 91.074410, 146.276565. The first setting is approximate.
OPENING_SCALE = 0.95036067266
OPENING_OFFSET_M = 0.012149895865
MAX_ROTATION_DEG = 5.0


def add_opening_args(parser):
    def fraction(value):
        value = float(value)
        if not 0 <= value <= 1:
            raise ValueError("Expected a fraction between 0 and 1")
        return value

    def finite_mm(value):
        value = float(value)
        if not np.isfinite(value):
            raise ValueError("Expected a finite offset in mm")
        return value

    parser.add_argument(
        "--oc",
        "--opening-correction",
        dest="opening_correction",
        type=fraction,
        default=1.0,
        metavar="0..1",
        help="Fraction of the fitted opening correction (0 raw, 1 full).",
    )
    parser.add_argument(
        "--ob",
        "--opening-bias-mm",
        dest="opening_bias_mm",
        type=finite_mm,
        default=0.0,
        metavar="MM",
        help="Signed offset in mm added after opening correction.",
    )


def reconstruct_inner_panel(
    outer, inner, *, opening_correction=1.0, opening_bias_mm=0.0
):
    """Return reconstructed base pose and signed raw/corrected travel in metres."""
    if not (np.isfinite(outer).all() and np.isfinite(inner).all()):
        raise ValueError("Non-finite panel pose")
    rotation = outer[:3, :3]
    relative = rotation.T @ inner[:3, :3]
    angle = np.degrees(np.arccos(np.clip((np.trace(relative) - 1) / 2, -1, 1)))
    if not np.isfinite(angle) or angle >= MAX_ROTATION_DEG:
        raise ValueError(f"Relative rotation {angle:.1f} deg - rejected")

    # Solve base Y = outer Y + R_yx * local X + R_yz * panel Z.
    axis_y = rotation[1, 0]
    if abs(axis_y) < 0.1:
        raise ValueError("Slide axis nearly perpendicular to base Y")
    delta_y = inner[1, 3] - outer[1, 3]
    local_x = (delta_y - rotation[1, 2] * PANEL_Z_M) / axis_y
    raw = CLOSED_X_M - local_x
    calibrated = OPENING_SCALE * raw + OPENING_OFFSET_M
    corrected = (1 - opening_correction) * raw + opening_correction * calibrated
    corrected += opening_bias_mm / 1000
    result = outer.copy()
    result[:3, 3] += rotation @ [CLOSED_X_M - corrected, 0, PANEL_Z_M]
    return result, raw, corrected


def rotation_z(rad: float) -> np.ndarray:
    c = np.cos(rad)
    s = np.sin(rad)
    return np.array(
        [
            [c, -s, 0.0],
            [s, c, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )


def rotation_y(rad: float) -> np.ndarray:
    c = np.cos(rad)
    s = np.sin(rad)
    return np.array(
        [
            [c, 0.0, s],
            [0.0, 1.0, 0.0],
            [-s, 0.0, c],
        ],
        dtype=np.float32,
    )


def build_small_board(small_board_dict):
    return aruco.GridBoard(
        (len(SMALL_BOARD_MARKER_IDS), 1),
        SMALL_BOARD_MARKER_LENGTH_M,
        SMALL_BOARD_MARKER_GAP_M,
        small_board_dict,
        np.array(SMALL_BOARD_MARKER_IDS, dtype=np.int32),
    )


def build_big_board(big_board_dict):
    return aruco.GridBoard(
        (BIG_MARKERS_X, BIG_MARKERS_Y),
        BIG_MARKER_LENGTH_M,
        BIG_MARKER_SEPARATION_M,
        big_board_dict,
    )


def transform_from_rvec_tvec(rvec, tvec) -> np.ndarray:
    rotation, _ = cv2.Rodrigues(rvec)
    transform = np.eye(4, dtype=np.float32)
    transform[:3, :3] = rotation.astype(np.float32)
    transform[:3, 3] = tvec.reshape(3).astype(np.float32)
    return transform


def estimate_small_board_pose(corners, ids, board, K, dist_coeffs):
    if ids is None or len(ids) == 0:
        return None, None

    retval, rvec, tvec = aruco.estimatePoseBoard(
        corners, ids, board, K, dist_coeffs, None, None
    )
    if retval <= 0:
        return None, None

    R_board, _ = cv2.Rodrigues(rvec)
    center_offset = np.array(
        [SMALL_BOARD_W_M * 0.5, SMALL_BOARD_H_M * 0.5, 0.0], dtype=np.float32
    )
    t_center = R_board @ center_offset.reshape(3, 1) + tvec.reshape(3, 1)
    target_offset = np.array(
        [-0.00, SMALL_BOARD_TARGET_Y_OFFSET_M, 0.0], dtype=np.float32
    )
    R_target = R_board @ rotation_y(SMALL_BOARD_TARGET_RY_OFFSET_RAD)
    t_target = R_board @ target_offset.reshape(3, 1) + t_center.reshape(3, 1)
    rvec_target, _ = cv2.Rodrigues(R_target)
    return rvec_target.reshape(3, 1), t_target.reshape(3, 1)


def estimate_big_board_outer_pose(corners, ids, board, K, dist_coeffs):
    if ids is None or len(ids) == 0:
        return None, None

    retval, rvec, tvec = aruco.estimatePoseBoard(
        corners, ids, board, K, dist_coeffs, None, None
    )
    if retval <= 0:
        return None, None

    center_offset = np.array(
        [BIG_BOARD_W_M * 0.5, BIG_BOARD_H_M * 0.5, 0.0], dtype=np.float32
    )
    z_offset = np.array([0.0, 0.0, -BIG_PANEL_Z_OFFSET_M], dtype=np.float32)
    flip_x = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=np.float32)

    R_board, _ = cv2.Rodrigues(rvec)
    R_outer = R_board @ flip_x @ rotation_z(BIG_BOARD_RZ_OFFSET_RAD)
    t_outer = R_board @ (center_offset + flip_x @ z_offset).reshape(3, 1)
    t_outer = t_outer + tvec.reshape(3, 1)
    rvec_outer, _ = cv2.Rodrigues(R_outer)
    return rvec_outer.reshape(3, 1), t_outer.reshape(3, 1)
