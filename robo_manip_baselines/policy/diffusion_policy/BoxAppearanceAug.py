"""箱マスクを使って、front画像の見た目を学習時にランダムに変える。

箱: 柄の貼り替え / 箱以外: 色相の変更と半透明の柄 / 画面全体: 明るさ・色味・照明・ぼけ・ノイズ
箱とロボットの位置や形は変えないので、stateとactionはそのまま使える。
"""

import os

import cv2
import numpy as np

MASK_FILENAME = "front_box_mask.npz"  # misc/MakeBoxMaskWithSam2.py が各.rmb内に保存する
TEXTURE_SIZE = 320
NUM_TEXTURES_PER_KIND = 40
TEXTURE_KINDS = (
    "plain",
    "wood",
    "marble",
    "concrete",
    "cloth",
    "checker",
    "stripe",
    "dot",
    "tile",
    "cloud",
    "camouflage",
    "gradation",
)

_texture_list = None  # trainとvalのdatasetで共有する


def load_box_masks(rmb_path, skip, image_size):
    """学習で使うフレーム(skipおき)の箱マスク (T, H, W) を読み込む。"""
    path = os.path.join(rmb_path, MASK_FILENAME)
    if not os.path.exists(path):
        raise FileNotFoundError(f"[load_box_masks] Box mask not found: {path}")
    with np.load(path) as data:
        masks, mask_skip = data["mask"], int(data["skip"])
    if mask_skip != skip:
        raise ValueError(
            f"[load_box_masks] Mask was made with skip={mask_skip}, but skip={skip}: {path}"
        )
    if masks.shape[1:] != (image_size[1], image_size[0]):
        raise ValueError(
            f"[load_box_masks] Mask size mismatch: {masks.shape[1:]}, image_size={image_size}: {path}"
        )
    return masks


def random_color(rng):
    hsv = [rng.integers(180), rng.integers(20, 220), rng.integers(50, 240)]
    return hsv_to_rgb(*hsv)


def hsv_to_rgb(h, s, v):
    hsv = np.array([[[h, s, v]]], dtype=np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)[0, 0].astype(np.float32)


def smooth_noise(rng, cell, octaves=4, aspect=1.0):
    """[0, 1]の滑らかなノイズ。cellは模様の大きさ[pixel]。"""
    n = TEXTURE_SIZE
    out = np.zeros((n, n), np.float32)
    for k in range(octaves):
        num = max(2, int(n / cell * 2**k))
        grid = rng.random(
            (min(n, max(2, int(num * aspect))), min(n, num)), dtype=np.float32
        )
        out += 0.5**k * cv2.resize(grid, (n, n), interpolation=cv2.INTER_CUBIC)
    out -= out.min()
    return out / out.max()


def make_texture(rng, kind):
    n = TEXTURE_SIZE
    c1, c2 = random_color(rng), random_color(rng)
    y, x = np.mgrid[0:n, 0:n].astype(np.float32)

    def mix(t):
        return c1 * (1 - t[..., None]) + c2 * t[..., None]

    if kind == "plain":
        tex = c1 * (0.975 + 0.05 * smooth_noise(rng, 30)[..., None])
    elif kind == "wood":
        c1 = hsv_to_rgb(
            rng.integers(8, 20), rng.integers(70, 170), rng.integers(90, 230)
        )
        warp = smooth_noise(rng, 110, 3, 6.0)
        ring = np.sin(
            2 * np.pi * (y / n * rng.uniform(10, 22) + warp * rng.uniform(3, 7))
        )
        t = 0.6 * (0.5 + 0.5 * ring) + 0.4 * smooth_noise(rng, 15, 2, 12.0)
        tex = c1 * (1 - (1 - rng.uniform(0.45, 0.75)) * t[..., None])
        plank = n // rng.integers(4, 8)
        tex *= rng.uniform(0.8, 1.12, n)[(y // plank).astype(int)][..., None]
        tex[(y % plank) < 1] *= 0.5
    elif kind == "marble":
        c1 = hsv_to_rgb(rng.integers(180), rng.integers(0, 40), rng.integers(170, 245))
        vein = np.sin((x / n * 2 + y / n * 3 + smooth_noise(rng, 100, 5) * 5) * np.pi)
        tex = c1 * (0.45 + 0.55 * np.abs(vein)[..., None] ** 0.25)
    elif kind == "concrete":
        gray = rng.uniform(80, 200) * (0.75 + 0.4 * smooth_noise(rng, 75, 6))
        tex = np.repeat((gray + rng.normal(0, 6, (n, n)))[..., None], 3, axis=2)
    elif kind == "cloth":
        p = rng.uniform(3, 5)
        weave = np.sin(2 * np.pi * x / p) + np.sin(2 * np.pi * y / p)
        tex = c1 * (0.9 + 0.1 * weave[..., None])
        tex *= 0.9 + 0.2 * smooth_noise(rng, 60)[..., None]
    elif kind == "checker":
        p = rng.integers(16, 64)
        tex = mix((x // p + y // p) % 2)
    elif kind == "stripe":
        p, a = rng.uniform(16, 60), rng.uniform(0, np.pi)
        tex = mix((((x * np.cos(a) + y * np.sin(a)) / p) % 1 > 0.5).astype(np.float32))
    elif kind == "dot":
        p = rng.integers(20, 60)
        u = (x + (y // p % 2) * p / 2) % p - p / 2
        v = y % p - p / 2
        tex = mix((u**2 + v**2 < (p * rng.uniform(0.2, 0.38)) ** 2).astype(np.float32))
    elif kind == "tile":
        p = rng.integers(30, 90)
        tone = rng.uniform(0.8, 1.15, (n, n))
        tex = c1 * tone[(y // p).astype(int), (x // p).astype(int)][..., None]
        tex[(x % p < 2) | (y % p < 2)] = c2 * 0.7 + 60
    elif kind == "cloud":
        tex = mix(smooth_noise(rng, rng.uniform(40, 130), 5))
    elif kind == "camouflage":
        t = smooth_noise(rng, 65, 3)
        tex = mix((t > 0.5).astype(np.float32))
        tex[t > 0.63] = random_color(rng)
        tex[t < 0.36] = (c1 + random_color(rng)) / 2
    elif kind == "gradation":
        a = rng.uniform(0, 2 * np.pi)
        t = (x / n - 0.5) * np.cos(a) + (y / n - 0.5) * np.sin(a) + 0.5
        tex = mix(np.clip(t, 0, 1))
    else:
        raise ValueError(f"[make_texture] Invalid kind: {kind}")
    return np.clip(tex, 0, 255).astype(np.uint8)


def get_textures():
    global _texture_list
    if _texture_list is None:
        rng = np.random.default_rng(0)
        _texture_list = [
            make_texture(rng, kind)
            for kind in TEXTURE_KINDS
            for _ in range(NUM_TEXTURES_PER_KIND)
        ]
    return _texture_list


def make_light_map(rng, w, h):
    """照明の明暗 (H, W, 1)。"""
    kind = rng.choice(["spot", "side", "shadow", "window"])
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    if kind == "spot":
        cx, cy = rng.uniform(0.15, 0.85) * w, rng.uniform(0.12, 0.7) * h
        sigma = rng.uniform(0.17, 0.3) * w
        light = 0.45 + 1.1 * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * sigma**2))
    elif kind == "side":
        a = rng.uniform(0, 2 * np.pi)
        light = 1 + 1.1 * ((x / w - 0.5) * np.cos(a) + (y / h - 0.5) * np.sin(a))
    elif kind == "shadow":
        shape = np.zeros((h, w), np.float32)
        for _ in range(rng.integers(1, 4)):
            pts = rng.uniform([0, 0], [w, h]) + rng.normal(0, 0.2 * w, (5, 2))
            cv2.fillConvexPoly(shape, cv2.convexHull(pts.astype(np.int32)), 1.0)
        light = 1 - 0.55 * cv2.GaussianBlur(shape, (0, 0), rng.uniform(2, 9))
    else:
        shape = np.zeros((h, w), np.float32)
        left, top = rng.uniform(0.19, 0.6) * w, rng.uniform(0.16, 0.46) * h
        s = w / 640
        for i in range(2):
            for j in range(2):
                corner = np.array([left + (75 * i + 20 * j) * s, top + 75 * j * s])
                pane = np.array([[0, 0], [65, 0], [84, 65], [19, 65]]) * s
                cv2.fillConvexPoly(shape, (corner + pane).astype(np.int32), 1.0)
        light = 0.75 + 0.75 * cv2.GaussianBlur(shape, (0, 0), 2)
    return light[..., None].astype(np.float32)


def shift_hue(image, shift):
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    hsv[..., 0] = (hsv[..., 0].astype(np.int32) + shift) % 180
    hsv[..., 1] = np.clip(hsv[..., 1] * 1.3, 0, 255)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def get_box_quads(masks):
    """各フレームで箱を囲む四角形。角の順番を前フレームに合わせ、柄が急に回るのを防ぐ。"""
    quads = []
    for mask in masks:
        points = cv2.findNonZero(mask.astype(np.uint8))
        quad = cv2.boxPoints(cv2.minAreaRect(points))
        if len(quads) > 0:
            prev = quads[-1] - quads[-1].mean(axis=0)
            quad = min(
                (np.roll(quad, i, axis=0) for i in range(4)),
                key=lambda q: np.abs(q - q.mean(axis=0) - prev).sum(),
            )
        quads.append(quad)
    return quads


def augment_box_appearance(images, masks, rng):
    """連続フレーム images (T, H, W, 3), uint8 RGB に、全フレーム共通の見た目を1つ適用する。"""
    textures = get_textures()
    h, w = images.shape[1:3]

    # 見た目を決める(フレーム間で共通)
    box_tex = textures[rng.integers(len(textures))] if rng.random() < 0.9 else None
    hue_shift = int(rng.integers(180)) if rng.random() < 0.7 else None
    overlay = None
    if rng.random() < 0.75:
        overlay = cv2.resize(textures[rng.integers(len(textures))], (w, h))
        overlay_alpha = rng.uniform(0.2, 0.6)
    gain = rng.uniform(0.65, 1.3) * rng.uniform(0.8, 1.2, 3).astype(np.float32)
    if rng.random() < 0.5:
        gain = gain * make_light_map(rng, w, h)
    blur_sigma = rng.uniform(0.25, 0.65) if rng.random() < 0.3 else None
    noise_std = rng.uniform(2, 9) if rng.random() < 0.4 else None

    n = TEXTURE_SIZE
    tex_corners = np.array([[0, 0], [n, 0], [n, n], [0, n]], np.float32)

    out_images = []
    for image, mask, quad in zip(images, masks, get_box_quads(masks)):
        # 箱以外
        background = image if hue_shift is None else shift_hue(image, hue_shift)
        background = background.astype(np.float32)
        if overlay is not None:
            background += overlay_alpha * (overlay - background)

        # 箱(元画像の明暗を残して柄を貼る)
        if box_tex is None:
            box = image.astype(np.float32)
        else:
            homography = cv2.getPerspectiveTransform(tex_corners, quad)
            box = cv2.warpPerspective(
                box_tex, homography, (w, h), borderMode=cv2.BORDER_REFLECT
            )
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)
            shade = np.clip(gray / max(np.median(gray[mask]), 1.0), 0.3, 1.4)
            box = box * shade[..., None]

        alpha = cv2.GaussianBlur(mask.astype(np.float32), (3, 3), 0)[..., None]
        out = (background + alpha * (box - background)) * gain

        if blur_sigma is not None:
            out = cv2.GaussianBlur(out, (0, 0), blur_sigma)
        if noise_std is not None:
            out = out + rng.normal(0, noise_std, out.shape)
        out_images.append(np.clip(out, 0, 255).astype(np.uint8))
    return np.stack(out_images)
