import math
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from config import (
    BG_EMA_ALPHA,
    BG_MASK_EXCLUDE_THRESHOLD,
    CROW_SPRITE_MAX_DIM,
    FX_SPRITE_MAX_DIM,
    LOG_SPRITE_MAX_WIDTH,
    MASK_TEMPORAL_ALPHA,
    SMOKE_SPRITE_MAX_DIM,
)

VALID_MODES = ("naruto", "itachi", "chidori", "rasengan", "kamui")
SUSTAINED_MODES = ("chidori", "rasengan")


def _ease_out_cubic(t: float) -> float:
    t = min(1.0, max(0.0, t))
    return 1.0 - ((1.0 - t) ** 3)


def _ease_out_quart(t: float) -> float:
    t = min(1.0, max(0.0, t))
    return 1.0 - ((1.0 - t) ** 4)


def _resize_max_dim(img: np.ndarray, max_dim: int) -> np.ndarray:
    h, w = img.shape[:2]
    m = max(h, w)
    if m <= max_dim:
        return img
    scale = max_dim / float(m)
    new_w = max(2, int(round(w * scale)))
    new_h = max(2, int(round(h * scale)))
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)


def _crop_to_alpha(img: np.ndarray, pad: int = 2) -> np.ndarray:
    if img.ndim < 3 or img.shape[2] < 4:
        return img
    nz = np.argwhere(img[:, :, 3] > 8)
    if len(nz) == 0:
        return img
    y0, x0 = nz.min(axis=0)
    y1, x1 = nz.max(axis=0)
    h, w = img.shape[:2]
    x0 = max(0, int(x0) - pad)
    y0 = max(0, int(y0) - pad)
    x1 = min(w, int(x1) + 1 + pad)
    y1 = min(h, int(y1) + 1 + pad)
    return img[y0:y1, x0:x1].copy()


def _to_float_sprite(img_bgra: np.ndarray) -> np.ndarray:
    """Converts uint8 BGRA sprite to float32 with BGR in [0,255] and alpha in [0,1]."""
    out = img_bgra.astype(np.float32)
    out[:, :, 3] *= 1.0 / 255.0
    return out


def _rotate_sprite_f32(sprite_f32: np.ndarray, angle_deg: float) -> np.ndarray:
    if abs(angle_deg) < 0.5:
        return sprite_f32
    sh, sw = sprite_f32.shape[:2]
    mat = cv2.getRotationMatrix2D((sw * 0.5, sh * 0.5), angle_deg, 1.0)
    return cv2.warpAffine(
        sprite_f32,
        mat,
        (sw, sh),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0.0, 0.0, 0.0, 0.0),
    )


def _build_angle_bank(
    sprites: list[np.ndarray], angles: list[float]
) -> list[list[np.ndarray]]:
    return [[_rotate_sprite_f32(sp, ang) for ang in angles] for sp in sprites]


def _overlay_sprite_fast(
    dst_f32: np.ndarray,
    sprite_f32: np.ndarray | None,
    center_x: int,
    center_y: int,
    scale: float = 1.0,
    opacity: float = 1.0,
    additive: bool = False,
    tint_bgr: np.ndarray | None = None,
) -> None:
    """Fast ROI blend of a pre-rotated float32 BGRA sprite onto float32 BGR dst."""
    if opacity <= 0.01 or scale <= 0.04 or sprite_f32 is None:
        return

    sh, sw = sprite_f32.shape[:2]
    new_w = max(4, int(sw * scale))
    new_h = max(4, int(sh * scale))
    if new_w != sw or new_h != sh:
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        resized = cv2.resize(sprite_f32, (new_w, new_h), interpolation=interp)
    else:
        resized = sprite_f32

    x1 = center_x - new_w // 2
    y1 = center_y - new_h // 2
    x2 = x1 + new_w
    y2 = y1 + new_h

    fh, fw = dst_f32.shape[:2]
    if x2 <= 0 or y2 <= 0 or x1 >= fw or y1 >= fh:
        return

    cx1, cy1 = max(0, x1), max(0, y1)
    cx2, cy2 = min(fw, x2), min(fh, y2)
    sx1, sy1 = cx1 - x1, cy1 - y1
    sx2, sy2 = sx1 + (cx2 - cx1), sy1 + (cy2 - cy1)

    patch = resized[sy1:sy2, sx1:sx2]
    if patch.ndim < 3 or patch.shape[2] < 4:
        return

    op = float(np.clip(opacity, 0.0, 1.0))
    alpha = patch[:, :, 3:4] * op
    fg = patch[:, :, :3]
    if tint_bgr is not None:
        fg = fg * tint_bgr

    bg = dst_f32[cy1:cy2, cx1:cx2]
    if additive:
        bg += fg * alpha
    else:
        bg += (fg - bg) * alpha


class DisappearanceEffect:
    """Real-time 30+ FPS Naruto VFX engine (Substitution, Itachi, Chidori, Rasengan, Kamui)."""

    def __init__(
        self,
        threshold: float = 0.5,
        effect_duration: float = 1.25,
        assets_dir: Path | None = None,
    ) -> None:
        self.threshold: float = threshold
        self.effect_duration: float = effect_duration
        self.background_plate: np.ndarray | None = None
        self._bg_ema: np.ndarray | None = None
        self.vanished: bool = False
        self.sustained_active: bool = False
        self.mode: str = "naruto"

        self._effect_start: float = 0.0
        self._sustained_start: float = 0.0
        self._last_action_vanish: bool = True
        self._effect_origin: tuple[int, int] = (320, 240)
        self._eye_pos: tuple[float, float] | None = None
        self._eye_radius: int = 9
        self._person_bbox: tuple[int, int, int, int] = (160, 80, 320, 400)
        self._last_mask: np.ndarray | None = None
        self._prev_alpha: np.ndarray | None = None
        self._room_tint: np.ndarray = np.ones((1, 1, 3), dtype=np.float32)
        self._rng = np.random.default_rng(42)

        self._puffs: list[dict[str, Any]] = []
        self._sparks: list[dict[str, Any]] = []
        self._crows: list[dict[str, Any]] = []
        self._vignette_cache: dict[tuple[int, int], np.ndarray] = {}
        self._polar_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
        self._smoke_buf: np.ndarray | None = None

        # Pre-cached radial light spill & 3D containment / Sharingan assets
        self._chidori_glow: np.ndarray = self._make_chidori_corona(260)
        self._rasengan_glow: np.ndarray = self._make_radial_glow(240, (255, 200, 60))
        self._kamui_glow: np.ndarray = self._make_radial_glow(160, (90, 20, 225))
        self._ras_sphere_mask, self._ras_fresnel = self._make_rasengan_sphere(180)
        self._ras_buf: np.ndarray = np.zeros((180, 180, 3), dtype=np.float32)
        self._mangekyo_sprite: np.ndarray = self._make_obito_mangekyo(64)

        self.smoke_sprites: list[np.ndarray] = []
        self.smoke_bank: list[list[np.ndarray]] = []
        self.spark_sprites: list[np.ndarray] = []
        self.spark_bank: list[list[np.ndarray]] = []
        self.twirl_sprites: list[np.ndarray] = []
        self.twirl_bank: list[list[np.ndarray]] = []
        self.crow_sprites_right: list[np.ndarray] = []
        self.crow_sprites_left: list[np.ndarray] = []
        self.crow_bank_right: list[list[np.ndarray]] = []
        self.crow_bank_left: list[list[np.ndarray]] = []
        self.log_sprite: np.ndarray | None = None
        self._log_angles: list[float] = [-16.0, -12.0, -8.0]
        self._log_bank: list[np.ndarray] = []

        self._morph_close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self._morph_open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self._erase_dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        self._ema_erode_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

        if assets_dir is not None:
            self._load_assets(assets_dir)

    @staticmethod
    def _make_radial_glow(size: int, bgr: tuple[int, int, int]) -> np.ndarray:
        yy, xx = np.ogrid[:size, :size]
        c = size * 0.5
        r2 = ((xx - c) ** 2 + (yy - c) ** 2) / ((size * 0.34) ** 2)
        falloff = np.exp(-r2).astype(np.float32)[..., None]
        color = np.array([[[float(bgr[0]), float(bgr[1]), float(bgr[2])]]], dtype=np.float32)
        return falloff * color

    @staticmethod
    def _make_chidori_corona(size: int) -> np.ndarray:
        """3-stop anime Chidori corona: #0066FF outer -> #66E0FF inner -> #FFFFFF core."""
        yy, xx = np.ogrid[:size, :size]
        c = size * 0.5
        r = np.sqrt((xx - c) ** 2 + (yy - c) ** 2) / (size * 0.5)
        outer = np.exp(-(r ** 2) * 5.0)[..., None] * np.array([[[255.0, 102.0, 0.0]]], dtype=np.float32)
        inner = np.exp(-(r ** 2) * 18.0)[..., None] * np.array([[[255.0, 224.0, 102.0]]], dtype=np.float32)
        core = np.exp(-(r ** 2) * 75.0)[..., None] * np.array([[[255.0, 255.0, 255.0]]], dtype=np.float32)
        return np.clip(outer + inner + core, 0.0, 255.0).astype(np.float32)

    @staticmethod
    def _make_rasengan_sphere(size: int) -> tuple[np.ndarray, np.ndarray]:
        """Circular containment mask + cyan-white Fresnel rim for 3D Rasengan sphere."""
        yy, xx = np.ogrid[:size, :size]
        c = size * 0.5
        r = np.sqrt((xx - c) ** 2 + (yy - c) ** 2) / (size * 0.46)
        sphere_mask = np.clip((1.0 - r) * 10.0, 0.0, 1.0).astype(np.float32)[..., None]
        rim = (np.exp(-((r - 0.92) ** 2) / 0.008) * (r <= 1.02)).astype(np.float32)[..., None]
        fresnel = rim * np.array([[[255.0, 240.0, 165.0]]], dtype=np.float32)
        return sphere_mask, fresnel

    @staticmethod
    def _make_obito_mangekyo(size: int) -> np.ndarray:
        """Procedural Obito Mangekyo Sharingan (#C8102E crimson iris + 3 curved blades)."""
        img = np.zeros((size, size, 4), dtype=np.uint8)
        c = size // 2
        r_iris = int(size * 0.44)
        # Crimson iris (#C8102E -> BGR (46, 16, 200)) + dark limbal ring
        cv2.circle(img, (c, c), r_iris, (46, 16, 200, 245), -1, cv2.LINE_AA)
        cv2.circle(img, (c, c), r_iris, (15, 10, 45, 255), 2, cv2.LINE_AA)
        # 3 curved black pinwheel blades
        for k in range(3):
            base_ang = k * 120.0
            cv2.ellipse(
                img,
                (c, c),
                (int(r_iris * 0.82), int(r_iris * 0.36)),
                base_ang + 25.0,
                0.0,
                165.0,
                (12, 10, 18, 255),
                -1,
                cv2.LINE_AA,
            )
        # Central black pupil + subtle crimson inner ring
        cv2.circle(img, (c, c), max(3, int(r_iris * 0.28)), (10, 10, 14, 255), -1, cv2.LINE_AA)
        cv2.circle(img, (c, c), max(5, int(r_iris * 0.42)), (46, 16, 200, 240), 1, cv2.LINE_AA)
        return _to_float_sprite(img)

    def _load_assets(self, assets_dir: Path) -> None:
        for p in sorted(assets_dir.glob("smoke*.png")):
            img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
            if img is not None and img.ndim == 3 and img.shape[2] == 4:
                self.smoke_sprites.append(
                    _to_float_sprite(_resize_max_dim(img, SMOKE_SPRITE_MAX_DIM))
                )
        smoke_angles = [i * 45.0 for i in range(8)]
        self.smoke_bank = _build_angle_bank(self.smoke_sprites, smoke_angles)

        for p in sorted(assets_dir.glob("spark*.png")):
            img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
            if img is not None and img.ndim == 3 and img.shape[2] == 4:
                self.spark_sprites.append(
                    _to_float_sprite(_resize_max_dim(img, FX_SPRITE_MAX_DIM))
                )
        spark_angles = [i * 45.0 for i in range(8)]
        self.spark_bank = _build_angle_bank(self.spark_sprites, spark_angles)

        for p in sorted(assets_dir.glob("twirl*.png")):
            img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
            if img is not None and img.ndim == 3 and img.shape[2] == 4:
                self.twirl_sprites.append(
                    _to_float_sprite(_resize_max_dim(img, FX_SPRITE_MAX_DIM))
                )
        twirl_angles = [i * 30.0 for i in range(12)]
        self.twirl_bank = _build_angle_bank(self.twirl_sprites, twirl_angles)

        raw_crows_right: list[np.ndarray] = []
        crow0_path = assets_dir / "crow_0.png"
        if crow0_path.exists():
            c0 = cv2.imread(str(crow0_path), cv2.IMREAD_UNCHANGED)
            if c0 is not None and c0.ndim == 3 and c0.shape[2] == 4:
                raw_crows_right.append(cv2.flip(_crop_to_alpha(c0), 1))

        crow1_path = assets_dir / "crow_1.png"
        if crow1_path.exists():
            c1 = cv2.imread(str(crow1_path), cv2.IMREAD_UNCHANGED)
            if c1 is not None and c1.ndim == 3 and c1.shape[2] == 4:
                alpha_bin = (c1[:, :, 3] > 10).astype(np.uint8)
                num, labels, stats, _ = cv2.connectedComponentsWithStats(alpha_bin)
                for idx in range(1, num):
                    x, y, w, h, area = stats[idx]
                    if area < 1000:
                        continue
                    sub = c1[y : y + h, x : x + w].copy()
                    sub_mask = labels[y : y + h, x : x + w] == idx
                    sub[~sub_mask] = 0
                    if x > 700 and y < 200:
                        sub = cv2.flip(sub, 1)
                    raw_crows_right.append(_crop_to_alpha(sub))

        crow2_path = assets_dir / "crow_2.png"
        if crow2_path.exists():
            c2 = cv2.imread(str(crow2_path), cv2.IMREAD_UNCHANGED)
            if c2 is not None and c2.ndim == 3 and c2.shape[2] == 4:
                raw_crows_right.append(_crop_to_alpha(c2))

        crow_tilts = [-30.0, -20.0, -10.0, 0.0, 10.0, 20.0, 30.0]
        for crow_img in raw_crows_right:
            scaled = _resize_max_dim(crow_img, CROW_SPRITE_MAX_DIM)
            r_f32 = _to_float_sprite(scaled)
            l_f32 = _to_float_sprite(cv2.flip(scaled, 1))
            self.crow_sprites_right.append(r_f32)
            self.crow_sprites_left.append(l_f32)
        self.crow_bank_right = _build_angle_bank(self.crow_sprites_right, crow_tilts)
        self.crow_bank_left = _build_angle_bank(self.crow_sprites_left, crow_tilts)

        log_path = assets_dir / "log.png"
        if log_path.exists():
            img = cv2.imread(str(log_path), cv2.IMREAD_UNCHANGED)
            if img is not None and img.ndim == 3 and img.shape[2] == 4:
                cropped = _crop_to_alpha(img, pad=4)
                self.log_sprite = _to_float_sprite(
                    _resize_max_dim(cropped, LOG_SPRITE_MAX_WIDTH)
                )
                self._log_bank = [
                    _rotate_sprite_f32(self.log_sprite, ang) for ang in self._log_angles
                ]

    def set_mode(self, mode: str) -> None:
        if mode in VALID_MODES:
            if mode != self.mode:
                self.sustained_active = False
            self.mode = mode

    def capture_background(self, frame: np.ndarray) -> None:
        blurred = cv2.GaussianBlur(frame.copy(), (5, 5), 0)
        self.background_plate = blurred
        self._bg_ema = blurred.astype(np.float32)

    def _update_background_ema(
        self, frame: np.ndarray, segmentation_mask: np.ndarray | None
    ) -> None:
        if self.vanished or self._bg_ema is None or segmentation_mask is None:
            return
        bg_only = (segmentation_mask < BG_MASK_EXCLUDE_THRESHOLD).astype(np.uint8)
        bg_safe = cv2.erode(bg_only, self._ema_erode_kernel, iterations=1)
        cv2.accumulateWeighted(frame, self._bg_ema, BG_EMA_ALPHA, mask=bg_safe)

    def _get_matched_background(
        self, frame_f32: np.ndarray, segmentation_mask: np.ndarray | None
    ) -> np.ndarray:
        """Matches _bg_ema brightness/color to the current frame using unmasked background pixels."""
        assert self._bg_ema is not None
        if segmentation_mask is None:
            return self._bg_ema

        sub_f = frame_f32[::4, ::4]
        sub_bg = self._bg_ema[::4, ::4]
        # Only use pixels clearly outside the person + safety margin
        sub_m = segmentation_mask[::4, ::4] < 0.05
        if int(np.count_nonzero(sub_m)) < 120:
            return self._bg_ema

        live_mean = sub_f[sub_m].mean(axis=0)
        bg_mean = np.maximum(1.0, sub_bg[sub_m].mean(axis=0))
        gain = np.clip(live_mean / bg_mean, 0.85, 1.20).reshape(1, 1, 3)
        return np.clip(self._bg_ema * gain, 0.0, 255.0)

    def _sample_room_tint(self) -> None:
        if self._bg_ema is None:
            return
        mean_bgr = self._bg_ema[::8, ::8].mean(axis=(0, 1))
        avg = max(1.0, float(mean_bgr.mean()))
        norm = np.clip(mean_bgr / avg, 0.78, 1.22).reshape(1, 1, 3).astype(np.float32)
        self._room_tint = 0.75 + 0.25 * norm

    def _update_eye_pos(self, eye_center: tuple[int, int] | None) -> tuple[int, int]:
        if eye_center is not None:
            ex, ey = float(eye_center[0]), float(eye_center[1])
            if self._eye_pos is None:
                self._eye_pos = (ex, ey)
            else:
                self._eye_pos = (
                    0.65 * ex + 0.35 * self._eye_pos[0],
                    0.65 * ey + 0.35 * self._eye_pos[1],
                )
            return (int(round(self._eye_pos[0])), int(round(self._eye_pos[1])))

        if self._eye_pos is not None:
            return (int(round(self._eye_pos[0])), int(round(self._eye_pos[1])))

        bx, by, bw, bh = self._person_bbox
        return (bx + int(bw * 0.54), by + int(bh * 0.16))
    def _update_person_bbox(self, segmentation_mask: np.ndarray | None) -> None:
        if segmentation_mask is None:
            return
        sub = segmentation_mask[::2, ::2]
        ys, xs = np.where(sub > self.threshold)
        if len(xs) < 50:
            return
        x0, x1 = int(xs.min()) * 2, int(xs.max()) * 2
        y0, y1 = int(ys.min()) * 2, int(ys.max()) * 2
        self._person_bbox = (x0, y0, max(40, x1 - x0), max(60, y1 - y0))

    def _get_vignette_mask(self, h: int, w: int) -> np.ndarray:
        key = (h, w)
        if key not in self._vignette_cache:
            yy, xx = np.ogrid[:h, :w]
            cx, cy = w * 0.5, h * 0.5
            nx = (xx - cx) / max(1.0, cx)
            ny = (yy - cy) / max(1.0, cy)
            dist = np.sqrt(nx * nx + ny * ny)
            vig = np.clip((dist - 0.35) / 0.85, 0.0, 1.0).astype(np.float32)
            self._vignette_cache[key] = vig[..., None]
        return self._vignette_cache[key]

    def _get_half_polar_grid(self, hh: int, hw: int) -> tuple[np.ndarray, np.ndarray]:
        key = (hh, hw)
        if key not in self._polar_cache:
            yy, xx = np.mgrid[:hh, :hw].astype(np.float32)
            self._polar_cache[key] = (xx, yy)
        return self._polar_cache[key]

    def trigger(self, origin: tuple[int, int], now: float | None = None) -> bool:
        if now is None:
            now = time.monotonic()

        if self.mode in SUSTAINED_MODES:
            self.sustained_active = not self.sustained_active
            if self.sustained_active:
                self._sustained_start = now
                self._effect_start = now
                self._effect_origin = origin
            return True

        if self.background_plate is None:
            return False

        self.vanished = not self.vanished
        self._last_action_vanish = self.vanished
        self._effect_start = now
        self._sample_room_tint()

        bx, by, bw, bh = self._person_bbox
        if self.mode == "kamui":
            self._effect_origin = self._update_eye_pos(None)
        else:
            torso_x = bx + bw // 2
            torso_y = by + int(bh * 0.45)
            ox = int(0.45 * origin[0] + 0.55 * torso_x)
            oy = int(0.45 * origin[1] + 0.55 * torso_y)
            self._effect_origin = (ox, oy)

        if self.mode == "naruto":
            self._puffs = []
            num_puffs = 10
            for i in range(num_puffs):
                is_core = i < 4
                angle = (2.0 * math.pi * i / max(1, num_puffs - 4)) + float(
                    self._rng.uniform(-0.35, 0.35)
                )
                dist = (
                    float(self._rng.uniform(4.0, 35.0))
                    if is_core
                    else float(self._rng.uniform(35.0, 110.0))
                )
                self._puffs.append(
                    {
                        "dx": math.cos(angle) * dist,
                        "dy": math.sin(angle) * dist,
                        "buoyancy": float(self._rng.uniform(-42.0, -14.0)),
                        "scale": float(self._rng.uniform(1.15, 1.75))
                        if is_core
                        else float(self._rng.uniform(0.90, 1.50)),
                        "angle_idx": int(self._rng.integers(0, 8)),
                        "spin_steps": int(self._rng.choice([-2, -1, 1, 2])),
                        "delay": 0.0 if is_core else float(self._rng.uniform(0.02, 0.08)),
                        "sprite_idx": i,
                    }
                )

            self._sparks = [
                {
                    "scale": float(self._rng.uniform(0.85, 1.25)),
                    "idx": i,
                }
                for i in range(2)
            ]

        elif self.mode == "itachi":
            self._crows = []
            num_crows = 18
            spawn_pts: list[tuple[int, int]] = []
            if self._last_mask is not None:
                ys, xs = np.where(self._last_mask[::2, ::2] > self.threshold)
                if len(xs) > 20:
                    chosen = self._rng.choice(len(xs), size=num_crows, replace=True)
                    spawn_pts = [(int(xs[k]) * 2, int(ys[k]) * 2) for k in chosen]

            for i in range(num_crows):
                sx, sy = spawn_pts[i] if spawn_pts else (ox, oy)
                depth = float(self._rng.uniform(0.0, 1.0))
                out_angle = math.atan2(sy - oy, sx - ox) + float(self._rng.uniform(-0.6, 0.6))
                speed = (120.0 + 260.0 * depth) * float(self._rng.uniform(0.85, 1.20))
                self._crows.append(
                    {
                        "x": float(sx),
                        "y": float(sy),
                        "prev_x": float(sx),
                        "prev_y": float(sy),
                        "vx": math.cos(out_angle) * speed,
                        "vy": math.sin(out_angle) * speed - (40.0 + 45.0 * depth),
                        "depth": depth,
                        "scale": 0.45 + 0.78 * depth,
                        "phase": float(self._rng.uniform(0.0, math.pi * 2.0)),
                        "freq": float(self._rng.uniform(5.0, 9.5)),
                        "turb": float(self._rng.uniform(35.0, 85.0)),
                    }
                )
            self._crows.sort(key=lambda c: c["depth"])

        return True

    def reset(self) -> None:
        self.vanished = False
        self.sustained_active = False
        self._crows = []
        self._prev_alpha = None

    def _clean_mask(
        self, segmentation_mask: np.ndarray, dilate_for_erase: bool = True
    ) -> np.ndarray:
        fh, fw = segmentation_mask.shape[:2]
        half = cv2.resize(
            segmentation_mask, (fw // 2, fh // 2), interpolation=cv2.INTER_LINEAR
        )
        cut = min(self.threshold, 0.25) if dilate_for_erase else self.threshold
        binary = (half > cut).astype(np.uint8) * 255
        closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, self._morph_close_kernel)
        opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, self._morph_open_kernel)
        if dilate_for_erase:
            opened = cv2.dilate(opened, self._erase_dilate_kernel, iterations=2)

        f = opened.astype(np.float32) * (1.0 / 255.0)
        soft = cv2.GaussianBlur(f, (15, 15), 0)
        solid = np.clip(soft * 1.5, 0.0, 1.0)
        full = cv2.resize(solid, (fw, fh), interpolation=cv2.INTER_LINEAR)[..., None]

        if self._prev_alpha is not None and self._prev_alpha.shape == full.shape:
            # Smoothly track mask without letting stale silhouette edges linger as a dark block
            alpha_rate = max(MASK_TEMPORAL_ALPHA, 0.55) if self.vanished else MASK_TEMPORAL_ALPHA
            full = alpha_rate * full + (1.0 - alpha_rate) * self._prev_alpha
        self._prev_alpha = full
        return full

    def _render_preburst(self, dst_f32: np.ndarray, progress: float) -> None:
        if progress > 0.14:
            return
        t = progress / 0.14
        ox, oy = self._effect_origin

        ring_radius = int(16 + 135 * _ease_out_cubic(t))
        ring_alpha = max(0.0, 1.0 - t) * 0.75
        if ring_alpha > 0.02:
            pad = ring_radius + 10
            fh, fw = dst_f32.shape[:2]
            rx1, ry1 = max(0, ox - pad), max(0, oy - pad)
            rx2, ry2 = min(fw, ox + pad), min(fh, oy + pad)
            if rx2 > rx1 and ry2 > ry1:
                roi_u8 = np.clip(dst_f32[ry1:ry2, rx1:rx2], 0, 255).astype(np.uint8)
                cv2.circle(
                    roi_u8, (ox - rx1, oy - ry1), ring_radius, (255, 245, 220), 3, cv2.LINE_AA
                )
                dst_f32[ry1:ry2, rx1:rx2] += (
                    roi_u8.astype(np.float32) - dst_f32[ry1:ry2, rx1:rx2]
                ) * ring_alpha

        flash = math.sin(min(1.0, t) * math.pi) * 0.25
        if flash > 0.01:
            dst_f32 += 255.0 * flash

        if self.twirl_bank:
            for sp_info in self._sparks:
                bank = self.twirl_bank[sp_info["idx"] % len(self.twirl_bank)]
                ang_idx = int((t * 8.0) % len(bank))
                _overlay_sprite_fast(
                    dst_f32,
                    bank[ang_idx],
                    ox,
                    oy,
                    scale=sp_info["scale"] * (0.4 + 0.8 * t),
                    opacity=0.65 * (1.0 - t),
                )

    def _render_smoke(self, dst_f32: np.ndarray, progress: float) -> None:
        if progress < 0.03 or progress > 0.82 or not self.smoke_bank:
            return
        local_p = (progress - 0.03) / 0.79
        fh, fw = dst_f32.shape[:2]
        hh, hw = fh // 2, fw // 2

        if self._smoke_buf is None or self._smoke_buf.shape[:2] != (hh, hw):
            self._smoke_buf = np.zeros((hh, hw, 4), dtype=np.float32)
        else:
            self._smoke_buf.fill(0.0)

        ox_h, oy_h = self._effect_origin[0] // 2, self._effect_origin[1] // 2
        buf_bgr = self._smoke_buf[:, :, :3]
        buf_a = self._smoke_buf[:, :, 3:4]

        for puff in self._puffs:
            p_t = max(0.0, min(1.0, (local_p - puff["delay"]) / max(0.2, 1.0 - puff["delay"])))
            if p_t <= 0.0:
                continue
            eased = _ease_out_quart(p_t)
            fade = (1.0 - p_t) ** 1.35
            px = int(ox_h + (puff["dx"] * 0.5) * (0.18 + 0.95 * eased))
            py = int(oy_h + (puff["dy"] * 0.5) * (0.18 + 0.95 * eased) + (puff["buoyancy"] * 0.5) * p_t)
            sc = puff["scale"] * 0.5 * (0.55 + 0.75 * eased)

            bank = self.smoke_bank[puff["sprite_idx"] % len(self.smoke_bank)]
            ang_idx = (puff["angle_idx"] + int(round(p_t * puff["spin_steps"]))) % len(bank)
            sp = bank[ang_idx]

            sh, sw = sp.shape[:2]
            nw, nh = max(4, int(sw * sc)), max(4, int(sh * sc))
            resized = cv2.resize(sp, (nw, nh), interpolation=cv2.INTER_LINEAR)
            x1, y1 = px - nw // 2, py - nh // 2
            x2, y2 = x1 + nw, y1 + nh
            if x2 <= 0 or y2 <= 0 or x1 >= hw or y1 >= hh:
                continue
            cx1, cy1 = max(0, x1), max(0, y1)
            cx2, cy2 = min(hw, x2), min(hh, y2)
            patch = resized[cy1 - y1 : cy2 - y1, cx1 - x1 : cx2 - x1]

            pa = patch[:, :, 3:4] * (0.90 * fade)
            fg = patch[:, :, :3] * self._room_tint
            buf_bgr[cy1:cy2, cx1:cx2] += (fg - buf_bgr[cy1:cy2, cx1:cx2]) * pa
            buf_a[cy1:cy2, cx1:cx2] = buf_a[cy1:cy2, cx1:cx2] + pa * (1.0 - buf_a[cy1:cy2, cx1:cx2])

        full_smoke = cv2.resize(self._smoke_buf, (fw, fh), interpolation=cv2.INTER_LINEAR)
        sa = full_smoke[:, :, 3:4]
        dst_f32 += (full_smoke[:, :, :3] - dst_f32) * sa

    def _render_log(self, dst_f32: np.ndarray, progress: float) -> None:
        if progress < 0.10 or progress > 0.96:
            return

        bx, by, bw, bh = self._person_bbox
        target_w = float(np.clip(bw * 0.68, 130.0, 340.0))
        base_w = float(self.log_sprite.shape[1]) if self.log_sprite is not None else 220.0
        log_scale = target_w / max(1.0, base_w)

        lx = bx + bw // 2
        ground_y = min(dst_f32.shape[0] - 48, by + int(bh * 0.72))

        if progress < 0.48:
            st = (progress - 0.10) / 0.38
            bounce = abs(math.cos(st * math.pi * 2.2)) * math.exp(-4.2 * st)
            drop_y = -68.0 * bounce
            tilt_idx = 0 if bounce > 0.35 else 1
        else:
            drop_y = 0.0
            tilt_idx = 2

        ly = int(ground_y + drop_y)
        if progress < 0.16:
            fade = (progress - 0.10) / 0.06
        elif progress > 0.80:
            fade = max(0.0, 1.0 - (progress - 0.80) / 0.16)
        else:
            fade = 1.0

        shadow_w = max(24, int(target_w * 0.42))
        shadow_h = max(6, int(shadow_w * 0.22))
        shadow_opacity = 0.42 * fade * max(0.35, 1.0 - abs(drop_y) / 90.0)
        if shadow_opacity > 0.02:
            pad = 18
            fh, fw = dst_f32.shape[:2]
            rx1, ry1 = max(0, lx - shadow_w - pad), max(0, ground_y + 22 - shadow_h - pad)
            rx2, ry2 = min(fw, lx + shadow_w + pad), min(fh, ground_y + 22 + shadow_h + pad)
            if rx2 > rx1 and ry2 > ry1:
                roi_sh = np.zeros((ry2 - ry1, rx2 - rx1), dtype=np.float32)
                cv2.ellipse(
                    roi_sh,
                    (lx - rx1, ground_y + 22 - ry1),
                    (shadow_w, shadow_h),
                    0,
                    0,
                    360,
                    1.0,
                    -1,
                )
                roi_sh = cv2.GaussianBlur(roi_sh, (21, 21), 0)[..., None]
                dst_f32[ry1:ry2, rx1:rx2] *= 1.0 - roi_sh * shadow_opacity

        if self._log_bank:
            _overlay_sprite_fast(
                dst_f32,
                self._log_bank[tilt_idx],
                lx,
                ly,
                scale=log_scale,
                opacity=0.97 * fade,
                tint_bgr=self._room_tint,
            )

    def _render_genjutsu_vignette(self, dst_f32: np.ndarray, progress: float) -> None:
        if progress > 0.48:
            return
        pulse = math.sin((progress / 0.48) * math.pi)
        if pulse <= 0.02:
            return
        vig = self._get_vignette_mask(dst_f32.shape[0], dst_f32.shape[1])
        dst_f32 *= 1.0 - vig * (0.55 * pulse)
        dst_f32[:, :, 2] += vig[:, :, 0] * (85.0 * pulse)

    def _render_crows(self, dst_f32: np.ndarray, elapsed: float, progress: float) -> None:
        dt = 1.0 / 30.0
        fade = max(0.0, 1.0 - (progress ** 1.7))

        for crow in self._crows:
            crow["prev_x"] = crow["x"]
            crow["prev_y"] = crow["y"]

            speed = math.hypot(crow["vx"], crow["vy"])
            px_dir, py_dir = (-crow["vy"] / speed, crow["vx"] / speed) if speed > 1e-3 else (0.0, 1.0)
            turb = math.sin(elapsed * crow["freq"] + crow["phase"]) * crow["turb"]
            vx_eff = crow["vx"] + px_dir * turb
            vy_eff = crow["vy"] + py_dir * turb

            crow["x"] += vx_eff * dt
            crow["y"] += vy_eff * dt
            crow["vy"] += 75.0 * dt

            cx, cy = int(crow["x"]), int(crow["y"])
            sc = crow["scale"]
            depth = crow["depth"]

            if self.crow_bank_right:
                flap_idx = int((elapsed * 13.0 + crow["phase"]) % len(self.crow_bank_right))
                facing_right = vx_eff >= 0.0
                tilt = math.degrees(math.atan2(vy_eff, max(20.0, abs(vx_eff)))) * 0.45
                angle_deg = -tilt if facing_right else tilt
                tilt_idx = int(np.clip(round((angle_deg + 30.0) / 10.0), 0, 6))
                bank = self.crow_bank_right if facing_right else self.crow_bank_left
                sp = bank[flap_idx][tilt_idx]
                op = (0.72 + 0.28 * depth) * fade

                # Lightweight 1-frame ghost trail on foreground crows instead of filter2D
                if depth > 0.65:
                    _overlay_sprite_fast(
                        dst_f32,
                        sp,
                        int(crow["prev_x"]),
                        int(crow["prev_y"]),
                        scale=sc,
                        opacity=op * 0.26,
                    )
                _overlay_sprite_fast(dst_f32, sp, cx, cy, scale=sc, opacity=op)

    def _add_radial_glow(
        self, dst_f32: np.ndarray, glow_patch: np.ndarray, cx: int, cy: int, intensity: float
    ) -> None:
        gh, gw = glow_patch.shape[:2]
        x1, y1 = cx - gw // 2, cy - gh // 2
        x2, y2 = x1 + gw, y1 + gh
        fh, fw = dst_f32.shape[:2]
        if x2 <= 0 or y2 <= 0 or x1 >= fw or y1 >= fh:
            return
        cx1, cy1 = max(0, x1), max(0, y1)
        cx2, cy2 = min(fw, x2), min(fh, y2)
        patch = glow_patch[cy1 - y1 : cy2 - y1, cx1 - x1 : cx2 - x1]
        dst_f32[cy1:cy2, cx1:cx2] += patch * intensity

    def _render_chidori(
        self, dst_f32: np.ndarray, palm_center: tuple[int, int], now: float
    ) -> None:
        cx, cy = palm_center
        elapsed = max(0.0, now - self._sustained_start)

        # Initial activation micro-shake & flash (first 0.16s)
        if elapsed < 0.16:
            t = elapsed / 0.16
            shake = int((1.0 - t) * 4.0)
            if shake > 0:
                dx = int(self._rng.integers(-shake, shake + 1))
                dy = int(self._rng.integers(-shake, shake + 1))
                M = np.float32([[1, 0, dx], [0, 1, dy]])
                dst_f32[:] = cv2.warpAffine(
                    dst_f32, M, (dst_f32.shape[1], dst_f32.shape[0]), borderMode=cv2.BORDER_REFLECT_101
                )
            dst_f32 += 48.0 * (1.0 - t)

        # High-contrast cool anime lighting grade (~15% blue-shifted darken)
        dst_f32 *= np.array([[[0.94, 0.86, 0.78]]], dtype=np.float32)

        # Blinding white-hot core + electric blue corona
        pulse = 0.86 + 0.14 * math.sin(elapsed * 32.0)
        self._add_radial_glow(dst_f32, self._chidori_glow, cx, cy, 0.78 * pulse)

        # 3-level jagged forked lightning bolts in 280x280 ROI
        roi_half = 140
        fh, fw = dst_f32.shape[:2]
        rx1, ry1 = max(0, cx - roi_half), max(0, cy - roi_half)
        rx2, ry2 = min(fw, cx + roi_half), min(fh, cy + roi_half)
        if rx2 > rx1 and ry2 > ry1:
            rw, rh = rx2 - rx1, ry2 - ry1
            glow_u8 = np.zeros((rh, rw, 3), dtype=np.uint8)
            crisp_u8 = np.zeros((rh, rw, 3), dtype=np.uint8)
            lx, ly = cx - rx1, cy - ry1

            for _ in range(7):
                ang = float(self._rng.uniform(0.0, 2.0 * math.pi))
                pts = [(lx, ly)]
                cur_x, cur_y = float(lx), float(ly)
                for step in range(5):
                    r_step = float(self._rng.uniform(18.0, 30.0))
                    ang += float(self._rng.uniform(-0.72, 0.72))
                    cur_x += math.cos(ang) * r_step
                    cur_y += math.sin(ang) * r_step
                    pts.append((int(cur_x), int(cur_y)))
                    # Secondary forked sub-branch mid-bolt
                    if step == 2 and self._rng.random() < 0.70:
                        b_ang = ang + float(self._rng.choice([-1.0, 1.0])) * float(self._rng.uniform(0.45, 0.85))
                        bx, by = cur_x, cur_y
                        b_pts = [(int(bx), int(by))]
                        for _b in range(2):
                            br = float(self._rng.uniform(14.0, 24.0))
                            b_ang += float(self._rng.uniform(-0.5, 0.5))
                            bx += math.cos(b_ang) * br
                            by += math.sin(b_ang) * br
                            b_pts.append((int(bx), int(by)))
                        b_arr = np.array(b_pts, dtype=np.int32)
                        cv2.polylines(glow_u8, [b_arr], False, (255, 102, 0), 4, cv2.LINE_AA)
                        cv2.polylines(crisp_u8, [b_arr], False, (255, 224, 102), 2, cv2.LINE_AA)
                        cv2.polylines(crisp_u8, [b_arr], False, (255, 255, 255), 1, cv2.LINE_AA)

                arr = np.array(pts, dtype=np.int32)
                cv2.polylines(glow_u8, [arr], False, (255, 95, 0), 6, cv2.LINE_AA)
                cv2.polylines(crisp_u8, [arr], False, (255, 224, 102), 3, cv2.LINE_AA)
                cv2.polylines(crisp_u8, [arr], False, (255, 255, 255), 1, cv2.LINE_AA)

            cv2.circle(crisp_u8, (lx, ly), int(10 * pulse), (255, 255, 255), -1, cv2.LINE_AA)
            blurred_glow = cv2.GaussianBlur(glow_u8.astype(np.float32), (11, 11), 0)
            dst_f32[ry1:ry2, rx1:rx2] += blurred_glow * 0.90 + crisp_u8.astype(np.float32)

        # Multi-layered additive spark_01..07 bursts
        if self.spark_bank:
            for k in range(3):
                sp_idx = (int(elapsed * 24.0) + k * 2) % len(self.spark_bank)
                ang_idx = int((elapsed * 18.0 + k * 3) % len(self.spark_bank[sp_idx]))
                jx = cx + int(self._rng.integers(-20, 21))
                jy = cy + int(self._rng.integers(-20, 21))
                _overlay_sprite_fast(
                    dst_f32,
                    self.spark_bank[sp_idx][ang_idx],
                    jx,
                    jy,
                    scale=0.85 + 0.35 * abs(math.sin(elapsed * 20.0 + k)),
                    opacity=0.82,
                    additive=True,
                )

    def _render_rasengan(
        self, dst_f32: np.ndarray, palm_center: tuple[int, int], now: float
    ) -> None:
        cx_raw, cy_raw = palm_center
        elapsed = max(0.0, now - self._sustained_start)
        charge_t = _ease_out_cubic(min(1.0, elapsed / 0.35))

        # Offset slightly above open palm so sphere sits ON the cupped palm
        cx = cx_raw
        cy = cy_raw - int(22 * charge_t)

        # Soft cyan bounce light onto palm/fingers below
        self._add_radial_glow(dst_f32, self._rasengan_glow, cx_raw, cy_raw, 0.55 * charge_t)

        # 3D Spherical Chakra Containment inside 180x180 local buffer
        self._ras_buf.fill(0.0)
        if self.twirl_bank:
            n_twirls = len(self.twirl_bank)
            for layer in range(3):
                bank = self.twirl_bank[layer % n_twirls]
                direction = 1 if layer % 2 == 0 else -1
                speed_mult = (22.0 + 12.0 * layer) * (0.4 + 0.6 * charge_t)
                ang_idx = int((elapsed * speed_mult * direction) % len(bank))
                sc = (0.72 + 0.14 * layer) * (0.35 + 0.65 * charge_t)
                _overlay_sprite_fast(
                    self._ras_buf,
                    bank[ang_idx],
                    90,
                    90,
                    scale=sc,
                    opacity=0.80 * charge_t,
                    additive=True,
                    tint_bgr=np.array([[[1.0, 0.82, 0.20]]], dtype=np.float32),
                )

        # Clip swirling streams to crisp sphere mask + add Fresnel rim
        self._ras_buf *= self._ras_sphere_mask
        self._ras_buf += self._ras_fresnel * charge_t

        # Scale & composite sphere onto dst_f32 (140-185px active diameter at full charge)
        sphere_dim = max(32, int(176 * (0.35 + 0.65 * charge_t)))
        sphere_patch = cv2.resize(self._ras_buf, (sphere_dim, sphere_dim), interpolation=cv2.INTER_LINEAR)
        x1, y1 = cx - sphere_dim // 2, cy - sphere_dim // 2
        x2, y2 = x1 + sphere_dim, y1 + sphere_dim
        fh, fw = dst_f32.shape[:2]
        if x2 > 0 and y2 > 0 and x1 < fw and y1 < fh:
            cx1, cy1 = max(0, x1), max(0, y1)
            cx2, cy2 = min(fw, x2), min(fh, y2)
            dst_f32[cy1:cy2, cx1:cx2] += sphere_patch[cy1 - y1 : cy2 - y1, cx1 - x1 : cx2 - x1]

        # Bright inner core + 2 tilted elliptical wind/chakra rings outside sphere
        core_r = max(8, int(28 * charge_t))
        pad = max(105, sphere_dim // 2 + 24)
        rx1, ry1 = max(0, cx - pad), max(0, cy - pad)
        rx2, ry2 = min(fw, cx + pad), min(fh, cy + pad)
        if rx2 > rx1 and ry2 > ry1:
            core_u8 = np.zeros((ry2 - ry1, rx2 - rx1, 3), dtype=np.uint8)
            lx, ly = cx - rx1, cy - ry1
            cv2.circle(core_u8, (lx, ly), core_r, (255, 225, 110), 2, cv2.LINE_AA)
            cv2.circle(core_u8, (lx, ly), max(4, int(core_r * 0.60)), (255, 255, 232), -1, cv2.LINE_AA)
            for i in range(2):
                orb_r = int((sphere_dim * 0.54 + 8 * i))
                orb_ang = (elapsed * (310.0 + 110.0 * i) + i * 140.0) % 360.0
                cv2.ellipse(
                    core_u8,
                    (lx, ly),
                    (orb_r, max(10, int(orb_r * 0.42))),
                    30.0 + i * 70.0,
                    orb_ang,
                    orb_ang + 115.0,
                    (255, 240, 155),
                    2,
                    cv2.LINE_AA,
                )
            dst_f32[ry1:ry2, rx1:rx2] += cv2.GaussianBlur(core_u8.astype(np.float32), (9, 9), 0) * 0.90

    def _render_kamui(
        self,
        dst_f32: np.ndarray,
        bg_matched: np.ndarray,
        alpha: np.ndarray,
        progress: float,
    ) -> None:
        fh, fw = dst_f32.shape[:2]
        hh, hw = fh // 2, fw // 2
        xx, yy = self._get_half_polar_grid(hh, hw)

        ox_h = self._effect_origin[0] * 0.5
        oy_h = self._effect_origin[1] * 0.5
        dx = xx - ox_h
        dy = yy - oy_h
        r = np.sqrt(dx * dx + dy * dy) + 1e-4

        warp_t = progress if self._last_action_vanish else (1.0 - progress)
        max_rad = float(max(hh, hw)) * 0.85
        falloff = np.exp(-r / (max_rad * 0.42))

        # Concentric space-time shear ripple rings radiating from the eye
        ripple = np.sin(r * 0.24 - warp_t * 14.0) * np.exp(-r / (max_rad * 0.52))
        swirl_angle = (warp_t * 5.8) * falloff + ripple * (0.45 * math.sin(warp_t * math.pi))
        pull_scale = 1.0 + (warp_t * 2.15) * falloff + ripple * (0.14 * warp_t)

        cos_a = np.cos(swirl_angle)
        sin_a = np.sin(swirl_angle)
        map_x_h = ox_h + (dx * cos_a - dy * sin_a) * pull_scale
        map_y_h = oy_h + (dx * sin_a + dy * cos_a) * pull_scale

        # Run remap at half-res (320x240) on foreground-isolated cutout only; keep room bg clean
        dst_h = cv2.resize(dst_f32, (hw, hh), interpolation=cv2.INTER_AREA)
        alpha_h = cv2.resize(alpha, (hw, hh), interpolation=cv2.INTER_AREA)
        bg_h = cv2.resize(bg_matched, (hw, hh), interpolation=cv2.INTER_AREA)

        # Isolate user body before warping so room background never tears/ghosts
        fg_isolated_h = bg_h + (dst_h - bg_h) * alpha_h[..., None]
        warped_fg_h = cv2.remap(
            fg_isolated_h,
            map_x_h,
            map_y_h,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        warped_alpha_h = cv2.remap(
            alpha_h, map_x_h, map_y_h, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
        )
        if warped_alpha_h.ndim == 2:
            warped_alpha_h = warped_alpha_h[..., None]

        # Dark-rimmed concentric space-time shear bands on the warped silhouette only
        band_darken = 1.0 - np.clip(np.abs(ripple) * 0.50 * math.sin(warp_t * math.pi), 0.0, 0.40)[..., None]
        warped_fg_h *= band_darken

        # Fade body completely out (0.0) as it enters the eye singularity
        suction_fade = max(0.0, 1.0 - _ease_out_cubic(min(1.0, warp_t / 0.85)))
        fg_vis_h = warped_alpha_h * suction_fade
        comp_h = bg_h + (warped_fg_h - bg_h) * fg_vis_h
        dst_f32[:] = cv2.resize(comp_h, (fw, fh), interpolation=cv2.INTER_LINEAR)

        # Crimson-violet Mangekyo eye glow, Obito Sharingan iris overlay, & spinning twirl
        rim_strength = math.sin(warp_t * math.pi)
        if rim_strength > 0.02:
            vig = self._get_vignette_mask(fh, fw)
            dst_f32 *= 1.0 - vig * (0.45 * rim_strength)
            dst_f32[:, :, 0] += vig[:, :, 0] * (35.0 * rim_strength)
            dst_f32[:, :, 2] += vig[:, :, 0] * (55.0 * rim_strength)

            ex, ey = self._effect_origin
            self._add_radial_glow(dst_f32, self._kamui_glow, ex, ey, 0.65 * rim_strength)
            sh_rot = _rotate_sprite_f32(self._mangekyo_sprite, progress * 360.0)
            sh_scale = max(0.18, (self._eye_radius * 2.1) / 64.0)
            _overlay_sprite_fast(dst_f32, sh_rot, ex, ey, scale=sh_scale, opacity=0.92 * rim_strength)

        if self.twirl_bank:
            bank = self.twirl_bank[0]
            ang_idx = int((progress * 24.0) % len(bank))
            _overlay_sprite_fast(
                dst_f32,
                bank[ang_idx],
                self._effect_origin[0],
                self._effect_origin[1],
                scale=0.32 + 0.42 * math.sin(warp_t * math.pi),
                opacity=0.68 * math.sin(warp_t * math.pi),
                additive=True,
                tint_bgr=np.array([[[0.78, 0.22, 0.92]]], dtype=np.float32),
            )

    def apply(
        self,
        frame: np.ndarray,
        segmentation_mask: np.ndarray | None,
        now: float | None = None,
        palm_center: tuple[int, int] | None = None,
        eye_center: tuple[int, int] | None = None,
        eye_radius: int | None = None,
    ) -> np.ndarray:
        if now is None:
            now = time.monotonic()

        self._last_mask = segmentation_mask
        self._update_person_bbox(segmentation_mask)
        if eye_radius is not None and eye_radius > 2:
            self._eye_radius = int(np.clip(eye_radius, 5, 20))
        if self.mode == "kamui" and eye_center is not None:
            tracked_eye = self._update_eye_pos(eye_center)
            if not self.vanished:
                self._effect_origin = tracked_eye
        self._update_background_ema(frame, segmentation_mask)

        elapsed = now - self._effect_start
        in_effect = 0.0 <= elapsed <= self.effect_duration

        if self.mode in SUSTAINED_MODES:
            if not self.sustained_active:
                return frame.copy()
            output_f32 = frame.astype(np.float32)
            active_palm = palm_center if palm_center is not None else self._effect_origin
            if self.mode == "chidori":
                self._render_chidori(output_f32, active_palm, now)
            else:
                self._render_rasengan(output_f32, active_palm, now)
            return cv2.convertScaleAbs(output_f32)

        if not self.vanished and not in_effect:
            return frame.copy()

        progress = min(1.0, max(0.0, elapsed / self.effect_duration)) if in_effect else 1.0
        fh, fw = frame.shape[:2]
        output_f32 = frame.astype(np.float32)

        if self._bg_ema is not None and segmentation_mask is not None:
            bg_matched = self._get_matched_background(output_f32, segmentation_mask)
            alpha = self._clean_mask(segmentation_mask)

            if self.mode == "kamui" and in_effect:
                self._render_kamui(output_f32, bg_matched, alpha, progress)
            elif self.vanished:
                if self.mode == "naruto" and in_effect:
                    if progress < 0.06:
                        alpha = alpha * 0.0
                    elif progress < 0.14:
                        alpha = alpha * _ease_out_cubic((progress - 0.06) / 0.08)
                elif self.mode == "itachi" and in_effect:
                    dissolve = max(0.0, 1.0 - _ease_out_cubic(min(1.0, progress / 0.55)))
                    alpha = alpha * (1.0 - dissolve)

                output_f32 += (bg_matched - output_f32) * alpha
                grain = self._rng.normal(0.0, 1.2, size=(fh, fw, 1)).astype(np.float32)
                output_f32 += grain * alpha
                if self.mode == "naruto" and in_effect:
                    self._render_log(output_f32, progress)
            elif in_effect and not self._last_action_vanish:
                # Mirror cover/dissolve curve when reappearing (vanished: True -> False)
                if self.mode == "naruto":
                    if progress < 0.08:
                        reveal = 1.0
                    elif progress < 0.18:
                        reveal = 1.0 - _ease_out_cubic((progress - 0.08) / 0.10)
                    else:
                        reveal = 0.0
                    output_f32 += (bg_matched - output_f32) * (alpha * reveal)
                elif self.mode == "itachi":
                    reveal = max(0.0, 1.0 - _ease_out_cubic(min(1.0, progress / 0.45)))
                    output_f32 += (bg_matched - output_f32) * (alpha * reveal)

        if in_effect and self._bg_ema is not None:
            if self.mode == "naruto":
                self._render_preburst(output_f32, progress)
                self._render_smoke(output_f32, progress)
            elif self.mode == "itachi":
                self._render_genjutsu_vignette(output_f32, progress)
                self._render_crows(output_f32, elapsed, progress)

        return cv2.convertScaleAbs(output_f32)
