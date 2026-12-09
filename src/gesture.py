import math
import time
from typing import Any, Sequence

import cv2
import numpy as np

from config import (
    CHIDORI_MONKEY_HOLD_SECONDS,
    COMBO_STEP_HOLD_SECONDS,
    COMBO_TIMEOUT_SECONDS,
)


class HandSignDetector:
    """Scale-invariant shinobi hand-seal & multi-step combo detector."""

    def __init__(
        self,
        width: int,
        height: int,
        hold_seconds: float = 0.45,
        cooldown_seconds: float = 1.4,
        combo_timeout: float = COMBO_TIMEOUT_SECONDS,
        step_hold_seconds: float = COMBO_STEP_HOLD_SECONDS,
    ) -> None:
        self.width: int = width
        self.height: int = height
        self.hold_seconds: float = hold_seconds
        self.cooldown_seconds: float = cooldown_seconds
        self.combo_timeout: float = combo_timeout
        self.step_hold_seconds: float = step_hold_seconds

        self._hold_start: float | None = None
        self._last_trigger: float = 0.0
        self.charge_progress: float = 0.0
        self.is_charging: bool = False
        self.active_center: tuple[int, int] = (width // 2, height // 2)

        # Multi-step combo state for Chidori / Rasengan
        self.combo_step: int = 0
        self.combo_total: int = 3
        self._combo_start: float = 0.0
        self._step_hold_start: float | None = None

    def reset(self) -> None:
        self._hold_start = None
        self.charge_progress = 0.0
        self.is_charging = False
        self.combo_step = 0
        self._combo_start = 0.0
        self._step_hold_start = None

    @staticmethod
    def _dist(a: Any, b: Any) -> float:
        return math.hypot(float(a.x) - float(b.x), float(a.y) - float(b.y))

    @classmethod
    def _palm_size(cls, landmarks: Sequence[Any]) -> float:
        return cls._dist(landmarks[0], landmarks[9])

    @classmethod
    def _hand_center_px(
        cls, landmarks: Sequence[Any], width: int, height: int
    ) -> tuple[int, int]:
        cx = (float(landmarks[0].x) + float(landmarks[9].x)) * 0.5
        cy = (float(landmarks[0].y) + float(landmarks[9].y)) * 0.5
        return (
            int(np.clip(cx * width, 0, width - 1)),
            int(np.clip(cy * height, 0, height - 1)),
        )

    @staticmethod
    def _is_near_face(
        hand_center: tuple[int, int], person_bbox: tuple[int, int, int, int] | None
    ) -> bool:
        """Returns True if hand center sits inside the head/chin resting zone."""
        if person_bbox is None:
            return False
        bx, by, bw, bh = person_bbox
        if bw < 40 or bh < 60:
            return False
        hx, hy = hand_center
        face_x1 = bx + int(bw * 0.28)
        face_x2 = bx + int(bw * 0.72)
        face_y1 = by + int(bh * 0.05)
        face_y2 = by + int(bh * 0.30)
        return face_x1 <= hx <= face_x2 and face_y1 <= hy <= face_y2

    def get_primary_palm_center(
        self, hand_landmarks_list: Sequence[Sequence[Any]] | None
    ) -> tuple[int, int] | None:
        """Returns the pixel palm center (landmarks[9]/[0] midpoint) of the primary hand."""
        if not hand_landmarks_list:
            return None
        return self._hand_center_px(hand_landmarks_list[0], self.width, self.height)

    @classmethod
    def _is_one_hand_seal(cls, landmarks: Sequence[Any]) -> bool:
        """Detects an upright half-Ram / Tiger seal (index+middle together, ring+pinky curled)."""
        palm = cls._palm_size(landmarks)
        if palm < 0.03:
            return False

        wrist = landmarks[0]
        middle_mcp = landmarks[9]
        if float(middle_mcp.y) > float(wrist.y) - 0.35 * palm:
            return False

        idx_tip, idx_pip = landmarks[8], landmarks[6]
        mid_tip, mid_pip = landmarks[12], landmarks[10]
        ring_tip, ring_pip = landmarks[16], landmarks[14]
        pinky_tip, pinky_pip = landmarks[20], landmarks[18]

        idx_ext = (
            cls._dist(wrist, idx_tip) > 1.55 * palm
            and cls._dist(wrist, idx_tip) > cls._dist(wrist, idx_pip) * 1.18
        )
        mid_ext = (
            cls._dist(wrist, mid_tip) > 1.55 * palm
            and cls._dist(wrist, mid_tip) > cls._dist(wrist, mid_pip) * 1.18
        )
        if not (idx_ext and mid_ext):
            return False

        if cls._dist(idx_tip, mid_tip) > 0.48 * palm:
            return False

        ring_curled = (
            cls._dist(wrist, ring_tip) < 1.25 * palm
            and cls._dist(wrist, ring_tip) < cls._dist(wrist, ring_pip) * 1.05
        )
        pinky_curled = (
            cls._dist(wrist, pinky_tip) < 1.18 * palm
            and cls._dist(wrist, pinky_tip) < cls._dist(wrist, pinky_pip) * 1.05
        )
        return ring_curled and pinky_curled

    @classmethod
    def _is_two_hand_seal(
        cls, hand_a: Sequence[Any], hand_b: Sequence[Any]
    ) -> bool:
        """Detects two hands brought together in a shinobi seal posture."""
        palm_a = cls._palm_size(hand_a)
        palm_b = cls._palm_size(hand_b)
        avg_palm = 0.5 * (palm_a + palm_b)
        if avg_palm < 0.03:
            return False

        ax = 0.5 * (float(hand_a[0].x) + float(hand_a[9].x))
        ay = 0.5 * (float(hand_a[0].y) + float(hand_a[9].y))
        bx = 0.5 * (float(hand_b[0].x) + float(hand_b[9].x))
        by = 0.5 * (float(hand_b[0].y) + float(hand_b[9].y))
        center_dist = math.hypot(ax - bx, ay - by)
        if center_dist > 1.55 * avg_palm:
            return False

        upright_a = float(hand_a[9].y) < float(hand_a[0].y) - 0.20 * palm_a
        upright_b = float(hand_b[9].y) < float(hand_b[0].y) - 0.20 * palm_b
        if not (upright_a and upright_b):
            return False

        seal_a = cls._dist(hand_a[0], hand_a[8]) > 1.40 * palm_a
        seal_b = cls._dist(hand_b[0], hand_b[8]) > 1.40 * palm_b
        crossed_palms = center_dist < 1.05 * avg_palm
        return (seal_a and seal_b) or crossed_palms

    @classmethod
    def _palm_dir(cls, landmarks: Sequence[Any]) -> tuple[float, float]:
        dx = float(landmarks[9].x) - float(landmarks[0].x)
        dy = float(landmarks[9].y) - float(landmarks[0].y)
        mag = math.hypot(dx, dy)
        if mag < 1e-6:
            return (0.0, -1.0)
        return (dx / mag, dy / mag)

    @classmethod
    def _is_ox_sign(cls, hand_a: Sequence[Any], hand_b: Sequence[Any]) -> bool:
        """Step 1 (Ox): Two hands near center with fingers extended in interlocking alignment."""
        palm_a = cls._palm_size(hand_a)
        palm_b = cls._palm_size(hand_b)
        avg_palm = 0.5 * (palm_a + palm_b)
        if avg_palm < 0.03:
            return False

        ax = 0.5 * (float(hand_a[0].x) + float(hand_a[9].x))
        ay = 0.5 * (float(hand_a[0].y) + float(hand_a[9].y))
        bx = 0.5 * (float(hand_b[0].x) + float(hand_b[9].x))
        by = 0.5 * (float(hand_b[0].y) + float(hand_b[9].y))
        center_dist = math.hypot(ax - bx, ay - by)
        if not (0.55 * avg_palm <= center_dist <= 2.35 * avg_palm):
            return False

        ext_a = max(
            cls._dist(hand_a[0], hand_a[8]) / max(1e-4, palm_a),
            cls._dist(hand_a[0], hand_a[12]) / max(1e-4, palm_a),
        )
        ext_b = max(
            cls._dist(hand_b[0], hand_b[8]) / max(1e-4, palm_b),
            cls._dist(hand_b[0], hand_b[12]) / max(1e-4, palm_b),
        )
        return ext_a > 1.38 and ext_b > 1.38

    @classmethod
    def _is_rabbit_sign(cls, hand_a: Sequence[Any], hand_b: Sequence[Any]) -> bool:
        """Step 2 (Rabbit): Two hands close with angled/asymmetric posture distinct from Ox."""
        palm_a = cls._palm_size(hand_a)
        palm_b = cls._palm_size(hand_b)
        avg_palm = 0.5 * (palm_a + palm_b)
        if avg_palm < 0.03:
            return False

        ax = 0.5 * (float(hand_a[0].x) + float(hand_a[9].x))
        ay = 0.5 * (float(hand_a[0].y) + float(hand_a[9].y))
        bx = 0.5 * (float(hand_b[0].x) + float(hand_b[9].x))
        by = 0.5 * (float(hand_b[0].y) + float(hand_b[9].y))
        center_dist = math.hypot(ax - bx, ay - by)
        if center_dist > 2.05 * avg_palm:
            return False

        dir_a = cls._palm_dir(hand_a)
        dir_b = cls._palm_dir(hand_b)
        cos_ang = dir_a[0] * dir_b[0] + dir_a[1] * dir_b[1]

        ext_a = cls._dist(hand_a[0], hand_a[12]) / max(1e-4, palm_a)
        ext_b = cls._dist(hand_b[0], hand_b[12]) / max(1e-4, palm_b)
        asymmetric_curl = (min(ext_a, ext_b) < 1.32) and (max(ext_a, ext_b) > 1.38)
        angled_hands = abs(cos_ang) < 0.78
        return asymmetric_curl or angled_hands

    @classmethod
    def _is_monkey_sign(cls, hand_a: Sequence[Any], hand_b: Sequence[Any]) -> bool:
        """Step 3 (Monkey): Both hands tightly clasped together and horizontally aligned."""
        palm_a = cls._palm_size(hand_a)
        palm_b = cls._palm_size(hand_b)
        avg_palm = 0.5 * (palm_a + palm_b)
        if avg_palm < 0.03:
            return False

        ax = 0.5 * (float(hand_a[0].x) + float(hand_a[9].x))
        ay = 0.5 * (float(hand_a[0].y) + float(hand_a[9].y))
        bx = 0.5 * (float(hand_b[0].x) + float(hand_b[9].x))
        by = 0.5 * (float(hand_b[0].y) + float(hand_b[9].y))
        center_dist = math.hypot(ax - bx, ay - by)
        if center_dist > 1.15 * avg_palm:
            return False

        return abs(ay - by) < 0.65 * avg_palm

    def _detect_two_hand_sign(
        self,
        hand_landmarks_list: Sequence[Sequence[Any]] | None,
        person_bbox: tuple[int, int, int, int] | None,
        checker: Any,
    ) -> tuple[bool, tuple[int, int]]:
        if not hand_landmarks_list or len(hand_landmarks_list) < 2:
            return False, (self.width // 2, self.height // 2)
        h0, h1 = hand_landmarks_list[0], hand_landmarks_list[1]
        if not checker(h0, h1):
            return False, (self.width // 2, self.height // 2)
        c0 = self._hand_center_px(h0, self.width, self.height)
        c1 = self._hand_center_px(h1, self.width, self.height)
        mid = ((c0[0] + c1[0]) // 2, (c0[1] + c1[1]) // 2)
        if self._is_near_face(mid, person_bbox):
            return False, (self.width // 2, self.height // 2)
        return True, mid

    def combo_step_label(self, mode: str) -> str:
        """Returns human-readable combo step progress for the HUD."""
        if mode == "chidori":
            labels = ("Ox (1/3)", "Rabbit (2/3)", "Monkey (3/3)")
            return labels[min(self.combo_step, 2)]
        return f"Step {min(self.combo_step + 1, self.combo_total)}/{self.combo_total}"

    @classmethod
    def _is_open_palm(cls, landmarks: Sequence[Any]) -> bool:
        """Detects an open spread palm (all 4 fingers extended)."""
        palm = cls._palm_size(landmarks)
        if palm < 0.03:
            return False
        wrist = landmarks[0]
        for tip_idx, pip_idx in ((8, 6), (12, 10), (16, 14), (20, 18)):
            tip_d = cls._dist(wrist, landmarks[tip_idx])
            pip_d = cls._dist(wrist, landmarks[pip_idx])
            if tip_d < 1.50 * palm or tip_d < pip_d * 1.10:
                return False
        return True

    @classmethod
    def _is_closed_fist(cls, landmarks: Sequence[Any]) -> bool:
        """Detects a closed/cupped fist (all 4 fingertips curled toward palm)."""
        palm = cls._palm_size(landmarks)
        if palm < 0.03:
            return False
        wrist = landmarks[0]
        for tip_idx in (8, 12, 16, 20):
            if cls._dist(wrist, landmarks[tip_idx]) > 1.28 * palm:
                return False
        return True

    def _detect_seal(
        self,
        hand_landmarks_list: Sequence[Sequence[Any]] | None,
        person_bbox: tuple[int, int, int, int] | None,
    ) -> tuple[bool, tuple[int, int]]:
        if not hand_landmarks_list:
            return False, (self.width // 2, self.height // 2)

        if len(hand_landmarks_list) >= 2 and self._is_two_hand_seal(
            hand_landmarks_list[0], hand_landmarks_list[1]
        ):
            c0 = self._hand_center_px(hand_landmarks_list[0], self.width, self.height)
            c1 = self._hand_center_px(hand_landmarks_list[1], self.width, self.height)
            mid = ((c0[0] + c1[0]) // 2, (c0[1] + c1[1]) // 2)
            if not self._is_near_face(mid, person_bbox):
                return True, mid

        for hand_lms in hand_landmarks_list:
            if self._is_one_hand_seal(hand_lms):
                c = self._hand_center_px(hand_lms, self.width, self.height)
                if not self._is_near_face(c, person_bbox):
                    return True, c

        return False, (self.width // 2, self.height // 2)

    def _detect_posture(
        self,
        hand_landmarks_list: Sequence[Sequence[Any]] | None,
        person_bbox: tuple[int, int, int, int] | None,
        checker: Any,
    ) -> tuple[bool, tuple[int, int]]:
        if not hand_landmarks_list:
            return False, (self.width // 2, self.height // 2)
        for hand_lms in hand_landmarks_list:
            if checker(hand_lms):
                c = self._hand_center_px(hand_lms, self.width, self.height)
                if not self._is_near_face(c, person_bbox):
                    return True, c
        return False, (self.width // 2, self.height // 2)

    def draw_landmarks(
        self, frame: np.ndarray, hand_landmarks_list: Sequence[Sequence[Any]] | None
    ) -> None:
        if not hand_landmarks_list:
            return
        for hand_lms in hand_landmarks_list:
            for lm in hand_lms:
                px = int(float(lm.x) * self.width)
                py = int(float(lm.y) * self.height)
                cv2.circle(frame, (px, py), 3, (0, 255, 255), -1, cv2.LINE_AA)

    def draw_charge_ring(self, frame: np.ndarray, mode: str = "naruto") -> None:
        """Draws a minimal chakra charge-up ring around the active hand when holding/charging."""
        if not self.is_charging or self.charge_progress <= 0.02:
            return

        cx, cy = self.active_center
        radius = 34
        if mode in ("chidori", "rasengan"):
            color = (255, 230, 70)
        elif mode in ("itachi", "kamui"):
            color = (60, 50, 235)
        else:
            color = (255, 200, 50)
        bg_color = (55, 55, 55)

        cv2.circle(frame, (cx, cy), radius, bg_color, 2, cv2.LINE_AA)
        end_angle = -90.0 + 360.0 * min(1.0, self.charge_progress)
        cv2.ellipse(
            frame,
            (cx, cy),
            (radius, radius),
            0.0,
            -90.0,
            end_angle,
            color,
            3,
            cv2.LINE_AA,
        )

    def _update_combo(
        self,
        hand_landmarks_list: Sequence[Sequence[Any]] | None,
        now: float,
        mode: str,
        person_bbox: tuple[int, int, int, int] | None,
    ) -> tuple[bool, tuple[int, int]]:
        """Handles 3-step gesture sequences for Chidori (seal->palm->hold) and Rasengan (fist->palm->hold)."""
        in_cooldown = (now - self._last_trigger) < self.cooldown_seconds
        if in_cooldown:
            self.is_charging = False
            self.charge_progress = 0.0
            return False, (self.width // 2, self.height // 2)

        if self.combo_step > 0 and (now - self._combo_start) > self.combo_timeout:
            self.reset()

        if mode == "chidori":
            step_checks = (
                lambda: self._detect_two_hand_sign(hand_landmarks_list, person_bbox, self._is_ox_sign),
                lambda: self._detect_two_hand_sign(hand_landmarks_list, person_bbox, self._is_rabbit_sign),
                lambda: self._detect_two_hand_sign(hand_landmarks_list, person_bbox, self._is_monkey_sign),
            )
            final_hold = CHIDORI_MONKEY_HOLD_SECONDS
        else:  # rasengan
            step_checks = (
                lambda: self._detect_posture(hand_landmarks_list, person_bbox, self._is_closed_fist),
                lambda: self._detect_posture(hand_landmarks_list, person_bbox, self._is_open_palm),
                lambda: self._detect_posture(hand_landmarks_list, person_bbox, self._is_open_palm),
            )
            final_hold = 0.25

        matched, center = step_checks[self.combo_step]()
        required_hold = final_hold if self.combo_step == 2 else self.step_hold_seconds

        if matched:
            self.active_center = center
            if self._step_hold_start is None:
                self._step_hold_start = now
            held = now - self._step_hold_start
            self.is_charging = True
            self.charge_progress = min(1.0, (self.combo_step + held / max(0.05, required_hold)) / 3.0)

            if held >= required_hold:
                self._step_hold_start = None
                if self.combo_step == 0:
                    self._combo_start = now
                    self.combo_step = 1
                elif self.combo_step == 1:
                    self.combo_step = 2
                else:
                    self.reset()
                    self._last_trigger = now
                    return True, center
        else:
            self._step_hold_start = None
            if self.combo_step > 0:
                self.is_charging = True
                self.charge_progress = self.combo_step / 3.0
            else:
                self.is_charging = False
                self.charge_progress = 0.0

        return False, center

    def update(
        self,
        hand_landmarks_list: Sequence[Sequence[Any]] | None,
        now: float | None = None,
        person_bbox: tuple[int, int, int, int] | None = None,
        mode: str = "naruto",
    ) -> tuple[bool, tuple[int, int]]:
        if now is None:
            now = time.monotonic()

        if mode in ("chidori", "rasengan"):
            return self._update_combo(hand_landmarks_list, now, mode, person_bbox)

        self.combo_step = 0
        detected_now, hand_center = self._detect_seal(hand_landmarks_list, person_bbox)
        in_cooldown = (now - self._last_trigger) < self.cooldown_seconds

        if detected_now and not in_cooldown:
            self.active_center = hand_center
            if self._hold_start is None:
                self._hold_start = now
                self.charge_progress = 0.0
                self.is_charging = True
            else:
                elapsed_hold = now - self._hold_start
                self.charge_progress = min(1.0, elapsed_hold / max(0.05, self.hold_seconds))
                self.is_charging = True
                if elapsed_hold >= self.hold_seconds:
                    self._hold_start = None
                    self.charge_progress = 0.0
                    self.is_charging = False
                    self._last_trigger = now
                    return True, hand_center
        else:
            self._hold_start = None
            self.charge_progress = 0.0
            self.is_charging = False

        return False, hand_center
