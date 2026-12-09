import argparse
import time
import urllib.request
from pathlib import Path
from typing import Any, Sequence

import cv2
import mediapipe as mp
import numpy as np
import pyvirtualcam

from config import (
    BG_CAPTURE_KEY,
    CAMERA_INDEX,
    COOLDOWN_SECONDS,
    EFFECT_DURATION,
    FACE_MODEL_PATH,
    FACE_MODEL_URL,
    FPS,
    HAND_MODEL_PATH,
    HAND_MODEL_URL,
    HEIGHT,
    HOLD_SECONDS,
    HUD_KEY,
    MODEL_DIR,
    MODE_CHIDORI_KEY,
    MODE_ITACHI_KEY,
    MODE_KAMUI_KEY,
    MODE_NARUTO_KEY,
    MODE_RASENGAN_KEY,
    QUIT_KEY,
    RESET_KEY,
    SEGMENTATION_THRESHOLD,
    SELFIE_MODEL_PATH,
    SELFIE_MODEL_URL,
    TOGGLE_KEY,
    WIDTH,
)
from effects import SUSTAINED_MODES, DisappearanceEffect
from gesture import HandSignDetector

BaseOptions = mp.tasks.BaseOptions
ImageSegmenter = mp.tasks.vision.ImageSegmenter
ImageSegmenterOptions = mp.tasks.vision.ImageSegmenterOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Jutsu-cam real-time webcam VFX")
    parser.add_argument(
        "--no-preview",
        action="store_true",
        help="Skip local OpenCV preview window to save CPU/GPU during calls.",
    )
    parser.add_argument(
        "--infer-width",
        type=int,
        default=320,
        help="Width passed to MediaPipe models for faster inference (default: 320).",
    )
    parser.add_argument(
        "--infer-height",
        type=int,
        default=240,
        help="Height passed to MediaPipe models for faster inference (default: 240).",
    )
    return parser.parse_args()


def ensure_model(path: Path, url: str) -> str:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        print(f"Downloading {path.name}...")
        urllib.request.urlretrieve(url, path)
    return str(path)


def _extract_mirrored_right_eye(
    face_landmarks_list: Sequence[Sequence[Any]] | None, w: int, h: int
) -> tuple[tuple[int, int], int] | None:
    """Returns ((eye_x, eye_y), iris_radius) for the user's right eye in a mirrored frame."""
    if not face_landmarks_list:
        return None
    lms = face_landmarks_list[0]
    if len(lms) < 387:
        return None

    c1_x = sum(float(lms[i].x) for i in (33, 133, 159, 145)) * 0.25
    c1_y = sum(float(lms[i].y) for i in (33, 133, 159, 145)) * 0.25
    c2_x = sum(float(lms[i].x) for i in (362, 263, 386, 374)) * 0.25
    c2_y = sum(float(lms[i].y) for i in (362, 263, 386, 374)) * 0.25

    if c2_x >= c1_x:
        ex, ey = c2_x, c2_y
        eye_w = abs(float(lms[263].x) - float(lms[362].x)) * w
    else:
        ex, ey = c1_x, c1_y
        eye_w = abs(float(lms[133].x) - float(lms[33].x)) * w

    iris_r = int(np.clip(eye_w * 0.23, 6, 18))
    return (
        (int(np.clip(ex * w, 0, w - 1)), int(np.clip(ey * h, 0, h - 1))),
        iris_r,
    )


def _scale_hand_landmarks_to_output(
    hand_landmarks_list: Sequence[Sequence[Any]] | None,
    infer_w: int,
    infer_h: int,
    out_w: int,
    out_h: int,
) -> list[list[Any]] | None:
    """Projects normalized landmarks from a downscaled inference frame onto output dimensions."""
    if not hand_landmarks_list:
        return None
    if infer_w == out_w and infer_h == out_h:
        return [list(hand) for hand in hand_landmarks_list]

    scaled_hands: list[list[Any]] = []
    for hand in hand_landmarks_list:
        scaled_pts = []
        for lm in hand:
            # Normalized [0, 1] coordinates remain valid, while pixel helpers use (out_w, out_h)
            scaled_pts.append(lm)
        scaled_hands.append(scaled_pts)
    return scaled_hands


def process_frame(
    frame: np.ndarray,
    now: float,
    start_time: float,
    segmenter: Any,
    hand_landmarker: Any,
    face_landmarker: Any,
    detector: HandSignDetector,
    effect: DisappearanceEffect,
    w: int,
    h: int,
    infer_w: int,
    infer_h: int,
) -> tuple[np.ndarray, Sequence[Sequence[Any]] | None]:
    if infer_w != w or infer_h != h:
        infer_bgr = cv2.resize(frame, (infer_w, infer_h), interpolation=cv2.INTER_AREA)
    else:
        infer_bgr = frame

    rgb = cv2.cvtColor(infer_bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    timestamp_ms = int((now - start_time) * 1000)

    seg_result = segmenter.segment_for_video(mp_image, timestamp_ms)
    mask: np.ndarray | None = None
    if seg_result.confidence_masks:
        raw_mask = seg_result.confidence_masks[0].numpy_view().astype(np.float32)
        if raw_mask.ndim == 3:
            raw_mask = raw_mask[:, :, 0]
        if raw_mask.shape[1] != w or raw_mask.shape[0] != h:
            mask = cv2.resize(raw_mask, (w, h), interpolation=cv2.INTER_LINEAR)
        else:
            mask = raw_mask

    eye_center: tuple[int, int] | None = None
    eye_radius: int | None = None
    if effect.mode == "kamui":
        face_result = face_landmarker.detect_for_video(mp_image, timestamp_ms)
        eye_info = _extract_mirrored_right_eye(face_result.face_landmarks, w, h)
        if eye_info is not None:
            eye_center, eye_radius = eye_info

    hand_result = hand_landmarker.detect_for_video(mp_image, timestamp_ms)
    scaled_hands = _scale_hand_landmarks_to_output(
        hand_result.hand_landmarks, infer_w, infer_h, w, h
    )
    triggered, hand_center = detector.update(
        scaled_hands,
        now=now,
        person_bbox=effect._person_bbox,
        mode=effect.mode,
    )
    if triggered and not effect.trigger(hand_center, now=now):
        print("Hand sign detected! Press 'b' first to capture a clean background.")

    palm_center = detector.get_primary_palm_center(scaled_hands)
    output = effect.apply(
        frame,
        mask,
        now=now,
        palm_center=palm_center,
        eye_center=eye_center,
        eye_radius=eye_radius,
    )
    return output, scaled_hands


def main() -> None:
    args = parse_args()
    seg_model_path = ensure_model(SELFIE_MODEL_PATH, SELFIE_MODEL_URL)
    hand_model_path = ensure_model(HAND_MODEL_PATH, HAND_MODEL_URL)
    face_model_path = ensure_model(FACE_MODEL_PATH, FACE_MODEL_URL)

    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open physical webcam at index {CAMERA_INDEX}.")

    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, FPS)

    ok, first_frame = cap.read()
    if not ok or first_frame is None:
        cap.release()
        raise RuntimeError(f"Camera index {CAMERA_INDEX} opened, but failed to read a frame.")

    first_frame = cv2.flip(first_frame, 1)
    h, w = first_frame.shape[:2]
    infer_w = max(160, min(w, args.infer_width))
    infer_h = max(120, min(h, args.infer_height))

    effect = DisappearanceEffect(
        threshold=SEGMENTATION_THRESHOLD,
        effect_duration=EFFECT_DURATION,
        assets_dir=Path(__file__).resolve().parent.parent / "assets",
    )
    detector = HandSignDetector(
        width=w,
        height=h,
        hold_seconds=HOLD_SECONDS,
        cooldown_seconds=COOLDOWN_SECONDS,
    )

    seg_options = ImageSegmenterOptions(
        base_options=BaseOptions(model_asset_path=seg_model_path),
        running_mode=RunningMode.VIDEO,
        output_confidence_masks=True,
        output_category_mask=False,
    )
    hand_options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=hand_model_path),
        running_mode=RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.55,
    )
    face_options = FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=face_model_path),
        running_mode=RunningMode.VIDEO,
        num_faces=1,
        min_face_detection_confidence=0.55,
        min_face_presence_confidence=0.55,
        min_tracking_confidence=0.55,
    )

    show_hud = not args.no_preview
    start_time = time.monotonic()

    with ImageSegmenter.create_from_options(seg_options) as segmenter, HandLandmarker.create_from_options(
        hand_options
    ) as hand_landmarker, FaceLandmarker.create_from_options(
        face_options
    ) as face_landmarker, pyvirtualcam.Camera(
        width=w,
        height=h,
        fps=FPS,
        fmt=pyvirtualcam.PixelFormat.BGR,
    ) as cam:
        print(f"Streaming ({w}x{h}) to virtual camera: {cam.device} [infer={infer_w}x{infer_h}]")
        if args.no_preview:
            print("Preview disabled (--no-preview). Press Ctrl+C in terminal to quit.")
        else:
            print(
                "Controls: 'b'=bg | '1'=Naruto | '2'=Itachi | '3'=Chidori | "
                "'4'=Rasengan | '5'=Kamui | 't'=toggle | 'h'=HUD | 'r'=reset | 'q'=quit"
            )

        current_frame = first_frame
        try:
            while True:
                now = time.monotonic()
                output, hand_landmarks = process_frame(
                    current_frame,
                    now,
                    start_time,
                    segmenter,
                    hand_landmarker,
                    face_landmarker,
                    detector,
                    effect,
                    w,
                    h,
                    infer_w,
                    infer_h,
                )

                if show_hud:
                    detector.draw_landmarks(output, hand_landmarks)
                    detector.draw_charge_ring(output, mode=effect.mode)
                    if effect.mode in SUSTAINED_MODES:
                        state_str = (
                            "ACTIVE"
                            if effect.sustained_active
                            else detector.combo_step_label(effect.mode)
                        )
                    else:
                        state_str = (
                            "VANISHED"
                            if effect.vanished
                            else ("NO BG ('b')" if effect.background_plate is None else "READY")
                        )
                    hud_text = f"Mode: {effect.mode.upper()} | State: {state_str} | 'h' hides HUD"
                    cv2.putText(
                        output,
                        hud_text,
                        (20, 36),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.68,
                        (0, 255, 180),
                        2,
                        cv2.LINE_AA,
                    )

                cam.send(output)

                if not args.no_preview:
                    cv2.imshow("Jutsu Cam", output)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord(QUIT_KEY):
                        break
                    elif key == ord(BG_CAPTURE_KEY):
                        effect.capture_background(current_frame)
                        print("Clean background captured!")
                    elif key == ord(TOGGLE_KEY):
                        effect.trigger((w // 2, h // 2), now=now)
                    elif key == ord(RESET_KEY):
                        effect.reset()
                        detector.reset()
                        print("Reset!")
                    elif key == ord(HUD_KEY):
                        show_hud = not show_hud
                    elif key == ord(MODE_NARUTO_KEY):
                        effect.set_mode("naruto")
                        detector.reset()
                        print("Switched to Naruto Substitution mode.")
                    elif key == ord(MODE_ITACHI_KEY):
                        effect.set_mode("itachi")
                        detector.reset()
                        print("Switched to Itachi Crow mode.")
                    elif key == ord(MODE_CHIDORI_KEY):
                        effect.set_mode("chidori")
                        detector.reset()
                        print("Switched to Chidori mode (Ox -> Rabbit -> Monkey).")
                    elif key == ord(MODE_RASENGAN_KEY):
                        effect.set_mode("rasengan")
                        detector.reset()
                        print("Switched to Rasengan mode (fist -> open palm -> hold).")
                    elif key == ord(MODE_KAMUI_KEY):
                        effect.set_mode("kamui")
                        detector.reset()
                        print("Switched to Obito Kamui mode.")

                cam.sleep_until_next_frame()

                ok, next_frame = cap.read()
                if not ok or next_frame is None:
                    print("Camera frame read stopped.")
                    break
                current_frame = cv2.flip(next_frame, 1)
        except KeyboardInterrupt:
            print("\nStopped by user.")

    cap.release()
    if not args.no_preview:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()