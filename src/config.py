from pathlib import Path

CAMERA_INDEX: int = 0
WIDTH: int = 640
HEIGHT: int = 480
FPS: int = 30

BG_CAPTURE_KEY: str = "b"
TOGGLE_KEY: str = "t"
RESET_KEY: str = "r"
HUD_KEY: str = "h"
MODE_NARUTO_KEY: str = "1"
MODE_ITACHI_KEY: str = "2"
MODE_CHIDORI_KEY: str = "3"
MODE_RASENGAN_KEY: str = "4"
MODE_KAMUI_KEY: str = "5"
QUIT_KEY: str = "q"

SEGMENTATION_THRESHOLD: float = 0.5
BG_EMA_ALPHA: float = 0.03
BG_MASK_EXCLUDE_THRESHOLD: float = 0.15
MASK_TEMPORAL_ALPHA: float = 0.72

MODEL_DIR: Path = Path(__file__).resolve().parent.parent / "models"
SELFIE_MODEL_PATH: Path = MODEL_DIR / "selfie_segmenter.tflite"
SELFIE_MODEL_URL: str = (
    "https://storage.googleapis.com/mediapipe-models/image_segmenter/"
    "selfie_segmenter/float16/latest/selfie_segmenter.tflite"
)

HAND_MODEL_PATH: Path = MODEL_DIR / "hand_landmarker.task"
HAND_MODEL_URL: str = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)

FACE_MODEL_PATH: Path = MODEL_DIR / "face_landmarker.task"
FACE_MODEL_URL: str = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)

HOLD_SECONDS: float = 0.45
COOLDOWN_SECONDS: float = 1.4
EFFECT_DURATION: float = 1.25
COMBO_TIMEOUT_SECONDS: float = 3.0
COMBO_STEP_HOLD_SECONDS: float = 0.15
CHIDORI_MONKEY_HOLD_SECONDS: float = 0.20

SMOKE_SPRITE_MAX_DIM: int = 140
CROW_SPRITE_MAX_DIM: int = 110
LOG_SPRITE_MAX_WIDTH: int = 360
FX_SPRITE_MAX_DIM: int = 180
