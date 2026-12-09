# Jutsu-cam

Real-time computer-vision webcam VFX engine that detects multi-step Naruto hand-sign combinations and facial/hand landmarks to trigger anime visual effects—and streams the processed feed straight into **Google Meet**, **Zoom**, and **OBS** as a virtual camera.

Built with **OpenCV**, **MediaPipe Tasks** (`ImageSegmenter`, `HandLandmarker`, `FaceLandmarker`), **NumPy**, and **`pyvirtualcam`**.

---

## Features

- **5 Interactive Jutsu Modes:**
  1. **Naruto Substitution (`1`):** Smoke burst, pre-burst shockwave ring, background replacement with adaptive lighting/grain matching, and a bouncing replacement log.
  2. **Itachi Crow Genjutsu (`2`):** Crimson genjutsu vignette, silhouette dissolve, and a flock of 18 depth-layered animated crows with flight turbulence.
  3. **Chidori (`3` — Sustained):** Multi-step hand-sign sequence (**Ox → Rabbit → Monkey**) igniting forked procedural lightning bolts, a 3-stop electric corona, and additive spark bursts on your palm.
  4. **Rasengan (`4` — Sustained):** Gesture charge (**Fist → Open Palm → Hold**) forming a 3D spherical chakra containment orb with Fresnel rim lighting and orbiting wind rings.
  5. **Obito Kamui (`5`):** Right-eye tracked space-time vortex (`FaceLandmarker`) with concentric shear ripples, foreground-isolated swirl suction, and a rotating Mangekyō Sharingan iris overlay.
- **Virtual Camera Integration:** Outputs directly via `pyvirtualcam` (`OBS Virtual Camera` on Windows) so you can use effects live on Google Meet, Zoom, Discord, or Microsoft Teams.
- **Low-Latency Real-Time Pipeline:** Uses `CAP_PROP_BUFFERSIZE = 1`, configurable downscaled MediaPipe inference (`320×240` default) paired with full-resolution (`640×480`) compositing, temporal EMA background adaptation, and an optional `--no-preview` headless mode.

---

## Project Structure

```text
Jutsu-cam/
├── assets/               # Alpha-masked sprites (smoke, sparks, twirls, crows, log)
├── models/               # Auto-downloaded MediaPipe .task models (ignored by Git)
├── src/
│   ├── config.py         # Resolution, FPS, model URLs, thresholds, and hotkeys
│   ├── effects.py        # Mask cleanup, background EMA, and 5 VFX renderers
│   ├── gesture.py        # Multi-step hand-sign state machine and HUD overlays
│   └── main.py           # Capture loop, MediaPipe inference, CLI args, virtual cam
├── requirements.txt      # Python dependencies
├── README.md
└── .gitignore
```

---

## Prerequisites

- **Python 3.10+**
- **Webcam** (built-in or USB)
- **Virtual Camera Driver:**
  - **Windows:** Install [OBS Studio](https://obsproject.com/) (includes **OBS Virtual Camera**; OBS does not need to stay open once installed).
  - **Linux:** `v4l2loopback` kernel module.
  - **macOS:** OBS Virtual Camera.

---

## Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Akrodriguez/Jutsu-cam.git
   cd Jutsu-cam
   ```

2. **Create and activate a virtual environment:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   *(On Linux/macOS: `source .venv/bin/activate`)*

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

> **Note:** On first launch, `src/main.py` automatically downloads the required MediaPipe `.task` models (`selfie_segmenter.tflite`, `hand_landmarker.task`, and `face_landmarker.task`) into `models/`.

---

## Usage

### Standard Mode (with Preview Window & Hotkeys)
```bash
python -u src/main.py
```

### Headless Call Mode (Maximum Performance)
Skips the local OpenCV preview window to reduce CPU/GPU overhead during video calls:
```bash
python -u src/main.py --no-preview
```

### CLI Options
| Flag | Default | Description |
| :--- | :--- | :--- |
| `--no-preview` | `False` | Disable the local `Jutsu Cam` OpenCV window and HUD rendering. |
| `--infer-width` | `320` | Width passed to MediaPipe models for faster inference. |
| `--infer-height` | `240` | Height passed to MediaPipe models for faster inference. |

---

## Controls & Hotkeys

Click the **`Jutsu Cam`** preview window so it has keyboard focus:

| Key | Action |
| :--- | :--- |
| `b` | Capture clean background plate *(step out of frame first for best vanish results)* |
| `1` | Switch to **Naruto Substitution** mode |
| `2` | Switch to **Itachi Crow Genjutsu** mode |
| `3` | Switch to **Chidori** mode (`Ox → Rabbit → Monkey`) |
| `4` | Switch to **Rasengan** mode (`Fist → Open Palm → Hold`) |
| `5` | Switch to **Obito Kamui** mode |
| `t` | Manual trigger / toggle for the active jutsu |
| `h` | Toggle HUD text and hand skeleton overlays on/off |
| `r` | Reset active vanish/sustained state and gesture combo |
| `q` | Quit application |

---

## Using with Google Meet / Zoom

1. Ensure OBS Studio is closed so it does not lock the virtual camera device.
2. Start `Jutsu-cam`:
   ```bash
   python -u src/main.py
   ```
3. Step out of the camera frame and press **`b`** to capture a clean background plate, then press **`h`** to hide the on-screen HUD overlays.
4. In **Google Meet** or **Zoom**, open **Settings → Video → Camera** and select **OBS Virtual Camera**.
5. *(Recommended)* Disable built-in background blur or mirror effects inside Meet/Zoom so they do not conflict with vanish or Kamui warping.

---

## Tech Stack

- **Computer Vision & ML:** OpenCV (`opencv-python`), MediaPipe Tasks (`mediapipe`), NumPy
- **Virtual Camera Output:** `pyvirtualcam`