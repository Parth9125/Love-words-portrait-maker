# Love Letter Portrait 3.0 — Maximum Detail

A local-first multilingual typographic portrait app. OpenCV preprocesses the photo (face crop when detected, bilateral denoising, CLAHE local contrast, unsharp masking, Canny + Sobel edge maps). The browser uses the processed luminance and edge maps to place adaptive multilingual phrases.

## Requirements
- Python 3.9+
- pip

## Windows setup
1. Extract this ZIP.
2. Open the extracted folder in Terminal / PowerShell.
3. Create a virtual environment (recommended):
   ```powershell
   py -m venv .venv
   .venv\Scripts\Activate.ps1
   ```
4. Install dependencies:
   ```powershell
   py -m pip install -r requirements.txt
   ```
5. Start the app:
   ```powershell
   py app.py
   ```
6. Open http://127.0.0.1:5174

## macOS / Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```
Then open http://127.0.0.1:5174.

## Included
- `assets/reference-photo.webp`: the supplied reference portrait, loaded automatically.
- Upload another photo from the browser; it is sent only to the local Flask server on your own computer.
- OpenCV face detection and portrait framing when a face is detected; otherwise full-image processing is used.
- Bilateral denoising, CLAHE contrast enhancement, unsharp mask, Canny contours and Sobel edge strength.
- Adaptive micro-typography, edge emphasis, monochrome rendering, subtle glow, floating motion, touch/mouse detail reveal, cinematic zoom.
- 3× PNG export based on the processed source resolution (the final pixel dimensions depend on the source photo).

## Privacy
The server binds to `127.0.0.1` only. Photos are processed in memory on your computer and are not stored or uploaded to an external service.

## Notes
The facial detector is a classical OpenCV Haar cascade, not a neural face-landmark model. It may not detect every face, particularly with strong filters, occlusion or unusual angles. The full-image processing fallback still works. For best results, use a clear, front-facing, well-lit photo. The supplied photo contains a decorative filter, which may reduce fine facial detail.

## Quick launch on Windows
Double-click `run_windows.bat`. It creates a virtual environment, installs the requirements, and starts the app. The first installation requires an internet connection to download Python packages.

## Quick launch on macOS / Linux
Run `./run_mac_linux.sh` from Terminal.
