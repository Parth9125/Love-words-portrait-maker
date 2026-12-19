
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote
from email.parser import BytesParser
from email.policy import default
from pathlib import Path

import json
import mimetypes
import os
import cv2
import numpy as np
import base64


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent

MAX_SIDE = 1200
MAX_UPLOAD = 25 * 1024 * 1024

HOST = "0.0.0.0"
PORT = int(os.environ.get("PORT", 5174))


# ==========================================
# IMAGE ENCODING
# ==========================================

def png_data_uri(image):

    ok, encoded = cv2.imencode(
        ".png",
        image,
        [cv2.IMWRITE_PNG_COMPRESSION, 3]
    )

    if not ok:
        raise RuntimeError(
            "Could not encode processed image."
        )

    return (
        "data:image/png;base64,"
        + base64.b64encode(
            encoded.tobytes()
        ).decode("ascii")
    )


# ==========================================
# FACE DETECTION
# IMPORTANT: NEVER CROP THE IMAGE
# ==========================================

def crop_face(image):

    """
    Detect faces without modifying the photograph.

    This function intentionally does NOT crop.

    The complete original photograph is preserved,
    including hair, face, neck, shoulders and background.
    """

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    cascade_path = (
        cv2.data.haarcascades
        + "haarcascade_frontalface_default.xml"
    )

    detector = cv2.CascadeClassifier(
        cascade_path
    )

    if detector.empty():
        print(
            "[WARNING] Haar Cascade could not be loaded."
        )

        return image, False

    faces = detector.detectMultiScale(
        gray,
        scaleFactor=1.08,
        minNeighbors=4,
        minSize=(40, 40)
    )

    face_found = len(faces) > 0

    print(
        f"[FACE DETECTION] "
        f"{len(faces)} face(s) detected."
    )

    # CRITICAL FIX:
    # Return the complete photograph.
    # Never extract a face-only rectangle.

    return image, face_found


# ==========================================
# IMAGE PROCESSING ENGINE
# ==========================================

def process_image(raw):

    # Decode uploaded image
    arr = np.frombuffer(
        raw,
        np.uint8
    )

    image = cv2.imdecode(
        arr,
        cv2.IMREAD_COLOR
    )

    if image is None:

        raise ValueError(
            "The uploaded file is not a readable image."
        )

    # Original dimensions
    original_h, original_w = image.shape[:2]

    print(
        f"[IMAGE DEBUG] Original image: "
        f"{original_w} x {original_h}"
    )

    # --------------------------------------
    # PROPORTIONAL RESIZING
    # --------------------------------------

    h, w = image.shape[:2]

    scale = min(
        MAX_SIDE / max(h, w),
        1.0
    )

    if scale < 1:

        new_w = max(1, round(w * scale))
        new_h = max(1, round(h * scale))

        image = cv2.resize(
            image,
            (new_w, new_h),
            interpolation=cv2.INTER_AREA
        )

    print(
        f"[IMAGE DEBUG] Resized image: "
        f"{image.shape[1]} x {image.shape[0]}"
    )

    # --------------------------------------
    # FACE DETECTION WITHOUT CROPPING
    # --------------------------------------

    image, face_found = crop_face(image)

    # --------------------------------------
    # DENOISING
    # --------------------------------------

    denoised = cv2.bilateralFilter(
        image,
        d=7,
        sigmaColor=38,
        sigmaSpace=38
    )

    gray = cv2.cvtColor(
        denoised,
        cv2.COLOR_BGR2GRAY
    )

    gray = cv2.medianBlur(
        gray,
        3
    )

    # --------------------------------------
    # LOCAL CONTRAST ENHANCEMENT
    # --------------------------------------

    clahe = cv2.createCLAHE(
        clipLimit=2.2,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(gray)

    # --------------------------------------
    # IMAGE SHARPENING
    # --------------------------------------

    blur = cv2.GaussianBlur(
        enhanced,
        (0, 0),
        1.15
    )

    sharp = cv2.addWeighted(
        enhanced,
        1.65,
        blur,
        -0.65,
        0
    )

    sharp = np.clip(
        sharp,
        0,
        255
    ).astype(np.uint8)

    # --------------------------------------
    # CANNY EDGE DETECTION
    # --------------------------------------

    edges = cv2.Canny(
        sharp,
        48,
        125
    )

    # --------------------------------------
    # SOBEL EDGE DETECTION
    # --------------------------------------

    sx = cv2.Sobel(
        sharp,
        cv2.CV_32F,
        1,
        0,
        ksize=3
    )

    sy = cv2.Sobel(
        sharp,
        cv2.CV_32F,
        0,
        1,
        ksize=3
    )

    magnitude = cv2.magnitude(
        sx,
        sy
    )

    magnitude = cv2.normalize(
        magnitude,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    ).astype(np.uint8)

    # --------------------------------------
    # COMBINE EDGE MAPS
    # --------------------------------------

    edge_map = cv2.addWeighted(
        edges,
        0.72,
        magnitude,
        0.28,
        0
    )

    edge_map = cv2.GaussianBlur(
        edge_map,
        (3, 3),
        0.55
    )

    # --------------------------------------
    # FINAL DIMENSIONS
    # --------------------------------------

    final_h, final_w = sharp.shape[:2]

    print(
        f"[IMAGE DEBUG] Final portrait: "
        f"{final_w} x {final_h}"
    )

    # --------------------------------------
    # RETURN PROCESSED IMAGE
    # --------------------------------------

    return {

        "gray": png_data_uri(sharp),

        "edges": png_data_uri(edge_map),

        "width": int(final_w),

        "height": int(final_h),

        "faceDetected": bool(face_found),

        "message": (
            "Face detected. Full photograph preserved."
            if face_found
            else
            "No face detected. Full photograph preserved."
        )
    }


# ==========================================
# HTTP SERVER
# ==========================================

class Handler(BaseHTTPRequestHandler):

    def _send(
        self,
        code,
        body,
        content_type
    ):

        self.send_response(code)

        self.send_header(
            "Content-Type",
            content_type
        )

        self.send_header(
            "Content-Length",
            str(len(body))
        )

        self.send_header(
            "Cache-Control",
            "no-store"
        )

        self.end_headers()

        self.wfile.write(body)

    # --------------------------------------
    # GET REQUESTS
    # --------------------------------------

    def do_GET(self):

        path = unquote(
            self.path.split("?", 1)[0]
        )

        # Health check
        if path == "/health":

            body = json.dumps({
                "ok": True,
                "opencv": cv2.__version__
            }).encode()

            return self._send(
                200,
                body,
                "application/json; charset=utf-8"
            )

        # Homepage
        if path in ("", "/"):

            path = "/index.html"

        target = (
            ROOT / path.lstrip("/")
        ).resolve()

        # Prevent directory traversal
        if ROOT not in target.parents and target != ROOT:

            return self._send(
                403,
                b"Forbidden",
                "text/plain"
            )

        if not target.is_file():

            return self._send(
                404,
                b"Not found",
                "text/plain"
            )

        content_type = (
            mimetypes.guess_type(
                str(target)
            )[0]
            or "application/octet-stream"
        )

        return self._send(
            200,
            target.read_bytes(),
            content_type
        )

    # --------------------------------------
    # POST REQUESTS
    # --------------------------------------

    def do_POST(self):

        if self.path != "/api/process":

            return self._send(
                404,
                b'{"error":"Not found"}',
                "application/json"
            )

        try:

            length = int(
                self.headers.get(
                    "Content-Length",
                    "0"
                )
            )

            if length <= 0:

                raise ValueError(
                    "Image upload is empty."
                )

            if length > MAX_UPLOAD:

                raise ValueError(
                    "Image is larger than 25 MB."
                )

            raw_body = self.rfile.read(
                length
            )

            content_type = self.headers.get(
                "Content-Type",
                ""
            )

            # Parse multipart form data
            message = BytesParser(
                policy=default
            ).parsebytes(

                (
                    f"Content-Type: {content_type}\r\n"
                    "MIME-Version: 1.0\r\n\r\n"
                ).encode()

                + raw_body
            )

            image_bytes = None

            if message.is_multipart():

                for part in message.iter_parts():

                    if (
                        part.get_param(
                            "name",
                            header="content-disposition"
                        ) == "image"
                    ):

                        image_bytes = part.get_payload(
                            decode=True
                        )

                        break

            if image_bytes is None:

                raise ValueError(
                    "Please choose an image first."
                )

            if len(image_bytes) == 0:

                raise ValueError(
                    "Uploaded image is empty."
                )

            print(
                f"[UPLOAD] Received "
                f"{len(image_bytes)} bytes."
            )

            # Process uploaded photograph
            result = process_image(
                image_bytes
            )

            body = json.dumps(
                result
            ).encode()

            return self._send(
                200,
                body,
                "application/json; charset=utf-8"
            )

        except ValueError as exc:

            body = json.dumps({
                "error": str(exc)
            }).encode()

            return self._send(
                400,
                body,
                "application/json; charset=utf-8"
            )

        except Exception as exc:

            print(
                f"[ERROR] Image processing failed: {exc}"
            )

            body = json.dumps({
                "error": "Image processing failed. Please try another photograph."
            }).encode()

            return self._send(
                500,
                body,
                "application/json; charset=utf-8"
            )

    # --------------------------------------
    # SERVER LOGGING
    # --------------------------------------

    def log_message(self, fmt, *args):

        print(
            "[SERVER] " + fmt % args
        )


# ==========================================
# RENDER PRODUCTION CONFIGURATION
# ==========================================

if __name__ == "__main__":

    print("=" * 50)

    print("LOVE LETTER PORTRAIT 3.0")

    print("OpenCV image processing engine")

    print("=" * 50)

    print(
        f"Starting server on {HOST}:{PORT}"
    )

    server = ThreadingHTTPServer(
        (HOST, PORT),
        Handler
    )

    print(
        "Server successfully started."
    )

    try:

        server.serve_forever()

    except KeyboardInterrupt:

        print(
            "\nServer stopped."
        )

    finally:

        server.server_close()
