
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

ROOT = Path(__file__).resolve().parent
MAX_SIDE = 1200
MAX_UPLOAD = 25 * 1024 * 1024


def png_data_uri(image):
    ok, encoded = cv2.imencode(
        '.png',
        image,
        [cv2.IMWRITE_PNG_COMPRESSION, 3]
    )

    if not ok:
        raise RuntimeError('Could not encode processed image')

    return (
        'data:image/png;base64,'
        + base64.b64encode(encoded.tobytes()).decode('ascii')
    )


def crop_face(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    cascade_path = (
        cv2.data.haarcascades
        + 'haarcascade_frontalface_default.xml'
    )

    detector = cv2.CascadeClassifier(cascade_path)

    faces = (
        detector.detectMultiScale(
            gray,
            scaleFactor=1.08,
            minNeighbors=4,
            minSize=(70, 70)
        )
        if not detector.empty()
        else ()
    )

    if len(faces):
        x, y, w, h = max(
            faces,
            key=lambda f: f[2] * f[3]
        )

        x0 = max(0, int(x - 0.24 * w))
        x1 = min(image.shape[1], int(x + 1.24 * w))

        y0 = max(0, int(y - 0.28 * h))
        y1 = min(image.shape[0], int(y + 1.18 * h))

        return image[y0:y1, x0:x1], True

    return image, False


def process_image(raw):
    arr = np.frombuffer(raw, np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)

    if image is None:
        raise ValueError('The uploaded file is not a readable image.')

    image, face_found = crop_face(image)

    h, w = image.shape[:2]

    scale = min(MAX_SIDE / max(h, w), 1.0)

    if scale < 1:
        image = cv2.resize(
            image,
            (round(w * scale), round(h * scale)),
            interpolation=cv2.INTER_AREA
        )

    # Denoising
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

    gray = cv2.medianBlur(gray, 3)

    # Local contrast enhancement
    clahe = cv2.createCLAHE(
        clipLimit=2.2,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(gray)

    # Sharpening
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

    # Edge detection
    edges = cv2.Canny(
        sharp,
        48,
        125
    )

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

    mag = cv2.magnitude(sx, sy)

    mag = cv2.normalize(
        mag,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    ).astype(np.uint8)

    edge_map = cv2.addWeighted(
        edges,
        0.72,
        mag,
        0.28,
        0
    )

    edge_map = cv2.GaussianBlur(
        edge_map,
        (3, 3),
        0.55
    )

    return {
        'gray': png_data_uri(sharp),
        'edges': png_data_uri(edge_map),
        'width': int(sharp.shape[1]),
        'height': int(sharp.shape[0]),
        'faceDetected': bool(face_found),
        'message': (
            'Face detected and framed.'
            if face_found
            else 'No face detected; processed the full image.'
        )
    }


class Handler(BaseHTTPRequestHandler):

    def _send(self, code, body, content_type):
        self.send_response(code)

        self.send_header(
            'Content-Type',
            content_type
        )

        self.send_header(
            'Content-Length',
            str(len(body))
        )

        self.send_header(
            'Cache-Control',
            'no-store'
        )

        self.end_headers()

        self.wfile.write(body)

    def do_GET(self):
        path = unquote(
            self.path.split('?', 1)[0]
        )

        if path == '/health':
            body = json.dumps({
                'ok': True,
                'opencv': cv2.__version__
            }).encode()

            return self._send(
                200,
                body,
                'application/json; charset=utf-8'
            )

        if path in ('', '/'):
            path = '/index.html'

        target = (
            ROOT / path.lstrip('/')
        ).resolve()

        if ROOT not in target.parents and target != ROOT:
            return self._send(
                403,
                b'Forbidden',
                'text/plain'
            )

        if not target.is_file():
            return self._send(
                404,
                b'Not found',
                'text/plain'
            )

        content_type = (
            mimetypes.guess_type(str(target))[0]
            or 'application/octet-stream'
        )

        return self._send(
            200,
            target.read_bytes(),
            content_type
        )

    def do_POST(self):
        if self.path != '/api/process':
            return self._send(
                404,
                b'{"error":"Not found"}',
                'application/json'
            )

        try:
            length = int(
                self.headers.get('Content-Length', '0')
            )

            if length <= 0 or length > MAX_UPLOAD:
                raise ValueError(
                    'Image is empty or larger than 25 MB.'
                )

            raw_body = self.rfile.read(length)

            content_type = self.headers.get(
                'Content-Type',
                ''
            )

            message = BytesParser(
                policy=default
            ).parsebytes(
                (
                    f'Content-Type: {content_type}\r\n'
                    'MIME-Version: 1.0\r\n\r\n'
                ).encode() + raw_body
            )

            image_bytes = None

            if message.is_multipart():
                for part in message.iter_parts():
                    if (
                        part.get_param(
                            'name',
                            header='content-disposition'
                        ) == 'image'
                    ):
                        image_bytes = part.get_payload(
                            decode=True
                        )
                        break

            if not image_bytes:
                raise ValueError(
                    'Please choose an image first.'
                )

            result = process_image(image_bytes)

            body = json.dumps(result).encode()

            return self._send(
                200,
                body,
                'application/json; charset=utf-8'
            )

        except Exception as exc:
            body = json.dumps({
                'error': str(exc)
            }).encode()

            return self._send(
                400,
                body,
                'application/json; charset=utf-8'
            )

    def log_message(self, fmt, *args):
        print('[server] ' + fmt % args)


# ==========================================
# RENDER PRODUCTION SERVER CONFIGURATION
# ==========================================

if __name__ == '__main__':

    HOST = '0.0.0.0'
    PORT = int(os.environ.get('PORT', 5174))

    server = ThreadingHTTPServer(
        (HOST, PORT),
        Handler
    )

    print(
        f'Love Letter Portrait 3.0 running on '
        f'http://{HOST}:{PORT}'
    )

    try:
        server.serve_forever()

    except KeyboardInterrupt:
        print('\nServer stopped.')

    finally:
        server.server_close()
