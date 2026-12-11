"""Replay a local, authorized video as an HTTP MJPEG camera on Windows."""

from argparse import ArgumentParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from time import monotonic, sleep

import cv2


def handler(video: Path, fps: float):
    class VideoHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != "/video":
                self.send_error(404)
                return

            capture = cv2.VideoCapture(str(video))
            try:
                ok, frame = capture.read()
                if not ok:
                    self.send_error(422, "OpenCV could not decode the video")
                    return
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                next_frame = monotonic()
                while ok:
                    encoded, jpeg = cv2.imencode(".jpg", frame)
                    if encoded:
                        data = jpeg.tobytes()
                        self.wfile.write(
                            b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                            + str(len(data)).encode() + b"\r\n\r\n" + data + b"\r\n"
                        )
                    next_frame += 1 / fps
                    sleep(max(0, next_frame - monotonic()))
                    ok, frame = capture.read()
                    if not ok:
                        capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        ok, frame = capture.read()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass
            finally:
                capture.release()

    return VideoHandler


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--fps", type=float, default=12, help="Playback target, not measured capture FPS")
    args = parser.parse_args()
    if not args.video.is_file() or args.fps <= 0:
        parser.error("Provide an existing video file and a positive playback rate.")
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler(args.video, args.fps)) as http:
        print(f"HTTP MJPEG: http://127.0.0.1:{args.port}/video", flush=True)
        try:
            http.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
