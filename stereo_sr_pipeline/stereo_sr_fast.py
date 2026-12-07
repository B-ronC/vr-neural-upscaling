"""Low-latency stereo camera server for human teleoperation.

Modes:
  native  : no neural inference; use this to establish the teleoperation baseline.
  fast    : small Real-ESRGAN general-scene model, output scale 2.

The capture thread keeps only the newest frame. If inference is slower than the
camera, old frames are discarded instead of creating dangerous control latency.
"""

from __future__ import annotations

import argparse
import socket
import struct
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import torch


def args():
    p = argparse.ArgumentParser()
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--port", type=int, default=5050)
    p.add_argument("--mode", choices=("native", "fast"), default="native")
    p.add_argument("--jpeg-quality", type=int, default=75)
    p.add_argument("--rotate", choices=("none", "90", "180", "270"), default="none")
    p.add_argument("--flip-y", action="store_true")
    return p.parse_args()


def rotate(frame, mode):
    if mode == "90":
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    if mode == "180":
        return cv2.rotate(frame, cv2.ROTATE_180)
    if mode == "270":
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return frame


def load_fast_model():
    from realesrgan import RealESRGANer
    from realesrgan.archs.srvgg_arch import SRVGGNetCompact

    path = Path("weights/realesr-general-x4v3.pth")
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Download it with the command in the instructions."
        )

    model = SRVGGNetCompact(
        num_in_ch=3,
        num_out_ch=3,
        num_feat=64,
        num_conv=32,
        upscale=4,
        act_type="prelu",
    )
    use_cuda = torch.cuda.is_available()
    print(f"CUDA available: {use_cuda}")
    if use_cuda:
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    return RealESRGANer(
        scale=4,
        model_path=str(path),
        model=model,
        tile=0,
        tile_pad=10,
        pre_pad=0,
        half=use_cuda,
    )


def read_exact(stream, count):
    data = bytearray(count)
    offset = 0
    while offset < count:
        n = stream.recv_into(memoryview(data)[offset:], count - offset)
        if n == 0:
            raise ConnectionError("Unity disconnected")
        offset += n
    return bytes(data)


def main():
    a = args()
    upsampler = load_fast_model() if a.mode == "fast" else None

    cap = cv2.VideoCapture(a.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {a.camera}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, a.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, a.height)
    cap.set(cv2.CAP_PROP_FPS, a.fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    newest = [None]
    lock = threading.Lock()
    stop = threading.Event()

    def capture_loop():
        while not stop.is_set():
            ok, frame = cap.read()
            if ok:
                with lock:
                    newest[0] = frame

    capture_thread = threading.Thread(target=capture_loop, daemon=True)
    capture_thread.start()

    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("127.0.0.1", a.port))
    server.listen(1)

    try:
        print(f"Mode: {a.mode}")
        print("Waiting for Unity on 127.0.0.1:5050...")
        client, address = server.accept()
        if address[0] != "127.0.0.1":
            raise RuntimeError("Only localhost Unity connections are allowed")
        client.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        print("Unity connected")

        frames = 0
        report_time = time.perf_counter()
        while not stop.is_set():
            with lock:
                frame = newest[0]
                newest[0] = None
            if frame is None:
                time.sleep(0.001)
                continue

            frame = rotate(frame, a.rotate)
            if a.flip_y:
                frame = cv2.flip(frame, 0)

            mid = frame.shape[1] // 2
            left = frame[:, :mid]
            right = frame[:, mid:]
            width = min(left.shape[1], right.shape[1])
            left = left[:, :width]
            right = right[:, :width]

            if a.mode == "native":
                stereo = cv2.hconcat([left, right])
            else:
                left_up, _ = upsampler.enhance(left, outscale=2)
                right_up, _ = upsampler.enhance(right, outscale=2)
                stereo = cv2.hconcat([left_up, right_up])

            ok, encoded = cv2.imencode(
                ".jpg", stereo, [cv2.IMWRITE_JPEG_QUALITY, a.jpeg_quality]
            )
            if not ok:
                continue
            payload = encoded.tobytes()
            client.sendall(struct.pack("<I", len(payload)))
            client.sendall(payload)

            frames += 1
            now = time.perf_counter()
            if now - report_time >= 2.0:
                print(f"Output: {frames / (now - report_time):.1f} FPS")
                frames = 0
                report_time = now
    except (ConnectionError, BrokenPipeError, ConnectionResetError):
        print("Unity disconnected")
    finally:
        stop.set()
        server.close()
        cap.release()


if __name__ == "__main__":
    main()
