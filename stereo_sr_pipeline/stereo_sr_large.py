"""Low-latency side-by-side stereo camera -> Real-ESRGAN -> Unity TCP stream.

Assumptions:
  * The USB stereo camera appears as one DirectShow camera.
  * Its image is left-eye | right-eye (side by side).
  * Unity and this process run on the same Windows PC using Quest Link.

The server deliberately processes the newest frame synchronously.  If the
upscaler cannot keep up, it slows the output instead of building a stale
latency queue, which is safer for teleoperation.
"""

from __future__ import annotations

import argparse
import socket
import struct
import time
from pathlib import Path

import cv2
import torch
from basicsr.archs.rrdbnet_arch import RRDBNet
from realesrgan import RealESRGANer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--camera", type=int, default=0, help="DirectShow camera index")
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--port", type=int, default=5050)
    p.add_argument(
        "--weights",
        type=Path,
        default=Path("weights/RealESRGAN_x2plus.pth"),
    )
    p.add_argument("--jpeg-quality", type=int, default=82)
    p.add_argument("--rotate", choices=("none", "90", "180", "270"), default="none")
    p.add_argument("--flip-y", action="store_true")
    p.add_argument("--preview", action="store_true")
    return p.parse_args()


def rotate(frame, mode: str):
    if mode == "90":
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    if mode == "180":
        return cv2.rotate(frame, cv2.ROTATE_180)
    if mode == "270":
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return frame


def load_upsampler(weights: Path) -> RealESRGANer:
    if not weights.exists():
        raise FileNotFoundError(f"Missing model weights: {weights.resolve()}")

    # Official RealESRGAN_x2plus architecture.
    model = RRDBNet(
        num_in_ch=3,
        num_out_ch=3,
        num_feat=64,
        num_block=23,
        num_grow_ch=32,
        scale=2,
    )
    use_cuda = torch.cuda.is_available()
    print(f"CUDA available: {use_cuda}")
    if use_cuda:
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    return RealESRGANer(
        scale=2,
        model_path=str(weights),
        model=model,
        tile=0,
        tile_pad=10,
        pre_pad=0,
        half=use_cuda,
    )


def receive_client(server: socket.socket) -> socket.socket:
    while True:
        print("Waiting for Unity on 127.0.0.1:5050...")
        client, address = server.accept()
        if address[0] != "127.0.0.1":
            client.close()
            continue
        client.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        print("Unity connected")
        return client


def send_frame(client: socket.socket, jpeg: bytes) -> None:
    # 4-byte little-endian length followed by JPEG payload.
    client.sendall(struct.pack("<I", len(jpeg)))
    client.sendall(jpeg)


def main() -> None:
    args = parse_args()
    upsampler = load_upsampler(args.weights)

    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open camera index {args.camera}. "
            "Try --camera 1, 2, or 3."
        )
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, args.fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Camera opened at {actual_w}x{actual_h}")
    if actual_w < 2:
        raise RuntimeError("Camera returned an invalid width")

    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("127.0.0.1", args.port))
    server.listen(1)

    client = None
    last_report = time.perf_counter()
    frames = 0

    try:
        while True:
            if client is None:
                client = receive_client(server)

            ok, frame = cap.read()
            if not ok:
                print("Camera read failed")
                time.sleep(0.01)
                continue

            frame = rotate(frame, args.rotate)
            if args.flip_y:
                frame = cv2.flip(frame, 0)

            # Expected layout: [left eye | right eye].
            mid = frame.shape[1] // 2
            left = frame[:, :mid]
            right = frame[:, mid:]
            if left.shape[1] != right.shape[1]:
                right = right[:, : left.shape[1]]

            # Upscale each eye independently to preserve the stereo boundary.
            left_up, _ = upsampler.enhance(left, outscale=2)
            right_up, _ = upsampler.enhance(right, outscale=2)
            stereo = cv2.hconcat([left_up, right_up])

            if args.preview:
                cv2.imshow("upscaled stereo - press q to stop", stereo)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            encoded_ok, encoded = cv2.imencode(
                ".jpg", stereo, [cv2.IMWRITE_JPEG_QUALITY, args.jpeg_quality]
            )
            if not encoded_ok:
                continue

            try:
                send_frame(client, encoded.tobytes())
            except (ConnectionResetError, BrokenPipeError, OSError):
                print("Unity disconnected")
                client.close()
                client = None
                continue

            frames += 1
            now = time.perf_counter()
            if now - last_report >= 2.0:
                print(f"Output: {frames / (now - last_report):.1f} FPS")
                frames = 0
                last_report = now
    finally:
        if client is not None:
            client.close()
        server.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
