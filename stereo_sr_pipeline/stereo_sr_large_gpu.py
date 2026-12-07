"""Lower-transfer Real-ESRGAN stereo server.

Compared with the original server this version:
  * loads RealESRGAN_x2plus directly onto CUDA;
  * runs both eyes in one batch;
  * concatenates both output eyes on the GPU;
  * performs one GPU-to-CPU readback for the stereo pair;
  * keeps only the newest camera frame;
  * preserves the existing 4-byte-length + JPEG TCP protocol used by Unity.

JPEG/TCP still requires one final GPU-to-CPU readback. Eliminating that last
copy requires a native DirectX/Unity texture plugin.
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
import torch.nn.functional as F
from basicsr.archs.rrdbnet_arch import RRDBNet


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--port", type=int, default=5050)
    p.add_argument("--weights", type=Path, default=Path("weights/RealESRGAN_x2plus.pth"))
    p.add_argument("--jpeg-quality", type=int, default=75)
    p.add_argument("--rotate", choices=("none", "90", "180", "270"), default="none")
    p.add_argument("--flip-y", action="store_true")
    p.add_argument("--preview", action="store_true")
    return p.parse_args()


def rotate(frame, mode):
    if mode == "90":
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    if mode == "180":
        return cv2.rotate(frame, cv2.ROTATE_180)
    if mode == "270":
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return frame


def load_model(weights: Path):
    if not weights.exists():
        raise FileNotFoundError(f"Missing model weights: {weights.resolve()}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. This optimized server requires an NVIDIA GPU.")

    model = RRDBNet(
        num_in_ch=3,
        num_out_ch=3,
        num_feat=64,
        num_block=23,
        num_grow_ch=32,
        scale=2,
    )
    checkpoint = torch.load(weights, map_location="cpu")
    state = checkpoint.get("params_ema", checkpoint.get("params", checkpoint))
    model.load_state_dict(state, strict=True)
    model.eval().to("cuda").half()
    return model


def make_gpu_batch(left_bgr, right_bgr):
    # One CPU staging tensor for both eyes, then one pinned transfer.
    left_rgb = cv2.cvtColor(left_bgr, cv2.COLOR_BGR2RGB)
    right_rgb = cv2.cvtColor(right_bgr, cv2.COLOR_BGR2RGB)
    batch = np.stack((left_rgb, right_rgb), axis=0)
    cpu_u8 = torch.from_numpy(batch).pin_memory()
    gpu = cpu_u8.to(device="cuda", non_blocking=True)
    gpu = gpu.permute(0, 3, 1, 2).contiguous().to(dtype=torch.float16)
    gpu.div_(255.0)
    return gpu


def gpu_batch_to_bgr_stereo(output, original_height, original_width):
    # x2 model output, crop any padding, concatenate on GPU, then read back once.
    output_height = original_height * 2
    output_width = original_width * 2
    output = output[..., :output_height, :output_width]
    output = output.clamp_(0.0, 1.0).mul_(255.0).byte()
    stereo_rgb = torch.cat((output[0], output[1]), dim=2)
    stereo_rgb = stereo_rgb.permute(1, 2, 0).contiguous().cpu().numpy()
    return cv2.cvtColor(stereo_rgb, cv2.COLOR_RGB2BGR)


def main():
    args = parse_args()
    torch.backends.cudnn.benchmark = True
    model = load_model(args.weights)
    print(f"GPU: {torch.cuda.get_device_name(0)}")

    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {args.camera}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, args.fps)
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

    threading.Thread(target=capture_loop, daemon=True).start()

    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("127.0.0.1", args.port))
    server.listen(1)

    client = None
    try:
        print("Waiting for Unity on 127.0.0.1:5050...")
        client, address = server.accept()
        if address[0] != "127.0.0.1":
            raise RuntimeError("Only localhost Unity connections are allowed")
        client.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        print("Unity connected")

        frames = 0
        report_time = time.perf_counter()
        with torch.inference_mode():
            while not stop.is_set():
                with lock:
                    frame = newest[0]
                    newest[0] = None
                if frame is None:
                    time.sleep(0.001)
                    continue

                frame = rotate(frame, args.rotate)
                if args.flip_y:
                    frame = cv2.flip(frame, 0)

                mid = frame.shape[1] // 2
                left = frame[:, :mid]
                right = frame[:, mid:mid * 2]
                eye_width = min(left.shape[1], right.shape[1])
                eye_height = min(left.shape[0], right.shape[0])
                left = left[:eye_height, :eye_width]
                right = right[:eye_height, :eye_width]

                # RealESRGAN_x2plus uses pixel-unshuffle and needs even dimensions.
                pad_h = eye_height % 2
                pad_w = eye_width % 2
                gpu_batch = make_gpu_batch(left, right)
                if pad_h or pad_w:
                    gpu_batch = F.pad(gpu_batch, (0, pad_w, 0, pad_h), mode="reflect")

                output = model(gpu_batch)
                torch.cuda.synchronize()
                stereo = gpu_batch_to_bgr_stereo(output, eye_height, eye_width)

                if args.preview:
                    cv2.imshow("ESRGAN GPU stereo - press q to stop", stereo)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

                encoded_ok, encoded = cv2.imencode(
                    ".jpg", stereo, [cv2.IMWRITE_JPEG_QUALITY, args.jpeg_quality]
                )
                if not encoded_ok:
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
        if client is not None:
            client.close()
        server.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
