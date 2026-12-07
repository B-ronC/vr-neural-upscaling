"""Low-latency controlled stereo server for Unity.

The server keeps only the newest camera frame, so slow SR inference never
creates a growing latency backlog.  Native mode bypasses CUDA and the SR
model completely.  SR mode uses half-resolution model input by default and
returns a configurable higher-resolution side-by-side JPEG.

Wire format per frame (little-endian):
    uint32 JPEG byte count
    int64  camera capture timestamp in Unix milliseconds
    JPEG bytes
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


DEVICE = torch.device("cuda")
FRAME_HEADER = struct.Struct("<IQ")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--width", type=int, default=1280,
                        help="Combined side-by-side camera width")
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--port", type=int, default=5050)
    parser.add_argument("--weights", type=Path,
                        default=Path("weights/realesr-general-x4v3.pth"))
    parser.add_argument("--jpeg-quality", type=int, default=65)
    parser.add_argument("--output-scale", type=float, default=2.0,
                        help="SR output scale relative to each source eye")
    parser.add_argument("--model-input-scale", type=float, default=None,
                        help="SR model input scale; defaults to output-scale / 4")
    parser.add_argument("--start-mode", choices=("sr", "native"), default="sr")
    parser.add_argument("--rotate", choices=("none", "90", "180", "270"), default="none")
    parser.add_argument("--flip-y", action="store_true")
    parser.add_argument("--mjpg", action="store_true",
                        help="Request MJPEG camera capture when supported")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--compile-mode", choices=("default", "reduce-overhead", "max-autotune"),
                        default="reduce-overhead")
    parser.add_argument("--no-channels-last", action="store_true")
    parser.add_argument("--warmup", type=int, default=2)
    return parser.parse_args()


def rotate(frame: np.ndarray, mode: str) -> np.ndarray:
    if mode == "90":
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    if mode == "180":
        return cv2.rotate(frame, cv2.ROTATE_180)
    if mode == "270":
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return frame


def configure_cuda() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; SR mode requires a CUDA GPU")

    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")


def load_model(weights: Path, channels_last: bool, compile_model: bool, compile_mode: str):
    # Import the SR architecture only when SR is actually requested. Native
    # mode should not fail just because the optional SR package is absent.
    from realesrgan.archs.srvgg_arch import SRVGGNetCompact

    configure_cuda()
    if not weights.is_file():
        raise FileNotFoundError(f"Missing model weights: {weights.resolve()}")

    model = SRVGGNetCompact(
        num_in_ch=3,
        num_out_ch=3,
        num_feat=64,
        num_conv=32,
        upscale=4,
        act_type="prelu",
    )
    checkpoint = torch.load(weights, map_location="cpu")
    if isinstance(checkpoint, dict):
        state = checkpoint.get("params_ema", checkpoint.get("params", checkpoint))
    else:
        state = checkpoint
    model.load_state_dict(state, strict=True)
    model.eval().to(device=DEVICE, dtype=torch.float16)

    if channels_last:
        model = model.to(memory_format=torch.channels_last)

    if compile_model:
        if not hasattr(torch, "compile"):
            print("WARNING: torch.compile is unavailable; using eager inference")
        else:
            try:
                model = torch.compile(model, mode=compile_mode, dynamic=False)
                print(f"torch.compile enabled: {compile_mode}")
            except Exception as exc:
                print(f"WARNING: torch.compile failed ({exc}); using eager inference")
    return model


class StereoPreprocessor:
    """Reusable CPU/GPU staging buffers for one source eye size."""

    def __init__(self, eye_width: int, eye_height: int, input_scale: float, channels_last: bool):
        self.source_eye_width = eye_width
        self.source_eye_height = eye_height
        self.model_width = max(1, int(round(eye_width * input_scale)))
        self.model_height = max(1, int(round(eye_height * input_scale)))
        self.resized_bgr = np.empty(
            (self.model_height, self.model_width * 2, 3), dtype=np.uint8
        )
        self.stereo_rgb = np.empty_like(self.resized_bgr)

        # The CPU buffer is pinned once.  A strided CHW view lets PyTorch copy
        # directly to the final GPU input, removing the old intermediate GPU
        # uint8 allocation and copy.
        self.pinned_u8 = torch.empty(
            (2, self.model_height, self.model_width, 3),
            dtype=torch.uint8,
            pin_memory=True,
        )
        self.pinned_np = self.pinned_u8.numpy()
        self.pinned_chw = self.pinned_u8.permute(0, 3, 1, 2)

        memory_format = torch.channels_last if channels_last else torch.contiguous_format
        self.gpu_input = torch.empty(
            (2, 3, self.model_height, self.model_width),
            dtype=torch.float16,
            device=DEVICE,
            memory_format=memory_format,
        )

    def make_input(self, frame: np.ndarray) -> torch.Tensor:
        expected_shape = (self.model_height, self.model_width * 2)
        if frame.shape[:2] == expected_shape:
            bgr = frame
        else:
            cv2.resize(
                frame,
                (self.model_width * 2, self.model_height),
                dst=self.resized_bgr,
                interpolation=cv2.INTER_AREA,
            )
            bgr = self.resized_bgr

        cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB, dst=self.stereo_rgb)
        np.copyto(self.pinned_np[0], self.stereo_rgb[:, :self.model_width])
        np.copyto(self.pinned_np[1], self.stereo_rgb[:, self.model_width:])

        self.gpu_input.copy_(self.pinned_chw, non_blocking=True)
        self.gpu_input.mul_(1.0 / 255.0)
        return self.gpu_input


def split_stereo(frame: np.ndarray):
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError(f"Expected a BGR image with three channels, got {frame.shape}")

    combined_width = frame.shape[1] & ~1
    if combined_width < 2 or frame.shape[0] < 1:
        raise ValueError(f"Invalid side-by-side camera frame: {frame.shape}")

    eye_width = combined_width // 2
    return frame[:, :combined_width], eye_width, frame.shape[0]


def output_to_bgr(stereo_rgb: torch.Tensor) -> np.ndarray:
    stereo_u8 = stereo_rgb.clamp_(0.0, 1.0).mul_(255.0).add_(0.5).to(torch.uint8)
    stereo_hwc = stereo_u8.permute(1, 2, 0).contiguous().cpu().numpy()
    return cv2.cvtColor(stereo_hwc, cv2.COLOR_RGB2BGR)


def open_camera(camera_index: int, use_mjpg: bool):
    # CAP_DSHOW is the lowest-latency choice on Windows.  The fallback keeps
    # the script usable with OpenCV builds or platforms without that backend.
    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {camera_index}")

    if use_mjpg:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    return cap


def main() -> None:
    args = parse_args()
    if args.width < 2 or args.height < 1:
        raise ValueError("--width must be at least 2 and --height must be positive")
    if args.fps < 1:
        raise ValueError("--fps must be positive")
    if not 1 <= args.jpeg_quality <= 100:
        raise ValueError("--jpeg-quality must be between 1 and 100")
    if args.output_scale <= 0:
        raise ValueError("--output-scale must be positive")
    if args.warmup < 0:
        raise ValueError("--warmup cannot be negative")

    input_scale = args.model_input_scale
    if input_scale is None:
        input_scale = args.output_scale / 4.0
    if not 0 < input_scale <= 1.0:
        raise ValueError("--model-input-scale must be greater than 0 and at most 1")

    channels_last = not args.no_channels_last
    cap = open_camera(args.camera, args.mjpg)
    try:
        # Set the codec before dimensions/FPS; many Windows camera drivers only
        # apply the requested mode when this order is used.
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        cap.set(cv2.CAP_PROP_FPS, args.fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = cap.get(cv2.CAP_PROP_FPS)
        print(
            f"Camera: requested {args.width}x{args.height}@{args.fps}; "
            f"active {actual_width}x{actual_height}@{actual_fps:.1f}"
        )

        model = None
        if args.start_mode == "sr":
            model = load_model(args.weights, channels_last, args.compile, args.compile_mode)
            print(f"GPU: {torch.cuda.get_device_name(0)}")
        else:
            print("Starting in native mode; SR model will load only when SR is selected")
        print(f"SR model input scale: {input_scale:.3f}; output scale: {args.output_scale:.3f}")

        latest_frame = [None]
        latest_timestamp_ms = [0]
        frame_condition = threading.Condition()
        mode_lock = threading.Lock()
        current_mode = [args.start_mode]
        stop = threading.Event()

        def capture_loop() -> None:
            while not stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    time.sleep(0.001)
                    continue
                with frame_condition:
                    latest_frame[0] = frame
                    latest_timestamp_ms[0] = time.time_ns() // 1_000_000
                    frame_condition.notify()

        def command_loop(client: socket.socket) -> None:
            buffer = bytearray()
            while not stop.is_set():
                try:
                    data = client.recv(128)
                except OSError:
                    return
                if not data:
                    return
                buffer.extend(data)
                if len(buffer) > 4096:
                    buffer.clear()
                    continue
                while True:
                    newline = buffer.find(b"\n")
                    if newline < 0:
                        break
                    line = bytes(buffer[:newline])
                    del buffer[:newline + 1]
                    command = line.decode("ascii", errors="ignore").strip().upper()
                    if command == "MODE SR":
                        with mode_lock:
                            current_mode[0] = "sr"
                        print("Mode changed to SR")
                    elif command == "MODE NATIVE":
                        with mode_lock:
                            current_mode[0] = "native"
                        print("Mode changed to native")

        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind(("127.0.0.1", args.port))
        server.listen(1)

        capture_thread = threading.Thread(
            target=capture_loop, name="camera-capture", daemon=True
        )
        capture_thread.start()

        client = None
        preprocessor = None
        warmed_up = False
        jpeg_params = (cv2.IMWRITE_JPEG_QUALITY, args.jpeg_quality)

        def ensure_model():
            nonlocal model
            if model is None:
                model = load_model(args.weights, channels_last, args.compile, args.compile_mode)
                print(f"GPU: {torch.cuda.get_device_name(0)}")
            return model

        try:
            with torch.inference_mode():
                while not stop.is_set():
                    print(f"Waiting for Unity on 127.0.0.1:{args.port}...")
                    client, address = server.accept()
                    if address[0] != "127.0.0.1":
                        client.close()
                        client = None
                        continue

                    client.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    threading.Thread(
                        target=command_loop,
                        args=(client,),
                        name="unity-commands",
                        daemon=True,
                    ).start()
                    print("Unity connected")

                    frames = 0
                    report_time = time.perf_counter()
                    try:
                        while not stop.is_set():
                            with frame_condition:
                                while latest_frame[0] is None and not stop.is_set():
                                    frame_condition.wait(timeout=0.1)
                                if stop.is_set():
                                    break
                                frame = latest_frame[0]
                                capture_timestamp_ms = latest_timestamp_ms[0]
                                latest_frame[0] = None

                            frame = rotate(frame, args.rotate)
                            if args.flip_y:
                                frame = cv2.flip(frame, 0)
                            if frame.shape[1] & 1:
                                frame = frame[:, :-1]

                            with mode_lock:
                                mode = current_mode[0]

                            if mode == "native":
                                stereo_bgr = frame
                            else:
                                active_model = ensure_model()
                                frame, eye_width, eye_height = split_stereo(frame)
                                if (
                                    preprocessor is None
                                    or preprocessor.source_eye_width != eye_width
                                    or preprocessor.source_eye_height != eye_height
                                ):
                                    preprocessor = StereoPreprocessor(
                                        eye_width, eye_height, input_scale, channels_last
                                    )
                                    warmed_up = False

                                batch = preprocessor.make_input(frame)
                                if not warmed_up:
                                    for _ in range(args.warmup):
                                        active_model(batch)
                                    if args.warmup:
                                        torch.cuda.synchronize()
                                    warmed_up = True

                                output = active_model(batch)
                                target_size = (
                                    max(1, int(round(eye_height * args.output_scale))),
                                    max(1, int(round(eye_width * args.output_scale))),
                                )
                                if output.shape[-2:] != target_size:
                                    output = F.interpolate(
                                        output,
                                        size=target_size,
                                        mode="bicubic",
                                        align_corners=False,
                                    )
                                stereo_rgb = torch.cat((output[0], output[1]), dim=2)
                                stereo_bgr = output_to_bgr(stereo_rgb)

                            ok, encoded = cv2.imencode(".jpg", stereo_bgr, jpeg_params)
                            if not ok:
                                continue

                            client.sendall(
                                FRAME_HEADER.pack(int(encoded.nbytes), capture_timestamp_ms)
                            )
                            client.sendall(memoryview(encoded))

                            frames += 1
                            now = time.perf_counter()
                            if now - report_time >= 2.0:
                                output_size = f"{stereo_bgr.shape[1]}x{stereo_bgr.shape[0]}"
                                print(
                                    f"Output: {frames / (now - report_time):.1f} FPS "
                                    f"({mode}, {output_size})"
                                )
                                frames = 0
                                report_time = now
                    except OSError as exc:
                        if not stop.is_set():
                            print(f"Unity disconnected: {exc}")
                    finally:
                        client.close()
                        client = None
        except KeyboardInterrupt:
            print("Stopping server")
        finally:
            stop.set()
            with frame_condition:
                frame_condition.notify_all()
            if client is not None:
                client.close()
            server.close()
            if capture_thread.is_alive():
                capture_thread.join(timeout=1.0)
    finally:
        cap.release()


if __name__ == "__main__":
    main()
