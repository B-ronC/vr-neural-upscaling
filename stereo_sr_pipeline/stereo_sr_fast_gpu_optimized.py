"""Low-latency stereo Real-ESRGAN sender for Unity.

The supplied version ran the x4 network at the full camera resolution and
then generated a 4x image only to resize it down to 2x.  The default here
feeds the same x4 network at half resolution, so its native output is the
desired 2x image.  This is the important performance mode for a GPU that is
already close to 100% SM utilization.

Use ``--model-input-scale 1.0 --output-scale 2.0`` when maximum image quality
is more important than frame rate.  The default ``0.5 / 2.0`` pair is the
fast 2x mode.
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
from realesrgan.archs.srvgg_arch import SRVGGNetCompact


DEVICE = torch.device("cuda")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Batched GPU stereo Real-ESRGAN server for Unity"
    )
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--port", type=int, default=5050)
    parser.add_argument(
        "--weights",
        type=Path,
        default=Path("weights/realesr-general-x4v3.pth"),
    )
    parser.add_argument(
        "--jpeg-quality",
        type=int,
        default=65,
        help="JPEG quality. 60-70 is a useful low-latency range.",
    )
    parser.add_argument(
        "--output-scale",
        type=float,
        default=2.0,
        help="Final scale relative to each camera eye (default: 2x).",
    )
    parser.add_argument(
        "--model-input-scale",
        type=float,
        default=None,
        help=(
            "Scale sent to the x4 model. Defaults to output-scale / 4. "
            "For best speed at 2x output, this is 0.5."
        ),
    )
    parser.add_argument(
        "--rotate",
        choices=("none", "90", "180", "270"),
        default="none",
    )
    parser.add_argument("--flip-y", action="store_true")
    parser.add_argument(
        "--mjpg",
        action="store_true",
        help="Ask DirectShow for MJPEG camera frames when supported.",
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Use torch.compile. The first inference can take a long time.",
    )
    parser.add_argument(
        "--compile-mode",
        choices=("default", "reduce-overhead", "max-autotune"),
        default="reduce-overhead",
    )
    parser.add_argument(
        "--no-channels-last",
        action="store_true",
        help="Disable channels-last convolution tensors if a driver rejects them.",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=2,
        help="Number of warmup inferences after the first frame.",
    )
    return parser.parse_args()


def rotate(frame: np.ndarray, mode: str) -> np.ndarray:
    if mode == "90":
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    if mode == "180":
        return cv2.rotate(frame, cv2.ROTATE_180)
    if mode == "270":
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return frame


def load_model(
    weights: Path,
    channels_last: bool,
    compile_model: bool,
    compile_mode: str,
) -> torch.nn.Module:
    if not weights.exists():
        raise FileNotFoundError(f"Missing model weights: {weights.resolve()}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")

    model = SRVGGNetCompact(
        num_in_ch=3,
        num_out_ch=3,
        num_feat=64,
        num_conv=32,
        upscale=4,
        act_type="prelu",
    )
    checkpoint = torch.load(weights, map_location="cpu")
    state = checkpoint.get("params_ema", checkpoint.get("params", checkpoint))
    model.load_state_dict(state, strict=True)
    model.eval().to(device=DEVICE, dtype=torch.float16)

    if channels_last:
        model = model.to(memory_format=torch.channels_last)

    if compile_model:
        if not hasattr(torch, "compile"):
            print("WARNING: this PyTorch build has no torch.compile; continuing normally")
        else:
            try:
                model = torch.compile(
                    model,
                    mode=compile_mode,
                    dynamic=False,
                )
                print(f"torch.compile enabled ({compile_mode})")
            except Exception as exc:  # pragma: no cover - driver/version dependent
                print(f"WARNING: torch.compile failed; continuing normally: {exc}")

    return model


class StereoPreprocessor:
    """Reusable CPU-pinned and GPU input buffers for one fixed camera shape."""

    def __init__(
        self,
        eye_width: int,
        eye_height: int,
        model_input_scale: float,
        channels_last: bool,
    ) -> None:
        self.source_eye_width = eye_width
        self.source_eye_height = eye_height
        self.model_width = max(1, int(round(eye_width * model_input_scale)))
        self.model_height = max(1, int(round(eye_height * model_input_scale)))

        self.resized_bgr = np.empty(
            (self.model_height, self.model_width * 2, 3), dtype=np.uint8
        )
        self.stereo_rgb = np.empty_like(self.resized_bgr)

        # Allocate pinned memory once instead of calling pin_memory() every frame.
        self.pinned_u8 = torch.empty(
            (2, self.model_height, self.model_width, 3),
            dtype=torch.uint8,
            pin_memory=True,
        )
        self.pinned_np = self.pinned_u8.numpy()
        self.gpu_u8 = torch.empty(
            self.pinned_u8.shape,
            dtype=torch.uint8,
            device=DEVICE,
        )
        memory_format = (
            torch.channels_last if channels_last else torch.contiguous_format
        )
        self.gpu_input = torch.empty(
            (2, 3, self.model_height, self.model_width),
            dtype=torch.float16,
            device=DEVICE,
            memory_format=memory_format,
        )

    @property
    def model_shape(self) -> tuple[int, int]:
        return self.model_height, self.model_width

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

        # Convert the stereo frame once, then copy both eye views into the
        # reusable pinned batch. This replaces two cvtColor calls, np.stack(),
        # and a fresh pinned allocation on every frame.
        cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB, dst=self.stereo_rgb)
        np.copyto(self.pinned_np[0], self.stereo_rgb[:, : self.model_width])
        np.copyto(self.pinned_np[1], self.stereo_rgb[:, self.model_width :])

        # The copies occur on the current CUDA stream, so no explicit sync is
        # needed before the model call.
        self.gpu_u8.copy_(self.pinned_u8, non_blocking=True)
        self.gpu_input.copy_(self.gpu_u8.permute(0, 3, 1, 2))
        self.gpu_input.mul_(1.0 / 255.0)
        return self.gpu_input


def split_stereo(frame: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Crop an odd final column and return the frame plus its eye dimensions."""
    eye_width = frame.shape[1] // 2
    if eye_width < 1 or frame.shape[0] < 1:
        raise ValueError(f"Camera frame is not a valid side-by-side image: {frame.shape}")
    return frame[:, : eye_width * 2], eye_width, frame.shape[0]


def output_to_bgr(stereo_rgb: torch.Tensor) -> np.ndarray:
    # This CPU transfer is intentionally the only synchronization point in the
    # frame path; JPEG encoding needs the final CPU image anyway.
    stereo_u8 = stereo_rgb.clamp_(0.0, 1.0).mul_(255.0).add_(0.5).to(torch.uint8)
    stereo_hwc = stereo_u8.permute(1, 2, 0).contiguous().cpu().numpy()
    return cv2.cvtColor(stereo_hwc, cv2.COLOR_RGB2BGR)


def open_camera(args: argparse.Namespace) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {args.camera}")

    if args.mjpg:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, args.fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def main() -> None:
    args = parse_args()
    if not 1 <= args.jpeg_quality <= 100:
        raise ValueError("--jpeg-quality must be between 1 and 100")
    if args.output_scale <= 0:
        raise ValueError("--output-scale must be positive")

    model_input_scale = args.model_input_scale
    if model_input_scale is None:
        model_input_scale = args.output_scale / 4.0
    if not 0 < model_input_scale <= 1.0:
        raise ValueError("--model-input-scale must be greater than 0 and at most 1")

    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")

    channels_last = not args.no_channels_last
    model = load_model(
        args.weights,
        channels_last=channels_last,
        compile_model=args.compile,
        compile_mode=args.compile_mode,
    )
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(
        f"Mode: model input {model_input_scale:.3f}x -> "
        f"output {args.output_scale:.3f}x, "
        f"channels_last={channels_last}"
    )

    cap = open_camera(args)
    print(
        "Camera: "
        f"{int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
        f"{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}"
    )

    newest: list[np.ndarray | None] = [None]
    frame_lock = threading.Lock()
    stop = threading.Event()

    def capture_loop() -> None:
        while not stop.is_set():
            ok, frame = cap.read()
            if ok:
                with frame_lock:
                    newest[0] = frame

    capture_thread = threading.Thread(target=capture_loop, daemon=True)
    capture_thread.start()

    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("127.0.0.1", args.port))
    server.listen(1)

    client: socket.socket | None = None
    preprocessor: StereoPreprocessor | None = None
    warmed_up = False
    try:
        print(f"Waiting for Unity on 127.0.0.1:{args.port}...")
        client, address = server.accept()
        if address[0] != "127.0.0.1":
            raise RuntimeError("Only localhost Unity connections are allowed")
        client.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        print("Unity connected")

        frames = 0
        report_time = time.perf_counter()
        with torch.inference_mode():
            while not stop.is_set():
                with frame_lock:
                    frame = newest[0]
                    newest[0] = None
                if frame is None:
                    time.sleep(0.0005)
                    continue

                frame = rotate(frame, args.rotate)
                if args.flip_y:
                    frame = cv2.flip(frame, 0)
                frame, eye_width, eye_height = split_stereo(frame)

                if (
                    preprocessor is None
                    or preprocessor.source_eye_width != eye_width
                    or preprocessor.source_eye_height != eye_height
                ):
                    preprocessor = StereoPreprocessor(
                        eye_width,
                        eye_height,
                        model_input_scale,
                        channels_last=channels_last,
                    )
                    warmed_up = False

                batch = preprocessor.make_input(frame)

                # Compile/autotune before displaying the first frame so the
                # one-time setup cost does not become a visible teleoperation
                # hitch. The actual frame below is then measured normally.
                if not warmed_up:
                    for _ in range(max(0, args.warmup)):
                        _ = model(batch)
                    torch.cuda.synchronize()
                    warmed_up = True

                output = model(batch)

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
                ok, encoded = cv2.imencode(
                    ".jpg",
                    stereo_bgr,
                    [cv2.IMWRITE_JPEG_QUALITY, args.jpeg_quality],
                )
                if not ok:
                    continue

                client.sendall(struct.pack("<I", int(encoded.nbytes)))
                client.sendall(memoryview(encoded))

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
        if capture_thread.is_alive():
            capture_thread.join(timeout=1.0)
        cap.release()


if __name__ == "__main__":
    main()
