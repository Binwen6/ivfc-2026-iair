"""YOLOP road-edge proposals corroborated by synchronized LiDAR and camera history."""

import json
import time
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

NO_POINTS = np.empty((0, 2))
CUDA_PROVIDER = "CUDAExecutionProvider"
CPU_PROVIDER = "CPUExecutionProvider"
STRICT_CUDA = "cuda-strict"


class YolopCudaError(RuntimeError):
    """Strict CUDA mode failed to initialize or run the trained road model."""


def _cuda_profile_evidence(events):
    kernels = Counter()
    cpu_learned = Counter()
    cuda_convolutions = 0
    for event in events:
        if event.get("cat") != "Node" or not event.get("name", "").endswith("_kernel_time"):
            continue
        args = event.get("args", {})
        provider, op = args.get("provider"), args.get("op_name", "")
        if not provider:
            continue
        kernels[provider] += 1
        learned = any(name in op.lower() for name in ("conv", "gemm", "matmul"))
        if provider == CUDA_PROVIDER and "conv" in op.lower():
            cuda_convolutions += 1
        elif provider == CPU_PROVIDER and learned:
            cpu_learned[op] += 1
    if not cuda_convolutions:
        raise YolopCudaError("YOLOP profiling did not observe a learned CUDA convolution")
    if cpu_learned:
        raise YolopCudaError(f"YOLOP profiling observed learned kernels on CPU: {dict(cpu_learned)}")
    return dict(kernels=dict(kernels), cuda_convolutions=cuda_convolutions)


class YolopRoad:
    def __init__(self, model_path, provider="cpu", threads=2):
        self.strict_cuda = provider == "cuda-strict"
        self.cuda_evidence = None
        self.forward_count = 0
        self.last_forward_ms = None
        self._profile_dir = None
        try:
            self._initialize(model_path, provider, threads)
        except Exception as error:
            self._cleanup_profile()
            if self.strict_cuda:
                raise YolopCudaError(f"YOLOP strict CUDA initialization failed: {error}") from error
            raise

    def _initialize(self, model_path, provider, threads):
        self.output = "drive_area_seg"
        if provider == "opencv":
            self.net = cv2.dnn.readNetFromONNX(model_path)
            self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
            if self.output not in self.net.getUnconnectedOutLayersNames():
                raise ValueError("Expected the official YOLOP drive_area_seg output")
            self.height = self.width = 320
            self.provider = "OpenCV-DNN-CPU"
            return
        import onnxruntime as ort

        providers = {"cpu": CPU_PROVIDER, "cuda": CUDA_PROVIDER, "cuda-strict": CUDA_PROVIDER}
        requested = providers[provider]
        if requested not in ort.get_available_providers():
            raise ValueError(f"YOLOP provider unavailable: {requested}")
        options = ort.SessionOptions()
        options.intra_op_num_threads = max(1, threads)
        options.inter_op_num_threads = 1
        if self.strict_cuda:
            self._profile_dir = TemporaryDirectory(prefix="longtail-road-")
            options.enable_profiling = True
            options.profile_file_prefix = str(Path(self._profile_dir.name) / "kernels")
        self.session = ort.InferenceSession(
            model_path, sess_options=options, providers=list(dict.fromkeys((requested, CPU_PROVIDER)))
        )
        if self.session.get_providers()[0] != requested:
            raise ValueError(f"YOLOP could not load provider: {requested}")
        self.session.disable_fallback()
        self.provider = requested
        (model_input,) = self.session.get_inputs()
        self.name = model_input.name
        self.height, self.width = model_input.shape[-2:]
        if (
            not isinstance(self.width, int)
            or not isinstance(self.height, int)
            or not 160 <= self.width <= 1280
            or not 160 <= self.height <= 1280
        ):
            raise ValueError(f"YOLOP requires a supported fixed input, got {model_input.shape}")
        outputs = {output.name for output in self.session.get_outputs()}
        if self.output not in outputs:
            raise ValueError(f"Expected the official YOLOP drive_area_seg output, got {sorted(outputs)}")

    def _cleanup_profile(self):
        if self._profile_dir is not None:
            self._profile_dir.cleanup()
            self._profile_dir = None

    def _verify_cuda_forward(self):
        if self.cuda_evidence is not None:
            return
        # ORT can keep shape operations on the host. Profile the graph to prove
        # the learned kernels really ran on CUDA and did not fall back to CPU.
        try:
            profile = Path(self.session.end_profiling())
            self.cuda_evidence = _cuda_profile_evidence(json.loads(profile.read_text(encoding="utf-8")))
        finally:
            self._cleanup_profile()

    def road(self, image):
        try:
            return self._road(image)
        except YolopCudaError:
            raise
        except Exception as error:
            if self.strict_cuda:
                raise YolopCudaError(f"YOLOP strict CUDA forward failed: {error}") from error
            raise

    def vehicle_score(self, image, u, v, pixels_per_metre):
        """Inspect the already packaged det_out head in a projected square crop.

        A negative detection is never evidence of free road. The segmentation
        path, its preprocessing, and its frame counter remain unchanged.
        """
        if not hasattr(self, "session") or not any(x.name == "det_out" for x in self.session.get_outputs()):
            return None
        image = np.asarray(image)
        if image.ndim != 3 or image.shape[2] not in (3, 4):
            return None
        h, w = image.shape[:2]
        side = min(h, w, 512)
        if side < 160 or not (0 <= u < w and 0 <= v < h):
            return None
        x = int(np.clip(round(u - side * 0.5), 0, w - side))
        y = int(np.clip(round(v - side * 0.5), 0, h - side))
        crop = image[y : y + side, x : x + side, :3]
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        a = cv2.resize(rgb, (self.width, self.height), interpolation=cv2.INTER_AREA).astype(np.float32)
        a = (a / 255.0 - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
        tensor = np.ascontiguousarray(a.transpose(2, 0, 1)[None])
        try:
            result = self.session.run(["det_out"], {self.name: tensor})[0]
            if self.strict_cuda:
                self._verify_cuda_forward()
        except Exception as err:
            if self.strict_cuda:
                raise YolopCudaError("YOLOP CUDA detection failed") from err
            return None
        if result.ndim != 3 or result.shape[0] != 1 or result.shape[2] != 6 or not np.isfinite(result).all():
            return None
        cx, cy, width, height, obj, cls = result[0].T
        dx = np.abs(x + cx * side / self.width - u)
        dy = np.abs(y + cy * side / self.height - v)
        bw = width * side / self.width
        bh = height * side / self.height
        near = (dx <= 0.55 * bw + 6.0) & (dy <= 0.58 * bh + 6.0)
        size = (
            (bw >= pixels_per_metre * 0.55)
            & (bw <= pixels_per_metre * 6.2)
            & (bh >= pixels_per_metre * 0.45)
            & (bh <= pixels_per_metre * 4.0)
        )
        return float(np.max((obj * cls)[near & size], initial=0.0))

    def _road(self, image):
        oh, ow = image.shape[:2]
        scale = min(self.width / ow, self.height / oh)
        wh = round(ow * scale), round(oh * scale)
        x, y = (self.width - wh[0]) // 2, (self.height - wh[1]) // 2
        canvas = np.full((self.height, self.width, 3), 114, np.uint8)
        rgb = cv2.cvtColor(image, cv2.COLOR_BGRA2RGB if image.shape[2] == 4 else cv2.COLOR_BGR2RGB)
        canvas[y : y + wh[1], x : x + wh[0]] = cv2.resize(rgb, wh, interpolation=cv2.INTER_AREA)
        pixels = canvas.astype(np.float32) / 255.0
        pixels -= np.array([0.485, 0.456, 0.406], dtype=np.float32)
        pixels /= np.array([0.229, 0.224, 0.225], dtype=np.float32)
        tensor = np.ascontiguousarray(pixels.transpose(2, 0, 1)[None])
        started = time.perf_counter()
        if self.provider == "OpenCV-DNN-CPU":
            self.net.setInput(tensor)
            result = self.net.forward(self.output)
        else:
            (result,) = self.session.run([self.output], {self.name: tensor})
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        if result.shape != (1, 2, self.height, self.width) or not np.isfinite(result).all():
            raise ValueError(f"Invalid YOLOP road segmentation shape or values: {result.shape}")
        if self.strict_cuda:
            self._verify_cuda_forward()
        score = result[0, 1] - result[0, 0]
        score = score[y : y + wh[1], x : x + wh[0]]
        mask = cv2.resize(score, (ow, oh), interpolation=cv2.INTER_LINEAR)
        self.forward_count += 1
        self.last_forward_ms = elapsed_ms
        return mask
