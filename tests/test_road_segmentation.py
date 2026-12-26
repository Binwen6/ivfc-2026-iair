"""Check the CPU default and strict CUDA failure/evidence boundary without a GPU."""

import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from longtail_drive.agent import Agent
from longtail_drive.perception.edge_fusion import EMPTY, FusionEvidence
from longtail_drive.perception.road_segmentation import (
    CPU_PROVIDER,
    CUDA_PROVIDER,
    STRICT_CUDA,
    YolopCudaError,
    YolopRoad,
)


def kernel(op, provider):
    return dict(cat="Node", name=f"{op}_kernel_time", args=dict(op_name=op, provider=provider))


class YolopProviderTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((90, 160, 4), dtype=np.uint8)
        self.session = Mock()
        self.session.get_inputs.return_value = [SimpleNamespace(name="image", shape=(1, 3, 320, 320))]
        self.session.get_outputs.return_value = [SimpleNamespace(name="drive_area_seg")]
        self.session.run.return_value = [np.zeros((1, 2, 320, 320), dtype=np.float32)]
        self.ort = SimpleNamespace(
            get_available_providers=lambda: [CUDA_PROVIDER, CPU_PROVIDER],
            SessionOptions=SimpleNamespace,
            InferenceSession=Mock(return_value=self.session),
        )
        runtime = patch.dict("sys.modules", onnxruntime=self.ort)
        runtime.start()
        self.addCleanup(runtime.stop)

    def test_cpu_default_preserves_session_preprocessing_and_result(self):
        self.session.get_providers.return_value = [CPU_PROVIDER]
        road = YolopRoad("weights.onnx")
        self.assertEqual(self.ort.InferenceSession.call_args.kwargs["providers"], [CPU_PROVIDER])
        self.assertFalse(hasattr(self.ort.InferenceSession.call_args.kwargs["sess_options"], "enable_profiling"))
        np.testing.assert_array_equal(road.road(self.image), np.zeros(self.image.shape[:2]))
        self.assertEqual(road.forward_count, 1)
        self.assertEqual(self.session.run.call_args.args[1]["image"].shape, (1, 3, 320, 320))
        self.session.end_profiling.assert_not_called()

    def test_strict_rejects_advertised_cuda_that_initializes_on_cpu(self):
        self.session.get_providers.return_value = [CPU_PROVIDER]
        with self.assertRaisesRegex(YolopCudaError, "could not load provider"):
            YolopRoad("weights.onnx", STRICT_CUDA)

    def profile(self, events):
        self.session.get_providers.return_value = [CUDA_PROVIDER, CPU_PROVIDER]
        road = YolopRoad("weights.onnx", STRICT_CUDA)
        path = Path(road._profile_dir.name) / "actual-ort-profile.json"
        path.write_text(json.dumps(events), encoding="utf-8")
        self.session.end_profiling.return_value = str(path)
        return road

    def test_strict_proves_learned_cuda_once_and_counts_real_forwards(self):
        road = self.profile([kernel("FusedConv", CUDA_PROVIDER), kernel("Shape", CPU_PROVIDER)])
        self.session.disable_fallback.assert_called_once()
        road.road(self.image)
        road.road(self.image)
        self.session.end_profiling.assert_called_once()
        self.assertEqual(road.forward_count, 2)
        self.assertEqual(road.cuda_evidence, dict(kernels={CUDA_PROVIDER: 1, CPU_PROVIDER: 1}, cuda_convolutions=1))

    def test_strict_rejects_no_learned_cuda_and_partial_learned_cpu(self):
        for events in (
            [kernel("MemcpyFromHost", CUDA_PROVIDER), kernel("Conv", CPU_PROVIDER)],
            [kernel("Conv", CUDA_PROVIDER), kernel("Gemm", CPU_PROVIDER)],
        ):
            with self.subTest(events=events):
                road = self.profile(events)
                with self.assertRaises(YolopCudaError):
                    road.road(self.image)
                self.assertEqual(road.forward_count, 0)

    def test_strict_fusion_runtime_error_is_reported(self):
        detector = Mock()
        detector.road.side_effect = YolopCudaError("model failure")
        fuse = FusionEvidence(Mock(), detector)
        packet = dict(valid=True, frame_id=1, timestamp=0.0, data=self.image)
        request = dict(frame_id=1, simulation_time=0.0, sensors=dict(front=packet, lidar=packet))
        args = (request, 0.0, np.zeros(2), 0.0, Mock(), 0.0, dict(free=1), dict(height=90, width=160), Mock())
        agent = Agent()
        agent.trace = Mock()
        agent._run_step = lambda _: fuse.update(*args)
        with self.assertRaisesRegex(YolopCudaError, "model failure"):
            agent.run_step(request)
        self.assertEqual(agent.trace.write.call_args.args[0]["ev"], "work_zone_yolop_error")
        self.assertIs(fuse.road, detector)

        detector.road.side_effect = ValueError("legacy provider failure")
        fuse.reset()
        with patch("longtail_drive.perception.edge_fusion.patch_features", return_value=(EMPTY, np.empty((0, 17)))):
            fuse.weights.scores.return_value = np.empty(0)
            fuse.weights.threshold = 0.9
            _, status, count = fuse.update(*args)
        self.assertEqual((status, count), ("yolop-disabled", 0))
        self.assertIsNone(fuse.road)
