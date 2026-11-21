"""Regresiones de evaluación con Block CPU y modelo en otro dispositivo."""
from __future__ import annotations

import os
import sys
import unittest

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import data as DT  # noqa: E402
import evaluate as EV  # noqa: E402


class TestPerspectiveDeviceAlignment(unittest.TestCase):
    def test_cpu_perspective_preserves_values_and_device(self):
        rows = torch.arange(2 * 3 * 2 * 4, dtype=torch.float32).reshape(2, 3, 2, 4)
        got = DT.persp(rows, torch.tensor([0, 1]))
        expected = torch.stack((rows[0], rows[1].flip(-2)))
        self.assertTrue(torch.equal(got, expected))
        self.assertEqual(got.device, rows.device)

    def test_sampling_generator_follows_model_not_block(self):
        model = torch.nn.Linear(2, 2)
        generator = EV.model_generator(model, 17)
        self.assertEqual(str(generator.device), "cpu")
        sample = torch.rand((2,), generator=generator, device=next(model.parameters()).device)
        self.assertEqual(sample.device, next(model.parameters()).device)

    @unittest.skipUnless(torch.cuda.is_available() and os.environ.get("E1_RUN_GPU_REGRESSION") == "1",
                         "CUDA regression opt-in para no competir con CAL local")
    def test_cross_device_port_mask_follows_rows(self):
        cpu_rows = torch.arange(16, dtype=torch.float32).reshape(2, 2, 4)
        cuda_ports = torch.tensor([0, 1], device="cuda")
        got_cpu = DT.persp(cpu_rows, cuda_ports)
        self.assertEqual(got_cpu.device.type, "cpu")
        self.assertTrue(torch.equal(got_cpu[1], cpu_rows[1].flip(-2)))

        cuda_rows = cpu_rows.cuda()
        cpu_ports = torch.tensor([0, 1])
        got_cuda = DT.persp(cuda_rows, cpu_ports)
        self.assertEqual(got_cuda.device.type, "cuda")
        self.assertTrue(torch.equal(got_cuda.cpu(), got_cpu))

        model = torch.nn.Linear(2, 2).cuda()
        generator = EV.model_generator(model, 17)
        self.assertEqual(generator.device.type, "cuda")
        torch.rand((2,), generator=generator, device="cuda")


if __name__ == "__main__":
    unittest.main()
