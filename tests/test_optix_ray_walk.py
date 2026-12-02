"""Analytic ray-walk regression for the optional OptiX renderer."""
import math
from types import SimpleNamespace
import unittest

import torch

from powerfoam.optix import HardwareSphereRays
from powerfoam.optix.build import binary_directory
from powerfoam.ray_inference import pack_ray_scene


class OptixRayWalkTest(unittest.TestCase):
    def test_three_cell_composite(self):
        if not torch.cuda.is_available():
            self.skipTest("Requires a CUDA GPU")
        directory = binary_directory()
        if not all((directory / name).is_file() for name in ("trace.so", "trace.ptx")):
            self.skipTest("Requires the OptiX adapter built for these sources")

        centers = torch.tensor([[0., 0., z] for z in (4., 4.5, 5.)], device="cuda")
        radii = torch.full((3,), 0.4, device="cuda")
        density = torch.ones(3, device="cuda")
        normals = torch.tensor([[0., 0., 1.]], device="cuda").expand(3, -1)
        neighbors = torch.tensor([1, 0, 2, 1], dtype=torch.int32, device="cuda")
        offsets = torch.tensor([0, 1, 3, 4], dtype=torch.int32, device="cuda")
        # Keep the bisector offsets but poison the cached normals. A renderer
        # using them for direction would lose the second and third segments.
        planes = torch.zeros((4, 4), dtype=torch.float16, device="cuda")
        planes[:, 3] = planes.new_tensor([2.125, -2.125, 2.375, -2.375])
        camera = SimpleNamespace(width=3, height=3, eye=centers.new_zeros(3),
                                 right=centers.new_tensor([-1., 0., 0.]),
                                 up=centers.new_tensor([0., 1., 0.]))
        # Bisectors at 4.25 and 4.75 clip the center ray into lengths
        # 0.65, 0.50 and 0.65. Unit density gives T(t) = exp(-t).
        expected = torch.zeros((3, 3, 3))
        expected[1, 1] = torch.tensor([
            1. - math.exp(-.65),
            math.exp(-.65) - math.exp(-1.15),
            math.exp(-1.15) - math.exp(-1.80),
        ])
        for count in (1, 8):  # Generic and specialized OptiX kernels
            with self.subTest(sites=count):
                sites = centers[:, None, :].expand(-1, count, -1)
                scene = pack_ray_scene(centers, radii, density, normals, sites, centers.new_ones((3, count)),
                                       neighbors, offsets, planes, torch.float16, make_start_index=False)
                colors = torch.eye(3, device="cuda", dtype=torch.float16)[:, None, :].expand_as(sites).contiguous()
                renderer = HardwareSphereRays(scene)
                image = renderer.render(camera, colors, threshold=0).cpu()
                torch.testing.assert_close(image, expected, rtol=1e-5, atol=1e-6)
