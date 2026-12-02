"""Analytic ray-walk regression for the optional OptiX renderer."""
import math
import multiprocessing
from types import SimpleNamespace
import unittest

import torch

from powerfoam.optix import HardwareSphereRays
from powerfoam.optix.build import binary_directory
from powerfoam.ray_inference import pack_ray_scene


def cycle_scene():
    # Cells 1, 2 and 3 use the three-cell rounding witness from test_ray_walk,
    # translated so the center ray goes through cell 1. Cell 0 is a visible prefix.
    direction = torch.tensor([.31094655, .49149618, .81347632])
    direction /= direction.norm()
    centers = torch.tensor([[.93283975, 1.4744886, 2.4404292],
                            [1.5547329, 2.457481, 4.067382],
                            [1.3131256, 2.4018245, 4.193362],
                            [1.6756173, 2.496825, 3.997403]])
    radii = torch.tensor([.25, .25, .37395275, .15])
    neighbors = torch.tensor([1, 0, 2, 3, 1, 3, 1, 2], dtype=torch.int32)
    offsets = torch.tensor([0, 1, 4, 6, 8], dtype=torch.int32)
    owners = torch.arange(4).repeat_interleave(offsets.diff())
    centers64 = centers.double()
    power = (centers64.square().sum(1) - radii.double().square()) / 2
    planes = torch.column_stack((centers64[neighbors] - centers64[owners],
                                 power[neighbors] - power[owners])).half()
    return direction, centers, radii, neighbors, offsets, planes


def render_cycle():
    direction, centers, radii, neighbors, offsets, planes = (t.cuda() for t in cycle_scene())
    right = torch.linalg.cross(direction, centers.new_tensor([0., 0., 1.]))
    right /= right.norm()
    camera = SimpleNamespace(width=3, height=3, eye=torch.zeros_like(direction),
                             right=right, up=torch.linalg.cross(right, direction))
    # Along the center ray the two visible spheres are centered at t=3 and 5,
    # both radius 1/4, with unit density across their entire diameter.
    alpha = -math.expm1(-.5)
    expected = torch.zeros((3, 3, 3))
    expected[1, 1] = torch.tensor([alpha, (1. - alpha) * alpha, 0.])
    for count in (1, 8):
        sites = centers[:, None, :].expand(-1, count, -1)
        scene = pack_ray_scene(centers, radii, centers.new_tensor([1., 1., 0., 0.]),
                               direction.expand(4, -1), sites, centers.new_ones((4, count)),
                               neighbors, offsets, planes, torch.float16, make_start_index=False)
        colors = centers.new_zeros((4, count, 3), dtype=torch.float16)
        colors[0, :, 0] = 1.
        colors[1, :, 1] = 1.
        renderer = HardwareSphereRays(scene)
        image = renderer.render(camera, colors, threshold=0.).cpu()
        torch.testing.assert_close(image, expected, rtol=2e-4, atol=1e-5)


class OptixRayWalkTest(unittest.TestCase):
    def require_optix(self):
        if not torch.cuda.is_available():
            self.skipTest("Requires a CUDA GPU")
        directory = binary_directory()
        if not all((directory / name).is_file() for name in ("trace.so", "trace.ptx")):
            self.skipTest("Requires the OptiX adapter built for these sources")

    def test_packed_faces_cycle_and_clip_visible_segment(self):
        d, centers, radii, neighbors, offsets, planes = cycle_scene()
        d = d.double()
        # Each packed cell has exactly one outgoing face: 0 -> 1 -> 2 -> 3 -> 1.
        # Every dot is nonzero, so the zero-denominator fallback cannot mask the cycle.
        for cell, target in enumerate([1, 2, 3, 1]):
            edges = slice(offsets[cell], offsets[cell + 1])
            dots = planes[edges, :3].double() @ d
            self.assertTrue(torch.all(dots.abs() > 1e-6))
            self.assertEqual(neighbors[edges][dots > 0].tolist(), [target])
        first_exit = 2  # 1 -> 2
        offset = planes[first_exit, 3].double()
        packed_t = offset / torch.dot(planes[first_exit, :3].double(), d)
        exact_t = offset / torch.dot(centers[2].double() - centers[1].double(), d)
        along = centers[1].double() @ d
        self.assertLess(packed_t, along - radii[1])
        self.assertGreater(exact_t, along + radii[1])

    def test_cycle_replays_visible_prefix_and_completes(self):
        self.require_optix()
        # Run in a separate process so a regression in the unbounded GPU walk
        # cannot hang the test runner.
        child = multiprocessing.get_context("spawn").Process(target=render_cycle)
        child.start()
        try:
            child.join(timeout=45)
            self.assertFalse(child.is_alive(), "OptiX renderer timed out on a repeated cell")
            self.assertEqual(child.exitcode, 0)
        finally:
            if child.is_alive():
                child.kill()
            child.join()

    def test_three_cell_composite(self):
        self.require_optix()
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
