"""CPU regression for nonterminating power-cell ray walks. Run with unittest discover -s tests."""
import math
import multiprocessing
from types import SimpleNamespace
import unittest

import numpy as np
import torch
import warp as wp

from powerfoam.camera import WarpCamera
from powerfoam.ray_inference import make_ray_kernel, pack_ray_scene
from powerfoam.raytrace import RayTracer


def render_fixture(tracer, ratio_kernel, centers, radii, direction, expected_rgb):
    centers = torch.tensor(centers, dtype=torch.float32)
    radii = torch.tensor(radii, dtype=torch.float32)
    count = len(centers)
    owners, neighbors = torch.where(~torch.eye(count, dtype=torch.bool))
    offsets = torch.arange(count + 1, dtype=torch.int32) * (count - 1)
    power = 0.5 * (centers.square().sum(1) - radii.square())
    faces = torch.column_stack((centers[neighbors] - centers[owners], power[neighbors] - power[owners])).half()
    start = int(power.argmin())
    normals = torch.tensor([[0., 0., 1.]]).repeat(count, 1)
    sites = centers[:, None, :].half()
    heights = torch.zeros((count, 1), dtype=torch.float16)
    colors = torch.eye(3, dtype=torch.float16)[:count, None, :].contiguous()
    scene = pack_ray_scene(centers, radii, torch.ones(count), normals, sites, heights,
                           neighbors, offsets, faces, torch.float16, make_start_index=False)

    direction = np.asarray(direction, dtype=np.float32)
    right = np.cross(direction, np.array([0., 1., 0.] if direction[2] == 1. else [0., 0., 1.], dtype=np.float32))
    right /= np.linalg.norm(right)
    camera = WarpCamera()
    camera.eye = wp.vec3f(0.)
    camera.right = wp.vec3f(*right)
    camera.up = wp.vec3f(*np.cross(right, direction))
    camera.width = camera.height = 3

    for kernel in (tracer.benchmark_kernel, tracer.packed_kernel, tracer.fast_math_kernel, ratio_kernel):
        output = wp.full((3, 3), value=wp.vec3f(float("nan")), dtype=wp.vec3f)
        if kernel is tracer.benchmark_kernel:
            inputs = [camera, start, scene.spheres, scene.normals_density, sites, colors, heights,
                      scene.neighbors, offsets, faces, 0.01, output]
            threads = 64
        else:
            inputs = [camera, wp.array([start], dtype=wp.int32), scene.spheres, scene.normals_density,
                      scene.sites_height, colors, scene.neighbors, scene.offsets, scene.planes,
                      math.log(0.01), scene.height_bounds, 0, 0., 0, output, output]
            threads = 32
        wp.launch(kernel, dim=threads, inputs=inputs)
        frame = output.numpy()
        assert np.isfinite(frame).all(), kernel.key
        np.testing.assert_allclose(frame[1, 1], expected_rgb, atol=2e-5, err_msg=kernel.key)


def check_renders():
    with wp.ScopedDevice("cpu"):
        tracer = RayTracer(SimpleNamespace(num_texel_sites=1), "cpu", "half")
        ratio_kernel = make_ray_kernel("half", 1, face_chunk=4, face_ratios=True)
        # Rounding these three face normals to FP16 makes every step in 0 -> 1 -> 2 -> 0
        # look forward. The middle pixel misses all three spheres, so opacity cannot stop it.
        render_fixture(tracer, ratio_kernel,
                       [[0.67511046, 0.96053356, 1.62018001],
                        [0.43350312, 0.90487713, 1.74616027],
                        [0.79599488, 0.99987775, 1.55020118]],
                       [0.001] * 3, [0.31094655, 0.49149618, 0.81347632], [0., 0., 0.])
        # The axial ray sees the front half of each sphere. The second color checks
        # that a renderer still crosses a valid face and composites the next cell.
        alpha = -math.expm1(-0.25)
        render_fixture(tracer, ratio_kernel, [[0., 0., 2.], [0., 0., 4.]], [0.25, 0.25],
                       [0., 0., 1.], [alpha, (1. - alpha) * alpha, 0.])


class RayWalkTest(unittest.TestCase):
    def test_ray_walk_terminates_and_composites(self):
        # A regressed native CPU kernel cannot be interrupted by a Python exception.
        process = multiprocessing.get_context("spawn").Process(target=check_renders)
        process.start()
        try:
            process.join(timeout=90)
            self.assertFalse(process.is_alive(), "CPU renderer timed out on the power-cell traversal")
            self.assertEqual(process.exitcode, 0)
        finally:
            if process.is_alive():
                process.kill()
            process.join()
