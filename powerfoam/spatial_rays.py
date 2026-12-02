# FlashVoro modifications to Power Foam. See NOTICE for attribution.
"""Alternative full-resolution ray renderers for a frozen regular triangulation."""

from dataclasses import replace

import torch
import warp as wp

from .camera import WarpCamera
from .inference_colors import PackedSphericalColors
from .spatial_order import morton_order, reorder_packed_raster


SPATIAL_RAY_MODES = ("rtx-int8", "tiled-int8", "morton-rtx-int8", "morton-tiled-int8")


@torch.no_grad()
def compile_bin_scene(scene):
    """Retain the faces that can clip an active cell's support sphere."""
    active = (scene.normals_density[:, 3] >= 0.001).nonzero().flatten()
    counts = scene.offsets.diff()
    rows = torch.arange(len(counts), device=counts.device)
    owners = torch.repeat_interleave(rows, counts.long(), output_size=scene.neighbors.numel())
    keep = torch.empty_like(owners, dtype=torch.bool)
    for begin in range(0, len(owners), 1 << 20):
        end = min(begin + (1 << 20), len(owners))
        ids = owners[begin:end]
        spheres = scene.spheres[ids]
        # Use the actual encoded half-precision planes for this decision.
        planes = scene.planes[begin:end].float()
        origin = (spheres[:, :3] * planes[:, :3]).sum(-1)
        extent = spheres[:, 3] * torch.linalg.vector_norm(planes[:, :3], dim=1)
        margin = 2.e-5 * (1.0 + origin.abs() + planes[:, 3].abs() + extent)
        inside = origin + extent + margin < planes[:, 3]
        keep[begin:end] = (scene.normals_density[ids, 3] >= 0.001) & ~inside
    counts = torch.bincount(owners[keep], minlength=len(counts))[active]
    offsets = torch.cat((scene.offsets[:1], counts.cumsum(0).to(torch.int32)))
    packed = replace(scene, spheres=scene.spheres[active], normals_density=scene.normals_density[active],
                     sites_height=scene.sites_height[active], height_bounds=scene.height_bounds[active],
                     offsets=offsets, planes=scene.planes[:len(owners)][keep], neighbors=scene.neighbors[:0],
                     start_index=None)
    return packed, active


def make_conservative_project(tile_width):
    """Project support spheres onto pinhole pixel centers, including near-plane crossings."""

    @wp.kernel(enable_backward=False)
    def project(camera: WarpCamera, spheres: wp.array(dtype=wp.vec4f),
                boxes: wp.array(dtype=wp.vec4i), obbs: wp.array2d(dtype=wp.vec3f),
                depths: wp.array(dtype=wp.int32), counts: wp.array(dtype=wp.int32)):
        i = wp.tid()
        s = spheres[i]
        v = wp.vec3f(s[0], s[1], s[2]) - camera.eye
        radius = s[3]
        counts[i + 1] = 0
        # The published ray renderer itself ignores spheres whose centers are this close.
        if wp.length(v) < 4.0 * radius:
            return
        forward = wp.normalize(wp.cross(camera.up, camera.right))
        z = wp.dot(forward, v)
        pad = 1.e-5 * (1.0 + wp.length(v))
        if z + radius < -pad:
            return
        # The dual axes allow nonorthogonal up/right vectors as in get_ray_dir().
        xd = wp.cross(forward, camera.up)
        yd = wp.cross(camera.right, forward)
        xd = xd / wp.dot(camera.right, xd)
        yd = yd / wp.dot(camera.up, yd)
        x = wp.dot(v, xd)
        y = wp.dot(v, yd)
        xx = wp.length_sq(xd)
        yy = wp.length_sq(yd)
        # Each pair of image sides is a pair of planes through the eye.
        if wp.abs(x) - z > (radius + pad) * wp.sqrt(xx + 1.0):
            return
        if wp.abs(y) - z > (radius + pad) * wp.sqrt(yy + 1.0):
            return
        xmin = int(0)
        ymin = int(0)
        xmax = camera.width - 1
        ymax = camera.height - 1
        if z > radius + pad:
            # Tangent slopes solve (axis_center - slope*z)^2 = r² (axis² + slope²).
            denom = (z - radius) * (z + radius)
            mx = radius * wp.sqrt(x * x + xx * denom)
            my = radius * wp.sqrt(y * y + yy * denom)
            ux0 = wp.clamp((x * z - mx) / denom, -2.0, 2.0)
            ux1 = wp.clamp((x * z + mx) / denom, -2.0, 2.0)
            uy0 = wp.clamp((y * z - my) / denom, -2.0, 2.0)
            uy1 = wp.clamp((y * z + my) / denom, -2.0, 2.0)
            xmin = wp.max(0, int(wp.ceil((ux0 + 1.0) * 0.5 * float(xmax) - 0.25)))
            ymin = wp.max(0, int(wp.ceil((1.0 - uy1) * 0.5 * float(ymax) - 0.25)))
            xmax = wp.min(xmax, int(wp.floor((ux1 + 1.0) * 0.5 * float(xmax) + 0.25)))
            ymax = wp.min(ymax, int(wp.floor((1.0 - uy0) * 0.5 * float(ymax) + 0.25)))
            if xmin > xmax or ymin > ymax:
                return
        x0 = xmin // tile_width
        x1 = xmax // tile_width
        y0 = ymin // tile_width
        y1 = ymax // tile_width
        boxes[i] = wp.vec4i(x0, x1, y0, y1)
        depths[i] = wp.cast(wp.dot(v, v) - radius * radius, wp.int32)
        counts[i + 1] = (x1 - x0 + 1) * (y1 - y0 + 1)

    return project


@torch.no_grad()
def prepare_spatial_rays(rasterizer, scene, texel_sites, axes, values, temperatures, mode):
    """Build a camera-independent acceleration structure and angular material."""
    if mode not in SPATIAL_RAY_MODES:
        raise ValueError(f"Unknown regular-graph ray renderer {mode}")
    tiled = "tiled" in mode
    if tiled and not rasterizer.args.is_pinhole:
        raise ValueError("The tile-binned regular-graph ray renderer requires a pinhole camera")
    order = None
    if mode.startswith("morton-"):
        order = morton_order(scene.spheres[:, :3])
        scene = reorder_packed_raster(scene, order)
    if tiled:
        from .rasterize import TILE_WIDTH
        scene, active = compile_bin_scene(scene)
        order = active if order is None else order[active]
        rasterizer.rectangle_project = make_conservative_project(TILE_WIDTH)
    if order is not None:
        n = texel_sites.shape[1]
        texel_order = (order[:, None] * n + torch.arange(n, device=order.device)).flatten()
        axes = axes[:, texel_order]
        values = values[:, texel_order]
        temperatures = temperatures[:, texel_order]
        texel_sites = texel_sites[order]
    shader = PackedSphericalColors(texel_sites, axes, values, temperatures, quantized=True)
    hardware = None
    if not tiled:
        from .optix import HardwareSphereRays
        hardware = HardwareSphereRays(scene)

    @torch.no_grad()
    def render(camera, start=None, threshold=1.e-2):
        rgb = shader.render(camera, scene.spheres)
        if hardware is not None:
            return hardware.render(camera, rgb, threshold)
        return rasterizer.render_prepared(camera, scene, rgb, threshold, rectangle_bins=True)

    return render
