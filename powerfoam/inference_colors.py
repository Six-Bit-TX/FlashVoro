# FlashVoro modifications to Power Foam. See NOTICE for attribution.
"""View-dependent Power Foam texel colors for a fixed scene."""

import math

import torch
import warp as wp


@wp.func
def unpack_signed_byte(word: wp.uint64, shift: int):
    return float(wp.int32((word >> wp.uint64(shift)) & wp.uint64(255)) - 128)


def make_packed_color_kernel(direction_count, dtype, cull_spheres=False, quantized=False):
    vec4s = wp.vec4h if dtype == torch.float16 else wp.vec4f
    vec3s = wp.vec3h if dtype == torch.float16 else wp.vec3f
    scalar = wp.float16 if dtype == torch.float16 else wp.float32

    @wp.kernel(
        enable_backward=False, module="powerfoam.inference_colors_int8" if quantized else None
    )
    def shade(
        points: wp.array(dtype=wp.vec3f),
        eye: wp.vec3f,
        forward: wp.vec3f,
        cutoff: float,
        axis_temp: wp.array2d(dtype=vec4s),
        values: wp.array2d(dtype=vec4s),
        words: wp.array2d(dtype=wp.int64),
        scales: wp.array(dtype=wp.float16),
        spheres: wp.array(dtype=wp.vec4f),
        texels_per_cell: int,
        right: wp.vec3f,
        up: wp.vec3f,
        output: wp.array(dtype=vec3s),
    ):
        i = wp.tid()
        if wp.static(cull_spheres):
            s = spheres[i // texels_per_cell]
            v = wp.vec3f(s[0], s[1], s[2]) - eye
            z = wp.dot(forward, v)
            # Each normalized side axis is perpendicular to the opposite pair
            # of frustum planes. Include the sphere radius projected onto the
            # plane normal, plus a small world-space rounding margin.
            side = wp.normalize(wp.cross(forward, up))
            top = wp.normalize(wp.cross(right, forward))
            tan_x = wp.dot(right, side)
            tan_y = wp.dot(up, top)
            pad = 1.0e-5 * (1.0 + wp.length(v))
            outside_x = (
                wp.abs(wp.dot(side, v)) > z * tan_x + s[3] * wp.sqrt(1.0 + tan_x * tan_x) + pad
            )
            outside_y = (
                wp.abs(wp.dot(top, v)) > z * tan_y + s[3] * wp.sqrt(1.0 + tan_y * tan_y) + pad
            )
            if outside_x or outside_y:
                output[i] = vec3s(scalar(0.5), scalar(0.5), scalar(0.5))
                return
        direction = wp.normalize(points[i] - eye)
        if wp.dot(direction, forward) < cutoff:
            output[i] = vec3s(scalar(0.5), scalar(0.5), scalar(0.5))
            return

        rgb_sum = wp.vec3f(0.0)
        weight_sum = float(0.0)
        for j in range(wp.static(direction_count)):
            if wp.static(quantized):
                bits = wp.uint64(words[j, i])
                axis = wp.vec3f(
                    unpack_signed_byte(bits, 0),
                    unpack_signed_byte(bits, 8),
                    unpack_signed_byte(bits, 16),
                ) * (1.0 / 127.0)
                rgb = wp.vec3f(
                    unpack_signed_byte(bits, 24),
                    unpack_signed_byte(bits, 32),
                    unpack_signed_byte(bits, 40),
                ) * float(scales[i])
                temperature = float(wp.cast(wp.uint16(bits >> wp.uint64(48)), wp.float16))
            else:
                packed = axis_temp[j, i]
                axis = wp.vec3f(float(packed[0]), float(packed[1]), float(packed[2]))
                temperature = float(packed[3])
                val = values[j, i]
                rgb = wp.vec3f(float(val[0]), float(val[1]), float(val[2]))
            w = wp.exp(-temperature * wp.length(direction - axis))
            weight_sum += w
            rgb_sum += w * rgb
        rgb = rgb_sum / weight_sum + wp.vec3f(0.5)
        output[i] = vec3s(
            scalar(wp.max(rgb[0], 0.0)), scalar(wp.max(rgb[1], 0.0)), scalar(wp.max(rgb[2], 0.0))
        )

    if quantized:
        shade.module.options["fast_math"] = True
    return shade


class PackedSphericalColors:
    """Pack angular attributes once; every requested camera gets freshly evaluated RGB."""

    @torch.no_grad()
    def __init__(self, texel_sites, axes, values, temperatures, *, quantized=False):
        self.shape = texel_sites.shape
        self.points = texel_sites.detach().reshape(-1, 3).contiguous()
        if self.points.dtype != torch.float32 or axes.dtype not in (torch.float16, torch.float32):
            raise ValueError(
                "Expected float32 positions and float16 or float32 directional attributes"
            )
        self.axis_temp = self.values = self.words = self.scales = None
        if quantized:
            if axes.dtype != torch.float16:
                raise ValueError(
                    "Angular int8 packing expects the half precision inference checkpoint"
                )
            self.words = torch.empty(temperatures.shape, device=axes.device, dtype=torch.int64)
            self.scales = torch.empty(axes.shape[1], dtype=torch.float16, device=axes.device)
            for start in range(0, axes.shape[1], 65536):
                block = slice(start, start + 65536)
                colors = values[:, block].float()
                # The single scale is shared by all directions/channels of one texel.
                scale = (colors.abs().amax(dim=(0, 2)) / 127).clamp_min(2**-24).half()
                self.scales[block] = scale
                a = (axes[:, block].float() * 127).round().clamp(-127, 127).to(torch.int64) + 128
                c = (colors / scale.float()[None, :, None]).round().clamp(-127, 127).to(
                    torch.int64
                ) + 128
                t = temperatures[:, block].contiguous().view(torch.int16).to(torch.int64) & 65535
                self.words[:, block] = (
                    a[..., 0]
                    | (a[..., 1] << 8)
                    | (a[..., 2] << 16)
                    | (c[..., 0] << 24)
                    | (c[..., 1] << 32)
                    | (c[..., 2] << 40)
                    | (t << 48)
                )
        else:
            self.axis_temp = torch.cat((axes, temperatures[..., None]), dim=-1).contiguous()
            self.values = torch.nn.functional.pad(values, (0, 1)).contiguous()
        self.kernel = make_packed_color_kernel(axes.shape[0], axes.dtype, quantized=quantized)
        self.frustum_kernel = make_packed_color_kernel(
            axes.shape[0], axes.dtype, cull_spheres=True, quantized=quantized
        )
        self.dtype = axes.dtype

    @torch.no_grad()
    def render(self, camera, spheres=None):
        """When analytic pinhole spheres are supplied, omit shading cells outside the view."""
        out = torch.empty((len(self.points), 3), device=self.points.device, dtype=self.dtype)
        if len(out):
            forward = torch.linalg.cross(camera.up, camera.right)
            forward = forward / torch.linalg.vector_norm(forward)
            tan_diagonal = math.hypot(
                float(torch.linalg.vector_norm(camera.up)),
                float(torch.linalg.vector_norm(camera.right)),
            )
            cutoff = math.cos(math.atan(tan_diagonal) + math.radians(10))
            kernel = self.kernel if spheres is None else self.frustum_kernel
            wp.launch(
                kernel,
                dim=len(out),
                inputs=[
                    self.points,
                    camera.eye,
                    forward,
                    cutoff,
                    self.axis_temp,
                    self.values,
                    self.words,
                    self.scales,
                    spheres.detach() if spheres is not None else None,
                    self.shape[1],
                    camera.right,
                    camera.up,
                    out,
                ],
                stream=wp.stream_from_torch(torch.cuda.current_stream(device=self.points.device)),
                block_dim=256,
            )
        return out.view(self.shape)
