# FlashVoro modifications to Power Foam. See NOTICE for attribution.
"""Differentiate Power Foam directional colors directly in checkpoint parameter layout."""

import math

import torch
import triton
import triton.language as tl


@triton.jit
def _raw_color_kernel(
    points,
    axes,
    colors,
    output,
    sums,
    grad_output,
    grad_axes,
    grad_colors,
    count,
    eye_x,
    eye_y,
    eye_z,
    front_x,
    front_y,
    front_z,
    fov_cos,
    DOF: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BACKWARD: tl.constexpr,
    LARGE: tl.constexpr,
):
    # One row per texture site, one lane per learned direction. Adjacent sites'
    # raw parameters are adjacent in memory in both the checkpoint and Adam.
    group = tl.program_id(0)
    if LARGE:
        group = group.to(tl.int64)
    sites = group * BLOCK_S + tl.arange(0, BLOCK_S)
    lobes = tl.arange(0, BLOCK_D)
    valid = sites < count
    point_offset = sites * 3
    x = tl.load(points + point_offset, valid, 0) - eye_x
    y = tl.load(points + point_offset + 1, valid, 0) - eye_y
    z = tl.load(points + point_offset + 2, valid, 0) - eye_z
    length = tl.sqrt(x * x + y * y + z * z)
    inv = tl.where(length > 0, 1.0 / length, 0.0)
    x, y, z = x * inv, y * inv, z * inv
    visible = valid & ((x * front_x + y * front_y + z * front_z) >= fov_cos)

    if BACKWARD:
        red = tl.load(output + point_offset, valid, 0)
        green = tl.load(output + point_offset + 1, valid, 0)
        blue = tl.load(output + point_offset + 2, valid, 0)
        gr = tl.load(grad_output + point_offset, visible & (red > 0), 0)
        gg = tl.load(grad_output + point_offset + 1, visible & (green > 0), 0)
        gb = tl.load(grad_output + point_offset + 2, visible & (blue > 0), 0)
        visible = visible & ((gr != 0) | (gg != 0) | (gb != 0))

    params = (sites[:, None] * DOF + lobes[None, :]) * 3
    active = visible[:, None] & (lobes[None, :] < DOF)
    ax = tl.load(axes + params, active, 0)
    ay = tl.load(axes + params + 1, active, 0)
    az = tl.load(axes + params + 2, active, 0)
    temperature = tl.sqrt(ax * ax + ay * ay + az * az)
    inv_temperature = tl.where(temperature > 0, 1.0 / temperature, 0.0)
    ux, uy, uz = ax * inv_temperature, ay * inv_temperature, az * inv_temperature
    dx, dy, dz = x[:, None] - ux, y[:, None] - uy, z[:, None] - uz
    dist = tl.sqrt(dx * dx + dy * dy + dz * dz)
    weight = tl.where(active, tl.exp(-temperature * dist), 0.0)
    r = tl.load(colors + params, active, 0)
    g = tl.load(colors + params + 1, active, 0)
    b = tl.load(colors + params + 2, active, 0)

    if BACKWARD:
        denom = tl.load(sums + sites, visible, 1.0)
        ratio = weight / denom[:, None]
        # The released custom backward prunes directions below this weight.
        ratio = tl.where(active & (ratio >= 1e-3), ratio, 0.0)
        grad_log_weight = ratio * (
            (r - (red[:, None] - 0.5)) * gr[:, None]
            + (g - (green[:, None] - 0.5)) * gg[:, None]
            + (b - (blue[:, None] - 0.5)) * gb[:, None]
        )
        # Differentiate u = a/||a|| and temperature = ||a|| in registers.
        # At coincident directions (a non-differentiable distance) use zero subgradient.
        d_dot_u = dx * ux + dy * uy + dz * uz
        inv_dist = tl.where((dist > 0) & (temperature > 0), 1.0 / dist, 0.0)
        normal_component = -dist - d_dot_u * inv_dist
        store = valid[:, None] & (lobes[None, :] < DOF)
        tl.store(
            grad_axes + params,
            grad_log_weight * (dx * inv_dist + ux * normal_component),
            store,
        )
        tl.store(
            grad_axes + params + 1,
            grad_log_weight * (dy * inv_dist + uy * normal_component),
            store,
        )
        tl.store(
            grad_axes + params + 2,
            grad_log_weight * (dz * inv_dist + uz * normal_component),
            store,
        )
        tl.store(grad_colors + params, ratio * gr[:, None], store)
        tl.store(grad_colors + params + 1, ratio * gg[:, None], store)
        tl.store(grad_colors + params + 2, ratio * gb[:, None], store)
    else:
        denom = tl.sum(weight, 1)
        inv_sum = tl.where(denom > 0, 1.0 / denom, 0.0)
        tl.store(sums + sites, denom, valid)
        tl.store(
            output + point_offset,
            tl.maximum(0.5 + tl.sum(weight * r, 1) * inv_sum, 0),
            valid,
        )
        tl.store(
            output + point_offset + 1,
            tl.maximum(0.5 + tl.sum(weight * g, 1) * inv_sum, 0),
            valid,
        )
        tl.store(
            output + point_offset + 2,
            tl.maximum(0.5 + tl.sum(weight * b, 1) * inv_sum, 0),
            valid,
        )


class _RawColor(torch.autograd.Function):
    @staticmethod
    def forward(ctx, points, camera, axes, colors):
        count = points.shape[0]
        dof = axes.shape[-1] // 3
        output = points.new_empty((count, 3))
        sums = points.new_empty(count)
        # Camera tensors in the training loader live on the CPU. The FOV buffer
        # and direction match the existing SphericalVoronoi camera convention.
        forward = torch.linalg.cross(camera.up, camera.right)
        forward = forward / torch.linalg.vector_norm(forward)
        tangent = math.hypot(
            torch.linalg.vector_norm(camera.up).item(),
            torch.linalg.vector_norm(camera.right).item(),
        )
        cutoff = math.cos(math.atan(tangent) + math.radians(10.0))
        camera_args = (*camera.eye.tolist(), *forward.tolist(), cutoff)
        if count:
            with torch.cuda.device(points.device):
                _raw_color_kernel[(triton.cdiv(count, 64),)](
                    points,
                    axes,
                    colors,
                    output,
                    sums,
                    output,
                    axes,
                    colors,
                    count,
                    *camera_args,
                    DOF=dof,
                    BLOCK_D=triton.next_power_of_2(dof),
                    BLOCK_S=64,
                    BACKWARD=False,
                    LARGE=axes.numel() >= 2**31,
                )
        ctx.save_for_backward(points, axes, colors, output, sums)
        ctx.camera_args = camera_args
        return output

    @staticmethod
    def backward(ctx, grad_output):
        points, axes, colors, output, sums = ctx.saved_tensors
        count = points.shape[0]
        dof = axes.shape[-1] // 3
        grad_axes = torch.empty_like(axes)
        grad_colors = torch.empty_like(colors)
        if count:
            with torch.cuda.device(points.device):
                _raw_color_kernel[(triton.cdiv(count, 64),)](
                    points,
                    axes,
                    colors,
                    output,
                    sums,
                    grad_output.contiguous(),
                    grad_axes,
                    grad_colors,
                    count,
                    *ctx.camera_args,
                    DOF=dof,
                    BLOCK_D=triton.next_power_of_2(dof),
                    BLOCK_S=64,
                    BACKWARD=True,
                    LARGE=axes.numel() >= 2**31,
                )
        return None, None, grad_axes, grad_colors


def raw_color(points, camera, axes, colors):
    return _RawColor.apply(
        points.contiguous(), camera, axes.contiguous(), colors.contiguous()
    )
