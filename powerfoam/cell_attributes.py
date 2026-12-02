# FlashVoro modifications to Power Foam. See NOTICE for attribution.
"""Transform per-cell texture coordinates and backpropagate directly into the scene tensors."""

import torch
import triton
import triton.language as tl


@triton.jit
def _unit(a, b, c):
    # Match the FP32 CUDA norm of a contiguous 3-vector: lanes 0 and 2
    # sum first. Sub-ULP direction changes can switch a ray's active face.
    length = tl.sqrt_rn((a * a + c * c) + b * b)
    return (
        tl.div_rn(a, length),
        tl.div_rn(b, length),
        tl.div_rn(c, length),
        1.0 / length,
    )


@triton.jit
def _unit_grad(a, b, c, inv, da, db, dc):
    projection = a * da + b * db + c * dc
    return (
        (da - a * projection) * inv,
        (db - b * projection) * inv,
        (dc - c * projection) * inv,
    )


@triton.jit
def _attributes_kernel(
    centers,
    radii,
    quats,
    uv,
    heights,
    normals,
    sites,
    scaled_height,
    grad_normals,
    grad_sites,
    grad_scaled_height,
    grad_centers,
    grad_radii,
    grad_quats,
    grad_uv,
    grad_heights,
    count,
    T: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BACKWARD: tl.constexpr,
    LARGE: tl.constexpr,
):
    group = tl.program_id(0)
    if LARGE:
        group = group.to(tl.int64)
    cells = group * BLOCK_N + tl.arange(0, BLOCK_N)
    tex = tl.arange(0, BLOCK_T)
    valid = cells < count
    valid_tex = valid[:, None] & (tex[None, :] < T)
    cell_tex = cells[:, None] * T + tex[None, :]
    w = tl.load(quats + 4 * cells, valid, 0)
    x = tl.load(quats + 4 * cells + 1, valid, 0)
    y = tl.load(quats + 4 * cells + 2, valid, 0)
    z = tl.load(quats + 4 * cells + 3, valid, 0)
    # PyTorch's contiguous 4-vector norm reduces adjacent pairs first.
    length = tl.sqrt_rn((w * w + x * x) + (y * y + z * z))
    invq = 1.0 / length
    w, x, y, z = (
        tl.div_rn(w, length),
        tl.div_rn(x, length),
        tl.div_rn(y, length),
        tl.div_rn(z, length),
    )
    # Match the independently normalized rows of the released orientation matrix.
    nx, ny, nz, invn = _unit(
        1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)
    )
    tx, ty, tz, invt = _unit(
        2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)
    )
    bx, by, bz, invb = _unit(
        2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)
    )
    radius = tl.load(radii + cells, valid, 0)
    u = tl.load(uv + 2 * cell_tex, valid_tex, 0)
    v = tl.load(uv + 2 * cell_tex + 1, valid_tex, 0)
    h = tl.load(heights + cell_tex, valid_tex, 0)
    ur, vr = u * radius[:, None], v * radius[:, None]

    if BACKWARD:
        # A cell owns its gradient destinations. Reduce its texture sites in
        # registers, including the gradient of its quaternion-based frame.
        sx = tl.load(grad_sites + 3 * cell_tex, valid_tex, 0)
        sy = tl.load(grad_sites + 3 * cell_tex + 1, valid_tex, 0)
        sz = tl.load(grad_sites + 3 * cell_tex + 2, valid_tex, 0)
        sh = tl.load(grad_scaled_height + cell_tex, valid_tex, 0)
        du = sx * tx[:, None] + sy * ty[:, None] + sz * tz[:, None]
        dv = sx * bx[:, None] + sy * by[:, None] + sz * bz[:, None]
        tl.store(grad_uv + 2 * cell_tex, du * radius[:, None], valid_tex)
        tl.store(grad_uv + 2 * cell_tex + 1, dv * radius[:, None], valid_tex)
        tl.store(grad_heights + cell_tex, sh * radius[:, None], valid_tex)
        tl.store(grad_centers + 3 * cells, tl.sum(sx, 1), valid)
        tl.store(grad_centers + 3 * cells + 1, tl.sum(sy, 1), valid)
        tl.store(grad_centers + 3 * cells + 2, tl.sum(sz, 1), valid)
        tl.store(grad_radii + cells, tl.sum(u * du + v * dv + h * sh, 1), valid)
        dnx, dny, dnz = _unit_grad(
            nx,
            ny,
            nz,
            invn,
            tl.load(grad_normals + 3 * cells, valid, 0),
            tl.load(grad_normals + 3 * cells + 1, valid, 0),
            tl.load(grad_normals + 3 * cells + 2, valid, 0),
        )
        dtx, dty, dtz = _unit_grad(
            tx, ty, tz, invt, tl.sum(ur * sx, 1), tl.sum(ur * sy, 1), tl.sum(ur * sz, 1)
        )
        dbx, dby, dbz = _unit_grad(
            bx, by, bz, invb, tl.sum(vr * sx, 1), tl.sum(vr * sy, 1), tl.sum(vr * sz, 1)
        )
        dw = 2.0 * (-dny * z + dnz * y + dtx * z - dtz * x - dbx * y + dby * x)
        dx = 2.0 * (
            dny * y
            + dnz * z
            + dtx * y
            - 2.0 * dty * x
            - dtz * w
            + dbx * z
            + dby * w
            - 2.0 * dbz * x
        )
        dy = 2.0 * (
            -2.0 * dnx * y
            + dny * x
            + dnz * w
            + dtx * x
            + dtz * z
            - dbx * w
            + dby * z
            - 2.0 * dbz * y
        )
        dz = 2.0 * (
            -2.0 * dnx * z
            - dny * w
            + dnz * x
            + dtx * w
            - 2.0 * dty * z
            + dtz * y
            + dbx * x
            + dby * y
        )
        dot = w * dw + x * dx + y * dy + z * dz
        tl.store(grad_quats + 4 * cells, (dw - w * dot) * invq, valid)
        tl.store(grad_quats + 4 * cells + 1, (dx - x * dot) * invq, valid)
        tl.store(grad_quats + 4 * cells + 2, (dy - y * dot) * invq, valid)
        tl.store(grad_quats + 4 * cells + 3, (dz - z * dot) * invq, valid)
    else:
        cx = tl.load(centers + 3 * cells, valid, 0)
        cy = tl.load(centers + 3 * cells + 1, valid, 0)
        cz = tl.load(centers + 3 * cells + 2, valid, 0)
        tl.store(normals + 3 * cells, nx, valid)
        tl.store(normals + 3 * cells + 1, ny, valid)
        tl.store(normals + 3 * cells + 2, nz, valid)
        tl.store(
            sites + 3 * cell_tex,
            cx[:, None] + (ur * tx[:, None] + vr * bx[:, None]),
            valid_tex,
        )
        tl.store(
            sites + 3 * cell_tex + 1,
            cy[:, None] + (ur * ty[:, None] + vr * by[:, None]),
            valid_tex,
        )
        tl.store(
            sites + 3 * cell_tex + 2,
            cz[:, None] + (ur * tz[:, None] + vr * bz[:, None]),
            valid_tex,
        )
        tl.store(scaled_height + cell_tex, h * radius[:, None], valid_tex)


class _CellAttributes(torch.autograd.Function):
    @staticmethod
    def forward(ctx, centers, radii, quaternions, uv, height):
        count, texels = height.shape
        ctx.save_for_backward(radii, quaternions, uv, height)
        locations = centers.new_empty((count, texels, 3))
        scaled_height = torch.empty_like(height)
        normal = torch.empty_like(centers)
        src = (centers, radii, quaternions, uv, height)
        dst = (normal, locations, scaled_height)
        if count:
            # BACKWARD is compile-time constant. Reuse tensor addresses in the
            # unused argument slots so neither specialization allocates scratch.
            with torch.cuda.device(centers.device):
                _attributes_kernel[(triton.cdiv(count, 64),)](
                    *src,
                    *dst,
                    *dst,
                    *src,
                    count,
                    T=texels,
                    BLOCK_T=triton.next_power_of_2(texels),
                    BLOCK_N=64,
                    BACKWARD=False,
                    LARGE=max(locations.numel(), quaternions.numel()) >= 2**31,
                    enable_fp_fusion=False,
                )
        return dst

    @staticmethod
    def backward(ctx, grad_normal, grad_locations, grad_height):
        radii, quaternions, uv, height = ctx.saved_tensors
        count, texels = height.shape
        grad_centers = torch.empty_like(
            grad_normal, memory_format=torch.contiguous_format
        )
        src = (grad_centers, radii, quaternions, uv, height)
        grads = (
            grad_centers,
            torch.empty_like(radii),
            torch.empty_like(quaternions),
            torch.empty_like(uv),
            torch.empty_like(height),
        )
        dst_grads = tuple(
            t.contiguous() for t in (grad_normal, grad_locations, grad_height)
        )
        if count:
            with torch.cuda.device(radii.device):
                _attributes_kernel[(triton.cdiv(count, 64),)](
                    *src,
                    *dst_grads,
                    *dst_grads,
                    *grads,
                    count,
                    T=texels,
                    BLOCK_T=triton.next_power_of_2(texels),
                    BLOCK_N=64,
                    BACKWARD=True,
                    LARGE=max(grad_locations.numel(), quaternions.numel()) >= 2**31,
                    enable_fp_fusion=False,
                )
        return grads


def cell_attributes(centers, radii, quaternions, uv, height):
    return _CellAttributes.apply(
        centers.contiguous(),
        radii.contiguous(),
        quaternions.contiguous(),
        uv.contiguous(),
        height.contiguous(),
    )
