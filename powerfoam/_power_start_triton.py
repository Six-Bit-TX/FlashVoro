# FlashVoro modifications to Power Foam. See NOTICE for attribution.
"""Reduction kernels for the closest weighted site."""
import triton
import triton.language as tl


@triton.jit
def _closest_in_blocks(spheres, x, y, z, min_dist, min_id, count, BLOCK: tl.constexpr):
    group = tl.program_id(0)
    ids = group * BLOCK + tl.arange(0, BLOCK)
    valid = ids < count
    base = ids * 4
    dx = tl.load(spheres + base, valid, 0) - x
    dy = tl.load(spheres + base + 1, valid, 0) - y
    dz = tl.load(spheres + base + 2, valid, 0) - z
    r2 = tl.load(spheres + base + 3, valid, 0)
    dist = tl.where(valid, dx*dx + dy*dy + dz*dz - r2, float("inf"))
    local_min = tl.min(dist, axis=0)
    closest = tl.min(tl.where(dist == local_min, ids, 2147483647), axis=0)
    tl.store(min_dist + group, local_min)
    tl.store(min_id + group, closest)


@triton.jit
def _merge_blocks(distances, ids, result, size, BLOCK: tl.constexpr):
    ix = tl.arange(0, BLOCK)
    distance = tl.load(distances + ix, ix < size, float("inf"))
    particle = tl.load(ids + ix, ix < size, 2147483647)
    winner = tl.min(tl.where(distance == tl.min(distance, 0), particle, 2147483647), 0)
    tl.store(result, winner)
