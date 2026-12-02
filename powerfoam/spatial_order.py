# FlashVoro modifications to Power Foam. See NOTICE for attribution.
"""Reorder fixed-scene attributes and graph rows without rebuilding topology."""

from dataclasses import replace

import torch


@torch.no_grad()
def morton_order(points):
    """Return old row IDs in 63-bit Morton order using 21 bits per coordinate."""
    if not len(points):
        return torch.empty(0, dtype=torch.int64, device=points.device)
    lower, upper = points.amin(0), points.amax(0)
    unit = (points - lower) / (upper - lower).clamp_min(1e-6)
    bits = (unit * (1 << 21)).clamp(0, (1 << 21) - 1).to(torch.int64)
    for shift, mask in (
        (32, 0x001F00000000FFFF),
        (16, 0x001F0000FF0000FF),
        (8, 0x100F00F00F00F00F),
        (4, 0x10C30C30C30C30C3),
        (2, 0x1249249249249249),
    ):
        bits = (bits | (bits << shift)) & mask
    code = (bits[:, 0] << 2) | (bits[:, 1] << 1) | bits[:, 2]
    return torch.argsort(code, stable=True)


@torch.no_grad()
def permute_graph(order, neighbors, offsets):
    """Return remapped neighbor IDs, new offsets, and old edge IDs in new row order."""
    new_ids = torch.arange(len(order), dtype=torch.int64, device=order.device)
    inverse = torch.empty_like(order)
    inverse[order] = new_ids
    counts = offsets.diff()[order].long()
    new_offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
    row = torch.repeat_interleave(new_ids, counts, output_size=neighbors.numel())
    within = torch.arange(neighbors.numel(), device=order.device) - new_offsets[row]
    edges = offsets[order[row]].long() + within
    return (
        inverse[neighbors[edges].long()].to(neighbors.dtype),
        new_offsets.to(offsets.dtype),
        edges,
    )


@torch.no_grad()
def reorder_packed_raster(scene, order):
    """Reindex an existing fixed raster scene, including the original face order."""
    if scene.start_index is not None:
        raise ValueError("A ray-traced scene also requires a remapped start index")
    neighbors, offsets, edges = permute_graph(order, scene.neighbors, scene.offsets)
    return replace(
        scene,
        spheres=scene.spheres[order],
        normals_density=scene.normals_density[order],
        sites_height=scene.sites_height[order],
        height_bounds=scene.height_bounds[order],
        neighbors=neighbors,
        offsets=offsets,
        planes=torch.nn.functional.pad(scene.planes[edges], (0, 0, 0, 8)),
    )


@torch.no_grad()
def reorder_angular_material(order, texel_sites, att_sites, att_values, att_temps):
    """Keep each texel's angular lobes attached to the same physical cell."""
    count = texel_sites.shape[1]
    texels = (order[:, None] * count + torch.arange(count, device=order.device)).flatten()
    return texel_sites[order], att_sites[:, texels], att_values[:, texels], att_temps[:, texels]
