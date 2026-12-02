# FlashVoro modifications to Power Foam. See NOTICE for attribution.
"""View-independent buffers and forward-only kernels for a trained Power Foam."""
from dataclasses import dataclass

import torch
import warp as wp

from .camera import WarpCamera, get_ray_dir
from .power_start import PowerStartIndex
from .rendering_math import ray_sphere_intersect


@wp.func
def center_projection(direction: wp.vec3f, center: wp.vec3f):
    # A common scalar order for all cells prevents cycles even at grazing angles.
    # Accumulate in double so nearby cells retain distinct projections.
    return wp.dot(wp.vec3d(direction), wp.vec3d(center))


@wp.func
def max_channel(value: wp.vec3f):
    a = wp.abs(value)
    return wp.max(a[0], wp.max(a[1], a[2]))


@dataclass
class PackedRayScene:
    spheres: torch.Tensor
    normals_density: torch.Tensor
    sites_height: torch.Tensor
    neighbors: torch.Tensor
    offsets: torch.Tensor
    planes: torch.Tensor
    start_index: PowerStartIndex | None
    height_bounds: torch.Tensor


@torch.no_grad()
def pack_ray_scene(points, radii, density, normals, sites, height, neighbors, offsets, planes, dtype, make_start_index=True):
    # Some graph builders emit the same face in both tetrahedron orientations
    # before symmetrizing the graph. Keep the first occurrence of each face so
    # that the tie breaking order of the original walk is preserved.
    counts = offsets.diff()
    owners = torch.repeat_interleave(torch.arange(len(points), device=points.device), counts.long())
    key = owners * len(points) + neighbors.long()
    order = torch.argsort(key, stable=True)
    sorted_keys = key[order]
    first = torch.ones_like(sorted_keys, dtype=torch.bool)
    first[1:] = sorted_keys[1:] != sorted_keys[:-1]
    keep = order[first].sort().values
    counts = torch.bincount(owners[keep], minlength=len(points))
    offsets = torch.cat((offsets[:1], counts.cumsum(0).to(torch.int32)))
    height = height.to(dtype)
    return PackedRayScene(
        spheres=torch.cat((points, radii[:, None]), dim=-1).float().contiguous(),
        normals_density=torch.cat((normals, density[:, None]), dim=-1).to(dtype).contiguous(),
        sites_height=torch.cat((sites.to(dtype), height[..., None]), dim=-1).contiguous(),
        neighbors=neighbors[keep].to(torch.int32).contiguous(),
        offsets=offsets.contiguous(),
        planes=torch.nn.functional.pad(planes[keep], (0, 0, 0, 8)).contiguous(),
        start_index=PowerStartIndex(points, radii) if make_start_index else None,
        height_bounds=torch.stack((height.amin(1).clamp_max(0), height.amax(1).clamp_min(0)), dim=1),
    )


def make_ray_kernel(attr_dtype, site_count, face_chunk=1, reuse_entry=False, height_bounds=False, reuse_weights=False, fast_math=False,
                    face_ratios=False, static_mode=-1, skip_opacity=0.0):
    vec4s = wp.vec4h if attr_dtype == 'half' else wp.vec4f
    vec3s = wp.vec3h if attr_dtype == 'half' else wp.vec3f
    vec2s = wp.vec2h if attr_dtype == 'half' else wp.vec2f
    weights_vector = wp.types.vector(length=site_count, dtype=wp.float32)

    @wp.kernel(enable_backward=False, module="powerfoam.ray_inference_fast_math" if fast_math else None)
    def render(camera: WarpCamera, start: wp.array(dtype=wp.int32),
               spheres: wp.array(dtype=wp.vec4f), normals_density: wp.array(dtype=vec4s),
               sites_height: wp.array2d(dtype=vec4s), colors: wp.array2d(dtype=vec3s),
               neighbors: wp.array(dtype=wp.int32), offsets: wp.array(dtype=wp.int32),
               planes: wp.array(dtype=wp.vec4h), stop_logt: float,
               bounds: wp.array(dtype=vec2s), mode: int, variation: float, tile_seed_width: int, coarse: wp.array2d(dtype=wp.vec3f),
               output: wp.array2d(dtype=wp.vec3f)):
        tid = wp.tid()
        # A warp covers an 8x4 footprint; adjacent lanes write adjacent pixels.
        tile = tid // 32
        width = output.shape[1]
        out_height = output.shape[0]
        across = (width + 7) // 8
        out_x = (tile % across) * 8 + tid % 8
        out_y = (tile // across) * 4 + (tid % 32) // 8
        if out_x >= width or out_y >= out_height:
            return

        px = out_x
        py = out_y
        render_mode = mode
        if wp.static(static_mode >= 0):
            render_mode = wp.static(static_mode)
        if render_mode == 1:
            px = wp.min(out_x * 2, camera.width-1)
            py = wp.min(out_y * 2, camera.height-1)
        elif render_mode == 2:
            x0 = out_x // 2
            y0 = out_y // 2
            x1 = wp.min(x0 + 1, coarse.shape[1]-1)
            y1 = wp.min(y0 + 1, coarse.shape[0]-1)
            xf = float(out_x - 2*x0) / float(wp.max(1, wp.min(2,camera.width-1-2*x0)))
            yf = float(out_y - 2*y0) / float(wp.max(1, wp.min(2,camera.height-1-2*y0)))
            c00 = coarse[y0,x0]
            c10 = coarse[y0,x1]
            c01 = coarse[y1,x0]
            c11 = coarse[y1,x1]
            if (xf == 0.0 or xf == 1.0) and (yf == 0.0 or yf == 1.0):
                output[out_y,out_x] = wp.lerp(wp.lerp(c00,c10,xf),wp.lerp(c01,c11,xf),yf)
                return
            difference = wp.max(wp.max(c00,c01),wp.max(c10,c11)) - wp.min(wp.min(c00,c01),wp.min(c10,c11))
            if wp.max(difference[0],wp.max(difference[1],difference[2])) <= variation:
                output[out_y,out_x] = wp.lerp(wp.lerp(c00,c10,xf),wp.lerp(c01,c11,xf),yf)
                return
        elif render_mode == 3:
            px = wp.min(2*out_x + out_y%2, camera.width-1)
        elif render_mode == 4:
            if (out_x + out_y) % 2 == 0:
                output[out_y, out_x] = coarse[out_y, out_x//2]
                return
            if out_x > 0 and out_y > 0 and out_x+1 < camera.width and out_y+1 < camera.height:
                left = coarse[out_y, (out_x-1)//2]
                right = coarse[out_y, (out_x+1)//2]
                above = coarse[out_y-1, out_x//2]
                below = coarse[out_y+1, out_x//2]
                dh = max_channel(left-right)
                dv = max_channel(above-below)
                horizontal = 0.5 * (left+right)
                vertical = 0.5 * (above+below)
                contrast = wp.min(dh,dv)
                ambiguity = max_channel(horizontal-vertical)*2.0*contrast/(dh+dv+0.015)
                if wp.max(contrast, ambiguity) <= variation:
                    wh = (dv+0.015)*(dv+0.015)
                    wv = (dh+0.015)*(dh+0.015)
                    output[out_y, out_x] = (wh*horizontal + wv*vertical)/(wh+wv)
                    return


        eye = camera.eye
        direction = wp.normalize(get_ray_dir(camera, float(py), float(px)))
        rgb = wp.vec3f(0.0)
        logt = float(0.0)
        start_index = int(0)
        if tile_seed_width > 0:
            start_index = (py // tile_seed_width)*((camera.width+tile_seed_width-1)//tile_seed_width) + px//tile_seed_width
        cell = start[start_index]
        entry_t = float(0.0)
        omitted_opacity = float(0.0)
        while cell >= 0 and logt > stop_logt:
            s = spheres[cell]
            center = wp.vec3f(s[0], s[1], s[2])
            projection = center_projection(direction, center)
            lo = offsets[cell]
            hi = offsets[cell+1]
            exit_depth = float(1.e10)
            entry_depth = float(0.0)
            exit_num = float(1.e10)
            exit_den = float(1.0)
            enter_num = float(0.0)
            enter_den = float(1.0)
            exit_edge = int(-1)
            for block in range(lo, hi, wp.static(face_chunk)):
                for lane in range(wp.static(face_chunk)):
                    edge = block + lane
                    if edge < hi:
                        adj = spheres[neighbors[edge]]
                        adj_center = wp.vec3f(adj[0], adj[1], adj[2])
                        dp = float(center_projection(direction, adj_center) - projection)
                        off = float(planes[edge][3]) - wp.dot(eye, adj_center - center)
                        if wp.static(face_ratios):
                            if dp > 0.0:
                                if off*exit_den < exit_num*dp:
                                    exit_num = off
                                    exit_den = dp
                                    exit_edge = edge
                            elif dp < 0.0 and off*enter_den < enter_num*dp:
                                enter_num = -off
                                enter_den = -dp
                        elif dp != 0.0:
                            t = off/dp
                            if dp > 0.0:
                                if t < exit_depth:
                                    exit_edge = edge
                                    exit_depth = t
                            elif wp.static(not reuse_entry):
                                entry_depth = wp.max(entry_depth,t)
            if wp.static(face_ratios):
                exit_depth = exit_num/exit_den
                entry_depth = enter_num/enter_den
            if wp.static(reuse_entry):
                entry_depth = entry_t
                entry_t = wp.max(entry_t,exit_depth)
            idx = cell
            cell = int(-1)
            if exit_edge >= 0:
                cell = neighbors[exit_edge]

            ns = normals_density[idx]
            sigma = float(ns[3])
            if sigma < 1.e-3:
                continue
            radius = s[3]
            v = center-eye
            if wp.length_sq(v) < 16.0*radius*radius:
                continue
            hit, near, far = ray_sphere_intersect(eye, direction, center, radius)
            near = wp.max(near,entry_depth)
            far = wp.min(far,exit_depth)
            if not hit or near >= far:
                continue
            if wp.static(skip_opacity > 0):
                # The displaced plane can only shorten this interval. Bound the total
                # transmittance-weighted opacity omitted for this pixel across cells.
                upper = wp.exp(logt)*wp.min(sigma*(far-near),1.0)
                if omitted_opacity + upper < wp.static(skip_opacity):
                    omitted_opacity += upper
                    continue

            normal = wp.vec3f(float(ns[0]),float(ns[1]),float(ns[2]))
            dp = wp.dot(normal,direction)
            plane_offset = wp.dot(v,normal)
            evaluate_height = True
            inv_radius_sq = 1.0/(radius*radius)
            if wp.static(height_bounds):
                # Signed plane offsets at both endpoints bound every possible
                # displaced surface. Skip the height interpolation when the
                # entire interval lies on the same side of all texture heights.
                limits = bounds[idx]
                d0 = dp * near - plane_offset
                d1 = dp * far - plane_offset
                if wp.min(d0,d1) > float(limits[1]) + 1.e-6:
                    continue
                evaluate_height = wp.max(d0,d1) >= float(limits[0]) - 1.e-6
            spatial_weights = weights_vector(0.0)
            query = float(0.0)
            if evaluate_height:
                base_t = plane_offset/dp
                query = near if dp>=0.0 else wp.max(near,base_t)
                p = eye+query*direction
                sum_w = float(0.0)
                sum_h = float(0.0)
                for j in range(wp.static(site_count)):
                    sh = sites_height[idx,j]
                    delta = p-wp.vec3f(float(sh[0]),float(sh[1]),float(sh[2]))
                    w = wp.exp(-10.0 * wp.length_sq(delta) * inv_radius_sq)
                    if wp.static(reuse_weights):
                        spatial_weights[j] = w
                    sum_h += w*float(sh[3])
                    sum_w += w
                height = sum_h/wp.max(sum_w,1.e-20)
                t = (plane_offset+height)/dp
                if dp >= 0.0:
                    far = wp.min(far,t)
                else:
                    near = wp.max(near,t)
            dt = far-near
            if dt <= 0.0:
                continue
            delta_logt = -sigma*dt
            coeff = wp.exp(logt)*(1.0-wp.exp(delta_logt))
            logt += delta_logt
            sample = eye+near*direction
            color = wp.vec3f(0.0)
            color_w = float(0.0)
            same_query = evaluate_height and query == near
            for j in range(wp.static(site_count)):
                w = float(0.0)
                if wp.static(reuse_weights) and same_query:
                    w = spatial_weights[j]
                else:
                    sh = sites_height[idx,j]
                    delta = sample-wp.vec3f(float(sh[0]),float(sh[1]),float(sh[2]))
                    w = wp.exp(-10.0*wp.length_sq(delta)*inv_radius_sq)
                c = colors[idx,j]
                color += w*wp.vec3f(float(c[0]),float(c[1]),float(c[2]))
                color_w += w
            rgb += (coeff/wp.max(color_w,1.e-20))*color
        output[out_y,out_x] = rgb

    if fast_math:
        render.module.options["fast_math"] = True
    return render
