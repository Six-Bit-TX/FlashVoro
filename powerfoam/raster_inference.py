# FlashVoro modifications to Power Foam. See NOTICE for attribution.
"""Forward-only tile renderer for a fixed, packed Power Foam scene."""

import warp as wp

from .camera import WarpCamera, get_ray_dir
from .rendering_math import ray_sphere_intersect


def make_packed_raster_kernel(
    attr_dtype, site_count, tile_width, use_height_bounds=True, fast_math=False
):
    vec4s = wp.vec4h if attr_dtype == "half" else wp.vec4f
    vec3s = wp.vec3h if attr_dtype == "half" else wp.vec3f
    vec2s = wp.vec2h if attr_dtype == "half" else wp.vec2f
    tile_size = tile_width * tile_width

    @wp.kernel(
        enable_backward=False, module="powerfoam.raster_inference_fast_math" if fast_math else None
    )
    def render(
        camera: WarpCamera,
        spheres: wp.array(dtype=wp.vec4f),
        normals_density: wp.array(dtype=vec4s),
        sites_height: wp.array2d(dtype=vec4s),
        colors: wp.array2d(dtype=vec3s),
        bounds: wp.array(dtype=vec2s),
        neighbor_offsets: wp.array(dtype=wp.int32),
        planes: wp.array(dtype=wp.vec4h),
        candidates: wp.array(dtype=wp.int32),
        tile_offsets: wp.array(dtype=wp.int64),
        stop_logt: float,
        output: wp.array2d(dtype=wp.vec3f),
    ):
        tid = wp.tid()
        tile = tid // tile_size
        tiles_h = (camera.height + tile_width - 1) // tile_width
        # The binning kernels use a column-major tile index. Within the tile
        # place consecutive threads along the image row for coalesced stores.
        px = (tile // tiles_h) * tile_width + tid % tile_width
        py = (tile % tiles_h) * tile_width + (tid % tile_size) // tile_width
        if px >= camera.width or py >= camera.height:
            return

        eye = camera.eye
        direction = wp.normalize(get_ray_dir(camera, float(py), float(px)))
        rgb = wp.vec3f(0.0)
        logt = float(0.0)
        lo = tile_offsets[tile]
        n = wp.int32(tile_offsets[tile + 1] - lo)
        for k in range(n):
            if logt < stop_logt:
                break
            idx = candidates[lo + wp.int64(k)]
            s = spheres[idx]
            center = wp.vec3f(s[0], s[1], s[2])
            radius = s[3]
            hit, near, far = ray_sphere_intersect(eye, direction, center, radius)
            if not hit:
                continue
            for edge in range(neighbor_offsets[idx], neighbor_offsets[idx + 1]):
                plane = planes[edge]
                face_n = wp.vec3f(float(plane[0]), float(plane[1]), float(plane[2]))
                dp = wp.dot(face_n, direction)
                t = (float(plane[3]) - wp.dot(eye, face_n)) / dp
                if dp >= 0.0:
                    far = wp.min(t, far)
                else:
                    near = wp.max(t, near)
                if near > far:
                    break
            if near >= far:
                continue

            ns = normals_density[idx]
            normal = wp.vec3f(float(ns[0]), float(ns[1]), float(ns[2]))
            dp = wp.dot(normal, direction)
            offset = wp.dot(center - eye, normal)
            inv_radius_sq = 1.0 / (radius * radius)
            needs_height = bool(True)
            if wp.static(use_height_bounds):
                limits = bounds[idx]
                height_near = near * dp - offset
                height_far = far * dp - offset
                pad = 1.0e-6 * (1.0 + wp.abs(offset) + wp.max(wp.abs(near * dp), wp.abs(far * dp)))
                if wp.min(height_near, height_far) > float(limits[1]) + pad:
                    continue
                # The weighted displaced height is bounded by the stored texels
                # and zero. Entirely occupied segments use their geometric ends.
                needs_height = wp.max(height_near, height_far) > float(limits[0]) - pad
            if needs_height:
                query = near if dp >= 0.0 else wp.max(near, offset / dp)
                p = eye + query * direction
                sum_w = float(0.0)
                height_sum = float(0.0)
                for j in range(wp.static(site_count)):
                    sh = sites_height[idx, j]
                    delta = p - wp.vec3f(float(sh[0]), float(sh[1]), float(sh[2]))
                    w = wp.exp(-10.0 * (wp.length_sq(delta) * inv_radius_sq))
                    height_sum += w * float(sh[3])
                    sum_w += w
                surface_t = (offset + height_sum / wp.max(sum_w, 1.0e-20)) / dp
                if dp >= 0.0:
                    far = wp.min(surface_t, far)
                else:
                    near = wp.max(surface_t, near)
                if far <= near:
                    continue

            # Texture RGB only contributes after clipping against the displaced
            # surface. Entirely empty ray segments skip all of the color loads.
            query_point = eye + near * direction
            color = wp.vec3f(0.0)
            color_w = float(0.0)
            for j in range(wp.static(site_count)):
                sh = sites_height[idx, j]
                delta = query_point - wp.vec3f(float(sh[0]), float(sh[1]), float(sh[2]))
                w = wp.exp(-10.0 * (wp.length_sq(delta) * inv_radius_sq))
                c = colors[idx, j]
                color += w * wp.vec3f(float(c[0]), float(c[1]), float(c[2]))
                color_w += w
            delta_logt = -float(ns[3]) * (far - near)
            alpha = 1.0 - wp.exp(delta_logt)
            rgb += (color / wp.max(color_w, 1.0e-20)) * alpha * wp.exp(logt)
            logt += delta_logt
        output[py, px] = rgb

    if fast_math:
        render.module.options["fast_math"] = True
    return render


def make_rectangle_binner(tile_width, verify_obb=False):
    """Emit contiguous per-particle lists of candidate tiles before depth sorting."""
    from .camera import proj_sphere_to_obb, verify_tile_obb_intersection

    @wp.kernel(enable_backward=False)
    def project(
        camera: WarpCamera,
        spheres: wp.array(dtype=wp.vec4f),
        boxes: wp.array(dtype=wp.vec4i),
        obbs: wp.array2d(dtype=wp.vec3f),
        depths: wp.array(dtype=wp.int32),
        counts: wp.array(dtype=wp.int32),
    ):
        i = wp.tid()
        s = spheres[i]
        center = wp.vec3f(s[0], s[1], s[2])
        radius = s[3]
        v = center - camera.eye
        if wp.length(v) < 4.0 * radius or wp.dot(v, wp.cross(camera.up, camera.right)) < 0.1:
            counts[i + 1] = 0
            return
        uc, vc, r1, r2, vx, vy = proj_sphere_to_obb(camera, center, radius)
        if wp.static(verify_obb):
            du = wp.abs(vx * r1) + wp.abs(vy * r2)
            dv = wp.abs(vy * r1) + wp.abs(vx * r2)
            xmin = wp.max(0, wp.int32(wp.floor((uc - du + 1.0) * 0.5 * float(camera.width - 1))))
            xmax = wp.min(
                camera.width - 1, wp.int32(wp.ceil((uc + du + 1.0) * 0.5 * float(camera.width - 1)))
            )
            ymin = wp.max(0, wp.int32(wp.floor((1.0 - (vc + dv)) * 0.5 * float(camera.height - 1))))
            ymax = wp.min(
                camera.height - 1,
                wp.int32(wp.ceil((1.0 - (vc - dv)) * 0.5 * float(camera.height - 1))),
            )
            obbs[i, 0] = wp.vec3f(uc, vc, r1)
            obbs[i, 1] = wp.vec3f(r2, vx, vy)
        else:
            # A raster sample lies at an integer pixel center. Include an eighth
            # of a pixel of numerical slack around the projected ellipse.
            du = wp.sqrt((vx * r1) * (vx * r1) + (vy * r2) * (vy * r2))
            dv = wp.sqrt((vy * r1) * (vy * r1) + (vx * r2) * (vx * r2))
            xmin = wp.max(
                0, wp.int32(wp.ceil((uc - du + 1.0) * 0.5 * float(camera.width - 1) - 0.125))
            )
            xmax = wp.min(
                camera.width - 1,
                wp.int32(wp.floor((uc + du + 1.0) * 0.5 * float(camera.width - 1) + 0.125)),
            )
            ymin = wp.max(
                0, wp.int32(wp.ceil((1.0 - vc - dv) * 0.5 * float(camera.height - 1) - 0.125))
            )
            ymax = wp.min(
                camera.height - 1,
                wp.int32(wp.floor((1.0 - vc + dv) * 0.5 * float(camera.height - 1) + 0.125)),
            )
            if xmin > xmax or ymin > ymax:
                counts[i + 1] = 0
                return
        x0 = xmin // tile_width
        x1 = xmax // tile_width
        y0 = ymin // tile_width
        y1 = ymax // tile_width
        if x0 > x1 or y0 > y1:
            counts[i + 1] = 0
            return
        boxes[i] = wp.vec4i(x0, x1, y0, y1)
        depths[i] = wp.cast(wp.dot(v, v) - radius * radius, wp.int32)
        counts[i + 1] = (x1 - x0 + 1) * (y1 - y0 + 1)

    @wp.kernel(enable_backward=False)
    def emit(
        camera: WarpCamera,
        boxes: wp.array(dtype=wp.vec4i),
        obbs: wp.array2d(dtype=wp.vec3f),
        depths: wp.array(dtype=wp.int32),
        particle_offsets: wp.array(dtype=wp.int64),
        tiles_h: int,
        keys: wp.array(dtype=wp.int64),
        ids: wp.array(dtype=wp.int32),
    ):
        i = wp.tid()
        at = particle_offsets[i]
        if at == particle_offsets[i + 1]:
            return
        box = boxes[i]
        total_tiles = ((camera.width + tile_width - 1) // tile_width) * tiles_h
        first = wp.vec3f(0.0)
        second = wp.vec3f(0.0)
        if wp.static(verify_obb):
            first = obbs[i, 0]
            second = obbs[i, 1]
        depth = wp.int64(wp.uint32(depths[i]))
        for x in range(box[0], box[1] + 1):
            for y in range(box[2], box[3] + 1):
                tile = y + x * tiles_h
                if wp.static(verify_obb):
                    if not verify_tile_obb_intersection(
                        y,
                        x,
                        camera,
                        tile_width,
                        first[0],
                        first[1],
                        first[2],
                        second[0],
                        second[1],
                        second[2],
                    ):
                        # Rejected entries sort after every rendered tile. This
                        # retains one projection and one SAT test per candidate.
                        tile = total_tiles
                keys[at] = (wp.int64(tile) << wp.int64(32)) | depth
                ids[at] = i
                at += wp.int64(1)

    return project, emit


@wp.kernel(enable_backward=False)
def sorted_tile_offsets(
    keys: wp.array(dtype=wp.int64), n: wp.int64, offsets: wp.array(dtype=wp.int64)
):
    tile = wp.tid()
    key = wp.int64(tile) << wp.int64(32)
    lo = wp.int64(0)
    hi = n
    while lo < hi:
        mid = lo + (hi - lo) // wp.int64(2)
        if keys[mid] < key:
            lo = mid + wp.int64(1)
        else:
            hi = mid
    offsets[tile] = lo
