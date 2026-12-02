# FlashVoro modifications to Power Foam. See NOTICE for attribution.
"""Find a common empty prefix of power-cell traversals for a pinhole pixel tile."""
import warp as wp

from .camera import WarpCamera, get_ray_dir


def make_tile_seed_kernel(attr_dtype):
    attr = wp.vec4h if attr_dtype == "half" else wp.vec4f

    @wp.kernel(enable_backward=False)
    def seed(camera: WarpCamera, start: wp.array(dtype=wp.int32), spheres: wp.array(dtype=wp.vec4f),
             attributes: wp.array(dtype=attr), neighbors: wp.array(dtype=wp.int32), offsets: wp.array(dtype=wp.int32),
             planes: wp.array(dtype=wp.vec4h), tile_width: int, seeds: wp.array(dtype=wp.int32)):
        tile = wp.tid()
        across = (camera.width + tile_width - 1) // tile_width
        x0 = (tile % across) * tile_width
        y0 = (tile // across) * tile_width
        x1 = wp.min(x0 + tile_width - 1, camera.width - 1)
        y1 = wp.min(y0 + tile_width - 1, camera.height - 1)
        d00 = wp.normalize(get_ray_dir(camera,float(y0),float(x0)))
        d01 = wp.normalize(get_ray_dir(camera,float(y1),float(x0)))
        d10 = wp.normalize(get_ray_dir(camera,float(y0),float(x1)))
        d11 = wp.normalize(get_ray_dir(camera,float(y1),float(x1)))
        center = wp.normalize(d00+d01+d10+d11)
        spread = wp.max(wp.max(wp.length(d00-center),wp.length(d01-center)),
                        wp.max(wp.length(d10-center),wp.length(d11-center))) + 1.e-5
        cell = start[0]
        for step in range(128):
            s = spheres[cell]
            sigma = float(attributes[cell][3])
            v = wp.vec3f(s[0],s[1],s[2])-camera.eye
            distance = wp.length(v)
            radius = s[3]
            # Every pixel direction lies inside the cone containing all four
            # corners of the tile. A sphere outside this cone cannot contribute.
            if sigma >= 1.e-3 and distance >= 4.0*radius:
                if wp.length(wp.cross(center,v)) <= radius+distance*spread+1.e-4:
                    break
            best = wp.vec4f(1.e10)
            edge_id = wp.vec4i(-1)
            for edge in range(offsets[cell],offsets[cell+1]):
                pl = planes[edge]
                norm = wp.vec3f(float(pl[0]),float(pl[1]),float(pl[2]))
                off = float(pl[3])-wp.dot(camera.eye,norm)
                dp = wp.vec4f(wp.dot(d00,norm),wp.dot(d01,norm),wp.dot(d10,norm),wp.dot(d11,norm))
                for corner in range(4):
                    if dp[corner] > 0.0:
                        t = off/dp[corner]
                        if t < best[corner]:
                            best[corner] = t
                            edge_id[corner] = edge
            # For positive exiting distances, the comparison between any two
            # faces is linear in ray direction after multiplying denominators.
            # A common exiting face at all corners holds throughout the tile.
            first = edge_id[0]
            if first < 0 or first != edge_id[1] or first != edge_id[2] or first != edge_id[3]:
                break
            if wp.min(wp.min(best[0],best[1]),wp.min(best[2],best[3])) <= 0.0:
                break
            cell = neighbors[first]
        seeds[tile] = cell

    return seed
