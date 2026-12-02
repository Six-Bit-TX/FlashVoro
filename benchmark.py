# FlashVoro modifications to Power Foam. See NOTICE for attribution.
import os
import json
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile
import numpy as np
from scipy.spatial import ConvexHull, cKDTree
from PIL import Image
import configargparse
import warnings

warnings.filterwarnings("ignore")

import torch
import torch.nn as nn
import warp as wp

from configs import *
from data_loader import DataHandler
from powerfoam.scene import PowerfoamScene
from powerfoam.spatial_rays import SPATIAL_RAY_MODES



seed = 0
torch.random.manual_seed(seed)
np.random.seed(seed)


def build_power_adjacency(
    points: torch.Tensor, radii: torch.Tensor, alpha_complex=False
):
    # 1. Lift points to 4D
    # The 4th coord is: x^2 + y^2 + z^2 - r^2
    norms = points.norm(dim=-1)
    weights = norms**2 - radii**2
    lifted_points = torch.cat([points, weights[:, None]], dim=-1)

    # 2. Compute Convex Hull in 4D
    lifted_points_np = lifted_points.detach().cpu().numpy()
    hull = ConvexHull(lifted_points_np)

    # 3. Filter for "Lower Hull"
    # hull.equations is (N_faces, 5) -> [nx, ny, nz, nw, offset]
    # We keep simplices where the normal points 'down' in the 4th dim (nw < 0)
    equations = hull.equations
    simplices = hull.simplices

    # Filter simplices => weighted delaunay tetrahedrons
    is_lower = equations[:, 3] < 0
    lower_hull_simplices = torch.tensor(simplices[is_lower], device=points.device)

    # Get unique edges from tetrahedrons
    edges = lower_hull_simplices[:, [0, 1]]
    edges = torch.cat([edges, lower_hull_simplices[:, [1, 2]]], dim=0)
    edges = torch.cat([edges, lower_hull_simplices[:, [2, 0]]], dim=0)
    edges = torch.cat([edges, lower_hull_simplices[:, [0, 3]]], dim=0)
    edges = torch.cat([edges, lower_hull_simplices[:, [1, 3]]], dim=0)
    edges = torch.cat([edges, lower_hull_simplices[:, [2, 3]]], dim=0)
    unique_edges = torch.unique(edges, dim=0)

    if alpha_complex:
        edge_norm = torch.norm(
            points[unique_edges[:, 0]] - points[unique_edges[:, 1]], dim=-1
        )
        radii_sum = radii[unique_edges[:, 0]] + radii[unique_edges[:, 1]]
        mask = edge_norm < radii_sum
        unique_edges = unique_edges[mask]

    # Count edges per point and build adjacency list vectorially
    directed_edges = torch.cat([unique_edges, unique_edges.flip(1)], dim=0)

    # Sort by source vertex
    sort_idx = torch.argsort(directed_edges[:, 0])
    sorted_edges = directed_edges[sort_idx]

    # Flattened adjacency list
    adjacency = sorted_edges[:, 1]

    # Compute offsets
    sources = sorted_edges[:, 0]
    counts = torch.bincount(sources, minlength=points.shape[0])
    offsets = torch.cat(
        (torch.tensor([0], device=points.device), torch.cumsum(counts, dim=0))
    )
    adjacency_offsets = offsets.int()

    return adjacency.to(points.device), adjacency_offsets.to(points.device)


def inverse_softplus(x, beta=100, threshold=20):
    mask = x * beta > threshold
    y = torch.empty_like(x)
    y[mask] = x[mask]
    y[~mask] = torch.log(torch.exp(beta * x[~mask]) - 1) / beta
    return y


def _greedy_min_overlap_fps(sample_points, sample_radii, threshold=0.1):
    """Greedy farthest-point sampling using minimum pairwise overlap.

    Selects a subset of (sample_points, sample_radii) such that no two selected
    spheres overlap by more than ``threshold`` (in the
    (r_i + r_j - ||p_i - p_j||) / (r_i + r_j) sense).

    This is mathematically identical to the original O(K*M) inner loop -- it
    picks the same indices in the same order -- but maintains the running
    ``max_overlap`` array incrementally so each iteration is O(N) instead of
    O(N*K) and allocates no K x M intermediate tensor.
    """
    n = sample_points.shape[0]
    device = sample_points.device
    is_candidate = torch.zeros(n, dtype=torch.bool, device=device)
    if n == 0:
        return is_candidate

    seed = int(torch.randint(0, n, (1,), device=device).item())
    is_candidate[seed] = True

    sum_r = sample_radii + sample_radii[seed]
    dist = (sample_points - sample_points[seed]).norm(dim=-1)
    max_overlap = (sum_r - dist) / sum_r
    max_overlap[seed] = float("inf")  # never re-select an already-picked point

    inf = torch.tensor(float("inf"), device=device, dtype=max_overlap.dtype)
    while True:
        val, idx = torch.min(max_overlap, dim=0)
        if val.item() > threshold:
            break
        idx_int = int(idx.item())
        is_candidate[idx_int] = True
        max_overlap[idx_int] = inf

        sum_r = sample_radii + sample_radii[idx_int]
        dist = (sample_points - sample_points[idx_int]).norm(dim=-1)
        new_overlap = (sum_r - dist) / sum_r
        torch.maximum(max_overlap, new_overlap, out=max_overlap)

    return is_candidate


def get_steiner_points(points, radii, cameras):
    points_mean = points.mean(dim=0, keepdim=True)
    points_std = points.std(dim=0, keepdim=True)

    steiner_points = torch.empty(0, 3, device=points.device)
    steiner_radii = torch.empty(0, device=points.device)
    for i in range(10):
        all_points = torch.cat([points, steiner_points], dim=0)
        all_radii = torch.cat([radii, steiner_radii], dim=0)
        kdtree = cKDTree(all_points.cpu().numpy())

        num_random_points = int(0.25 * points.shape[0])
        sample_points = points_mean + 0.5 * points_std * torch.randn(
            num_random_points, 3, device=points.device
        )
        dists, idxs = kdtree.query(sample_points.cpu().numpy(), k=32)
        dists = torch.from_numpy(dists).to(points.device).float()
        idxs = torch.from_numpy(idxs).to(points.device)
        sample_radii, closest_idx = (dists - all_radii[idxs]).min(dim=1)
        closest_pt_idx = idxs[torch.arange(idxs.shape[0]), closest_idx]
        ratio = sample_radii / all_radii[closest_pt_idx]

        mask = (ratio > 2.0) & (ratio < 6.0)
        sample_points = sample_points[mask]
        sample_radii = sample_radii[mask]

        # Select candidates from samples so that they have minimum overlap with
        # each other. Uses an incremental O(N^2) update over the original
        # O(N^3) double loop; result is identical.
        is_candidate = _greedy_min_overlap_fps(
            sample_points, sample_radii, threshold=0.1
        )

        steiner_points = torch.cat([steiner_points, sample_points[is_candidate]], dim=0)
        steiner_radii = torch.cat(
            [steiner_radii, 0.8 * sample_radii[is_candidate]], dim=0
        )

    steiner_points = steiner_points.to(points.dtype)
    steiner_radii = inverse_softplus(steiner_radii, beta=100)
    steiner_radii = steiner_radii.to(radii.dtype)

    return steiner_points, steiner_radii


def add_steiner_points(model, new_points, new_radii, attr_dtype):
    num_new_samples = new_points.shape[0]
    new_params = {
        "points": new_points,
        "radii": new_radii,
        "density": -10
        * torch.ones(num_new_samples, device=model.device, dtype=attr_dtype),
        "quaternions": torch.randn(
            num_new_samples, 4, device=model.device, dtype=attr_dtype
        ),
        "texel_sites": torch.zeros(
            num_new_samples,
            *model.texel_sites.shape[1:],
            device=model.device,
            dtype=attr_dtype,
        ),
        "texel_sv_axis": torch.randn(
            num_new_samples,
            *model.texel_sv_axis.shape[1:],
            device=model.device,
            dtype=attr_dtype,
        ),
        "texel_sv_rgb": torch.zeros(
            num_new_samples,
            *model.texel_sv_rgb.shape[1:],
            device=model.device,
            dtype=attr_dtype,
        ),
        "texel_height": torch.zeros(
            num_new_samples,
            *model.texel_height.shape[1:],
            device=model.device,
            dtype=attr_dtype,
        ),
    }
    optimizable_tensors = {}
    for group in model.optimizer.param_groups:
        stored_state = model.optimizer.state.get(group["params"][0], None)
        if stored_state is not None:
            new_stored_state = torch.zeros_like(stored_state[:num_new_samples])
            stored_state["exp_avg"] = torch.cat(
                [stored_state["exp_avg"], new_stored_state["exp_avg"]], dim=0
            )
            stored_state["exp_avg_sq"] = torch.cat(
                [stored_state["exp_avg_sq"], new_stored_state["exp_avg_sq"]], dim=0
            )

            del model.optimizer.state[group["params"][0]]
            group["params"][0] = nn.Parameter(
                torch.cat(
                    [group["params"][0], new_params[group["name"]]], dim=0
                ).requires_grad_(True)
            )
            model.optimizer.state[group["params"][0]] = stored_state
            optimizable_tensors[group["name"]] = group["params"][0]
        else:
            group["params"][0] = nn.Parameter(
                torch.cat(
                    [group["params"][0], new_params[group["name"]]], dim=0
                ).requires_grad_(True)
            )
            optimizable_tensors[group["name"]] = group["params"][0]

    model.points = optimizable_tensors["points"]
    model.density = optimizable_tensors["density"]
    model.radii = optimizable_tensors["radii"]
    model.quaternions = optimizable_tensors["quaternions"]
    model.texel_sites = optimizable_tensors["texel_sites"]
    model.texel_sv_axis = optimizable_tensors["texel_sv_axis"]
    model.texel_sv_rgb = optimizable_tensors["texel_sv_rgb"]
    model.texel_height = optimizable_tensors["texel_height"]


def write_quality(path, frames, dataset, args, render_type, ray_mode, checkpoint, fps,
                  elapsed_ms, repetitions, raster_mode="exact"):
    from powerfoam.metrics import lpips_eval, psnr, ssim_eval
    rows = []
    for i, frame in enumerate(frames):
        # The dataset provides premultiplied targets, matching a black background.
        gt = dataset.rgbs[i].to(frame.device)
        image = frame.clamp(0, 1)
        rows.append(dict(index=i, psnr=psnr(image, gt).item(),
                         ssim=ssim_eval(image, gt).item(),
                         lpips=lpips_eval(image, gt, net="vgg").item()))
    scores = {k: mean(r[k] for r in rows) for k in ("psnr", "ssim", "lpips")}
    record = dict(scene=args.scene, checkpoint=str(Path(checkpoint, "model.pt").resolve()),
                  views=len(rows), resolution=list(map(int, dataset.img_wh)), fps=fps,
                  timed_ms=elapsed_ms, timed_frames=repetitions*len(rows),
                  render_type=render_type, ray_mode=ray_mode if render_type == "raytrace" else None,
                  raster_mode=raster_mode if render_type == "rasterize" else None,
                  protocol="Power Foam held-out split; same RGB frames as timed renders; black background; VGG LPIPS",
                  per_view=rows, **scores)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as out:
        json.dump(record, out, indent=2, allow_nan=False)
        out.write("\n")
    Path(out.name).replace(path)


def prepare_renderer(args, checkpoint, test_data_handler, render_type, ray_mode="exact", *, raster_mode="exact",
                     topology_cache=None):
    """Build a static renderer from the checkpoint; the returned callable accepts a new camera each frame."""
    # Setting up model
    model = PowerfoamScene(args, attr_dtype="half")
    model.initialize_from_dataset(test_data_handler, device="cuda")
    model.load_pt(f"{checkpoint}/model.pt")
    model.declare_optimizers(args, args.iterations)
    model.sort_points()
    cache = None
    if topology_cache:
        from powerfoam.topology_cache import TopologyCache
        cache = TopologyCache(topology_cache, Path(checkpoint) / "model.pt",
                              (get_steiner_points, inverse_softplus, _greedy_min_overlap_fps,
                               add_steiner_points, PowerfoamScene.sort_points, build_power_adjacency))

    if render_type == "raytrace":
        with torch.no_grad():
            input_radii = model.get_radii().to(torch.float32)
            def sample():
                return get_steiner_points(model.points, input_radii, test_data_handler.cameras)
            steiner_points, steiner_radii = cache.steiner(model.points, input_radii, sample) if cache else sample()
            add_steiner_points(
                model,
                steiner_points,
                steiner_radii,
                model.tscalar,
            )
            model.sort_points()

    with torch.no_grad():
        points = model.points
        radii = model.get_radii()

        alpha_complex = render_type == "rasterize"
        def build():
            return build_power_adjacency(points, radii, alpha_complex=alpha_complex)
        adjacency, adjacency_offsets = cache.adjacency(points, radii, alpha_complex, build) if cache else build()
        num_adjs = adjacency_offsets.diff()

        pm = 0.5 * (points.norm(dim=-1) ** 2 - radii**2)
        self_points = points.repeat_interleave(num_adjs, dim=0)
        adjacency_diff = points[adjacency] - self_points
        pm_diff = pm[adjacency] - pm.repeat_interleave(num_adjs, dim=0)
        adjacency_diff = torch.cat([adjacency_diff, pm_diff[:, None]], dim=-1)
        adjacency_diff = adjacency_diff.to(torch.float16)

        density = model.get_density()
        normals = model.get_normals()
        tangents, bitangent = model.get_tangents()
        offsets = model.texel_sites * radii[:, None, None]
        offsets = (
            offsets[..., 0:1] * tangents[:, None, :]
            + offsets[..., 1:2] * bitangent[:, None, :]
        )
        texel_sites = model.points[:, None, :] + offsets

        att_sites, att_values, att_temps = model.get_att_sv()

        texel_height = model.texel_height * radii[:, None]

        if render_type == "raytrace" and ray_mode in SPATIAL_RAY_MODES:
            from powerfoam.spatial_rays import prepare_spatial_rays
            scene = model.rasterizer.prepare(points, radii, density, normals, texel_sites, texel_height,
                                             adjacency, adjacency_offsets, adjacency_diff)
            render = prepare_spatial_rays(model.rasterizer, scene, texel_sites, att_sites, att_values, att_temps,
                                          ray_mode)
            return render, None

        prepared_scene = None
        renderer = model.raytracer if render_type == "raytrace" else model.rasterizer
        reference = (ray_mode if render_type == "raytrace" else raster_mode) == "reference"
        if not reference:
            prepared_scene = renderer.prepare(points, radii, density, normals, texel_sites,
                                              texel_height, adjacency, adjacency_offsets, adjacency_diff)
        spherical_voronoi = model.sv
        raster_colors = None
        rectangle_bins = raster_mode in {"rectangle", "int8", "morton-half", "morton-int8"}
        if render_type == "rasterize" and rectangle_bins:
            from powerfoam.inference_colors import PackedSphericalColors
            if raster_mode.startswith("morton-"):
                from powerfoam.spatial_order import morton_order, reorder_angular_material, reorder_packed_raster
                order = morton_order(points)
                prepared_scene = reorder_packed_raster(prepared_scene, order)
                texel_sites, att_sites, att_values, att_temps = reorder_angular_material(
                    order, texel_sites, att_sites, att_values, att_temps)
            raster_colors = PackedSphericalColors(texel_sites, att_sites, att_values, att_temps,
                                                 quantized=raster_mode in {"int8", "morton-int8"})
            # render_frame now reads its angular material from the packed scene.
            att_sites = att_values = att_temps = None

    @torch.no_grad()
    def render_frame(camera, start=None, threshold=1e-2):
        if raster_colors is None:
            rgb = spherical_voronoi.forward(texel_sites.view(-1, 3).detach(), camera,
                                            att_sites, att_values, att_temps)
            rgb = rgb.view(len(points), args.num_texel_sites, 3)
        else:
            rgb = raster_colors.render(camera, prepared_scene.spheres if args.is_pinhole else None)
        if prepared_scene is not None:
            if render_type == "raytrace":
                return renderer.render_prepared(camera, start, prepared_scene, rgb, threshold,
                                                variation=0.10 if ray_mode == "adaptive" else 0.0,
                                                fast_math=ray_mode in ("fast", "adaptive"))
            return renderer.render_prepared(camera, prepared_scene, rgb, threshold, rectangle_bins=rectangle_bins)
        if render_type == "rasterize":
            return renderer.benchmark(camera, points, radii, density, normals, texel_sites,
                                      rgb, texel_height, adjacency, adjacency_offsets, adjacency_diff, threshold)
        return renderer.benchmark(camera, start, points, radii, density, normals, texel_sites,
                                  rgb, texel_height, adjacency, adjacency_offsets, adjacency_diff, threshold)

    def reference_start(camera):
        dists = torch.linalg.norm(points - camera.eye.to(points.device)[None, :], dim=-1)
        return int(torch.argmin(dists**2 - radii**2))

    return render_frame, reference_start


def test(args, config_path, render_type, ray_mode="exact", quality_json=None, *, raster_mode="exact", topology_cache=None):
    wp.init()

    checkpoint = str(Path(config_path).resolve().parent)
    os.makedirs(os.path.join(checkpoint, "test"), exist_ok=True)

    test_data_handler = DataHandler(args)
    test_data_handler.reload("test", downsample=args.downsample[-1])

    render_frame, reference_start = prepare_renderer(args, checkpoint, test_data_handler, render_type, ray_mode,
                                                    raster_mode=raster_mode, topology_cache=topology_cache)
    cameras = test_data_handler.cameras
    n_frames = len(cameras)
    start_point_idxs = [None] * n_frames
    if render_type == "raytrace" and ray_mode == "reference":
        start_point_idxs = [reference_start(camera) for camera in cameras]
    with torch.no_grad():
        print("Warming up...")
        for i in range(n_frames):
            render_frame(cameras[i], start_point_idxs[i])
        torch.cuda.synchronize()

        print("Benchmarking...")
        n_reps = 5
        output = torch.empty((n_frames, cameras[0].height, cameras[0].width, 3), device="cuda")
        torch.cuda.synchronize()
        start_event = torch.cuda.Event(enable_timing=True)
        start_event.record()
        for _ in range(n_reps):
            for i in range(n_frames):
                output[i] = render_frame(cameras[i], start_point_idxs[i])

        end_event = torch.cuda.Event(enable_timing=True)
        end_event.record()
        torch.cuda.synchronize()

        total_time = start_event.elapsed_time(end_event)
        framerate = n_reps * n_frames / (total_time / 1000.0)

        print(f"Total time: {total_time} ms")
        print(f"FPS: {framerate}")
        if quality_json:
            write_quality(quality_json, output, test_data_handler, args, render_type,
                          ray_mode, checkpoint, framerate, total_time, n_reps, raster_mode)



if __name__ == "__main__":
    parser = configargparse.ArgParser()

    get_params = add_group(parser, Params)

    # Add argument to specify a custom config file
    parser.add_argument(
        "-c", "--config", is_config_file=True, help="Path to config file"
    )

    # Add argument to specify render type
    parser.add_argument(
        "--render_type",
        type=str,
        default="rasterize",
        choices=["raytrace", "rasterize"],
        help="Render type: raytrace or rasterize",
    )

    parser.add_argument("--ray_mode", choices=["exact", "reference", "fast", "adaptive", *SPATIAL_RAY_MODES], default="exact",
                        help="Full-resolution graph, RTX sphere-seeded or tile-binned rays; adaptive interpolates low-contrast 2x2 regions")
    parser.add_argument("--quality_json", help="Score the timed frames against all held-out images and save JSON")
    parser.add_argument("--topology_cache", help="Directory outside checkpoints for reusing view-independent geometry")
    parser.add_argument("--raster_mode", choices=["exact", "reference", "rectangle", "int8", "morton-half", "morton-int8"], default="exact",
                        help="Choose the rasterizer, angular-lobe precision and optional fixed-scene Morton reordering")
    # Parse arguments
    args = parser.parse_args()

    test(get_params(args), args.config, args.render_type, args.ray_mode, args.quality_json,
         raster_mode=args.raster_mode, topology_cache=args.topology_cache)
