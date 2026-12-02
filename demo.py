"""Fit a synthetic ring of power cells and render it with FlashVoro."""

import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace


def initialize_ring(model, camera):
    import torch

    device = model.device
    # Six staggered rows of sites wrap around the surface of a tilted torus.
    u, v = torch.meshgrid(torch.arange(40, device=device),
                          torch.arange(6, device=device), indexing="ij")
    u = (u + 0.5 * (v % 2)) * (2 * math.pi / 40)
    v = v * (2 * math.pi / 6)
    radius = 0.60 + 0.16 * v.cos()
    x, y, z = radius * u.cos(), radius * u.sin(), 0.16 * v.sin()
    centers = torch.stack((x, 0.87 * y - 0.5 * z, 0.5 * y + 0.87 * z), -1)
    centers = centers.reshape(-1, 3)
    model.points.copy_(centers + 0.003 * torch.randn_like(centers))
    model.radii.fill_(0.14)
    model.density.fill_(24.0)
    # The rotation (w, x, y, z) below maps the local normal (+X) to +Z.
    model.quaternions.copy_(centers.new_tensor([2**-0.5, 0, -(2**-0.5), 0]))
    hue = (0.5 + 0.5 * (u + 0.4).cos()).reshape(-1, 1)
    cool = centers.new_tensor([0.07, 0.56, 0.94])
    warm = centers.new_tensor([0.99, 0.36, 0.08])
    light = (0.77 + 0.22 * (v - 0.8).cos()).reshape(-1, 1)
    colors = (cool.lerp(warm, hue) * light - 0.5)[:, None, None, :]
    model.texel_sv_rgb.reshape(len(centers), model.args.num_texel_sites,
                               model.args.sv_dof, 3).copy_(colors)
    model.rebuild_adjacency()
    target = model(camera)[0].detach()

    # Fit the target from displaced geometry and a nearly gray material.
    model.points.add_(0.025 * torch.randn_like(model.points))
    model.texel_sv_rgb.mul_(0.12)
    model.rebuild_adjacency()
    return target


def save_image(image, path):
    import torch
    from PIL import Image

    if not torch.isfinite(image).all() or (image.max() - image.min()).item() < 1 / 255:
        raise RuntimeError(f"The renderer produced an empty or invalid image for {path.name}")
    pixels = image.detach().clamp(0, 1).mul(255).round().byte().cpu().numpy()
    Image.fromarray(pixels).save(path)


def run(options):
    import torch
    import warp as wp
    import configargparse
    from configs import Params, add_group
    from powerfoam.camera import TorchCamera
    from powerfoam.scene import PowerfoamScene, cell_attributes, raw_color

    if not torch.cuda.is_available():
        raise RuntimeError("The demo requires a CUDA-capable GPU visible to PyTorch.")
    if cell_attributes is None or raw_color is None:
        raise RuntimeError("Install Triton to run the optimized training kernels.")
    torch.manual_seed(7)
    wp.init()
    preset = Path(__file__).resolve().parent / "configs" / "mipnerf360_indoor.yaml"
    parser = configargparse.ArgParser()
    extract = add_group(parser, Params)
    parser.add_argument("-c", is_config_file=True)
    args = extract(parser.parse_args(["-c", str(preset)]))
    args.init_type = "random_bounded"
    args.init_points = 40 * 6
    args.texel_sv_rgb_lr_init = 0.025
    args.quaternions_lr_init = 0.002
    args.density_lr_init = 0.02
    camera = TorchCamera(torch.tensor([0., 0., 2.8]), torch.tensor([0.35, 0., 0.]),
                         torch.tensor([0., 0.35, 0.]), width=128, height=128)
    data = SimpleNamespace(cameras=[camera])
    model = PowerfoamScene(args)
    model.initialize_from_dataset(data, device="cuda")
    with torch.no_grad():
        target = initialize_ring(model, camera)
        initial_positions = model.points.clone()
        initial_material = model.texel_sv_rgb.clone()

    output = options.output
    output.mkdir(parents=True, exist_ok=True)
    save_image(target, output / "target.png")
    model.declare_optimizers(args, options.steps)
    for step in range(options.steps):
        model.optimizer.zero_grad(set_to_none=True)
        image = model(camera)[0]
        loss = torch.nn.functional.mse_loss(image, target)
        if step == 0:
            initial_loss = loss.item()
            save_image(image, output / "before.png")
        loss.backward()
        if step == 0:
            position_gradient = model.points.grad.norm().item()
        model.optimizer.step()
        with torch.no_grad():
            model.rebuild_adjacency()

    with torch.no_grad():
        raster = model(camera)[0]
        final_loss = torch.nn.functional.mse_loss(raster, target).item()
        save_image(raster, output / "raster.png")
        position_update = (model.points - initial_positions).abs().max().item()
        material_update = (model.texel_sv_rgb - initial_material).abs().max().item()
    if not all(math.isfinite(value) and value > 0
               for value in (position_gradient, position_update, material_update)):
        raise RuntimeError("The geometry gradient or an optimizer update was zero or non-finite.")
    model.save_pt(output / "model.pt")
    stats = dict(device=torch.cuda.get_device_name(), renderer=options.renderer,
                 cells=args.init_points, steps=options.steps, mse_before=initial_loss,
                 mse_after=final_loss, initial_position_gradient_norm=position_gradient,
                 max_position_change=position_update, max_material_change=material_update)
    if options.renderer == "rtx":
        from benchmark import prepare_renderer

        render, _ = prepare_renderer(args, output, data, "raytrace", "morton-rtx-int8")
        traced = render(camera)
        save_image(traced, output / "rtx.png")
        stats["rtx_raster_mean_abs_error"] = (traced - raster).abs().mean().item()
    result = json.dumps(stats, indent=2, allow_nan=False)
    (output / "metrics.json").write_text(result + "\n")
    print(result)
    print(f"Saved images, checkpoint and metrics to {output.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=16, help="Number of training updates")
    parser.add_argument("--output", type=Path, default=Path("output/demo"))
    parser.add_argument("--renderer", choices=("raster", "rtx"), default="raster",
                        help="RTX also traces the trained scene with the compiled OptiX backend")
    opts = parser.parse_args()
    if opts.steps < 1:
        parser.error("--steps must be positive")
    run(opts)
