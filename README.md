# FlashVoro

FlashVoro trains textured Power Foam cells with fused GPU geometry and appearance kernels. Its RTX renderer uses support spheres to find the start of each ray, then follows the neighboring cells. The package includes a procedural demo, scene training, held-out image evaluation and a moving-camera benchmark.

## Run the demo

From the repository root on a Linux x86-64 machine with an NVIDIA GPU and a driver compatible with CUDA 12.8, run:

```bash
./run.sh
```

The launcher creates a local Python environment and installs CUDA-enabled PyTorch and the runtime dependencies on first use. It needs Python 3.10–3.12 with `venv` and matching development headers, a C compiler for Triton, internet access for the first installation, and space for the PyTorch CUDA wheels. The reference workstation uses Python 3.10 and an RTX PRO 6000 Blackwell.

The demo generates a 240-cell torus, optimizes its geometry and appearance for 16 steps, and writes the target, before/after renders, learned checkpoint and metrics to `output/demo/`. Open `output/demo/raster.png` to see the result. The JSON includes the initial and final image loss and the size of the parameter updates.

To render the learned scene with both the rasterizer and the RTX backend:

```bash
./run.sh demo --renderer rtx
```

This also writes `output/demo/rtx.png` and the mean absolute difference between the two renders. The RTX path needs an OptiX 9-compatible NVIDIA RTX GPU and driver, a CUDA 12.8 toolkit with `nvcc`, Git and a C++17 compiler. The launcher fetches NVIDIA’s pinned OptiX 9.0.0 headers and builds the adapter on first use. Set `CUDA_HOME` for a toolkit outside `/usr/local/cuda` or `OPTIX_INCLUDE_DIR` to use an existing copy of the headers.

## Train and evaluate a scene

Use an existing [Mip-NeRF 360](https://jonbarron.info/mipnerf360/) data directory. The Garden preset reads `garden/images_8/`, `garden/images_4/` and `garden/sparse/0/` under the dataset root. The indoor preset uses `images_4/` and `images_2/`. Train from the images and COLMAP reconstruction, then render and score the held-out cameras:

```bash
./run.sh train -c configs/mipnerf360_outdoor.yaml \
  --data_path /path/to/mipnerf360 --scene garden --experiment_name garden
./run.sh render -c output/garden/config.yaml
./run.sh rtx -c output/garden/config.yaml --quality_json output/garden/rtx.json
```

Use `configs/mipnerf360_indoor.yaml` for Bonsai, Counter, Kitchen and Room. The training launcher applies the 24,000-update recipe with spatial SSIM, fused Adam and densification from update 800 through 18,000. Additional command-line flags override the defaults. Training saves `model.pt` and `config.yaml`; held-out evaluation writes PNG panels and metrics. Scoring downloads the LPIPS backbone weights on first use.

Run `./run.sh --help` for all commands. Set `FLASHVORO_PYTHON` to the executable of an already prepared environment to skip installation, or `PYTHON` to select the interpreter used to create `.venv`.

## Implementation and attribution

- [Cell geometry](powerfoam/cell_attributes.py) and [directional appearance](powerfoam/raw_appearance.py) implement the fused forward and backward operations.
- [Ray preparation](powerfoam/spatial_rays.py) and the [OptiX programs](powerfoam/optix/programs.cu) implement the RTX rendering path.
- The Warp and RTX ray walkers project cell centers onto each ray in double precision. Every exit advances to a center with a strictly larger projection, so a ray cannot revisit a cell. Existing checkpoints retain their packed half-precision face offsets. The original inference timings predate this change.
- The code derives from [Power Foam](https://github.com/theialab/powerfoam). The packaged training and rendering paths are based on the FlashVoro seven-scene experiment snapshot. See [NOTICE](NOTICE) for source revisions and [LICENSE](LICENSE) for the Apache 2.0 terms. [VoroTracing](https://github.com/zenseact/VoroTracing) is a related renderer and comparison baseline.
