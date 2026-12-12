# FlashVoro

Official implementation of **FlashVoro: Efficient Training and Inference for Power Foam**, by Tianyu Xiong, Rui Li, and Jiaqi Yang.

[Project website](https://six-bit-tx.github.io/FlashVoro/) · [arXiv](https://arxiv.org/abs/2612.10391) · [Latest manuscript (PDF)](https://six-bit-tx.github.io/FlashVoro/assets/FlashVoro.pdf) · [LaTeX source archive](https://six-bit-tx.github.io/FlashVoro/assets/FlashVoro-arXiv.zip)

FlashVoro trains textured Power Foam cells with fused GPU geometry and appearance kernels. Its RTX renderer uses support spheres to find the start of each ray, then follows the neighboring cells. The package includes a procedural demo, scene training, held-out image evaluation and a moving-camera benchmark.

## Performance

The paper evaluates 11 scenes from Mip-NeRF 360, Deep Blending, and Tanks and Temples on one NVIDIA RTX PRO 6000 Blackwell. Each scene has equal weight. Training time covers each method’s full training command, and FPS measures its native renderer on held-out views.

| Method | Training, min/scene ↓ | Render FPS ↑ | SSIM ↑ | LPIPS ↓ |
| --- | ---: | ---: | ---: | ---: |
| 3DGS | 12.40 | 239 | 0.8706 | 0.245 |
| 3DGRT | 38.22 | 87 | 0.8610 | 0.248 |
| VoroTracing | 42.77 | 668 | 0.8419 | 0.256 |
| Power Foam (RT) | 32.69 | 174 | 0.8219 | 0.295 |
| **FlashVoro** | **11.93** | **943** | **0.8435** | **0.266** |

VoroTracing and released Power Foam take 3.59× and 2.74× as long to train as FlashVoro, respectively. FlashVoro renders at 1.41× and 5.41× their native frame rates. VoroTracing achieves lower mean LPIPS. Radiant Foam completed 10 of the 11 scenes and is included in the paper’s per-dataset results.

The optimized RTX walker used for the fast traversal benchmark is available on the [fast-packed-ray-recovery branch](https://github.com/Six-Bit-TX/FlashVoro/tree/fast-packed-ray-recovery).

[![Held-out Kitchen photograph and matched crops, with training time versus replay VRAM and native FPS versus held-out SSIM](https://six-bit-tx.github.io/FlashVoro/assets/teaser-ssim.webp)](https://six-bit-tx.github.io/FlashVoro/assets/teaser-ssim.webp)

*Figure 1 from the FlashVoro paper.* The plots compare the five methods with complete results. VRAM is the largest scene peak in live PyTorch tensor allocation over 100 updates replayed from each final checkpoint, after 20 warm-up updates. The FlashVoro authors prepared the visualization from their benchmark runs. The Kitchen reference photograph is from Barron et al.’s [Mip-NeRF 360 dataset](https://jonbarron.info/mipnerf360/). The matched rendered crops are from FlashVoro and [VoroTracing](https://github.com/zenseact/VoroTracing).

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

On the 24k Garden checkpoint, RTX rendering of 24 held-out views at 1297 × 840 on an RTX PRO 6000 Blackwell averaged 825.9 FPS with packed traversal and cycle recovery. Revision `4e5eeeb` averaged 179.4 FPS on the same checkpoint and cameras. Each version ran twice, with five timed sweeps after warm-up per run. PSNR changed from 26.584 to 26.544 dB, SSIM from 0.83559 to 0.83371, and LPIPS from 0.15144 to 0.15316.

## Implementation and attribution

- [Cell geometry](powerfoam/cell_attributes.py) and [directional appearance](powerfoam/raw_appearance.py) implement the fused forward and backward operations.
- [Ray preparation](powerfoam/spatial_rays.py) and the [OptiX programs](powerfoam/optix/programs.cu) implement the RTX rendering path.
- The RTX walker tests packed FP16 face planes and loads the neighbor index for the winning exit. It checks for repeated cells with Brent's cycle detector. On a detected cycle or a zero projected face normal, it discards the ray's provisional color and opacity and restarts from the same sphere hit. The recovery walk and the Warp walker use strictly increasing double-precision center projections. On ordinary rays, FP16 intersections can give different colors from the recovery walk.
- The code derives from [Power Foam](https://github.com/theialab/powerfoam). The packaged training and rendering paths are based on the FlashVoro seven-scene experiment snapshot. See [NOTICE](NOTICE) for source revisions and [LICENSE](LICENSE) for the Apache 2.0 terms. [VoroTracing](https://github.com/zenseact/VoroTracing) is a related renderer and comparison baseline.
