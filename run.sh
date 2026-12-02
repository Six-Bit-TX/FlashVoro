#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

usage() {
    cat <<'EOF'
Usage: ./run.sh [COMMAND] [OPTIONS]

  demo          Train and render the bundled procedural scene (default)
  train         Train on a dataset with the 24,000-update paper settings
  render        Render held-out views and score a training checkpoint
  rtx           Benchmark the paper's INT8 RTX renderer and optionally score frames
  benchmark     Run benchmark.py with its native CLI and defaults
  setup         Install the CUDA Python environment only
  optix-build   Build the OptiX 9.0 renderer only

  ./run.sh demo --renderer rtx
  ./run.sh train -c configs/mipnerf360_indoor.yaml --scene bonsai --experiment_name bonsai
  ./run.sh render -c output/bonsai/config.yaml
  ./run.sh rtx -c output/bonsai/config.yaml --quality_json output/bonsai/rtx.json

Relative paths are resolved from the repository root. Set PYTHON to choose the
base Python 3.10–3.12 interpreter, or FLASHVORO_PYTHON to reuse a prepared
environment. Set CUDA_HOME to the toolkit root and OPTIX_INCLUDE_DIR to use
your local OptiX 9.0.0 headers.
EOF
}

die() { echo "FlashVoro: $*" >&2; exit 1; }

prepare_environment() {
    if [[ -n ${FLASHVORO_PYTHON:-} ]]; then
        python=$(command -v -- "$FLASHVORO_PYTHON") || die "Cannot find $FLASHVORO_PYTHON"
        return
    fi
    [[ $(uname -sm) == 'Linux x86_64' ]] || die 'The CUDA environment requires Linux x86_64.'
    python=.venv/bin/python
    mkdir -p .venv
    (
        flock 9
        signature=$(sha256sum run.sh requirements.txt | sha256sum)
        if [[ -x $python && -f .venv/.flashvoro-ready && $(<.venv/.flashvoro-ready) == "$signature" ]]; then
            exit 0
        fi
        if [[ ! -x $python ]] || ! "$python" -m pip --version >/dev/null 2>&1; then
            candidates=(python3 python3.11 python3.10 python3.12)
            if [[ -n ${PYTHON:-} ]]; then candidates=("$PYTHON"); fi
            base=
            for candidate in "${candidates[@]}"; do
                if command -v -- "$candidate" >/dev/null && "$candidate" -c 'import sys; sys.exit(not ((3, 10) <= sys.version_info[:2] <= (3, 12)))'; then
                    base=$candidate
                    break
                fi
            done
            [[ -n $base ]] || die 'Install Python 3.10, 3.11 or 3.12 with venv support, or set PYTHON to its executable.'
            "$base" -m venv .venv || die "Could not create .venv with $base. Check that its venv and ensurepip modules are installed."
        fi
        # Older pip versions can reject differing hyphen/underscore spellings
        # in the PyTorch index's dependency metadata.
        package_index=${PIP_INDEX_URL:-https://pypi.org/simple}
        "$python" -m pip install --index-url "$package_index" pip==25.3
        "$python" -m pip install --index-url https://download.pytorch.org/whl/cu128 \
            torch==2.9.1 torchvision==0.24.1
        "$python" -m pip install --index-url "$package_index" -r requirements.txt
        printf '%s\n' "$signature" > .venv/.flashvoro-ready
    ) 9>.venv/.flashvoro-install.lock
}

prepare_optix() (
    binaries=$("$python" -c 'import runpy; print(runpy.run_path("powerfoam/optix/build.py")["binary_directory"]())')
    mkdir -p -- "$binaries"
    exec 8>"$binaries/.build.lock"
    flock 8
    if [[ -s $binaries/trace.ptx && -s $binaries/trace.so ]]; then
        echo "Using OptiX renderer in $binaries"
        return
    fi
    toolkit=${CUDA_HOME:-/usr/local/cuda}
    [[ -x $toolkit/bin/nvcc ]] || die 'Set CUDA_HOME to a CUDA toolkit containing bin/nvcc for the RTX renderer.'
    command -v g++ >/dev/null || die 'Install g++ to build the OptiX host adapter.'
    if [[ -n ${OPTIX_INCLUDE_DIR:-} ]]; then
        headers=$OPTIX_INCLUDE_DIR
    else
        # NVIDIA's v9.0.0 tag as used in the experiments.
        revision=fff65c2a7c592f1ea5f1661ad7d2381cf965f9bd
        cache=${XDG_CACHE_HOME:-$HOME/.cache}/flashvoro
        checkout=$cache/optix-dev-$revision
        mkdir -p -- "$cache"
        exec 7>"$cache/.optix-headers.lock"
        flock 7
        if [[ ! -d $checkout ]]; then
            temporary=$(mktemp -d "$cache/.optix-dev.XXXXXXXX")
            trap 'rm -rf -- "$temporary"' EXIT
            git clone --quiet --depth 1 --branch v9.0.0 https://github.com/NVIDIA/optix-dev.git "$temporary"
            [[ $(git -C "$temporary" rev-parse HEAD) == "$revision" ]] || die 'The downloaded OptiX revision differs from the paper version.'
            mv -- "$temporary" "$checkout"
            trap - EXIT
        fi
        headers=$checkout/include
    fi
    [[ -f $headers/optix.h ]] || die "Expected OptiX 9.0.0 headers in $headers"
    # The host adapter links to the CUDA driver. Toolkit stubs are link-time only.
    LIBRARY_PATH="$toolkit/lib64/stubs${LIBRARY_PATH:+:$LIBRARY_PATH}" \
        "$python" powerfoam/optix/build.py --headers "$headers" --cuda "$toolkit"
)

mode=${1:-demo}
if (($#)); then shift; fi
case "$mode" in
    --help|-h|help) usage; exit ;;
    demo) script=demo.py ;;
    train) script=train.py ;;
    render) script=test.py ;;
    rtx|benchmark) script=benchmark.py ;;
    setup|optix-build) (($# == 0)) || die "$mode takes no arguments" ;;
    *) usage >&2; die "Unknown command: $mode" ;;
esac

prepare_environment
case "$mode" in
    setup) echo "Using Python environment $python"; exit ;;
    optix-build) prepare_optix; exit ;;
    train)
        set -- --iterations 24000 --densify_from 800 --densify_until 18000 \
            --training_ssim spatial --adam_backend fused --validation_interval 0 \
            --checkpoint_interval 0 --checkpoint_steps 7000 --ply_format binary "$@"
        ;;
    rtx) set -- --render_type raytrace --ray_mode morton-rtx-int8 "$@" ;;
esac

renderer=
previous=
for option in "$@"; do
    case "$option" in
        -h|--help) exec "$python" "$script" "$@" ;;
        --ray_mode=*|--renderer=*) renderer=${option#*=} ;;
        *) if [[ $previous == --ray_mode || $previous == --renderer ]]; then renderer=$option; fi ;;
    esac
    previous=$option
done
case "$renderer" in
    rtx|rtx-int8|morton-rtx-int8) prepare_optix ;;
esac
exec "$python" -u "$script" "$@"
