# FlashVoro modifications to Power Foam. See NOTICE for attribution.
"""Build the optional RTX ray renderer with the NVIDIA OptiX 9.0.0 headers."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

def binary_directory():
    source=Path(__file__).resolve().parent
    digest=hashlib.sha256()
    for name in ("build.py","host.cpp","programs.cu","params.h"):
        digest.update((source/name).read_bytes())
    default=Path(os.environ.get("XDG_CACHE_HOME",Path.home()/".cache"))/"powerfoam"/"optix"
    return Path(os.environ.get("POWERFOAM_OPTIX_CACHE",default))/digest.hexdigest()[:20]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headers",type=Path,required=True,help="Directory containing optix.h from NVIDIA/optix-dev v9.0.0")
    parser.add_argument("--cuda",type=Path,default=Path(os.environ.get("CUDA_HOME","/usr/local/cuda")))
    opts=parser.parse_args()
    source=Path(__file__).resolve().parent
    destination=binary_directory()
    destination.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=destination) as tmp:
        tmp=Path(tmp)
        subprocess.run([str(opts.cuda/"bin/nvcc"),"-O3","--ptx","--gpu-architecture=compute_86",
                        "-I"+str(opts.headers),str(source/"programs.cu"),"-o",str(tmp/"trace.ptx")],check=True)
        subprocess.run(["g++","-std=c++17","-O3","-shared","-fPIC","-I"+str(opts.headers),"-I"+str(opts.cuda/"include"),
                        str(source/"host.cpp"),"-lcuda","-ldl","-o",str(tmp/"trace.so")],check=True)
        for name in ("trace.ptx","trace.so"):
            (tmp/name).replace(destination/name)
    print(destination)


if __name__=="__main__":
    main()
