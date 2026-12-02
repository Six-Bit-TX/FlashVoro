# FlashVoro modifications to Power Foam. See NOTICE for attribution.
"""Ray tracing from an OptiX built-in sphere acceleration structure."""
import ctypes as C
import math
from threading import Lock
import weakref

import torch

from .build import binary_directory


class HardwareSphereRays:
    """Find the nearest sphere on RT hardware, then walk and shade the frozen weighted cells."""

    def __init__(self, scene):
        self.scene = scene
        directory = binary_directory()
        ptx_path = directory / "trace.ptx"
        library_path = directory / "trace.so"
        if not library_path.is_file() or not ptx_path.is_file():
            raise RuntimeError(
                "Build the RTX renderer using python powerfoam/optix/build.py --headers /path/to/optix/include"
            )
        self.lib = C.CDLL(str(library_path))
        ptr = C.c_void_p
        self.lib.seed_build.argtypes = [C.c_char_p, C.c_size_t, C.c_uint, ptr, ptr, ptr, ptr, ptr, ptr]
        self.lib.seed_build.restype = ptr
        self.lib.seed_trace.argtypes = [ptr, C.POINTER(C.c_float), C.c_uint, C.c_uint, ptr, C.c_int, C.c_float,
                                        ptr, ptr, ptr, ptr, ptr]
        self.lib.seed_trace.restype = C.c_int
        self.lib.seed_error.restype = C.c_char_p
        self.lib.seed_destroy.argtypes = [ptr]
        self.ids = (scene.normals_density[:, 3] >= 1e-3).nonzero().flatten().to(torch.int32)
        self.spheres = scene.spheres[self.ids.long()].contiguous()
        self.handle = None
        self.lock = Lock()
        if not len(self.spheres):
            return
        program = ptx_path.read_bytes()
        with torch.cuda.device(self.spheres.device):
            stream = torch.cuda.current_stream()
            self.handle = self.lib.seed_build(
                program, len(program), len(self.spheres), self.spheres.data_ptr(), self.ids.data_ptr(),
                scene.spheres.data_ptr(), scene.offsets.data_ptr(), scene.planes.data_ptr(), stream.cuda_stream,
            )
        if not self.handle:
            raise RuntimeError(self.lib.seed_error().decode())
        self.cleanup = weakref.finalize(self, self.lib.seed_destroy, self.handle)

    def render(self, camera, colors, threshold):
        scene = self.scene
        result = torch.empty((camera.height, camera.width, 3), dtype=torch.float32, device=scene.spheres.device)
        if self.handle is None:
            return result.zero_()
        forward = torch.linalg.cross(camera.up, camera.right)
        forward = forward / torch.linalg.norm(forward)
        view = (C.c_float * 12)(*camera.eye.tolist(), *camera.right.tolist(), *camera.up.tolist(), *forward.tolist())
        stop = math.log(threshold) if threshold > 0 else -math.inf
        with self.lock, torch.cuda.device(result.device):
            stream = torch.cuda.current_stream()
            status = self.lib.seed_trace(
                self.handle, view, camera.width, camera.height, stream.cuda_stream, scene.sites_height.shape[1], stop,
                scene.normals_density.data_ptr(), scene.sites_height.data_ptr(), colors.data_ptr(),
                scene.neighbors.data_ptr(), result.data_ptr(),
            )
        if status:
            raise RuntimeError(self.lib.seed_error().decode())
        return result
