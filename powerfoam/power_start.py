# FlashVoro modifications to Power Foam. See NOTICE for attribution.
"""Find the first power cell of an arbitrary camera ray bundle on the GPU."""
import torch
try:
    import triton
    from ._power_start_triton import _closest_in_blocks, _merge_blocks
except ImportError:
    triton = None


class PowerStartIndex:
    """Immutable geometry for finding the cell minimizing squared distance minus squared radius."""

    def __init__(self, points, radii):
        if points.ndim != 2 or points.shape[1] != 3 or radii.shape != points.shape[:1] or not len(points):
            raise ValueError("Expected N 3D positions and N radii for a nonempty scene")
        if not points.is_cuda or points.device != radii.device:
            raise ValueError("Positions and radii must be on the same CUDA device")
        # Match the scene's native radius precision before comparing power distances.
        self.spheres = torch.cat((points.detach().float(), radii.detach().square().float()[:, None]), dim=1)
        self.block_count = (len(points) + 1023) // 1024

    def query(self, eye):
        """Return the index on the current GPU stream. Power Foam cameras store the eye on the CPU."""
        if eye.is_cuda or triton is None:
            delta = self.spheres[:, :3] - eye.to(self.spheres)
            return (delta.square().sum(1) - self.spheres[:, 3]).argmin().to(torch.int32).view(1)
        x, y, z = eye.tolist()
        return self.query_xyz(x, y, z)

    def query_xyz(self, x, y, z):
        device = self.spheres.device
        if triton is None:
            return self.query(torch.tensor((x, y, z), device=device))
        with torch.cuda.device(device):
            distances = torch.empty(self.block_count, dtype=torch.float32, device=device)
            ids = torch.empty(self.block_count, dtype=torch.int32, device=device)
            _closest_in_blocks[(self.block_count,)](self.spheres, x, y, z, distances, ids,
                                                    len(self.spheres), BLOCK=1024, enable_fp_fusion=False)
            if self.block_count > 32768:
                return ids[distances.argmin().view(1)]
            result = torch.empty(1, device=device, dtype=torch.int32)
            _merge_blocks[(1,)](distances, ids, result, self.block_count, BLOCK=triton.next_power_of_2(self.block_count))
            return result
