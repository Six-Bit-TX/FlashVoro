# FlashVoro modifications to Power Foam. See NOTICE for attribution.
"""Content-addressed, view-independent inference geometry cached outside model checkpoints."""
import hashlib
import inspect
import json
import os
from pathlib import Path
import pickle
import platform
from tempfile import NamedTemporaryFile

import numpy as np
import scipy
import torch


FORMAT = 1


def _digest(metadata):
    return hashlib.sha256(json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _checkpoint_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(4 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _tensors_digest(*tensors):
    digest = hashlib.sha256()
    for tensor in tensors:
        array = tensor.detach().cpu().contiguous().numpy()
        digest.update(str(array.dtype).encode())
        digest.update(str(array.shape).encode())
        digest.update(memoryview(array).cast("B") if array.size else b"")
    return digest.hexdigest()


class TopologyCache:
    def __init__(self, directory, checkpoint, algorithms):
        self.directory = Path(directory).expanduser().resolve()
        checkpoint = Path(checkpoint).resolve()
        if self.directory.is_relative_to(checkpoint.parent):
            raise ValueError("Choose a topology cache directory outside the model checkpoint directory")
        self.directory.mkdir(parents=True, exist_ok=True)
        self.identity = dict(format=FORMAT, checkpoint=_checkpoint_digest(checkpoint),
                             algorithms=_digest([inspect.getsource(fn) for fn in algorithms]),
                             torch=str(torch.__version__), scipy=scipy.__version__, numpy=np.__version__,
                             cuda=torch.version.cuda)

    def key(self, stage, points, radii, *, alpha_complex=False, rng=None):
        metadata = dict(self.identity, stage=stage, alpha_complex=alpha_complex,
                        geometry=_tensors_digest(points, radii),
                        device=(torch.cuda.get_device_name(points.device), torch.cuda.get_device_capability(points.device))
                               if points.is_cuda else platform.machine())
        if rng is not None:
            metadata["device_rng"] = _tensors_digest(rng)
        return _digest(metadata)

    def load(self, stage, key, validate):
        path = self.directory / f"{stage}-{key}.pt"
        if not path.exists():
            return None
        try:
            record = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
            values = record["tensors"]
            if (record["key"] != key or record["stage"] != stage or not validate(values)
                    or record["payload_sha256"] != _tensors_digest(*values)):
                raise ValueError("Cache metadata, tensor shape, indices, or content digest did not match")
        except (ValueError, KeyError, TypeError, RuntimeError, EOFError, OSError, pickle.UnpicklingError) as error:
            print(f"Rebuilding invalid topology cache {path.name} ({error})")
            return None
        print(f"Loaded topology cache {path.name}")
        return values

    def save(self, stage, key, tensors):
        values = tuple(t.detach().cpu().contiguous() for t in tensors)
        record = {"key": key, "stage": stage, "tensors": values, "payload_sha256": _tensors_digest(*values)}
        path = self.directory / f"{stage}-{key}.pt"
        temporary = None
        try:
            with NamedTemporaryFile(dir=self.directory, prefix=".topology-", delete=False) as output:
                temporary = Path(output.name)
                torch.save(record, output)
                output.flush()
                os.fsync(output.fileno())
            temporary.replace(path)
        except (OSError, RuntimeError) as error:
            print(f"Could not write topology cache {path.name}. Using computed geometry ({error})")
            return
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        print(f"Saved topology cache {path.name}")

    def steiner(self, points, radii, sample):
        def rng_state():
            return torch.cuda.get_rng_state(points.device) if points.is_cuda else torch.random.get_rng_state()
        rng = rng_state()
        key = self.key("steiner", points, radii, rng=rng)
        def valid(values):
            if not isinstance(values, (tuple, list)) or len(values) != 3:
                return False
            xyz, radius, state = values
            return (all(isinstance(t, torch.Tensor) for t in values)
                    and xyz.dtype == points.dtype and xyz.ndim == 2 and xyz.shape[1] == 3
                    and radius.dtype == radii.dtype and radius.shape == (len(xyz),)
                    and state.dtype == rng.dtype and state.shape == rng.shape
                    and bool(torch.isfinite(xyz).all() and torch.isfinite(radius).all()))
        saved = self.load("steiner", key, valid)
        if saved is not None:
            xyz, radius, state = saved
            # add_steiner_points also samples attributes. Advance its generator by
            # exactly the work skipped above, preserving every initialized value.
            if points.is_cuda:
                torch.cuda.set_rng_state(state, points.device)
            else:
                torch.random.set_rng_state(state)
            return xyz.to(points.device), radius.to(points.device)
        xyz, radius = sample()
        self.save("steiner", key, (xyz, radius, rng_state()))
        return xyz, radius

    def adjacency(self, points, radii, alpha_complex, build):
        key = self.key("adjacency", points, radii, alpha_complex=alpha_complex)
        def valid(values):
            if not isinstance(values, (tuple, list)) or len(values) != 2:
                return False
            adj, offsets = values
            return (all(isinstance(t, torch.Tensor) for t in values)
                    and adj.dtype == torch.int32 and adj.ndim == 1
                    and offsets.dtype == torch.int32 and offsets.shape == (len(points)+1,)
                    and int(offsets[0]) == 0 and int(offsets[-1]) == len(adj)
                    and bool((offsets[1:] >= offsets[:-1]).all())
                    and (not len(adj) or bool(adj.min() >= 0 and adj.max() < len(points))))
        saved = self.load("adjacency", key, valid)
        if saved is not None:
            return tuple(t.to(points.device) for t in saved)
        result = build()
        self.save("adjacency", key, result)
        return result
