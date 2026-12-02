# FlashVoro modifications to Power Foam. See NOTICE for attribution.
import os
from copy import copy
from functools import partial
import numpy as np
from PIL import Image
from tqdm import tqdm
import torch
import torch.nn.functional as F
import pycolmap

from powerfoam.camera import TorchCamera
from .metric3D import Metric3DEstimator


def image_plane_basis(camera):
    pix_min = np.array([0.5, 0.5], dtype=np.float32)
    ip_min = camera.cam_from_img(pix_min)
    right = np.array([-ip_min[0], 0.0, 0.0], dtype=np.float32)
    up = np.array([0.0, ip_min[1], 0.0], dtype=np.float32)
    return torch.from_numpy(right), torch.from_numpy(up)


def get_cam_raymaps(camera):
    x = np.arange(camera.width, dtype=np.float32) + 0.5
    y = np.arange(camera.height, dtype=np.float32) + 0.5
    x, y = np.meshgrid(x, y)
    pix_coords = np.stack([x, y], axis=-1).reshape(-1, 2)
    ip_coords = camera.cam_from_img(pix_coords)
    ip_coords = np.concatenate([ip_coords, np.ones_like(ip_coords[:, :1])], axis=-1)
    ray_dirs = ip_coords / np.linalg.norm(ip_coords, axis=-1, keepdims=True)
    return torch.tensor(ray_dirs, dtype=torch.float32)


class CalibratedRayGrid:
    def __init__(self, camera):
        # Match the rays of this split even if its reconstruction is later rescaled.
        self.camera = copy(camera)
        self.directions = None

    def __call__(self):
        if self.directions is None:
            self.directions = get_cam_raymaps(self.camera)
        return self.directions


def world_ray_map(local_directions, pose, width, height):
    directions = local_directions()
    world = torch.einsum("ij,kj->ik", directions, pose[:, :3])
    origins = pose[:3, 3].expand_as(directions)
    return torch.cat((origins, world), dim=-1).reshape(height, width, 6).pin_memory()


class CalibratedCamera(TorchCamera):
    """Keep the original calibrated rays available without allocating them for analytic rendering."""

    def __init__(self, map_factory, **fields):
        self._map_factory = map_factory
        super().__init__(**fields)

    @property
    def ray_maps(self):
        if self._ray_maps is None:
            self._ray_maps = self._map_factory().to(self.eye.device)
        return self._ray_maps

    @ray_maps.setter
    def ray_maps(self, value):
        self._ray_maps = value

    def to_device(self, device):
        return CalibratedCamera(
            self._map_factory,
            eye=self.eye.to(device),
            up=self.up.to(device),
            right=self.right.to(device),
            width=self.width,
            height=self.height,
            ray_maps=self._ray_maps.to(device) if self._ray_maps is not None else None,
            fov_cos_cutoff=self.fov_cos_cutoff,
        )


class COLMAPDataset:
    def __init__(self, datadir, split, downsample, alpha_format_on_disk, use_metric3d):
        assert downsample in [1, 2, 4, 8]

        self.root_dir = datadir
        self.colmap_dir = os.path.join(datadir, "sparse/0/")
        self.split = split
        self.downsample = downsample
        self.alpha_format_on_disk = alpha_format_on_disk
        self.use_metric3d = use_metric3d

        if downsample == 1:
            images_dir = os.path.join(datadir, "images")
        else:
            images_dir = os.path.join(datadir, f"images_{downsample}")

        if not os.path.exists(images_dir):
            raise ValueError(f"Images directory {images_dir} not found")

        self.reconstruction = pycolmap.Reconstruction()
        self.reconstruction.read(self.colmap_dir)

        if len(self.reconstruction.cameras) > 1:
            raise ValueError("Multiple cameras are not supported")

        names = sorted(im.name for im in self.reconstruction.images.values())
        indices = np.arange(len(names))

        metric3d_dir = os.path.join(datadir, "metric3d")
        if use_metric3d and not os.path.exists(metric3d_dir):
            print("Precomputed Metric3D data not found; running now...")
            os.makedirs(metric3d_dir)
            input_dir = os.path.join(datadir, "images")
            input_paths = list(os.path.join(input_dir, name) for name in names)
            estimator = Metric3DEstimator()
            estimator.process_dir(input_paths, metric3d_dir)

        if split == "all":
            names = list(names)
        elif split == "train":
            names = list(np.array(names)[indices % 8 != 0])
        elif split == "test":
            names = list(np.array(names)[indices % 8 == 0])
        else:
            raise ValueError(f"Invalid split: {split}")

        names = list(str(name) for name in names)

        im = Image.open(os.path.join(images_dir, names[0]))
        self.img_wh = im.size
        im.close()

        self.camera = list(self.reconstruction.cameras.values())[0]
        self.camera.rescale(self.img_wh[0], self.img_wh[1])

        cam_space_right, cam_space_up = image_plane_basis(self.camera)
        # All poses in this split use the same calibration. Only renderers that
        # explicitly need per-pixel rays evaluate the distortion model.
        local_directions = CalibratedRayGrid(self.camera)

        self.images = []
        for name in names:
            image = None
            for image_id in self.reconstruction.images:
                image = self.reconstruction.images[image_id]
                if image.name == name:
                    break

            if image is None:
                raise ValueError(f"Image {name} not found in COLMAP reconstruction")

            self.images.append(image)

        self.poses = []
        self.all_cameras = []
        if self.alpha_format_on_disk not in ("premultiplied", "straight"):
            raise ValueError(
                f"Unsupported alpha format on disk: {self.alpha_format_on_disk}"
            )
        w, h = self.img_wh
        # Decode directly into the pinned tensors consumed by asynchronous transfer.
        self.all_rgbs = torch.empty(
            (len(names), h, w, 3), dtype=torch.float32, pin_memory=True
        )
        self.all_alphas = torch.empty(
            (len(names), h, w), dtype=torch.float32, pin_memory=True
        )
        for index, image in enumerate(tqdm(self.images)):
            c2w = torch.tensor(
                image.cam_from_world().inverse().matrix(), dtype=torch.float32
            )
            self.poses.append(c2w)
            world_right = torch.einsum("j,kj->k", cam_space_right, c2w[:, :3])
            world_up = torch.einsum("j,kj->k", cam_space_up, c2w[:, :3])

            self.all_cameras.append(
                CalibratedCamera(
                    partial(world_ray_map, local_directions, c2w, *self.img_wh),
                    eye=c2w[:3, 3].pin_memory(),
                    right=world_right.pin_memory(),
                    up=world_up.pin_memory(),
                    width=self.img_wh[0],
                    height=self.img_wh[1],
                )
            )

            with Image.open(os.path.join(images_dir, image.name)) as im:
                if im.size != self.img_wh:
                    raise ValueError(
                        f"Expected image of size {self.img_wh}, got {im.size} for {image.name}"
                    )
                rgba = np.array(im.convert("RGBA"), dtype=np.float32)
            rgba /= 255.0
            self.all_alphas[index].numpy()[...] = rgba[..., 3]
            rgb_view = self.all_rgbs[index].numpy()
            if self.alpha_format_on_disk == "straight":
                np.multiply(rgba[..., :3], rgba[..., 3:4], out=rgb_view)
            else:
                rgb_view[...] = rgba[..., :3]

        self.poses = torch.stack(self.poses)

        self.points3D = []
        self.points3D_color = []
        for point in self.reconstruction.points3D.values():
            self.points3D.append(point.xyz)
            self.points3D_color.append(point.color)

        self.points3D = torch.tensor(np.array(self.points3D), dtype=torch.float32)
        self.points3D_color = torch.tensor(
            np.array(self.points3D_color), dtype=torch.float32
        )
        self.points3D_color = self.points3D_color / 255.0

        if use_metric3d:
            self.all_normals = []

            for i, image in enumerate(tqdm(self.images)):
                m3d_name = os.path.splitext(image.name)[0] + ".pt"
                m3d = torch.load(os.path.join(metric3d_dir, m3d_name))
                depth = F.interpolate(
                    m3d["depth"][None, None],
                    size=(self.img_wh[1], self.img_wh[0]),
                    mode="nearest",
                )[0, 0]
                normal = F.interpolate(
                    m3d["normal"][None],
                    size=(self.img_wh[1], self.img_wh[0]),
                    mode="bilinear",
                    align_corners=False,
                )[0]
                normal = normal.permute(1, 2, 0)
                confidence = F.interpolate(
                    m3d["confidence"][None, None],
                    size=(self.img_wh[1], self.img_wh[0]),
                    mode="bilinear",
                    align_corners=False,
                )[0, 0]

                self.all_normals.append(normal)

            self.all_normals = torch.stack(self.all_normals)

        else:
            self.all_normals = None
