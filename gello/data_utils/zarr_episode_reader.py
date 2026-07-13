"""Read camera streams from GELLO multimodal Zarr episodes."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import zarr


@dataclass(frozen=True)
class CameraIntrinsics:
    """Pinhole intrinsics and the calibration stream they came from."""

    matrix: np.ndarray
    source_stream: str

    @property
    def fx(self) -> float:
        return float(self.matrix[0, 0])

    @property
    def fy(self) -> float:
        return float(self.matrix[1, 1])

    @property
    def cx(self) -> float:
        return float(self.matrix[0, 2])

    @property
    def cy(self) -> float:
        return float(self.matrix[1, 2])


def resolve_episode_path(path: str | Path) -> Path:
    """Resolve a GELLO episode without assuming a fixed store filename."""

    episode_path = Path(path).expanduser()
    if not episode_path.exists():
        raise FileNotFoundError(f"Zarr episode does not exist: {episode_path}")
    if not episode_path.is_dir():
        raise ValueError(f"Expected a Zarr directory, got: {episode_path}")

    # Zarr v3 group stores have a zarr.json at their root.  Accept any store
    # name (including timestamp-based names) instead of requiring episode.zarr.
    if not (episode_path / "zarr.json").is_file():
        raise ValueError(
            f"{episode_path} is not a Zarr v3 group (missing zarr.json). "
            "Pass the timestamp-named .zarr directory itself."
        )
    return episode_path


class GelloZarrEpisode:
    """Typed access to the camera portion of a GELLO multimodal episode."""

    FORMAT_NAME = "gello_multimodal_episode"

    def __init__(self, path: str | Path) -> None:
        self.path = resolve_episode_path(path)
        self.root = zarr.open_group(str(self.path), mode="r")
        actual_format = self.root.attrs.get("format")
        if actual_format != self.FORMAT_NAME:
            raise ValueError(
                f"Unsupported episode format {actual_format!r}; "
                f"expected {self.FORMAT_NAME!r}"
            )
        if "cameras" not in self.root:
            raise KeyError("Episode has no cameras group")

    @property
    def camera_names(self) -> tuple[str, ...]:
        return tuple(sorted(self.root["cameras"].group_keys()))

    def _camera(self, camera: str):
        cameras = self.root["cameras"]
        if camera not in cameras:
            available = ", ".join(self.camera_names) or "none"
            raise KeyError(
                f"Camera {camera!r} not found. Available cameras: {available}"
            )
        return cameras[camera]

    def frame_position(self, camera: str, sample_index: int) -> int:
        """Map the recorder-wide sample index to a camera-array row."""

        camera_group = self._camera(camera)
        if "sample_index" not in camera_group:
            raise KeyError(f"Camera {camera!r} has no sample_index array")
        indices = np.asarray(camera_group["sample_index"][:], dtype=np.uint64)
        matches = np.flatnonzero(indices == int(sample_index))
        if matches.size == 0:
            if indices.size:
                available = f"{int(indices.min())}..{int(indices.max())}"
            else:
                available = "none"
            raise KeyError(
                f"Sample {sample_index} not found for {camera!r}. "
                f"Available sample range: {available}"
            )
        return int(matches[0])

    def rgb_jpeg(self, camera: str, sample_index: int) -> bytes:
        camera_group = self._camera(camera)
        position = self.frame_position(camera, sample_index)
        rgb_group = camera_group["rgb"]
        offsets = rgb_group["offsets"]
        if position + 1 >= offsets.shape[0]:
            raise ValueError(
                f"RGB offsets are incomplete for {camera!r} sample {sample_index}"
            )
        start = int(offsets[position])
        stop = int(offsets[position + 1])
        if stop < start:
            raise ValueError(f"Invalid RGB offsets {start}..{stop}")
        return bytes(rgb_group["data"][start:stop])

    def rgb(self, camera: str, sample_index: int) -> np.ndarray:
        """Decode one RGB frame as an HxWx3 RGB uint8 array."""

        payload = np.frombuffer(self.rgb_jpeg(camera, sample_index), np.uint8)
        bgr = cv2.imdecode(payload, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(
                f"Could not decode RGB JPEG for {camera!r} sample {sample_index}"
            )
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def infrared(
        self, camera: str, side: str, sample_index: int
    ) -> np.ndarray:
        if side not in ("left", "right"):
            raise ValueError("Infrared side must be 'left' or 'right'")
        camera_group = self._camera(camera)
        position = self.frame_position(camera, sample_index)
        key = f"infrared_{side}"
        if key not in camera_group:
            raise KeyError(f"Camera {camera!r} has no {key} stream")
        return np.asarray(camera_group[key][position], dtype=np.uint8)

    def depth_raw(self, camera: str, sample_index: int) -> np.ndarray:
        camera_group = self._camera(camera)
        position = self.frame_position(camera, sample_index)
        if "depth" not in camera_group:
            raise KeyError(f"Camera {camera!r} has no depth stream")
        return np.asarray(camera_group["depth"][position])

    def _calibration(self, camera: str):
        camera_group = self._camera(camera)
        if "calibration" not in camera_group:
            raise KeyError(f"Camera {camera!r} has no calibration group")
        return camera_group["calibration"]

    def stream_intrinsics(self, camera: str, stream: str) -> CameraIntrinsics:
        calibration = self._calibration(camera)
        path = f"streams/{stream}/intrinsic_matrix"
        if path not in calibration:
            raise KeyError(
                f"Camera {camera!r} calibration has no intrinsics for {stream!r}"
            )
        matrix = np.asarray(calibration[path][:], dtype=np.float64)
        if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)):
            raise ValueError(
                f"Invalid {stream!r} intrinsic matrix for {camera!r}: {matrix}"
            )
        return CameraIntrinsics(matrix=matrix, source_stream=stream)

    def stereo_calibration(
        self, camera: str
    ) -> tuple[CameraIntrinsics, float]:
        calibration = self._calibration(camera)
        intrinsics = self.stream_intrinsics(camera, "infrared_left")
        baseline = calibration.attrs.get("stereo_baseline_m")
        if baseline is None or not np.isfinite(float(baseline)):
            raise ValueError(f"Invalid stereo baseline for {camera!r}: {baseline}")
        if float(baseline) <= 0.0:
            raise ValueError(f"Stereo baseline must be positive: {baseline}")
        return intrinsics, float(baseline)

    def depth_intrinsics(self, camera: str) -> CameraIntrinsics:
        """Return intrinsics matching the coordinate grid of saved depth."""

        calibration = self._calibration(camera)
        path = "saved_depth/intrinsics/intrinsic_matrix"
        if path not in calibration:
            raise KeyError(
                f"Camera {camera!r} calibration has no saved-depth intrinsics"
            )
        matrix = np.asarray(calibration[path][:], dtype=np.float64)
        geometry = str(
            calibration["saved_depth"].attrs.get("geometry_stream", "unknown")
        )
        if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)):
            raise ValueError(
                f"Invalid saved-depth intrinsic matrix for {camera!r}: {matrix}"
            )
        return CameraIntrinsics(matrix=matrix, source_stream=geometry)

    def depth_scale_m(self, camera: str) -> float:
        calibration = self._calibration(camera)
        if "saved_depth" not in calibration:
            raise KeyError(
                f"Camera {camera!r} calibration has no saved_depth group"
            )
        scale = calibration["saved_depth"].attrs.get("depth_scale_m")
        if scale is None or not np.isfinite(float(scale)) or float(scale) <= 0.0:
            raise ValueError(f"Invalid depth scale for {camera!r}: {scale}")
        return float(scale)

    def depth_m(self, camera: str, sample_index: int) -> np.ndarray:
        depth = self.depth_raw(camera, sample_index)
        if np.issubdtype(depth.dtype, np.integer):
            return depth.astype(np.float32) * self.depth_scale_m(camera)
        if np.issubdtype(depth.dtype, np.floating):
            return depth.astype(np.float32, copy=False)
        raise ValueError(f"Unsupported depth dtype: {depth.dtype}")

    def optical_transform(
        self,
        camera: str,
        name: str = "infrared_left_optical_to_color_optical",
    ) -> np.ndarray:
        """Load a saved 4x4 optical-frame transform."""

        calibration = self._calibration(camera)
        path = f"optical_frame_transforms/{name}/transform"
        if path not in calibration:
            raise KeyError(f"Camera {camera!r} calibration has no transform {name!r}")
        transform = np.asarray(calibration[path][:], dtype=np.float64)
        if transform.shape != (4, 4) or not np.all(np.isfinite(transform)):
            raise ValueError(f"Invalid optical transform {name!r}: {transform}")
        return transform


def depth_to_points(
    depth_m: np.ndarray,
    intrinsics: CameraIntrinsics,
    max_depth_m: float = 3.0,
    stride: int = 2,
) -> np.ndarray:
    """Back-project a depth image to XYZ points in its optical frame."""

    if stride < 1:
        raise ValueError("stride must be >= 1")
    if max_depth_m <= 0.0:
        raise ValueError("max_depth_m must be positive")
    depth_image = np.asarray(depth_m, dtype=np.float32)
    if depth_image.ndim != 2:
        raise ValueError(f"Expected an HxW depth image, got {depth_image.shape}")

    depth = depth_image[::stride, ::stride]
    v, u = np.mgrid[0 : depth.shape[0], 0 : depth.shape[1]]
    u = u.astype(np.float32) * stride
    v = v.astype(np.float32) * stride
    valid = (
        np.isfinite(depth)
        & (depth > 0.0)
        & (depth <= float(max_depth_m))
    )
    z = depth[valid]
    x = (u[valid] - intrinsics.cx) * z / intrinsics.fx
    y = (v[valid] - intrinsics.cy) * z / intrinsics.fy
    return np.column_stack((x, y, z)).astype(np.float32, copy=False)
