import os
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from gello.cameras.camera import CameraDriver


def get_device_ids() -> List[str]:
    import pyrealsense2 as rs

    ctx = rs.context()
    return [
        dev.get_info(rs.camera_info.serial_number)
        for dev in ctx.query_devices()
    ]


class RealSenseCamera(CameraDriver):
    """Capture synchronized RGB, depth, and stereo-infrared RealSense frames."""

    def __repr__(self) -> str:
        return f"RealSenseCamera(device_id={self._device_id})"

    def __init__(
        self,
        device_id: Optional[str] = None,
        flip: bool = False,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        enable_infrared: bool = True,
        align_depth_to_color: bool = True,
    ):
        import pyrealsense2 as rs

        self._rs = rs
        self._device_id = None if device_id is None else str(device_id)
        self._flip = bool(flip)
        self._enable_infrared = bool(enable_infrared)
        self._align_depth_to_color = bool(align_depth_to_color)
        self._closed = False

        self._pipeline = rs.pipeline()
        config = rs.config()
        if self._device_id is not None:
            config.enable_device(self._device_id)

        config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
        config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        if self._enable_infrared:
            config.enable_stream(
                rs.stream.infrared, 1, width, height, rs.format.y8, fps
            )
            config.enable_stream(
                rs.stream.infrared, 2, width, height, rs.format.y8, fps
            )

        pipeline_started = False
        try:
            self._profile = self._pipeline.start(config)
            pipeline_started = True
            self._align = (
                rs.align(rs.stream.color)
                if self._align_depth_to_color
                else None
            )
            self._calibration = self._read_calibration()
            if self._device_id is None:
                self._device_id = self._calibration["device"]["serial_number"]
        except BaseException:
            if pipeline_started:
                try:
                    self._pipeline.stop()
                except BaseException:
                    pass
            self._closed = True
            raise

        print(f"STARTED REALSENSE WITH ID: {self._device_id}")

    @staticmethod
    def _intrinsics_to_dict(intrinsics: Any) -> Dict[str, Any]:
        return {
            "width": int(intrinsics.width),
            "height": int(intrinsics.height),
            "fx": float(intrinsics.fx),
            "fy": float(intrinsics.fy),
            "ppx": float(intrinsics.ppx),
            "ppy": float(intrinsics.ppy),
            "distortion_model": str(intrinsics.model),
            "distortion_coefficients": [
                float(value) for value in intrinsics.coeffs
            ],
            "intrinsic_matrix": [
                [float(intrinsics.fx), 0.0, float(intrinsics.ppx)],
                [0.0, float(intrinsics.fy), float(intrinsics.ppy)],
                [0.0, 0.0, 1.0],
            ],
        }

    @staticmethod
    def _extrinsics_to_dict(
        extrinsics: Any,
        source_frame: Optional[str] = None,
        target_frame: Optional[str] = None,
    ) -> Dict[str, Any]:
        # librealsense exposes rs2_extrinsics.rotation as a column-major flat
        # array. Store an ordinary row-major matrix satisfying
        # p_target = rotation @ p_source + translation.
        rotation = np.asarray(extrinsics.rotation, dtype=np.float64).reshape(
            3, 3, order="F"
        )
        translation = np.asarray(extrinsics.translation, dtype=np.float64)
        transform = np.eye(4, dtype=np.float64)
        transform[:3, :3] = rotation
        transform[:3, 3] = translation
        result = {
            "rotation": rotation.tolist(),
            "translation_m": translation.tolist(),
            "transform": transform.tolist(),
            "equation": "point_target = rotation @ point_source + translation_m",
            "matrix_layout": "row_major",
        }
        if source_frame is not None:
            result["source_frame"] = source_frame
        if target_frame is not None:
            result["target_frame"] = target_frame
        return result

    def _read_calibration(self) -> Dict[str, Any]:
        rs = self._rs
        device = self._profile.get_device()

        def device_info(info: Any) -> Optional[str]:
            return device.get_info(info) if device.supports(info) else None

        stream_profiles = {
            "color": self._profile.get_stream(rs.stream.color),
            "depth": self._profile.get_stream(rs.stream.depth),
        }
        if self._enable_infrared:
            stream_profiles["infrared_left"] = self._profile.get_stream(
                rs.stream.infrared, 1
            )
            stream_profiles["infrared_right"] = self._profile.get_stream(
                rs.stream.infrared, 2
            )

        streams = {
            name: self._intrinsics_to_dict(
                profile.as_video_stream_profile().get_intrinsics()
            )
            for name, profile in stream_profiles.items()
        }
        extrinsics = {}
        for source_name, source_profile in stream_profiles.items():
            for target_name, target_profile in stream_profiles.items():
                if source_name == target_name:
                    continue
                key = f"{source_name}_to_{target_name}"
                extrinsics[key] = self._extrinsics_to_dict(
                    source_profile.get_extrinsics_to(target_profile),
                    source_frame=f"{source_name}_optical_frame",
                    target_frame=f"{target_name}_optical_frame",
                )

        depth_sensor = device.first_depth_sensor()
        calibration = {
            "device": {
                "serial_number": device_info(rs.camera_info.serial_number),
                "name": device_info(rs.camera_info.name),
                "firmware_version": device_info(rs.camera_info.firmware_version),
                "product_line": device_info(rs.camera_info.product_line),
            },
            "depth_scale_m": float(depth_sensor.get_depth_scale()),
            "depth_aligned_to_color": self._align_depth_to_color,
            "pixels_flipped_180": self._flip,
            "optical_frame_convention": "x_right_y_down_z_forward",
            "streams": streams,
            "extrinsics": extrinsics,
        }
        saved_depth_geometry = (
            "color" if self._align_depth_to_color else "depth"
        )
        calibration["saved_depth"] = {
            "source_stream": "depth",
            "geometry_stream": saved_depth_geometry,
            "optical_frame": f"{saved_depth_geometry}_optical_frame",
            "intrinsics": streams[saved_depth_geometry],
            "depth_scale_m": float(depth_sensor.get_depth_scale()),
        }
        if self._enable_infrared:
            baseline = np.asarray(
                extrinsics["infrared_left_to_infrared_right"]["translation_m"],
                dtype=np.float64,
            )
            calibration["stereo_baseline_m"] = float(np.linalg.norm(baseline))
            # Explicit, stable path for the transform needed to project points
            # from the saved left IR optical frame into the color optical frame.
            calibration["optical_frame_transforms"] = {
                "infrared_left_optical_to_color_optical": extrinsics[
                    "infrared_left_to_color"
                ]
            }
        return calibration

    @property
    def calibration(self) -> Dict[str, Any]:
        return self._calibration

    def read(
        self,
        img_size: Optional[Tuple[int, int]] = None,
    ) -> dict:
        """Read one synchronized frameset from the selected RealSense device."""
        if self._closed:
            raise RuntimeError("Cannot read from a closed RealSense camera")

        frames = self._pipeline.wait_for_frames()
        read_wall_time_ns = time.time_ns()
        read_monotonic_time_ns = time.monotonic_ns()

        output_frames = self._align.process(frames) if self._align else frames
        color_frame = output_frames.get_color_frame()
        depth_frame = output_frames.get_depth_frame()
        if not color_frame or not depth_frame:
            raise RuntimeError(f"Incomplete RGB/depth frameset from {self._device_id}")

        color_bgr = np.asanyarray(color_frame.get_data())
        image = np.ascontiguousarray(color_bgr[:, :, ::-1])
        # Own every returned buffer. Keeping RealSense-backed numpy views in the
        # recorder queue exhausts the SDK frame pool after a small number of
        # samples and can also expose reused memory to the writer thread.
        depth = np.array(depth_frame.get_data(), copy=True)

        infrared_left = None
        infrared_right = None
        if self._enable_infrared:
            left_frame = frames.get_infrared_frame(1)
            right_frame = frames.get_infrared_frame(2)
            if not left_frame or not right_frame:
                raise RuntimeError(
                    f"Incomplete stereo-infrared frameset from {self._device_id}"
                )
            infrared_left = np.array(left_frame.get_data(), copy=True)
            infrared_right = np.array(right_frame.get_data(), copy=True)

        if img_size is not None:
            image = cv2.resize(image, img_size, interpolation=cv2.INTER_AREA)
            depth = cv2.resize(depth, img_size, interpolation=cv2.INTER_NEAREST)
            if infrared_left is not None:
                infrared_left = cv2.resize(
                    infrared_left, img_size, interpolation=cv2.INTER_AREA
                )
                infrared_right = cv2.resize(
                    infrared_right, img_size, interpolation=cv2.INTER_AREA
                )

        if self._flip:
            image = cv2.rotate(image, cv2.ROTATE_180)
            depth = cv2.rotate(depth, cv2.ROTATE_180)
            if infrared_left is not None:
                infrared_left = cv2.rotate(infrared_left, cv2.ROTATE_180)
                infrared_right = cv2.rotate(infrared_right, cv2.ROTATE_180)

        data = {
            "rgb": image,
            "depth": depth,
            "read_wall_time_ns": read_wall_time_ns,
            "read_monotonic_time_ns": read_monotonic_time_ns,
        }
        for stream_name, frame in (
            ("rgb", color_frame),
            ("depth", depth_frame),
        ):
            data[f"{stream_name}_timestamp_ms"] = float(frame.get_timestamp())
            data[f"{stream_name}_frame_number"] = int(frame.get_frame_number())
            data[f"{stream_name}_timestamp_domain"] = str(
                frame.get_frame_timestamp_domain()
            )
        if infrared_left is not None:
            data["infrared_left"] = infrared_left
            data["infrared_right"] = infrared_right
            for stream_name, frame in (
                ("infrared_left", left_frame),
                ("infrared_right", right_frame),
            ):
                data[f"{stream_name}_timestamp_ms"] = float(
                    frame.get_timestamp()
                )
                data[f"{stream_name}_frame_number"] = int(
                    frame.get_frame_number()
                )
                data[f"{stream_name}_timestamp_domain"] = str(
                    frame.get_frame_timestamp_domain()
                )
        return data

    @property
    def type(self):
        return "RealSense"

    def close(self) -> None:
        if not self._closed:
            self._pipeline.stop()
            self._closed = True


def _debug_read(camera, save_datastream=False):
    cv2.namedWindow("image")
    cv2.namedWindow("depth")
    counter = 0
    if not os.path.exists("images"):
        os.makedirs("images")
    if save_datastream and not os.path.exists("stream"):
        os.makedirs("stream")
    while True:
        data = camera.read()
        image = data["rgb"]
        depth = data["depth"]
        depth_display = cv2.convertScaleAbs(depth, alpha=0.03)
        key = cv2.waitKey(1)
        cv2.imshow("image", image[:, :, ::-1])
        cv2.imshow("depth", depth_display)
        if key == ord("s"):
            cv2.imwrite(f"images/image_{counter}.png", image[:, :, ::-1])
            cv2.imwrite(f"images/depth_{counter}.png", depth)
        if save_datastream:
            cv2.imwrite(f"stream/image_{counter}.png", image[:, :, ::-1])
            cv2.imwrite(f"stream/depth_{counter}.png", depth)
        counter += 1
        if key == 27:
            break


if __name__ == "__main__":
    device_ids = get_device_ids()
    print(f"Found {len(device_ids)} devices")
    print(device_ids)
    camera = RealSenseCamera(flip=False, device_id=device_ids[0])
    try:
        _debug_read(camera, save_datastream=True)
    finally:
        camera.close()
