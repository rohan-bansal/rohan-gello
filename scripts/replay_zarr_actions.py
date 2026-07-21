#!/usr/bin/env python3
"""Replay absolute Panda actions from a GELLO Zarr episode."""

import argparse
import time

import numpy as np
import zarr
from deoxys.utils import transform_utils

from gello.robots.panda_deoxys_simple import PandaRobot


class Rate:
    def __init__(self, hz: float):
        self.period = 1.0 / hz
        self.last = time.perf_counter()

    def sleep(self) -> None:
        while self.last + self.period > time.perf_counter():
            time.sleep(0.001)
        self.last = time.perf_counter()


def load_actions(zarr_path: str) -> np.ndarray:
    print(f"Loading demo from: {zarr_path}")
    root = zarr.open_group(zarr_path, mode="r")
    actions = np.asarray(root["control/action_absolute"][:])
    print(f"Loaded {len(actions)} actions")
    return actions


def main(zarr_path: str, hz: float = 10.0, go_home: bool = True) -> None:
    actions = load_actions(zarr_path)

    print("Initializing robot...")
    robot = PandaRobot(
        "OSC_POSE",
        gripper_type="franka",
        reset_on_init=False,
    )

    try:
        if go_home:
            print("Moving to home position...")
            robot.reset()

        print(f"Replaying trajectory at {hz:g} Hz...")
        rate = Rate(hz)
        for index, action in enumerate(actions):
            position = action[:3]
            quaternion = transform_utils.axisangle2quat(action[3:6])
            gripper = action[-1]
            robot_action = np.concatenate([position, quaternion, [gripper]])
            robot.step(robot_action)
            rate.sleep()

            if index % 100 == 0:
                print(f"Replayed {index + 1}/{len(actions)}")

        print("Done!")
    finally:
        robot.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("zarr_path")
    parser.add_argument("--hz", type=float, default=10.0)
    parser.add_argument("--no-home", action="store_true")
    args = parser.parse_args()
    main(args.zarr_path, hz=args.hz, go_home=not args.no_home)
