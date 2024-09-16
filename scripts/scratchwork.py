import nexusformat.nexus as nx
import numpy as np
import h5py
from collections import defaultdict
import json

demo_fn = "/media/aloha/Data/robomimic-v2/Demos/Merged/can/move_to_skynet/left_cam_high_75_demos_filtered.hdf5"

demo = nx.nxload(demo_fn)
print(demo.tree)

demo_file = h5py.File(demo_fn)
demo = demo_file['data/demo_0']

control_enabled = demo["control_enabled"][:]
# absolute_actions = demo['absolute_actions'][:]
# delta_actions = demo['delta_actions'][:]
#
# eef_pos = demo['obs/eef_pos'][:]
# eef_quat = demo['obs/eef_quat'][:]
# eef_angles = demo['obs/eef_axis_angle'][:]
# env_args = json.loads(demo_file['data'].attrs['env_args'])


print()

