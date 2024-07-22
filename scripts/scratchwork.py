import nexusformat.nexus as nx
import numpy as np
import h5py
from collections import defaultdict

demo_fn = "/media/robot/0e230ee7-e486-472e-8972-20b4e9e4cf0f/bc_data/rmv2/gello/merged_demos/merged_place_bowl_on_plate/place_bowl_on_plate_vary_both_locations_big_demo.hdf5"

demo = nx.nxload(demo_fn)
print(demo.tree)

demo_file= h5py.File(demo_fn)

demo = demo_file['data/demo_1']
gripper_obs = demo['obs/gripper_position'][:]
actions = demo['absolute_actions'][:]

print()

