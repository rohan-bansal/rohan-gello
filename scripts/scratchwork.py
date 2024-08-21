import nexusformat.nexus as nx
import numpy as np
import h5py
from collections import defaultdict
import json

demo_fn = "/media/aloha/Data/robomimic-v2/Demos/Merged/new_camera_test_demo.hdf5"

demo = nx.nxload(demo_fn)
print(demo.tree)

demo_file = h5py.File(demo_fn)
env_args = json.loads(demo_file['data'].attrs['env_args'])


print()

