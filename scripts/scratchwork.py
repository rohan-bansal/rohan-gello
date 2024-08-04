import nexusformat.nexus as nx
import numpy as np
import h5py
from collections import defaultdict

demo_fn = "/home/aloha/nadun/Demos/merged/camera_test_demo.hdf5"

demo = nx.nxload(demo_fn)
print(demo.tree)


print()

