import nexusformat.nexus as nx
import h5py
import time
from gello.robots.panda_deoxys_simple import PandaRobot
from deoxys.utils import transform_utils


demo_fn = "/home/aloha/nadun/Demos/experiment_1/merged/put_marker_in_bowl_demo.hdf5"
demo_file = nx.nxload(demo_fn)

print(demo_file.tree)

demo_file = h5py.File(demo_fn)
actions = demo_file['data/demo_0/absolute_actions'][:]

### Start robot
robot = PandaRobot('OSC_POSE', gripper_type='robotiq')

for i in range(actions.shape[0]):
    act = actions[i]
    act_pos = act[0:3].tolist()
    act_axis_angles = act[3:6]
    act_quat = transform_utils.axisangle2quat(act_axis_angles).tolist()
    act_gripper = act[-1].tolist()
    act = act_pos + act_quat + [act_gripper]
    robot.step(act)
    time.sleep(0.1)

