import argparse
from glob import glob
import os
import h5py
import json
import numpy as np
from collections import defaultdict

def merge_hdf5s(demo_dir, save_dir):
    """
    Helper function to merge all source demonstration hdf5s
    into one hdf5 in order.
    """
    source_hdf5s = glob(os.path.join(demo_dir, "*.hdf5"))

    all_hdf5s = []
    for source_hdf5_path in source_hdf5s:
        all_hdf5s.append(source_hdf5_path)

    # write demos in order to new file
    merged_hdf5_path = os.path.join(save_dir, "source.hdf5")
    f_new = h5py.File(merged_hdf5_path, "w")
    f_new_grp = f_new.create_group("data")

    for i, source_hdf5_path in enumerate(all_hdf5s):
        print(f"Copying source demo: {i}")
        with h5py.File(source_hdf5_path, "r") as f:
            # copy this episode over under a different name
            demo_str = "demo_{}".format(i)
            f.copy("data/demo_0", f_new_grp, name=demo_str)

    f_new.close()


def postprocess_hdf5(src_hdf5_path, dst_hdf5_path):
    """
    Helper function to postprocess the collected (merged) demonstrations by
    aggregating chunks of data into single datasets per demonstration,
    """

    with h5py.File(src_hdf5_path, "r") as f_src:

        # ensure we traverse demos in order
        src_demos = list(f_src["data"].keys())
        inds = np.argsort([int(elem[5:]) for elem in src_demos])
        src_demos = [src_demos[i] for i in inds]

        with h5py.File(dst_hdf5_path, "w") as f_dst:

            f_dst_grp = f_dst.create_group("data")
            num_written = 0
            total_samples = 0

            for demo_ind, src_demo_key in enumerate(src_demos):
                print(f"Postprocessing demo: {demo_ind}")

                # source group for this demonstration i.e. demo_{0,1,etc}
                src_grp = f_src["data"][src_demo_key]

                #destination group for this demo
                dst_grp = f_dst_grp.create_group("demo_{}".format(num_written))

                # first, we will merge the chunks of the various data in this trajectory

                # TODO: currently relying on Python to maintain the link to the dst_grp object so that when it is
                # changed in the function below, it also changes in the f_dst_grp object. This is very sketchy and
                # probably should be changed

                dst_grp = merge_chunks_and_create_dest_grp(src_grp, dst_grp)

                # f_dst_grp["demo_{}".format(num_written)] = dst_grp
                total_samples += dst_grp.attrs["num_samples"]
                num_written += 1

            f_dst_grp.attrs["total"] = total_samples


def merge_chunks_and_create_dest_grp(src_grp, dst_grp):
    """
    Merge all the chunks of a source demo and return it
    demo: a src demo
    """
    obs_key_to_merged_obs = defaultdict(list)
    actions_merged = []
    for chunk in src_grp.keys():
        actions = src_grp[chunk]["action"]
        actions_merged.append(actions)
        all_obs = src_grp[chunk]["obs"]
        for obs in all_obs:
            obs_key_to_merged_obs[obs].append(all_obs[obs])

    actions_merged = np.concatenate(actions_merged, axis=0)
    dst_grp.create_dataset("absolute_actions", data=np.array(actions_merged))

    for obs in obs_key_to_merged_obs:
        merged_obs = np.concatenate(obs_key_to_merged_obs[obs], axis=0)
        dst_grp.create_dataset(f"obs/{obs}", data=np.array(merged_obs))

    delta_actions = np.zeros(actions_merged.shape)
    delta_actions[1:, :] = actions_merged[1:, :] - actions_merged[0:-1, :]
    dst_grp.create_dataset("delta_actions", data=np.array(delta_actions))
    dst_grp.attrs["num_samples"] = actions_merged.shape[0]

    # assume sparse rewards for now, that occur at the end of a demonstration
    rewards = np.zeros(actions_merged.shape[0])
    rewards[-1] = 1.
    dones = np.zeros(actions_merged.shape[0])
    dones[-1] = 1.
    dones = dones.astype(int)
    dst_grp.create_dataset("rewards", data=np.array(rewards))
    dst_grp.create_dataset("dones", data=np.array(dones))

    return dst_grp


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    # location of folder to save hdf5 files in
    parser.add_argument(
        "--save_dir",
        default="",
        type=str,
    )

    # location of source folder with hdf5s to merge / postprocess (optional)
    # if not provided, a source.hdf5 folder must be present in @save_dir,
    # corresponding to the merged source demonstration file.
    parser.add_argument(
        "--demo_dir",
        type=str,
        default="",
    )

    args = parser.parse_args()

    # create save dir if it doesn't exist
    if not os.path.exists(args.save_dir):
        os.makedirs(args.save_dir)

    if args.demo_dir is not None:
        # merge hdf5s into one source hdf5 first (with sorted demos)
        merge_hdf5s(demo_dir=args.demo_dir, save_dir=args.save_dir)

        # paths to source and postprocessed hdf5s
    source_hdf5_path = os.path.join(args.save_dir, "source.hdf5")
    assert os.path.exists(source_hdf5_path)
    dest_hdf5_path = os.path.join(args.save_dir, "demo.hdf5")

    postprocess_hdf5(src_hdf5_path=source_hdf5_path, dst_hdf5_path=dest_hdf5_path)