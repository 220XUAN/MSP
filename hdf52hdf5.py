import os
import h5py
import numpy as np
import cv2
import io
from tqdm import tqdm
from mmengine import fileio

import os

base_dir = "/home/extend2/lzx/Dataset/filter_libero/image_224/libero/libero_spatial"  # ??????

all_files = os.listdir(base_dir)
hdf5_files = [f for f in all_files if f.endswith(".hdf5")]

print(f"Total files in dir: {len(all_files)}")
print(f"Total .hdf5 files : {len(hdf5_files)}")

# Show which files are excluded
excluded = set(all_files) - set(hdf5_files)
print("Excluded files:")
for f in excluded:
    print(f"  {f!r}")


data_names = ['libero_spatial']

for data_name in data_names:
    obs_keys = ['agentview_rgb', 'eye_in_hand_rgb']
    base_dir = f'/home/extend2/lzx/Dataset/filter_libero/image_224/libero/{data_name}'
    save_base_dir = f'/home/extend2/lzx/Dataset/LBP_libero/{data_name}'
    os.makedirs(save_base_dir, exist_ok=True)

    hdf5_path_list = [f for f in os.listdir(base_dir) if f.endswith(".hdf5")]

    for hdf5_path in hdf5_path_list:
        save_dir = os.path.join(save_base_dir, hdf5_path.split('.')[0])

        # Skip if already processed
        if os.path.exists(save_dir):
            print(f"Skipping already processed: {hdf5_path}")
            continue

        try:
            # open file
            hdf5_file = h5py.File(os.path.join(base_dir, hdf5_path), 'r', swmr=False, libver='latest')
            demos = list(hdf5_file["data"].keys())
            inds = np.argsort([int(elem[5:]) for elem in demos])
            demos_sorted = [demos[i] for i in inds]

            # language instruction
            lang_instruction = hdf5_path.split("_demo.hdf5")[0].replace("_", " ")
            lang_instruction = ''.join([char for char in lang_instruction if not (char.isupper() or char.isdigit())])
            lang_instruction = lang_instruction.lstrip(' ')

            # process demos
            for ep in tqdm(demos_sorted, desc=f"Processing {hdf5_path}"):
                all_data = {}
                all_data["third_image"] = hdf5_file[f"data/{ep}/obs/agentview_rgb"][()].astype('float32')
                all_data["wrist_image"] = hdf5_file[f"data/{ep}/obs/eye_in_hand_rgb"][()].astype('float32')
                all_data["action"] = hdf5_file[f"data/{ep}/actions/"][()].astype('float32')
                all_data['state'] = hdf5_file[f"data/{ep}/robot_states/"][()].astype('float32')
                all_data['lang'] = lang_instruction

                # compress images
                compressed_3rd_img = []
                compressed_wrist_img = []
                for i in range(all_data["third_image"].shape[0]):
                    img_3rd = all_data["third_image"][i][::-1, ::-1]
                    _, encimg_3rd = cv2.imencode('.jpg', img_3rd)
                    compressed_3rd_img.append(encimg_3rd)

                for i in range(all_data["wrist_image"].shape[0]):
                    img_wrist = all_data["wrist_image"][i]
                    _, encimg_wrist = cv2.imencode('.jpg', img_wrist)
                    compressed_wrist_img.append(encimg_wrist)

                # save
                os.makedirs(save_dir, exist_ok=True)
                f = io.BytesIO()
                h = h5py.File(f, 'w')
                g = h.create_group('observation')
                dset = g.create_dataset('third_image', (len(compressed_3rd_img),), dtype=h5py.vlen_dtype(np.uint8))
                for i, image in enumerate(compressed_3rd_img):
                    dset[i] = image

                dset_wrist = g.create_dataset('wrist_image', (len(compressed_wrist_img),), dtype=h5py.vlen_dtype(np.uint8))
                for i, image in enumerate(compressed_wrist_img):
                    dset_wrist[i] = image

                h['action'] = all_data['action']
                h['proprio'] = all_data['state']
                h['language_instruction'] = all_data['lang']

                file_save_path = os.path.join(save_dir, f"{ep}.hdf5")
                h.close()
                fileio.put(f.getvalue(), file_save_path)

            print(f"? Finished processing: {hdf5_path}")

        except Exception as e:
            print(f"? Error processing {hdf5_path}: {e}")
            continue