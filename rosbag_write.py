import os
import cv2
import numpy as np
from pathlib import Path
from rosbags.rosbag2 import Writer
from rosbags.typesys import Stores, get_typestore
from rosbags.typesys.stores.ros2_humble import (
    sensor_msgs__msg__Image as Image,
    std_msgs__msg__Header as Header,
    builtin_interfaces__msg__Time as Time,
)

typestore = get_typestore(Stores.ROS2_HUMBLE)

# Config
IMAGE_DIR = "cam_v6_scenes/Isaac-Drone-Racer-A2RL-full-Play-v6/"   # directory of directories
OUTPUT_BAG = "a2rl_drone_cam_sim"
TOPIC = "/camera/image_raw"
FPS = 30

with Writer(OUTPUT_BAG, version=2) as writer:
    conn = writer.add_connection(TOPIC, Image.__msgtype__, typestore=typestore)
    
    timestamp_ns = 0
    dt_ns = int(1e9 / FPS)

    # Walk directory of directories
    for subdir in sorted(os.listdir(IMAGE_DIR)):
        subdir_path = os.path.join(IMAGE_DIR, subdir)
        if not os.path.isdir(subdir_path):
            continue
            
        for img_file in sorted(os.listdir(subdir_path)):
            if not img_file.endswith(('.png', '.jpg', '.jpeg')):
                continue
                
            img_path = os.path.join(subdir_path, img_file)
            img = cv2.imread(img_path)
            # --- NEW SAFETY CHECK ---
            if img is None:
                print(f"Warning: OpenCV could not read '{img_path}'. Skipping this file.")
                continue
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            h, w, c = img_rgb.shape
            sec = timestamp_ns // int(1e9)
            nanosec = timestamp_ns % int(1e9)

            msg = Image(
                header=Header(
                    stamp=Time(sec=sec, nanosec=nanosec),
                    frame_id='camera'
                ),
                height=h,
                width=w,
                encoding='rgb8',
                is_bigendian=False,
                step=w * 3,
                data=img_rgb.flatten().astype(np.uint8),
            )

            writer.write(conn, timestamp_ns, typestore.serialize_cdr(msg, Image.__msgtype__))
            timestamp_ns += dt_ns

print(f"Bag written to {OUTPUT_BAG}")