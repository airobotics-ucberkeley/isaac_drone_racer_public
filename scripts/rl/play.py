# Copyright (c) 2025, Kousheek Chakraborty
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

import argparse

from isaaclab.app import AppLauncher
from PIL import Image as PIL_Image

# add argparse arguments
parser = argparse.ArgumentParser(description="Play a checkpoint of an RL agent from skrl.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--save_cam", type = str, default = None, help = "Save drone pov camera data")
parser.add_argument("--checkpoint", type=str, default=None, help="Path to model checkpoint.")
parser.add_argument(
    "--use_pretrained_checkpoint",
    action="store_true",
    help="Use the pre-trained checkpoint from Nucleus.",
)
parser.add_argument(
    "--ml_framework",
    type=str,
    default="torch",
    choices=["torch", "jax", "jax-numpy"],
    help="The ML framework used for training the skrl agent.",
)
parser.add_argument(
    "--algorithm",
    type=str,
    default="PPO",
    choices=["AMP", "PPO", "IPPO", "MAPPO"],
    help="The RL algorithm used for training the skrl agent.",
)
parser.add_argument("--real-time", action="store_true", default=False, help="Run in real-time, if possible.")
parser.add_argument(
    "--renderer",
    type=str,
    default="RayTracedLighting",
    choices=["RayTracedLighting", "PathTracing"],
    help="Renderer to use.",
)
parser.add_argument("--log", type=int, default=None, help="Log the observations and metrics.")

# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import os
import time

import gymnasium as gym
import skrl
import torch
from packaging import version
import cv2

# check for minimum supported skrl version
SKRL_VERSION = "1.4.2"
if version.parse(skrl.__version__) < version.parse(SKRL_VERSION):
    skrl.logger.error(
        f"Unsupported skrl version: {skrl.__version__}. "
        f"Install supported version using 'pip install skrl>={SKRL_VERSION}'"
    )
    exit()

if args_cli.ml_framework.startswith("torch"):
    from skrl.utils.runner.torch import Runner
elif args_cli.ml_framework.startswith("jax"):
    from skrl.utils.runner.jax import Runner

import isaaclab_tasks  # noqa: F401
from isaaclab.envs import DirectMARLEnv, multi_agent_to_single_agent
from isaaclab.utils.dict import print_dict
from isaaclab.utils.pretrained_checkpoint import get_published_pretrained_checkpoint
from isaaclab_rl.skrl import SkrlVecEnvWrapper
from isaaclab_tasks.utils import (
    get_checkpoint_path,
    load_cfg_from_registry,
    parse_env_cfg,
)
from isaaclab.utils.math import combine_frame_transforms, matrix_from_quat


import tasks  # noqa: F401
from utils.logger import CSVLogger


# config shortcuts
algorithm = args_cli.algorithm.lower()


def main():
    """Play with skrl agent."""
    # configure the ML framework into the global skrl variable
    if args_cli.ml_framework.startswith("jax"):
        skrl.config.jax.backend = "jax" if args_cli.ml_framework == "jax" else "numpy"

    if args_cli.log and args_cli.num_envs > 1:
        raise ValueError("Logging is only supported for a single agent. Set --num_envs to 1.")

    # parse configuration
    env_cfg = parse_env_cfg(
        args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs, use_fabric=not args_cli.disable_fabric
    )
    try:
        experiment_cfg = load_cfg_from_registry(args_cli.task, f"skrl_{algorithm}_cfg_entry_point")
    except ValueError:
        experiment_cfg = load_cfg_from_registry(args_cli.task, "skrl_cfg_entry_point")

    # specify directory for logging experiments (load checkpoint)
    log_root_path = os.path.join("logs", "skrl", experiment_cfg["agent"]["experiment"]["directory"])
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Loading experiment from directory: {log_root_path}")
    # get checkpoint path
    if args_cli.use_pretrained_checkpoint:
        resume_path = get_published_pretrained_checkpoint("skrl", args_cli.task)
        if not resume_path:
            print("[INFO] Unfortunately a pre-trained checkpoint is currently unavailable for this task.")
            return
    elif args_cli.checkpoint:
        resume_path = os.path.abspath(args_cli.checkpoint)
    else:
        resume_path = get_checkpoint_path(
            log_root_path, run_dir=f".*_{algorithm}_{args_cli.ml_framework}", other_dirs=["checkpoints"]
        )
    log_dir = os.path.dirname(os.path.dirname(resume_path))

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    env.reset()

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv) and algorithm in ["ppo"]:
        env = multi_agent_to_single_agent(env)

    # get environment (step) dt for real-time evaluation
    try:
        dt = env.step_dt
    except AttributeError:
        dt = env.unwrapped.step_dt

    if args_cli.log:
        logger = CSVLogger(log_dir)

    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "play"),
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # wrap around environment for skrl
    env = SkrlVecEnvWrapper(env, ml_framework=args_cli.ml_framework)  # same as: `wrap_env(env, wrapper="auto")`


    track = env.scene["track"]
    outer = 2.70
    inner = 1.50
    depth = 0.14
    z_is_center = True
    print("Num tracks: ", track.num_objects)

    def gate_corners_midplane(pos_w, quat_w, size=1.50):   # size=1.5 inner, 2.7 outer
        R = matrix_from_quat(quat_w.unsqueeze(0))[0]
        center = pos_w.clone()
        center[2] = center[2] + 1.35 
        lateral, vertical = R[:, 1], R[:, 2]               # confirm column mapping
        h = size / 2
        sgn = torch.tensor([[-1.,1.],[1.,1.],[1.,-1.],[-1.,-1.]], device=pos_w.device)
        #return torch.stack([center for s in sgn])  # (4,3)
        return torch.stack([center + s[0]*h*lateral + s[1]*h*vertical for s in sgn])  # (4,3)
    
    def project_world_to_pixel(X_w, K, R_cw, t_cw):
        width = 640
        height = 480
        # X_w: (...,3) world points
        X_c = (R_cw @ X_w.unsqueeze(-1)).squeeze(-1) + t_cw   # camera frame
        in_front = X_c[..., 2] > 0                            # +Z is depth in ROS frame
        uvw = (K @ X_c.unsqueeze(-1)).squeeze(-1)
        uv = uvw[..., :2] / uvw[..., 2:3]
        in_view = (uv[...,0] >= 0) & (uv[...,0] < width) & \
                (uv[...,1] >= 0) & (uv[...,1] < height)
        return uv, in_front & in_view
    
    def draw_points(rgb, uv, vis, radius=6, color=(0, 0, 255), thickness=2):
        img = rgb.copy()                       # don't mutate the original
        if img.shape[2] == 4:                  # drop alpha if RGBA
            img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
        else:                                  # Isaac gives RGB; OpenCV wants BGR
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

        uv_np  = uv.detach().cpu().numpy()
        vis_np = vis.detach().cpu().numpy()

        for (u, v), ok in zip(uv_np, vis_np):
            if not ok:
                continue
            cv2.circle(img, (int(round(u)), int(round(v))), radius, color, thickness)

        return img                              # BGR, ready for cv2.imwrite


    gate_corners_w = torch.stack([
        gate_corners_midplane(track.data.object_pos_w[0, g],
                            track.data.object_quat_w[0, g])
        for g in range(track.num_objects)
        ]
    )
    K = env.scene["tiled_camera"].data.intrinsic_matrices[0]   # constant       


    print("Gate Positions: ")
    print(gate_corners_w)
    print()

    print("K")
    print(K)
    print()

    fu, fv = 286.1049216472548, 379.74681979953806
    cu, cv = 298.6928654543223, 259.9514882177658

    K2 = torch.tensor([[fu, 0.0, cu],
                    [0.0, fv, cv],
                    [0.0, 0.0, 1.0]])

    print("K2")
    print(K2)
    print()



    # configure and instantiate the skrl runner
    # https://skrl.readthedocs.io/en/latest/api/utils/runner.html
    experiment_cfg["trainer"]["close_environment_at_exit"] = False
    experiment_cfg["agent"]["experiment"]["write_interval"] = 0  # don't log to TensorBoard
    experiment_cfg["agent"]["experiment"]["checkpoint_interval"] = 0  # don't generate checkpoints
    runner = Runner(env, experiment_cfg)

    print(f"[INFO] Loading model checkpoint from: {resume_path}")
    runner.agent.load(resume_path)
    # set agent to evaluation mode
    runner.agent.set_running_mode("eval")

    # reset environment
    obs, _ = env.reset()
    timestep = 0
    num_episode = 0
    # simulate environment
    frame_count = 0
    while simulation_app.is_running():
        start_time = time.time()

        # run everything in inference mode
        with torch.inference_mode():
            # agent stepping
            outputs = runner.agent.act(obs, timestep=0, timesteps=0)
            # - multi-agent (deterministic) actions
            if hasattr(env, "possible_agents"):
                actions = {a: outputs[-1][a].get("mean_actions", outputs[0][a]) for a in env.possible_agents}
            # - single-agent (deterministic) actions
            else:
                actions = outputs[-1].get("mean_actions", outputs[0])
            # env stepping
            obs, rew, terminated, truncated, info = env.step(actions)


        

        camera_data = env.scene["tiled_camera"].data.output["rgb"].detach().cpu().numpy().squeeze()
        cmd = env.command_manager.get_term("target")     # the GateTargetingCommand instance
        imu_data = env.scene["imu"].data

        cam = env.scene["tiled_camera"]
        

        robot = env.scene["robot"]
        p_wb = robot.data.root_pos_w[0:1]      # (1,3)
        q_wb = robot.data.root_quat_w[0:1]     # (1,4)
        
        #print("cam pos:", cam.data.pos_w[0].cpu().numpy(), "cam ori:", cam.data.quat_w_ros[0].cpu().numpy(), "robot:", env.scene["robot"].data.root_pos_w[0].cpu().numpy())

       

        # static offset from your OffsetCfg (pos=(0.14,0,0.05))
        t_bc = torch.tensor([[0.14, 0.0, 0.05]], device=p_wb.device)
        q_bc = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=p_wb.device)  # OffsetCfg rot (identity)

        p_wc, q_wc = combine_frame_transforms(p_wb, q_wb, t_bc, q_bc)    # camera world pose, fresh every step

        #p_wc = cam.data.pos_w[0]          # camera position in world, (3,)
        #q_wc = cam.data.quat_w_ros[0]     # camera orientation, ROS/optical convention, (w,x,y,z)
        #track = env.scene["track"]

        #R_wc = matrix_from_quat(cam.data.quat_w_ros[0])
        #R_cw = R_wc.transpose(-1, -2)
        #t_cw = -R_cw @ cam.data.pos_w[0]    # extrinsics change because camera moved

        R_opt_in_body = torch.tensor([[ 0.0,  0.0, 1.0],
                              [-1.0,  0.0, 0.0],
                              [ 0.0, -1.0, 0.0]], device=q_wc.device)

        #R_wc = matrix_from_quat(q_wc) @ R_opt_in_body
        #print("R_cw shape: ", R_wc.shape)
        R_wc = matrix_from_quat(q_wc[0]) @ R_opt_in_body
        R_cw = R_wc.transpose(-1, -2)
        t_cw = -R_cw @ p_wc[0]    # extrinsics change because camera moved

        g  = cmd.next_gate_idx[0].item()
        uv, valid = project_world_to_pixel(gate_corners_w, K, R_cw, t_cw)  # reproject


        
        #print({k: tuple(v.shape) for k, v in vars(cmd).items()
        #    if torch.is_tensor(v)})                    # one-time: spot the (num_envs,) int tensor
        next_gate = cmd.next_gate_idx[0].item()          # index of the gate ahead, env 0

        # either look it up in the track collection:
        next_gate_pos_w = track.data.object_pos_w[0, next_gate]

        #print("Next Gate: ", next_gate)
        #print("Next Gate Pos", next_gate_pos_w )

        

        frame_count += 1
        if args_cli.save_cam and frame_count%10==0:
                
            scene_name = env_cfg.scene_bg.split('_')[0]#env_cfg.scene.scene_name.split('_')[0]
            camera_out_dir = f"{args_cli.save_cam}/{args_cli.task}/{scene_name}"
            if args_cli.save_cam:
                os.makedirs(camera_out_dir, exist_ok = True)
            frame_filename = os.path.join(
                        camera_out_dir, 
                        f"frame_{frame_count}.png"
                    )
            #PIL_Image.fromarray(camera_data).save(frame_filename)
            out = draw_points(camera_data, uv.reshape(-1, 2), valid.reshape(-1))
            cv2.imwrite(frame_filename, out)
            frame_count+=1


        if args_cli.video:
            timestep += 1
            # exit the play loop after recording one video
            if timestep == args_cli.video_length:
                break

        # time delay for real-time evaluation
        sleep_time = dt - (time.time() - start_time)
        if args_cli.real_time and sleep_time > 0:
            time.sleep(sleep_time)

        if args_cli.log:
            if truncated or terminated:
                num_episode += 1
                logger.save()
                if num_episode >= args_cli.log:
                    break
            logger.log(info["metrics"])

    # close the simulator
    env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
