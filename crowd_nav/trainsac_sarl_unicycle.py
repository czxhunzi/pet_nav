import logging
import numpy as np
import torch
import sys
import argparse
import configparser
import os
import shutil
import gym
from crowd_sim.envs.utils.robot import Robot
from crowd_nav.policy.sarl_sac_unicycle import SARLSAC
from crowd_sim.envs.utils.action import ActionXY, ActionRot
from crowd_sim.envs.utils.state import JointState
from crowd_sim.envs.utils.info import *
from crowd_nav.utils.utils_state_unicycle import transform, pad_state

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)


def main():
    # 创建一个解析器
    parser = argparse.ArgumentParser('Parse configuration file')
    # default后是默认值
    parser.add_argument('--env_config', type=str, default='configs/env.config')
    parser.add_argument('--policy_config', type=str, default='configs/policy.config')
    parser.add_argument('--train_config', type=str, default='configs/train.config')
    parser.add_argument('--output_dir', type=str, default='data/output')
    parser.add_argument('--weights', type=str)
    # 使用选项时，值被设置为true
    parser.add_argument('--resume', default=False, action='store_true')
    parser.add_argument('--gpu', default=True, action='store_true')
    parser.add_argument('--debug', default=False, action='store_true')
    parser.add_argument('--video_file', type=str, default=None)
    args = parser.parse_args()
    # make_new_dir = True
    # if os.path.exists(args.output_dir):
    #     key = 'y'
    #     if key == 'y' and not args.resume:
    #         shutil.rmtree(args.output_dir)
    #     else:
    #         make_new_dir = False
    #         # 让args.env_config指向data/output下的同名文件
    #         args.env_config = os.path.join(args.output_dir, os.path.basename(args.env_config))
    #         args.policy_config = os.path.join(args.output_dir, os.path.basename(args.policy_config))
    #         args.train_config = os.path.join(args.output_dir, os.path.basename(args.train_config))
    #     if make_new_dir:
    #         os.makedirs(args.output_dir)
    #         shutil.copy(args.env_config, args.output_dir)
    #         shutil.copy(args.policy_config, args.output_dir)
    #         shutil.copy(args.train_config, args.output_dir)
    base_output_dir = args.output_dir
    idx = 1
    while True:
        new_output_dir = f"{base_output_dir}_{idx}"
        if not os.path.exists(new_output_dir):
            args.output_dir = new_output_dir
            break
        idx += 1
    os.makedirs(args.output_dir)
    shutil.copy(args.env_config, args.output_dir)
    shutil.copy(args.policy_config, args.output_dir)
    shutil.copy(args.train_config, args.output_dir)
    log_file = os.path.join(args.output_dir, 'output.log')
    rl_weight_file = os.path.join(args.output_dir, 'rl_model.pth')
    rl_weight_file2 = os.path.join(args.output_dir, 'rl_model.pth2')
    rl_weight_file3 = os.path.join(args.output_dir, 'rl_model.pth3')
    rl_weight_file4 = os.path.join(args.output_dir, 'rl_model.pth4')

    mode = 'a' if args.resume else 'w'
    file_handler = logging.FileHandler(log_file, mode=mode)
    stdout_handler = logging.StreamHandler(sys.stdout)
    level = logging.INFO if not args.debug else logging.DEBUG
    logging.basicConfig(level=level, handlers=[stdout_handler, file_handler],
                        format='%(asctime)s, %(levelname)s: %(message)s', datefmt="%Y-%m-%d %H:%M:%S")
    torch.cuda.set_device(0)
    device = torch.device("cuda:0" if torch.cuda.is_available() and args.gpu else "cpu")
    logging.info('Using device: %s', device)
    policy = SARLSAC(2, 50000, 256)
    env_config = configparser.RawConfigParser()
    env_config.read(args.env_config)
    env = gym.make('CrowdSim-v0')
    env.configure(env_config)
    robot = Robot(env_config, 'robot')
    env.set_robot(robot)
    robot.set_policy(policy)
    robot.print_info()
    timeout = 0
    phase = 'train'
    v_max = robot.v_pref
    r_max  = np.pi / 6
    logging.info('v_max (robot.v_pref) = %.4f', v_max)
    for episode in range(0, 50000):
        ob = env.reset(phase = phase)
        total_reward = 0
        done = False
        success_rate = 0.0
        collision_rate = 0.0
        info = ''
        joint_state = JointState(robot.get_full_state(), ob)
        state = transform(joint_state)
        # print("state 张量的形状为：", state.shape)
        while not done:
            joint_state = JointState(robot.get_full_state(), ob)
            state = transform(joint_state)
            # print("state 张量的形状为：", state.shape) torch.Size([5, 13])
            action = policy.predict(state, deterministic=True)
            action = action.cpu()
            # action_use = ActionXY(np.float32(action[0][0]) * v_max, np.float32(action[0][1]) * v_max)
            v_norm = action[0][0] 
            r_norm = action[0][1]
            v_cmd  = (v_norm + 1.0) * 0.5 * v_max
            r_cmd  = r_norm * r_max
            action_use = ActionRot(np.float32(v_cmd), np.float32(r_cmd)) 

            ob, reward, done, info = env.step(action_use)
            next_joint_state = JointState(robot.get_full_state(), ob)
            next_state = transform(next_joint_state)

            #添加的人数变化的代码
            # state_padded = pad_state(state, n_max=5)
            # next_state_padded = pad_state(next_state, n_max=5)
            # policy.replay_buffer.push(state_padded, action, reward, next_state_padded, done)

            policy.replay_buffer.push(state.cpu(), action, reward, next_state.cpu(), done)
            total_reward += reward
        # env.render(mode = 'video', output_file = args.video_file)    
        if len(policy.replay_buffer) > 1000:
            policy.optim_sac(episode)
        if isinstance(info, ReachGoal):
            success_rate = 1.0
            avg_nav_time = env.global_time
        elif isinstance(info, Collision):
            collision_rate = 1.0
            avg_nav_time = env.global_time
        elif isinstance(info, Timeout):
            timeout += 1
            avg_nav_time = env.global_time
        else:
            raise ValueError('Invalid end signal from environment')

        extra_info = '' if episode is None else 'in episode {} '.format(episode)
        logging.info(
            '{:<5} {}has success rate: {:.2f}, collision rate: {:.2f}, nav time: {:.2f}, total reward: {:.4f}'.
            format(phase.upper(), extra_info, success_rate, collision_rate, avg_nav_time,
                   total_reward))
        if episode % 1000 == 0 and episode != 0:
            torch.save(policy.policynet.state_dict(), rl_weight_file)
        if episode == 19999:
            torch.save(policy.policynet.state_dict(), rl_weight_file2)
        if episode == 29999:
            torch.save(policy.policynet.state_dict(), rl_weight_file3)
        if episode == 39999:
            torch.save(policy.policynet.state_dict(), rl_weight_file4)
    torch.save(policy.policynet.state_dict(), rl_weight_file)


if __name__ == '__main__':
    main()
