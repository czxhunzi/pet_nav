import logging
import argparse
import configparser
import os
import sys
import torch
import numpy as np
import gym

from crowd_sim.envs.utils.robot import Robot
from crowd_sim.envs.utils.action import ActionXY
from crowd_sim.envs.utils.state import JointState
from crowd_sim.envs.utils.info import ReachGoal, Collision, Timeout, Danger
from crowd_nav.policy.sarl_sac import SARLSAC
from crowd_nav.utils.utils_state import transform, pad_state, rotate




def main():
    parser = argparse.ArgumentParser('Parse configuration file')
    parser.add_argument('--env_config', type=str, default='configs/env.config')
    parser.add_argument('--model_dir', type=str, default='data/output_8')
    parser.add_argument('--weights', type=str, default='rl_model.pth3',
                        help='checkpoint name inside model_dir, e.g. rl_model.pth / rl_model.pth2 / rl_model.pth3 / rl_model.pth4')
    parser.add_argument('--gpu', default=False, action='store_true')
    parser.add_argument('--visualize', default=False, action='store_true')
    parser.add_argument('--phase', type=str, default='test')
    parser.add_argument('--test_case', type=int, default=None)
    parser.add_argument('--square', default=False, action='store_true')
    parser.add_argument('--circle', default=False, action='store_true')
    parser.add_argument('--mixed', default=True, action='store_true')
    parser.add_argument('--video_file', type=str, default=None)
    parser.add_argument('--traj', default=False, action='store_true')
    args = parser.parse_args()

    if args.model_dir is not None:
        env_config_file = os.path.join(args.model_dir, os.path.basename(args.env_config))
        model_weights = os.path.join(args.model_dir, args.weights)
        if not os.path.exists(model_weights):
            raise FileNotFoundError('Model weights not found: {}'.format(model_weights))
    else:
        env_config_file = args.env_config
        model_weights = None

    logging.basicConfig(level=logging.INFO,
                        format='%(asctime)s, %(levelname)s: %(message)s',
                        datefmt='%Y-%m-%d %H:%M:%S')
    device = torch.device('cuda:0' if torch.cuda.is_available() and args.gpu else 'cpu')
    logging.info('Using device: %s', device)

    policy = SARLSAC(2, 50000, 256)
    if model_weights is not None:
        policy.policynet.load_state_dict(torch.load(model_weights, map_location=device))
        logging.info('Loaded weights from %s', model_weights)
    policy.policynet.eval()

    env_config = configparser.RawConfigParser()
    env_config.read(env_config_file)
    env = gym.make('CrowdSim-v0')
    env.configure(env_config)
    if args.square:
        env.test_sim = 'square_crossing'
    if args.circle:
        env.test_sim = 'circle_crossing'
    if args.mixed:
        env.test_sim = 'mixed'
    # logging.info('test_sim = %s', env.test_sim)

    robot = Robot(env_config, 'robot')
    env.set_robot(robot)
    robot.set_policy(policy)
    robot.print_info()

    # 对位置、速度都很敏感
    # 'px', 'py', 'vx', 'vy', 'radius', 'gx', 'gy',
    #  'v_pref', 'theta', 'px1', 'py1', 'vx1', 'vy1', 'radius1'
    # state = torch.tensor([[0.0, -3, 0.0, 0.0, 0.30000001192092896, 0.0, 3, 
    #                        0.3, -1.5544794797897339, 0.2981356680393219, -7.936855316162109, 0.0, 0.0, 0.30000001192092896]])
    # state = torch.tensor([[0.5449760556221008, 1.398384928703308, 0.0, 0.0, 0.30000001192092896, 0.430298388004303, -2.9386022090911865, 
    #                        0.5, -1.5544794797897339, 0.2981356680393219, -7.936855316162109, 0.0, 0.0, 0.30000001192092896]])
    state = torch.tensor([[0.0, -2.9072, 0.0, 0.0, 0.30000001192092896, 0.0, 3.1014, 
                           0.30000001192092896, 1.5707963705062866, -2.8631908893585205, -0.8956215381622314, 0.0, 0.0, 0.30000001192092896]])
    
    state = rotate(state)
    action = policy.predict(state, deterministic=True)
    action = action.cpu()
    print(f"action[0][0]={action[0][0]}, action[0][1]={action[0][1]}")

   


if __name__ == '__main__':
    main()





