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
from crowd_nav.utils.utils_state import transform, pad_state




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
    parser.add_argument('--traj', default=True, action='store_true')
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

    if args.visualize:
        run_visualize(env, robot, policy, args)
    else:
        run_batch(env, robot, policy, args)


def rollout_one_episode(env, robot, policy, phase, test_case=None):
    # mixed 模式会改写 env.human_num 并跨 episode 累积，导致下一轮 reset() 里
    # human_times 长度不够而越界。这里在每个 episode 前手动复位 human_num，
    # 避开 crowd_sim.py 内部的 bug。
    env.unwrapped.human_num = env.unwrapped.config.getint('sim', 'human_num')
    ob = env.reset(phase=phase, test_case=test_case)
    done = False
    ep_reward = 0.0
    too_close = 0
    steps = 0
    info = None
    v_max = robot.v_pref
    while not done:
        joint_state = JointState(robot.get_full_state(), ob)
        state = transform(joint_state)

        #添加的人数变化的代码
        # state = pad_state(state, n_max=5)

        action = policy.predict(state, deterministic=True)
        action = action.cpu()
        action_use = ActionXY(np.float32(action[0][0]) * v_max , np.float32(action[0][1]) * v_max)
        ob, reward, done, info = env.step(action_use)
        ep_reward += reward
        steps += 1
        if isinstance(info, Danger):
            too_close += 1
    return info, ep_reward, env.global_time, steps, too_close


def run_batch(env, robot, policy, args):
    n_cases = env.case_size[args.phase]
    logging.info('Running %d %s episodes', n_cases, args.phase)

    success = collision = timeout = 0
    nav_times = []
    total_rewards = []
    too_close_steps = 0
    total_steps = 0
    failure_cases = []

    for i in range(n_cases):
        info, ep_reward, ep_time, steps, ep_close = rollout_one_episode(
            env, robot, policy, args.phase, test_case=i)
        total_rewards.append(ep_reward)
        too_close_steps += ep_close
        total_steps += steps

        if isinstance(info, ReachGoal):
            success += 1
            nav_times.append(ep_time)
        elif isinstance(info, Collision):
            collision += 1
            failure_cases.append((i, 'collision'))
        elif isinstance(info, Timeout):
            timeout += 1
            failure_cases.append((i, 'timeout'))
        else:
            failure_cases.append((i, 'unknown:{}'.format(info)))

        if (i + 1) % 50 == 0:
            logging.info('[%d/%d] success=%d collision=%d timeout=%d',
                         i + 1, n_cases, success, collision, timeout)

    avg_nav = float(np.mean(nav_times)) if nav_times else 0.0
    avg_reward = float(np.mean(total_rewards))
    logging.info('====== %s Summary ======', args.phase.upper())
    logging.info('success rate:   %.4f (%d/%d)', success / n_cases, success, n_cases)
    logging.info('collision rate: %.4f (%d/%d)', collision / n_cases, collision, n_cases)
    logging.info('timeout rate:   %.4f (%d/%d)', timeout / n_cases, timeout, n_cases)
    logging.info('avg nav time (success only): %.2f s', avg_nav)
    logging.info('avg total reward: %.4f', avg_reward)
    logging.info('discomfort frequency: %.4f',
                 too_close_steps / max(total_steps, 1))

    if failure_cases:
        logging.info('Failure cases (case_idx, reason):')
        for idx, reason in failure_cases[:30]:
            logging.info('  case %d: %s', idx, reason)
        if len(failure_cases) > 30:
            logging.info('  ... %d more', len(failure_cases) - 30)


def run_visualize(env, robot, policy, args):
    env.unwrapped.human_num = env.unwrapped.config.getint('sim', 'human_num')
    v_max = robot.v_pref
    ob = env.reset(phase=args.phase, test_case=args.test_case)
    done = False
    last_pos = np.array(robot.get_position())
    info = None
    while not done:
        joint_state = JointState(robot.get_full_state(), ob)
        state = transform(joint_state)
        # print("state 张量的形状为：", state.shape)
        action = policy.predict(state, deterministic=True)
        action = action.cpu()
        print(f"action[0][0]={action[0][0]}, action[0][1]={action[0][1]}")
        action_use = ActionXY(np.float32(action[0][0]) * v_max, np.float32(action[0][1]) * v_max)
        ob, _, done, info = env.step(action_use)
        current_pos = np.array(robot.get_position())
        logging.debug('Speed: %.2f',
                      np.linalg.norm(current_pos - last_pos) / robot.time_step)
        last_pos = current_pos

    if args.traj:
        env.render(mode='traj', output_file=args.video_file)
    else:
        env.render(mode='video', output_file=args.video_file)

    logging.info('Episode finished in %.2f s, status: %s', env.global_time, info)
    if robot.visible and isinstance(info, ReachGoal):
        human_times = env.get_human_times()
        logging.info('Average time for humans to reach goal: %.2f',
                     sum(human_times) / len(human_times))


if __name__ == '__main__':
    main()





