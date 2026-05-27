import random

import numpy as np
import torch

kinematics = 'holonomic'


def transform(state):
    """
    Take the state passed from agent and transform it to the input of value network

    :param state:
    :return: tensor of shape (# of humans, len(state))
    """
    state_tensor = torch.cat([torch.Tensor([state.self_state + human_state])
                              for human_state in state.human_states], dim=0)
    # print(state_tensor.shape)，这里输出为5*14
    print("before:", state_tensor.detach().cpu().tolist())
    state_tensor = rotate(state_tensor)
    print("after:", state_tensor.detach().cpu().tolist())
    # print(state_tensor.shape)，这里输出为5*13
    return state_tensor


def rotate(state):
    """
    Transform the coordinate to agent-centric.
    Input state tensor is of size (batch_size, state_length)

    """
    # 'px', 'py', 'vx', 'vy', 'radius', 'gx', 'gy', 'v_pref', 'theta', 'px1', 'py1', 'vx1', 'vy1', 'radius1'
    #  0     1      2     3      4        5     6      7         8       9     10      11     12       13
    batch = state.shape[0]
    dx = (state[:, 5] - state[:, 0]).reshape((batch, -1))
    dy = (state[:, 6] - state[:, 1]).reshape((batch, -1))

    #机器人指向目标的方向角
    rot = torch.atan2(state[:, 6] - state[:, 1], state[:, 5] - state[:, 0])

    #到目标点欧式距离
    dg = torch.norm(torch.cat([dx, dy], dim=1), 2, dim=1, keepdim=True)
    v_pref = state[:, 7].reshape((batch, -1))

    #机器人速度朝目标方向和垂直目标方向的分量的分量
    vx = (state[:, 2] * torch.cos(rot) + state[:, 3] * torch.sin(rot)).reshape((batch, -1))
    vy = (state[:, 3] * torch.cos(rot) - state[:, 2] * torch.sin(rot)).reshape((batch, -1))

    radius = state[:, 4].reshape((batch, -1))
    if kinematics == 'unicycle':
        theta = (state[:, 8] - rot).reshape((batch, -1))
    else:
        # set theta to be zero since it's not used
        theta = torch.zeros_like(v_pref)
    vx1 = (state[:, 11] * torch.cos(rot) + state[:, 12] * torch.sin(rot)).reshape((batch, -1))
    vy1 = (state[:, 12] * torch.cos(rot) - state[:, 11] * torch.sin(rot)).reshape((batch, -1))
    # 行人在以机器人为原点、+x 指向目标的坐标系下的位置
    px1 = (state[:, 9] - state[:, 0]) * torch.cos(rot) + (state[:, 10] - state[:, 1]) * torch.sin(rot)
    px1 = px1.reshape((batch, -1))
    py1 = (state[:, 10] - state[:, 1]) * torch.cos(rot) - (state[:, 9] - state[:, 0]) * torch.sin(rot)
    py1 = py1.reshape((batch, -1))
    radius1 = state[:, 13].reshape((batch, -1))
    radius_sum = radius + radius1
    # 机器人到第 i 个人的欧氏距离（米）
    da = torch.norm(torch.cat([(state[:, 0] - state[:, 9]).reshape((batch, -1)), (state[:, 1] - state[:, 10]).
                              reshape((batch, -1))], dim=1), 2, dim=1, keepdim=True) 
    # 到目标点距离 不变量 全向轮永远为0 永远为0.3 机器人速度朝目标方向和垂直目标方向的分量的分量 
    # 行人在以机器人为原点、+x 指向目标的坐标系下的位置 行人速度对"机器人目标方向"的投影 
    new_state = torch.cat([dg, v_pref, theta, radius, vx, vy, px1, py1, vx1, vy1, radius1, da, radius_sum], dim=1)
    return new_state


def extract_state(state):
    return torch.flatten(state).cpu().numpy()


def extract_action(action):
    numpy_array = action.numpy()
    flattened_array = numpy_array.flatten()
    return flattened_array

def pad_state(state, n_max=5):
      """Zero-pad (N, F) -> (N_max, F). 真实行 radius1 != 0,padding 行全 0。"""
      n, f = state.shape
      if n < n_max:
          pad = torch.zeros((n_max - n, f), dtype=state.dtype, device=state.device)
          state = torch.cat([state, pad], dim=0)
      elif n > n_max:
          state = state[:n_max]  # mixed 规则下不会触发,留个兜底
      return state



class ReplayBuffer:
    def __init__(self, capacity):
        self.capacity = capacity
        self.buffer = []
        self.position = 0
        self.flag = True

    def push(self, state, action, reward, next_state, done):
        if len(self.buffer) < self.capacity:
            self.buffer.append(None)
        if len(self.buffer) >= self.capacity and self.flag is True:
            print('Replay experience pool is full')
            self.flag = False
        self.buffer[self.position] = (state, action, reward, next_state, done)
        self.position = (self.position + 1) % self.capacity

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, done = map(
            lambda x: np.stack([i.cpu().numpy() if isinstance(i, torch.Tensor) else i for i in x]), zip(*batch))

        return state, action, reward, next_state, done

    def __len__(self):
        return len(self.buffer)


