import argparse
from collections import deque
import itertools
import os
import random
import time

import gym
import gym_super_mario_bros
from gym_super_mario_bros import smb_env
from gym_super_mario_bros.actions import COMPLEX_MOVEMENT, RIGHT_ONLY, SIMPLE_MOVEMENT
import nes_py._rom as _rom
import nes_py.nes_env as _nes_env
from nes_py.wrappers import JoypadSpace
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.optim as optim
import yaml

try:
    import gymnasium
    _USE_GYMNASIUM = issubclass(_nes_env.NESEnv, gymnasium.Env)
except ImportError:
    gymnasium = None
    _USE_GYMNASIUM = False

_WRAPPER_API = gymnasium if _USE_GYMNASIUM else gym

from dqn import DQN
from experience_replay import ReplayMemory


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PARAMS_FILE = os.path.join(BASE_DIR, "parameters.yml")
RUNS_DIR = os.path.join(BASE_DIR, "runs")

ACTION_SETS = {
    "right_only": RIGHT_ONLY,
    "simple_movement": SIMPLE_MOVEMENT,
    "complex_movement": COMPLEX_MOVEMENT,
}

if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"

_PATCHED = False


class _TkImageViewer:
    """Lightweight Tkinter fallback viewer when pyglet cannot open a display window."""

    def __init__(self, caption, height, width):
        import tkinter as tk
        from PIL import ImageTk

        self._ImageTk = ImageTk
        self._root = tk.Tk()
        self._root.title(caption)
        self._label = tk.Label(self._root)
        self._label.pack()
        self._photo = None
        self._closed = False
        self._root.protocol("WM_DELETE_WINDOW", self.close)

    def show(self, frame):
        if self._closed:
            return
        resample = getattr(Image, "Resampling", Image).NEAREST
        img = Image.fromarray(frame).resize((frame.shape[1] * 2, frame.shape[0] * 2), resample)
        self._photo = self._ImageTk.PhotoImage(img)
        self._label.configure(image=self._photo)
        self._root.update_idletasks()
        self._root.update()

    def close(self):
        if not self._closed:
            self._closed = True
            try:
                self._root.destroy()
            except Exception:
                pass


def apply_env_compatibility_patches():
    """Patch nes_py, gym_super_mario_bros, and gym 0.26 for NumPy 2.x / Python 3.14."""
    global _PATCHED
    if _PATCHED:
        return
    _PATCHED = True

    if not hasattr(np, "bool8"):
        np.bool8 = np.bool_

    # nes-py < 9.0 performs uint8 arithmetic on ROM header bytes; cast to Python int
    if not hasattr(_rom.ROM, "_header_byte"):
        _rom.ROM.prg_rom_size = property(lambda self: 16 * int(self.header[4]))
        _rom.ROM.chr_rom_size = property(lambda self: 8 * int(self.header[5]))
        _rom.ROM.prg_ram_size = property(
            lambda self: 8 * (1 if int(self.header[8]) == 0 else int(self.header[8]))
        )
        _rom.ROM.prg_rom_stop = property(
            lambda self: self.prg_rom_start + self.prg_rom_size * 1024
        )
        _rom.ROM.chr_rom_stop = property(
            lambda self: self.chr_rom_start + self.chr_rom_size * 1024
        )

    # Cast RAM uint8 registers to Python int so coordinate/reward math cannot overflow or wrap
    smb_env.SuperMarioBrosEnv._level = property(
        lambda self: int(self.ram[0x075F]) * 4 + int(self.ram[0x075C])
    )
    smb_env.SuperMarioBrosEnv._world = property(lambda self: int(self.ram[0x075F]) + 1)
    smb_env.SuperMarioBrosEnv._stage = property(lambda self: int(self.ram[0x075C]) + 1)
    smb_env.SuperMarioBrosEnv._area = property(lambda self: int(self.ram[0x0760]) + 1)
    smb_env.SuperMarioBrosEnv._x_position = property(
        lambda self: int(self.ram[0x6D]) * 0x100 + int(self.ram[0x86])
    )
    smb_env.SuperMarioBrosEnv._y_position = property(
        lambda self: (
            255 + (255 - int(self._y_pixel))
            if self._y_viewport < 1
            else 255 - int(self._y_pixel)
        )
    )

    def _safe_x_reward(self):
        reward = int(self._x_position) - int(self._x_position_last)
        self._x_position_last = int(self._x_position)
        if reward < -5 or reward > 5:
            return 0
        return reward

    smb_env.SuperMarioBrosEnv._x_reward = property(_safe_x_reward)

    orig_viewer = _nes_env.ImageViewer

    def _safe_image_viewer(caption, height, width):
        try:
            return orig_viewer(caption=caption, height=height, width=width)
        except Exception:
            return _TkImageViewer(caption=caption, height=height, width=width)

    _nes_env.ImageViewer = _safe_image_viewer


class SkipFrame(_WRAPPER_API.Wrapper):
    """Repeat the selected action for `skip` frames and accumulate rewards."""

    def __init__(self, env, skip=4, render_delay=0.0, call_render=False):
        super().__init__(env)
        self._skip = skip
        self._render_delay = render_delay
        self._call_render = call_render

    def reset(self, **kwargs):
        result = self.env.reset()
        if self._call_render:
            self.env.render()
        return result

    def step(self, action):
        total_reward = 0.0
        for _ in range(self._skip):
            obs, reward, terminated, truncated, info = self.env.step(action)
            total_reward += reward
            if self._call_render:
                self.env.render()
            if self._render_delay > 0:
                time.sleep(self._render_delay)
            if terminated or truncated:
                break
        return obs, total_reward, terminated, truncated, info


class GrayScaleResize(_WRAPPER_API.ObservationWrapper):
    """Convert RGB NES frames into downsampled (size, size) uint8 grayscale frames."""

    def __init__(self, env, size=84):
        super().__init__(env)
        self.size = size
        self.resample = getattr(Image, "Resampling", Image).BILINEAR
        self.observation_space = _WRAPPER_API.spaces.Box(
            low=0, high=255, shape=(size, size), dtype=np.uint8
        )

    def observation(self, observation):
        gray = Image.fromarray(observation).convert("L").resize(
            (self.size, self.size), self.resample
        )
        return np.asarray(gray, dtype=np.uint8)


class FrameStack(_WRAPPER_API.Wrapper):
    """Stack the latest `num_stack` grayscale frames along channel dimension 0."""

    def __init__(self, env, num_stack=4):
        super().__init__(env)
        self.num_stack = num_stack
        self.frames = deque(maxlen=num_stack)
        height, width = env.observation_space.shape
        self.observation_space = _WRAPPER_API.spaces.Box(
            low=0, high=255, shape=(num_stack, height, width), dtype=np.uint8
        )

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        for _ in range(self.num_stack):
            self.frames.append(obs)
        return np.stack(self.frames, axis=0), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.frames.append(obs)
        return np.stack(self.frames, axis=0), reward, terminated, truncated, info


def make_mario_env(env_id, actions_name, frame_skip, frame_size, frame_stack, render=False):
    """Create and wrap the Super Mario Bros environment."""
    apply_env_compatibility_patches()
    if actions_name not in ACTION_SETS:
        raise ValueError(f"Unknown actions '{actions_name}'. Choose from: {list(ACTION_SETS)}")

    if _USE_GYMNASIUM:
        spec = gym.envs.registry[env_id]
        env_cls = gym.envs.registration.load(spec.entry_point)
        env = env_cls(**spec.kwargs)
        env.unwrapped.spec = spec
        env.unwrapped.render_mode = "human" if render else None
    else:
        env = gym_super_mario_bros.make(
            env_id,
            apply_api_compatibility=True,
            render_mode="human" if render else None,
        )

    env = JoypadSpace(env, ACTION_SETS[actions_name])
    env = SkipFrame(
        env,
        skip=frame_skip,
        render_delay=(0.012 if render else 0.0),
        call_render=(_USE_GYMNASIUM and render),
    )
    env = GrayScaleResize(env, size=frame_size)
    env = FrameStack(env, num_stack=frame_stack)
    return env


class Agent:
    """Double Deep Q-Network (DDQN) agent for Super Mario Bros."""

    def __init__(self, param_set):
        self.param_set = param_set

        with open(PARAMS_FILE, "r") as f:
            all_param_set = yaml.safe_load(f)
            if param_set not in all_param_set:
                raise KeyError(
                    f"Parameter set '{param_set}' not found in {PARAMS_FILE}. "
                    f"Available: {list(all_param_set)}"
                )
            params = all_param_set[param_set]

        self.env_id = params["env_id"]
        self.actions = params["actions"]
        self.frame_skip = params["frame_skip"]
        self.frame_stack = params["frame_stack"]
        self.frame_size = params["frame_size"]

        self.alpha = params["alpha"]
        self.gamma = params["gamma"]

        self.epsilon_init = params["epsilon_init"]
        self.epsilon_min = params["epsilon_min"]
        self.epsilon_decay = params["epsilon_decay"]

        self.replay_memory_size = params["replay_memory_size"]
        self.mini_batch_size = params["mini_batch_size"]
        self.learning_starts = params["learning_starts"]
        self.learn_every = params["learn_every"]

        self.reward_threshold = params["reward_threshold"]
        self.network_sync_rate = params["network_sync_rate"]

        self.loss_fn = nn.SmoothL1Loss()
        self.optimizer = None

        self.LOG_FILE = os.path.join(RUNS_DIR, f"{self.param_set}.log")
        self.MODEL_FILE = os.path.join(RUNS_DIR, f"{self.param_set}.pt")

    def select_action(self, state, policy_dqn, env, epsilon, is_training):
        if is_training and random.random() < epsilon:
            return env.action_space.sample()

        state_t = torch.from_numpy(state).unsqueeze(0).to(device, dtype=torch.float32) / 255.0
        with torch.no_grad():
            return policy_dqn(state_t).argmax(dim=1).item()

    def run(self, is_training=True, render=False, resume=False, max_episodes=None):
        env = make_mario_env(
            env_id=self.env_id,
            actions_name=self.actions,
            frame_skip=self.frame_skip,
            frame_size=self.frame_size,
            frame_stack=self.frame_stack,
            render=render,
        )

        state_shape = env.observation_space.shape
        num_actions = env.action_space.n

        policy_dqn = DQN(state_shape, num_actions).to(device)

        if is_training:
            os.makedirs(RUNS_DIR, exist_ok=True)
            memory = ReplayMemory(self.replay_memory_size)
            epsilon = self.epsilon_init
            best_reward = float("-inf")
            total_steps = 0

            if resume:
                if not os.path.isfile(self.MODEL_FILE):
                    raise FileNotFoundError(f"Cannot resume; model not found at {self.MODEL_FILE}")
                policy_dqn.load_state_dict(
                    torch.load(self.MODEL_FILE, map_location=device, weights_only=True)
                )
                epsilon = self.epsilon_min

                if os.path.isfile(self.LOG_FILE):
                    with open(self.LOG_FILE, "r") as f:
                        for line in f:
                            if line.startswith("best reward = "):
                                best_reward = float(
                                    line.split("best reward = ", 1)[1].split(" for episode=", 1)[0]
                                )

            target_dqn = DQN(state_shape, num_actions).to(device)
            target_dqn.load_state_dict(policy_dqn.state_dict())
            target_dqn.eval()
            target_dqn.requires_grad_(False)

            self.optimizer = optim.Adam(policy_dqn.parameters(), lr=self.alpha)
        else:
            if not os.path.isfile(self.MODEL_FILE):
                raise FileNotFoundError(
                    f"Trained model not found at {self.MODEL_FILE}. Run with --train first."
                )
            policy_dqn.load_state_dict(
                torch.load(self.MODEL_FILE, map_location=device, weights_only=True)
            )
            policy_dqn.eval()

        episodes = range(max_episodes) if max_episodes is not None else itertools.count()

        try:
            for episode in episodes:
                state, info = env.reset()
                episode_reward = 0.0
                done = False

                while not done and episode_reward < self.reward_threshold:
                    action = self.select_action(
                        state, policy_dqn, env, epsilon if is_training else 0.0, is_training
                    )
                    next_state, reward, terminated, truncated, info = env.step(action)
                    done = terminated or truncated
                    episode_reward += reward

                    if is_training:
                        memory.append((state, action, next_state, float(reward), bool(terminated)))
                        total_steps += 1
                        epsilon = max(epsilon * self.epsilon_decay, self.epsilon_min)

                        if (
                            total_steps >= self.learning_starts
                            and len(memory) >= self.mini_batch_size
                            and total_steps % self.learn_every == 0
                        ):
                            mini_batch = memory.sample(self.mini_batch_size)
                            self.optimize(mini_batch, policy_dqn, target_dqn)

                        if total_steps % self.network_sync_rate == 0:
                            target_dqn.load_state_dict(policy_dqn.state_dict())

                    state = next_state

                epsilon_status = f"{epsilon:.4f}" if is_training else "n/a"
                x_pos = info.get("x_pos", 0)
                flag_get = info.get("flag_get", False)
                print(
                    f"episode={episode + 1} | reward={episode_reward:.1f} "
                    f"| x_pos={x_pos} | flag={flag_get} | epsilon={epsilon_status}"
                )

                if is_training and episode_reward > best_reward:
                    log_msg = (
                        f"best reward = {episode_reward} for episode={episode + 1} "
                        f"x_pos={x_pos} flag={flag_get}"
                    )
                    with open(self.LOG_FILE, "a") as f:
                        f.write(log_msg + "\n")
                    torch.save(policy_dqn.state_dict(), self.MODEL_FILE)
                    best_reward = episode_reward
        finally:
            env.close()

    def optimize(self, mini_batch, policy_dqn, target_dqn):
        states, actions, next_states, rewards, terminations = zip(*mini_batch)

        states = torch.from_numpy(np.asarray(states)).to(device, dtype=torch.float32) / 255.0
        actions = torch.tensor(actions, dtype=torch.long, device=device)
        next_states = (
            torch.from_numpy(np.asarray(next_states)).to(device, dtype=torch.float32) / 255.0
        )
        rewards = torch.tensor(rewards, dtype=torch.float32, device=device)
        terminations = torch.tensor(terminations, dtype=torch.float32, device=device)

        # Double DQN: policy_dqn selects best next action, target_dqn evaluates its Q-value
        with torch.no_grad():
            best_next_actions = policy_dqn(next_states).argmax(dim=1, keepdim=True)
            next_q = target_dqn(next_states).gather(dim=1, index=best_next_actions).squeeze(1)
            target_q = rewards + (1.0 - terminations) * self.gamma * next_q

        current_q = policy_dqn(states).gather(dim=1, index=actions.unsqueeze(1)).squeeze(1)
        loss = self.loss_fn(current_q, target_q)

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train or test Double DQN Mario agent.")
    parser.add_argument(
        "hyperparameters",
        nargs="?",
        default="supermario",
        help="Parameter set key in parameters.yml (default: supermario)",
    )
    parser.add_argument("--train", action="store_true", help="Run in training mode")
    parser.add_argument(
        "--resume", action="store_true", help="Continue training from saved weights"
    )
    parser.add_argument(
        "--render", action="store_true", help="Render game window during training"
    )
    parser.add_argument(
        "--episodes", type=int, default=None, help="Optional number of episodes to run"
    )
    args = parser.parse_args()

    if args.resume and not args.train:
        parser.error("--resume can only be used with --train")

    agent = Agent(param_set=args.hyperparameters)

    if args.train:
        agent.run(
            is_training=True,
            render=args.render,
            resume=args.resume,
            max_episodes=args.episodes,
        )
    else:
        agent.run(
            is_training=False,
            render=True,
            max_episodes=args.episodes,
        )
