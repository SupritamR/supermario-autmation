# 🍄 Super Mario Bros AI — Double Deep Q-Network (Double DQN)

An AI agent that learns to play and **beat World 1-1** of **Super Mario Bros** from raw pixels using **PyTorch** and **Double Deep Q-Networks (Double DQN)** — trained locally on my own GPU (`NVIDIA GeForce RTX 4050 Laptop GPU` / CUDA).

<p align="center">
  <img src="assets/mario_demo.gif" alt="Trained Double DQN Mario Clearing World 1-1" width="520" />
</p>

<p align="center">
  <em>Actual gameplay of the trained agent (<code>runs/supermario.pt</code>) reaching the flagpole (<code>x_pos = 3161</code>, <code>flag = True</code>).</em>
</p>

---

## 📈 Training Results

Training progress parsed directly from [`runs/supermario.log`](runs/supermario.log):

<p align="center">
  <img src="assets/training_progress.png" alt="Super Mario Bros Double DQN Training Progress" width="880" />
</p>

| Episode | Reward | `x_pos` | Level Cleared |
| :---: | :---: | :---: | :---: |
| `1` | `224.0` | `290` | `False` |
| `2` | `635.0` | `722` | `False` |
| `6` | `638.0` | `722` | `False` |
| `7` | `1025.0` | `1132` | `False` |
| `11` | `1169.0` | `1518` | `False` |
| `17` | `1332.0` | `1675` | `False` |
| `46` | `1439.0` | `1670` | `False` |
| `100` | `1461.0` | `1676` | `False` |
| `128` | `1687.0` | `1791` | `False` |
| `129` | `1869.0` | `2012` | `False` |
| `542` | `1921.0` | `2029` | `False` |
| `864` | `1924.0` | `2025` | `False` |
| `1001` | `1926.0` | `2028` | `False` |
| `2451` | `2324.0` | `2469` | `False` |
| **`2664` (First Win)** | **`2998.0`** | **`3161`** | **`True`** |
| `4740` | `3041.0` | `3161` | `True` |
| `7358` | `3050.0` | `3161` | `True` |
| `10947` | `3055.0` | `3161` | `True` |
| `11706` | `3056.0` | `3161` | `True` |
| `12357` | `3057.0` | `3161` | `True` |
| `12734` | `3060.0` | `3161` | `True` |
| `14916` | `3062.0` | `3161` | `True` |
| `15473` | `3065.0` | `3161` | `True` |
| `17562` | `3066.0` | `3161` | `True` |
| `24164` | `3067.0` | `3161` | `True` |
| **`27239` (Best)** | **`3068.0`** | **`3161`** | **`True`** |

*(An earlier short run at lines 1–5 of [`runs/supermario.log`](runs/supermario.log#L1-L5) reached `2305.0` at episode `443` before this full training run started from episode `1`.)*

---

## 🧠 What I Learned

- **Double DQN vs Vanilla DQN:**
  Instead of using the target network to both *pick* and *evaluate* the next action, Double DQN decouples them to reduce Q-value overestimation:
  - `policy_dqn` selects the best next action (`argmax`).
  - `target_dqn` evaluates the Q-value of that chosen action.
- **Image Preprocessing & Motion:**
  Raw `240×256×3` NES RGB frames are converted to grayscale, resized to `84×84`, repeated for `4` frames (`SkipFrame`), and stacked `4` deep (`FrameStack` → `(4, 84, 84)`) so the CNN can perceive movement speed and direction.
- **Memory-Efficient Experience Replay:**
  Storing `30,000` transitions as `uint8` frame stacks in CPU RAM uses ~1.7 GB instead of overflowing GPU VRAM; only each sampled mini-batch (`32`) is moved to CUDA and normalized by `255.0`.
- **Stability & Why Rewards Drop Suddenly:**
  Temporary reward drops during training are normal due to `epsilon` exploration, strict jump timing (`frame_skip: 4`), and moving Q-value targets. Because `runs/supermario.pt` is only saved when `episode_reward > best_reward`, bad episodes never overwrite the best model.
- **Hybrid GPU + CPU Workflow:**
  The CNN forward/backward passes and Adam updates run automatically on **CUDA**, while the NES emulator (`nes_py`), Pillow frame resizing, and display window run on CPU.
- **Compatibility Across Environments:**
  Added runtime patches in `agent.py` so the same code works smoothly across both older `nes-py` (`gym`) and newer `nes-py 9.x` (`gymnasium`), NumPy 2.x, and Windows Tkinter rendering when `pyglet` cannot open a window.

---

## 🗂️ Project Structure

```text
super_mario/
├── agent.py              # Double DQN agent, env wrappers, compatibility patches & CLI
├── dqn.py                # CNN Q-Network (3 Conv2d + 2 Linear layers)
├── experience_replay.py  # Fixed-size FIFO replay buffer
├── parameters.yml        # Hyperparameters and environment configuration
├── assets/
│   ├── mario_demo.gif    # Gameplay animation of the trained agent
│   └── training_progress.png  # Reward & distance chart from training log
└── runs/
    ├── supermario.pt     # Saved best model weights (6.44 MB)
    └── supermario.log    # Best reward / x_pos / flag log
```

---

## ⚙️ Key Hyperparameters (`parameters.yml`)

| Parameter | Value | Purpose |
| :--- | :---: | :--- |
| `env_id` | `SuperMarioBros-1-1-v0` | Original NES World 1-1 |
| `actions` | `right_only` | 5 discrete actions (`NOOP`, right, right+A, right+B, right+A+B) |
| `frame_skip` / `frame_stack` | `4` / `4` | Action repeat & stacked frames |
| `frame_size` | `84` | Downsampled grayscale image size (`84×84`) |
| `epsilon_init` → `epsilon_min` | `1.0` → `0.05` | Exploration rate schedule |
| `epsilon_decay` | `0.99998` | Per-step decay |
| `replay_memory_size` | `30000` | Max stored transitions in CPU RAM |
| `mini_batch_size` | `32` | Batch size moved to GPU per update |
| `network_sync_rate` | `5000` | Steps between target network copies |
| `alpha` / `gamma` | `0.00025` / `0.9` | Adam learning rate & discount factor |

---

## 🚀 How to Run

### 1. Install Dependencies
```bash
pip install torch gym==0.26.2 gym-super-mario-bros==7.4.0 nes-py numpy pillow PyYAML
```
*(For CUDA 12.8 GPU PyTorch on Windows: `pip install torch --index-url https://download.pytorch.org/whl/cu128`)*

### 2. Train from Scratch
```bash
python agent.py supermario --train
```
*(Optional: `--episodes 500` to limit episodes, `--render` to watch while training.)*

### 3. Resume Training
```bash
python agent.py supermario --train --resume
```

### 4. Watch the Trained Mario Play
```bash
python agent.py supermario
```
*(You can also omit `supermario` since it is the default parameter set.)*
