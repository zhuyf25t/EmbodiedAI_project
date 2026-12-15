# Team 22 Track 1 Real-Robot Runbook (2026-12-16 Wed 16:30–17:00, Station 2)

## 1. Location & Schedule
- **Slot**: `2026-12-16 (Wed) 16:30–17:00`, **Station 2**, Team 22 (TA: 陈仙颖 `cxy`)
- **Venue**: 中关村智造大街 G 座（原点社区 G 座，清华大学人工智能学院东侧米色带柱子楼）
  - 从成府路进原点社区 → 进 G 座中间玻璃大门 → 上楼梯到 **二层** → 左转进大走廊 → 右手边大厅正中即实验区。
  - **建议 16:10–16:15 到场**，提前熟悉端口和机械臂零位。

## 2. Verified Policy Benchmarks (Held-Out Real-World Episodes @ 30 Hz Normalized)
| Task | Policy (Default) | Epoch | Val Eps | MAE (norm) | RMSE | Gripper Acc | GPU Latency | CPU Latency (4 threads) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Lift** | **ACT** (`act_lift_ep40.pt`) | 40 | 8 | **2.624** | **4.226** | **96.6%** | **4.69 ms** | **33.6 ms** (357 Hz) |
| **Stack** | **ACT** (`act_stack_ep25.pt`) | 25 | 15 | **2.603** | **4.411** | **91.9%** | **4.73 ms** | **36.8 ms** (326 Hz) |
| **Sort** | **ACT** (`act_sort_ep09.pt`) | 9 | 15 | **3.369** | **5.874** | **95.3%** | **4.94 ms** | **49.7 ms** (242 Hz) |

Backup **DP-CNN** set (`TRACK1_POLICY_SET=dp_cnn`):
- `Lift` ep 50: MAE 2.969, Gripper Acc 96.3% (`29.8 ms` GPU / `153.8 ms` CPU)
- `Stack` ep 25: MAE 2.868, Gripper Acc 90.2% (`30.0 ms` GPU / `151.5 ms` CPU)
- `Sort` ep 25: MAE 3.565, Gripper Acc 92.5% (`31.7 ms` GPU / `174.8 ms` CPU)

## 3. Running on the Lab Console (Linux, Python 3.12)
Activate the lab Python 3.12 / LeRobot environment and launch:

```bash
# Default (ACT — wins both accuracy and speed on GPU & CPU!)
python scripts/robot_console.py /path/to/lab_bundle/dummy_eval.py
```

### Critical Console Settings
1. **Keep `Normalized · original calibration` CHECKED (default ON)** — all checkpoints were trained natively at **30 Hz** on normalized units (`[-100, 100]` joints, `[0, 100]` gripper).
2. Double-check camera port mapping (`front`, `wrist` / `left_wrist`, `right_wrist`) and calibration IDs (`Sort` requires both arms calibrated).
3. Workflow per task (`Lift` → `Stack` → `Sort`): **`Reset`** → **`Check`** → **`Run`**.
4. Safety: `dummy_eval.py` enforces per-tick slew-rate limits (`±8.0` arm / `±15.0` gripper, override with `TRACK1_MAX_STEP_DELTA=0` to disable). Press `Esc` (GUI) or `Ctrl+C` (headless) to stop; support arms before **`Release`**.

## 4. Instant Policy Switching (No Code Edits)
```bash
# Switch to DP-CNN backup set:
TRACK1_POLICY_SET=dp_cnn python scripts/robot_console.py /path/to/lab_bundle/dummy_eval.py

# Force CPU if CUDA mismatch occurs:
TRACK1_DEVICE=cpu python scripts/robot_console.py /path/to/lab_bundle/dummy_eval.py

# Test external/teammate checkpoints (10 Hz checkpoints are auto-upsampled 3x to 30 Hz):
python lab_bundle/verify_checkpoints.py --checkpoints-json /path/to/my_ckpts.json
TRACK1_CHECKPOINTS_JSON=/path/to/my_ckpts.json python scripts/robot_console.py /path/to/lab_bundle/dummy_eval.py
```

## 5. On-Site 30-Minute Division of Labor
- **Console Operator**: `Reset` → `Check` → `Run`, switch policy set if needed, `Esc` on collision/stall.
- **Trial Logger**: Record per-task `Success / Total`, failure mode, and safety stops for Final Report.
- **Videographer**: Film clean landscape videos of `Lift`, `Stack`, and `Sort` runs for the Dec 30 Presentation!
