# Track 1 真机流程

从项目仓库根目录运行命令。训练机器和上机电脑可以分开。训练机器需要源码和数据，上机电脑只需要导出的策略目录、助教 V2 控制台及其运行环境。下面的控制台命令全部带 `--simulate`，仅使用视频和虚拟机械臂。

## 哪些内容需要搬到 GPU 机器

| 内容 | 用途 | 建议 |
|---|---|---|
| 当前项目源码和配置 | 训练、离线验证、导出 | 包含新增且尚未提交的文件，排除 .env、tmp、output、data |
| `data/run02/` | 原始 MP4、Parquet、250 个小 HDF5 和清单 | 整个目录约 842 MiB，可直接复制 |
| `data/sources/track1/dataset.zip` | 助教原始数据，约 830 MiB | 与复制 run02 二选一。只传 ZIP 时在训练机导入一次 |
| `data/sources/track1/track1_robot_console_v2.zip` | 保留官方控制台原件 | 训练时用不到 |
| `data/.frame_cache/` | 首次训练按任务生成的缩放 RGB 帧 | 在 GPU 机器本地生成，多个模型共享 |
| `data/run01/`、`output/vista/` | 以前的仿真数据和采集记录 | 真机流程用不到 |

建议优先复制已生成的 `run02`，保留完整相对路径和文件字节。训练快照绑定清单及各 HDF5 的 SHA-256。跨机器评估或续训时使用同一份批次，避免重复导入导致文件摘要不同。只传 ZIP 时，之后把训练机生成的批次随实验保留。不要把权重、原始数据、密钥或缓存提交到 Git。

## 数据检查

使用 Python 3.11。在 GPU 环境中安装与 CUDA 环境匹配的 PyTorch 和 torchvision，再装项目依赖。先确认当前环境能识别显卡。

```bash
python -m pip install -r requirements-real.txt
python -c "import torch, av, pyarrow, h5py; print(torch.__version__, torch.cuda.is_available())"
```

本机已完成导入。在只收到 ZIP 的新环境中运行以下命令。相同 ZIP 和选项再次运行会校验已有批次，目标目录不同或损坏时会报错并保留原文件。

```bash
python -m demos.import_lerobot --source data/sources/track1/dataset.zip --out run02
```

- `data/run02/source/eai/<task>/` 保留官方 LeRobot v3.0 文件。多个 episode 会共用一个 MP4。导入器核对关节顺序、数据行索引、30 Hz 时间戳、每路视频区间和总帧数。
- `data/run02/<task>/ep_0000.h5` 保存同一行的 `observations/state`、`action`，以及 `timestamp`、`frame_index`。属性 `videos` 给出相机路径和起始帧。第 t 帧对应同一行的绝对动作目标，未降采样，未改成角度或增量。
- `manifest.json` 记录原始编号、视频定位和摘要。`quality_report.csv` 与 `quality_report.json` 记录静止时长、最大关节跨度、标记和默认是否参与训练。
- 标记沿用原始从 0 开始的 episode 编号。整段所有关节的实测和目标跨度均小于 1 个原生单位时默认排除。此批对应 Stack 19、Sort 29，原文件都保留。Sort 4、82 有疑似人为干预，18 有红块残留标记，均保留供复核。标记只适用于本批原始 ZIP。
- 初始等待默认保留。需要做消融时单独导入 `--out run02_trim --trim-wait-ticks 30`，在实测首次偏离初值 1 个单位前最多跳过 30 帧，图像和标签同步偏移，原始记录完整。不要覆盖基准批次。

| 任务 | 原始条数 / 时间步 | 训练条数 / 时间步 | 验证条数 / 时间步 | 240×320 缓存约占 |
|---|---:|---:|---:|---:|
| Lift | 50 / 8934 | 40 / 7061 | 10 / 1873 | 3.83 GiB |
| Stack | 100 / 24883 | 79 / 19663 | 20 / 5132 | 10.64 GiB |
| Sort | 100 / 33526 | 79 / 26811 | 20 / 6692 | 21.57 GiB |

训练和验证按完整 episode 固定划分，随机种子为 42。每种模型只用训练集估计统计量。缓存大小取决于解码后的图像数，三项约 36.04 GiB。该数字不含优化器和模型文件。每个任务首次启动会检查剩余磁盘空间，按相机生成 uint8 的 NPY 文件，并用内存映射读取。机器的缓存盘和模型输出盘都要留空间。

## 第一轮在 GPU 上训练 Lift

在 Linux 上可将 `EMBODIED_FRAME_CACHE` 设为有足够空间的本地 SSD 目录。未设置时使用 `data/.frame_cache`。初次启动可能下载预训练 ResNet-18，离线机器应预先备好权重。`--no-pretrained` 只用于调试随机初始化。

```bash
python -m training.train --data run02 --out real_v1 --task lift --policy act
python -m training.train --data run02 --out real_v1 --task lift --policy diffusion_cnn --split-from output/act/real_v1/lift/training_data.json
```

入口根据清单选 `configs/real/`，旧仿真仍读取原配置。首版训练 100 轮、batch 64、单帧观测、预测 32 步、执行 8 步。DP-CNN 和 DP-Transformer 使用 100 个扩散时间步、10 步 DDIM 和 EMA。DP 在内部裁剪 216×288，外部只做一次 240×320 缩放。显存紧张时可在新实验中调小 `--batch-size`。续训使用原命令加 `--resume`，移除 `--split-from`，保持原 batch 大小。

`output/<policy>/real_v1/<task>/` 下，`training_data.json` 记录划分和统计量，`recipe.json` 记录配置，`runtime.json` 记录耗时和显存。`last.pt` 用于续训，`best_loss.pt` 和周期权重用于推理。扩散模型的推理权重已经取 EMA。单臂的相机顺序是 wrist、front，双臂是 left_wrist、right_wrist、front。Sort 状态和动作都先左后右，各臂五个关节用 −100 至 100，夹爪用 0 至 100。策略内部完成 z-score 或 min-max 正反变换，控制台外层无需再做一遍。

## 模型训好后先做离线评估

```bash
python -m evaluation.real_offline --data run02 --checkpoint output/act/real_v1/lift/best_loss.pt
python -m evaluation.real_offline --data run02 --checkpoint output/diffusion_cnn/real_v1/lift/best_loss.pt
```

保留与权重同目录的 `training_data.json`。评估会从原始视频流式解码留出示范，不需要全量缓存。CPU 可以加 `--device cpu`。默认结果位于 `output/real_eval/real_v1/lift/<policy>/best_loss/`。再次评估同一权重时指定新的 `--out` 目录。

1. 打开 `report.html` 选择示范和关节，拖动时间轴对照观测、示范动作和预测动作。每隔 8 帧使用真实观测重新预测一次，末尾不足一段的部分只统计有效帧。画面为查询时刻的缩略图。
2. `summary.json` 和 `episodes.csv` 给出第一步、前 8 步、整段 32 步的平均绝对误差。先看运动段能否优于保持当前姿态，再看夹爪、首步偏移、跨段跳变和越界。某一查询窗口内实测关节相对起点变化至少 1 个单位时记为运动段。不同模型的训练 loss 量纲不同，不建议直接横比。
3. `joint_metrics.csv` 可定位具体关节。`events.csv` 以每段示范中夹爪开合范围的中点估计首次闭合和随后张开的时间差，只是辅助指标。`predictions/` 保存每次查询的原始预测。扩散默认用 42、43、44 三组固定噪声种子，汇总按有效样本加权，页面曲线展示第一组。候选模型可用相同划分和种子对照。
4. `latency.json` 记录 batch 1 预热后从 RGB 缩放到动作回传的 P50、P95 和峰值显存。这里没有相机采集、串口与控制台的开销。必须在目标硬件复测。离线误差无法推算真实抓取成功率。

## 导出和对接 V2

`configs/real/deployment.yaml` 是初始候选映射。把策略类型和权重文件名改成离线比较选中的版本。只准备好 Lift 时，可导出单任务包。

```bash
python -m deployment.export --experiment real_v1 --tasks lift --out output/submission_lift
```

三项都准备好后，省略 `--tasks` 并指定新目录，例如 `--out submission`。整个目录一起复制到上机电脑，保留 `dummy_eval.py`、策略源码、`deployment.json`、`weights/` 和依赖。加载时核对权重摘要、数据域、30 Hz、单位、任务、图像与关节顺序。运行环境默认优先 CUDA，必要时设置 `TRACK1_DEVICE=cpu`。运行时无需训练数据和预训练权重下载。

V2 原包解压后控制台入口位于 `robot_console/scripts/robot_console.py`。在当前仓库中用下列命令对接已导出的 Lift 包，安装好控制台及策略依赖后运行。

```bash
python data/sources/track1/robot_console/scripts/robot_console.py output/submission_lift/dummy_eval.py --headless --simulate --normalized --recordings data/run02/source/eai --task lift --operation check
python data/sources/track1/robot_console/scripts/robot_console.py output/submission_lift/dummy_eval.py --headless --simulate --normalized --recordings data/run02/source/eai --task lift --operation run
```

- `check` 加载策略并用当前画面做一次推理。`run` 先检查再循环，V2 当前版本时限为 45 秒。默认包只带 Lift 的短录像，指定 `--recordings` 后也可用 Stack 和 Sort 的首个视频文件。每路录像独立循环，虚拟关节状态跟随指令，图像不会随预测动作发生物理变化。这里能检查接口、时序、数值和运行稳定性。
- Lift 与 Stack 共用 single_arm，按官方 prompt 分流。控制台在每次开始前调用 reset 和 enable_normalized。策略每次只返回前 8 行，控制台取完才再次查询。请保持 normalized 开启。V2 负责执行校准限制。换权重后重启控制台，避免内存中仍使用之前的模型。
- 控制台会打印 JSONL 路径。用 `python -m evaluation.console_log <日志路径> --horizon 8` 读取完整 run。按实际返回的动作行数设置 horizon。报告把新推理与队列取值分开，按右臂指令时间戳计算实际频率，双臂不会重复计数。比较原始目标与控制台限幅结果，关注跳变、连续限幅和相机延迟。45 秒内下发的指令条数取决于实际耗时。
- 30 Hz 的一拍约 33.3 ms，8 拍约 267 ms。当前 V2 同步查询，首条动作需要等推理结束。Lift 在发送后额外等待一拍，Stack 和 Sort 会扣掉本拍已用时间。不能仅凭推理低于 267 ms 就认定控制频率达标。

实机阶段使用课程提供的控制台环境和现场设备配置，选择导出目录的 `dummy_eval.py`，保持 normalized。先在允许的场地按助教流程复位、检查起始姿态和各相机，确认检查通过后再进行受监督的实机测试。虚拟模式不会验证真实标定、接触、抓取或成功率。
