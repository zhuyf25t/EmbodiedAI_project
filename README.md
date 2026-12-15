# SO-101 · MuJoCo · VISTA 示范采集与多策略训练

Track 1 真机流程见 [30 Hz 数据、训练、离线检查和 V2 控制台](docs/real_robot.md)。真机示范放在 `data/run02`，下文的 MuJoCo 和 VISTA 流程仍使用 10 Hz。

VISTA 支持四个采集任务，分别是右臂抬红块（Lift）、右臂把红块叠到绿块上（Stack）、双臂分拣（Sort）和双臂卡口装配（KeyLock）。四个任务共用一张桌子、两台 SO-101 和一套 10 Hz 控制接口。VISTA 根据相机画面和手臂状态操作，采集器保存每拍的观测与关节目标，并把成功示范导出为 HDF5。前三项任务支持 ACT 和 Diffusion Policy 的独立训练与评估。

已有 VISTA 批次可直接从 `data/<批次名>/` 读取。`demos/` 负责准备训练样本，`policies/` 定义策略，`training/` 负责训练，`evaluation/` 在 MuJoCo 中做闭环评估。可用的策略名为 `act`、`diffusion_cnn` 和 `diffusion_transformer`。

## 用 Stack 跑通采集、训练和闭环评估

以下命令从仓库根目录运行。示例把数据批次命名为 `stack_demo`，把训练实验命名为 `stack_v1`。已有 `data/run01/` 时，可以直接从第 2 步开始，将 `--data` 改成 `data/run01`。

**1. 用 VISTA 录制示范。** 安装 Python 3.11 和采集依赖。在新环境中将仓库根目录的 `.env.example` 复制为 `.env`，在启用的服务商配置下填写 API key。已有可用的 `.env` 时直接沿用。VISTA 读取 `.env`，同名环境变量优先。

```bash
python -m pip install -r requirements.txt
python run_collect.py --out stack_demo --task stack --seed 0 --episodes 10 --threads 2 --max-play-rounds 24
```

这会尝试 seed 0–9。成功的局写入 `data/stack_demo/stack/*.h5`，成功与失败的尝试都记入 `data/stack_demo/manifest.json`。训练至少需要两条成功导出的示范，才能按整局划分训练集和验证集。若需追加，用 `python run_collect.py --resume stack_demo --add 10 --threads 2`。十局示例用于检查流程。

**2. 在 GPU 上训练。** 将项目代码和整个 `data/stack_demo/` 复制到训练机，保留清单与 HDF5 的相对路径。安装与该机 CUDA 环境匹配的 PyTorch、torchvision 和项目依赖，确认下面的 CUDA 检查返回 `True`。

```bash
python -m pip install -r requirements-train.txt
python -c "import torch; print(torch.cuda.is_available())"
python -m training.train --policy act --data data/stack_demo --out stack_v1 --task stack
```

训练读取清单中有导出记录的成功局。每轮保存离线指标，验证集上 `L1 + 10 × KL` 最低的权重写入 `output/act/stack_v1/stack/best_loss.pt`。`last.pt` 用于恢复同一次训练。日后扩充示范再训时，保留 `--data` 指向扩充后的批次，另取实验名（例如 `--out stack_v2`），即可把新旧示范一起重新划分为训练集和验证集。

**3. 让 ACT 独立操作机械臂。** 在有 MuJoCo、训练依赖和上述权重的机器上运行。Linux 无窗口 GPU 渲染可设置 `MUJOCO_GL=egl`。

```bash
python -m pip install -r requirements.txt -r requirements-train.txt
python -m evaluation.rollout --out stack_v1 --task stack --seed 1000 --episodes 100 --threads 10
```

这里的 `--out stack_v1` 对应第 2 步的训练实验名。ACT 从随机初姿开始，根据相机和实测关节状态预测动作，每执行 8 拍重新观察。示例测试 seed 1000–1099，与示范 seed 分开。终端结尾会打印本次评估目录；打开该目录的 `summary.json` 看 `successes / total`，打开相应 seed 的 MP4 看成功或失败的过程。正式入口中三个任务每局默认上限为 1000 拍，`--episodes 100` 指测试 100 局。

## 先看三个场景

在 Python 3.11 环境中从仓库根目录运行。Linux 无窗口运行可设置 `MUJOCO_GL=egl`。

```bash
python -m pip install -r requirements.txt
python -m scene.check_tabletop --task lift  --seed 0 --gui
python -m scene.check_tabletop --task stack --seed 0 --gui
python -m scene.check_tabletop --task sort  --seed 0 --gui
python -m scene.check_workspace
```

每次自检用同一 seed 跑一正一反两局，从随机初姿开始显示全部传感器画面，保存到 `output/check_<task>/` 下的新目录。目录包含两段 MP4、每拍实测状态、下发目标、裁判结果和动作回执。脚本可以读取方块位姿做物理自检。VISTA 只能从相机判断方块的位置与朝向。

| 任务 | 初始布局与操作 | 仿真判定与反例 |
| --- | --- | --- |
| Lift | 右臂在右侧作业格抓红块 | 方块最低点离桌 ≥50 mm，且两指对同一红块有受力接触。允许分步抬升。空爪升到同样高度应失败。 |
| Stack | 在右侧作业格采样两块，右臂将红块放在绿块上 | 松爪，桌面支撑绿块、绿块支撑红块；水平中心误差 ≤8 mm、中心高差 30±3 mm。放回绿块旁边应失败。 |
| Sort | 两块始于中央混合区，右臂送红块到图纸右格，左臂送绿块到图纸左格 | 松爪，两块都落在桌面，旋转后的完整投影位于各自目标区。只送达红块应失败。 |

Stack 和 Sort 都要求上述条件以及低线速度、低角速度连续满足 5 个控制拍。容差与保持时间是本项目对课程定性要求的仿真实现。Sort 按 details 的完成态示意图解释方向，俯视实拍图中图纸右格出现在画面左边。

### 桌面、相机和随机化

按 Track 1 details 与参考脚本重建安装布局。以图纸左边为横向原点，三格内侧横向范围分别为 38–204、222–378、396–562 mm，纵向范围为 168–332 mm。两台机械臂同向安装，分别使用自己的基座坐标。局部 +X 远离基座，+Y 指向图纸左侧，+Z 向上。

每个方块边长 30 mm，绕竖轴均匀提议一整圈的角度，再在相应格内提议中心。按实际旋转轮廓检查边界与两块的间距，再检查接近、下降、抬起和送达的逆运动学与机械臂碰撞。路径筛查覆盖桌面、机械臂自身与另一臂，抓取阶段保留真实的爪块接触；相邻方块在操作中仍可能被碰动。最终布局受可达性筛选，位置与朝向的接受分布会偏离原始均匀分布。`output/check_workspace/` 给出每项 16 个 seed 的实际布局及 0°、15°、30°、45° 路径探针，并在同一中央位置做四个角度的真实夹持抬升。

单臂任务录 `wrist`、`front`，Sort 录 `left_wrist`、`right_wrist`、`front`，均为同步 640×480 RGB。腕相机使用参考 URDF 的安装变换和 50° 垂直视场。固定相机使用课程安装位置与 K、D，姿态参照实拍胶带交点校准。校准有效区以外，仿真平滑延伸径向曲线，避免图像边缘出现重复的方块。仿真保留 Menagerie 的黄色臂壳与合成光照，课程参考实拍为白色臂壳。实机的最终外参和关节零点仍须按实际设备校对。

### 从随机初姿开始录制

`env.reset(seed)` 返回随机初姿 `f0`，方块布局和手臂初姿使用独立的随机序列。活动臂从观察姿态附近采样五个关节和开度，排除会碰桌、碰方块或碰另一臂的回位路径。Lift、Stack 的左臂停放，Sort 左右臂依次回位。

1. 采集器先存 `f0`，再通过控制接口插值回位。每拍先存同步 RGB 和实测关节状态，标签是该拍实际下发的关节目标。Lift、Stack、Sort 到位后继续发送最终目标，直到连续两拍的关节和各相机画面都稳定。对近焦边缘的亚像素闪动，只在整帧平均通道差 ≤0.15/255 且双向逐像素邻域检查通过时允许一像素容差。所有运动拍和保持拍都录入。
2. 若回位占 H 拍，样本 0 至 H−1 教回位。VISTA 在 `fH` 首次决策，样本 H 教第一拍操作。回位与后续操作同属一局，回位不占 play 次数。模型思考期间仿真时钟暂停。

## 用 VISTA 录制

`.env.example` 包含 DeepSeek、OpenAI 和 GLM 三组配置。默认启用 DeepSeek，复制为 `.env` 后填写 `OPENAI_API_KEY` 即可，也可以填写 `DEEPSEEK_API_KEY`。使用官方 DeepSeek 时默认开启思考，`OPENAI_REASONING_EFFORT=low` 指定低推理强度。切换服务商时，注释掉当前配置组，启用目标组并填写其密钥。OpenAI SOL 通过 Responses API 接收多相机图像和工具回执。

```bash
# 新建具名批次。三个任务各规划 seed 0–9，共用 10 个 worker
python run_collect.py --out run01 --task lift stack sort --seed 0 --episodes 10 --threads 10 --max-play-rounds 24

# 接着执行已规划、尚未尝试的局
python run_collect.py --resume run01

# 给原有的每个任务追加 10 个 seed，并开始录制
python run_collect.py --resume run01 --add 10 --threads 2

# 执行待录局、补录异常中断的局，并修复缺失的成功导出
python run_collect.py --resume run01 --fix --threads 2

# 在单 worker 模式打开同步相机 GUI
python run_collect.py --out preview --task lift --seed 0 --episodes 1 --gui

# 双臂 KeyLock，先用一个 seed 检查采集
python run_collect.py --out keylock_demo --task keylock --seed 0 --episodes 1
```

KeyLock 采集沿用 VISTA 的双臂动作和三路 RGB。仅该任务按机械状态判定动作完成，连续 3 拍到位且每拍关节变化小于 0.003 rad、夹爪开度变化小于 0.005 即通过。保留闭爪接触确认，画面变化不阻塞后续动作，VISTA 仍须看图检查零件滑动。仿真裁判独立检查互锁、提起验锁、放回及松爪后的连续 5 拍稳定。满足判据即结束该局。成功轨迹写入 `data/keylock_demo/keylock/`，逐拍判据保存在 `output/vista/keylock_demo/keylock/` 下各次尝试的 `raw/ticks.jsonl` 中。此入口仅支持采集，训练和策略评估的任务列表保持不变。

| 参数 | 约定 |
| --- | --- |
| `--out NAME` / `--resume NAME` | 二选一，只填批次名。`--out` 创建新目录；同名批次用 `--resume` 打开。 |
| `--task`、`--seed`、`--episodes` | 新建时指定任务列表。起始 seed 默认 0，每个任务默认 1 局。共同的 seed 列表写入批次清单。 |
| `--max-play-rounds` | 新建时设定，默认 20。一次 play 可提交多个子动作。回位和模型调用的等待时间均不占 play 轮数。 |
| `--threads` | 所有任务合计的并发上限，默认 1。续录时可以修改。每个并发 worker 独占一套仿真环境。 |
| `--add N` | 从清单已登记的最大 seed 后追加 N 个新 seed，所有任务一起扩容，包括此前已有失败 seed 的任务。 |
| `--fix` | 调度尚未尝试的 seed，以及进程退出或模型异常中断的 seed。每次重跑从同一个 seed 的随机初姿开始，建立独立的 attempt。可与 `--add` 同用。 |

续录沿用批次的任务、任务提示和 play 上限。更换模型后使用 `--add N`，新增 seed 会绑定新模型。清单的 `provider` 记录起始模型，`provider_changes` 记录后续配置生效的第一个 seed，每次尝试的 `provider` 记录实际模型和推理档位。补录按当前模型处理匹配的 seed，其余 seed 可切回对应模型继续。若一次扩容执行到一半退出，用 `--resume NAME --fix` 接续；再次传 `--add N` 表示另外新增 N 个 seed。达到 play 上限属于一次已完成的策略试验，成功或正常失败的 seed 都跳过。每个 seed 的首次实际录制叫 `attempt_01`，手动 `--fix` 重新启动该 seed 才会产生下一个编号。单局内重试模型请求沿用当前 attempt。局末复盘错误保留在已完成的记录中。若物理任务已经成功而 HDF5 导出失败，`--fix` 从该次 raw 重建文件。遇到已有文件与记录不一致时会报错并保留现场。

## 数据、经验和回放

```text
data/run01/
  manifest.json
  lift/ep_0000.h5
  stack/ep_0000.h5
  sort/ep_0000.h5

output/vista/run01/
  lift/
  stack/
  sort/
    system_prompt.txt
    guide.md
    guide_start.md
    guide_end.md
    ep_0000/
      attempt_01/
        actions.jsonl  calls.jsonl  messages.jsonl  working.md  outcome.json
        raw/
          reset.json  ticks.jsonl  front_ruler.png
          frames/{left_wrist,right_wrist,front}/
      attempt_02/
        ...
```

- 一个成功 seed 发布一份 HDF5。T 个动作与 T 份执行前观测按行对齐，字段为 `observations/images/<camera>`、`observations/state` 和 `action`。单臂 6 维，双臂 12 维且左臂在前。每臂前五维是弧度，第六维是 0–1 开度。HDF5 属性包含关节名、单位、相机、版本和回位交接帧。
- 批次清单的 `tasks.<task>.episodes` 按 seed 保存历次尝试。成功记录含批次相对路径和 SHA-256。任务的 `summary` 分别记录规划 seed 数、开始的 seed 数、尝试次数、首试成功数、中断次数和已导出的 seed 数。整批训练数据可随 `data/run01/` 一起复制。
- `raw` 供 VISTA 在线查图、导出和回放使用。T 个动作对应每台相机 T+1 张原图，包含初帧和动作结束后的终帧。`ticks.jsonl` 记录每拍的阶段、观测帧号、实测关节、实际动作和执行后的裁判结果。失败尝试也保留原始记录。
- 每次尝试独立保存 working、工具回执和对话。在线 guide 由同批次、同任务的 worker 共享，修改使用文件锁和版本校验。首次创建批次时初始化该任务的 guide。

复核需要同名批次的 `data` 和 `output/vista` 目录。在仓库根目录运行：

```bash
python -m scene.review_tabletop data/run01/sort --seed 0 --attempt 2 --replay
```

复核工具在所选的 attempt 中生成同步录像 `episode.mp4`、动作回执 `play_receipts.json`、关键帧和 `verification.json`。`--replay` 额外从随机初姿重放动作，对照逐拍状态、裁判和边界帧图像。省略 seed 和 attempt 会复核该任务下所有有记录的已结束尝试。

## 控制与模型工具

`move_by(dx_mm,dy_mm,dz_mm)` 从当前实测 TCP 起步，每轴至多 100 mm；可选 `grasp_yaw_deg` 是相对基座中性抓取朝向的绝对角，范围 ±45°，省略时保持上一朝向。控制层负责逆运动学和逐拍插值。双臂操作要指定活动臂，另一臂保持当前关节目标。闭爪只返回夹稳与否，抬升后由 VISTA 看图复核。未稳定会收到 `SETTLE_TIMEOUT`，下一次用 `observe` 或续发同一夹爪指令等待。

首轮另附一张带毫米刻度的固定相机副本，供模型目视读取桌上方块的顶面位置。标尺根据相机标定和固定基座绘制。示范保存同步相机的原始 RGB。`read_ruler` 可按模型指定的毫米范围逐点读取同一张 front 原图的 RGB，由模型自己判断颜色、方位和步幅。若下降受阻且实测关节和图像已稳定，允许原朝向纯竖直上退重新对准。已静止而实测仍未到指定位置的移动报 `MOTION_BLOCKED`，整批后续动作取消，下一步从实测关节重新规划。

Stack 的 `mark_span` 只对 VISTA 选择的四个毫米边界取中点。

## 在 RTX 4090 上比较三种策略

在训练机上准备 Python 3.11、项目代码和完整的 `data/run01/`。Linux 无桌面环境用 EGL 渲染 MuJoCo。下面使用 PyTorch 2.10.0 的 CUDA 12.8 发行包，驱动须支持该版本。三种策略只需一份 torchvision 的 ImageNet ResNet-18 初始化权重。训练首次自动下载到 Torch 缓存，后续实验复用。各任务的动作模型从头训练。[PyTorch 安装版本表](https://pytorch.org/get-started/previous-versions/)

```bash
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-train.txt -r requirements.txt
python -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(), torch.version.cuda)"
export MUJOCO_GL=egl
```

以下以 Lift 为例。三种策略共用按整局冻结的示范划分，观测 1 拍、预测 32 拍绝对关节目标，在 10 Hz 下执行前 8 拍再规划。各策略的默认配置如下。

| 配置 | ACT | DP-CNN | DP-Transformer |
| --- | --- | --- | --- |
| 动作网络 | CVAE、4 层编码器和 4 层解码器 | 条件 1D U-Net，通道数 256/512/1024，卷积核 5，GroupNorm 8 组 | 8 层因果解码器，4 头，宽度 256，前馈层 1024，注意力 dropout 0.3 |
| 目标 | 有效动作 L1 + 10 × KL | 噪声预测 MSE | 噪声预测 MSE |
| 默认轮数 / 验证间隔 | 50 / 5 | 200 / 10 | 100 / 5 |
| AdamW 的 β | (0.9, 0.999) | (0.95, 0.999) | (0.9, 0.95) |
| 学习率 | 恒定 | 500 次更新预热，随后余弦衰减 | 1000 次更新预热，随后余弦衰减 |
| 权重衰减 | 1e-4 | 1e-6 | 观测编码器 1e-6，Transformer 权重矩阵 1e-3，偏置、LayerNorm 和位置嵌入为 0 |
| 验证与部署 | 在线权重 | EMA 0.995 | EMA 0.995 |

三种策略当前默认 batch 均为 64，使用 8 个数据加载进程，ResNet 学习率 1e-5，其余参数学习率 1e-4。ACT 在不同相机间共享一个 ImageNet ResNet-18，使用 240×320 全图，状态和动作按训练集做 z-score 标准化。动作补零，重建损失忽略填充位置。

两版 DP 共用观测编码器、训练数据处理和扩散算法，主要比较去噪网络和优化器配方。每台相机使用独立的 ImageNet ResNet-18 和 FrozenBN。输入先缩放至 240×320，训练随机裁剪至 216×288，验证与推理中心裁剪。空间 softmax 提取 32 个关键点，每路输出 64 维特征，与实测关节拼接。状态和动作使用训练集 min-max 归一化，近常数维只平移。末尾重复最后一个真实动作，全部 32 步参与损失，去噪器不读取动作填充掩码。

- `diffusion_cnn` 用 [时序 U-Net](https://github.com/real-stanford/diffusion_policy/blob/main/diffusion_policy/model/diffusion/conditional_unet1d.py) 的全局 FiLM 条件分支，时间嵌入为 128 维。
- `diffusion_transformer` 采用[作者的条件解码器](https://github.com/real-stanford/diffusion_policy/blob/main/diffusion_policy/model/diffusion/transformer_for_diffusion.py)和[图像任务配置](https://github.com/real-stanford/diffusion_policy/blob/main/diffusion_policy/config/train_diffusion_transformer_hybrid_workspace.yaml)中的网络超参数。每个观测时刻对应一个 token。单帧时，条件 MLP 分别编码扩散步和观测两个 token，32 个动作 token 通过因果自注意力和交叉注意力预测噪声。`obs_tokens: camera` 暂未实现。

两版 DP 训练时从 100 个余弦噪声等级中抽一个，仅对动作加噪。闭环推理使用 10 步 DDIM（99、89、…、9），每步裁剪干净动作估计，最后反归一化。两者复用按 manifest 指纹、示范哈希和尺寸区分的 uint8 帧缓存，默认位于输入批次旁的 `.frame_cache`，可用 `EMBODIED_FRAME_CACHE` 指定目录。

本次对照把训练预算统一为 100 轮，每 5 轮验证一次。以下命令适用于新实验，运行前先为 DP-CNN 生成独立的对照配置，保留仓库默认值。

```bash
set -e
mkdir -p output
python - <<'PY'
from pathlib import Path
import yaml
cfg = yaml.safe_load(Path("configs/diffusion_cnn.yaml").read_text())
cfg["training"]["epochs"] = 100
cfg["checkpoints"]["every"] = 5
Path("output/diffusion_cnn_100.yaml").write_text(yaml.safe_dump(cfg))
PY
for policy in act diffusion_cnn diffusion_transformer; do
  args=(--epochs 100)
  if [ "$policy" != act ]; then args+=(--split-from output/act/cnn_compare/lift/training_data.json); fi
  if [ "$policy" = diffusion_cnn ]; then args+=(--config output/diffusion_cnn_100.yaml); fi
  python -m experiments.sim_compare --policy "$policy" --task lift --data data/run01 --out cnn_compare "${args[@]}"
  python -m experiments.report --policy "$policy" --task lift --out cnn_compare
done
```

汇总只包含已完成的策略。各策略须使用相同的训练与验证划分，采用相同归一化方法的策略还须使用相同的统计量。复现已有实验时以对应的 `recipe.json` 和逐轮记录为准。

每个周期 checkpoint 用 seed 500–599 闭环验证。成功数相同时，先比成功局平均拍数，再取较早轮次。最低离线损失、最后一轮、最佳闭环三种候选在 seed 1000–1499 上独立测试，入口为 `experiments.final_test`。逐轮成功数在每个运行的 `sim_val/val_rollout.csv`，合并曲线和耗时表在 `output/eval/cnn_compare/reports/lift/`。已移除的旧生成策略权重不能在当前版本加载。

## 在 GPU 上训练 ACT

从仓库根目录运行。`--out run01 --task lift` 读取 `data/run01/manifest.json` 和 `data/run01/lift/`，权重写入 `output/act/run01/lift/`。换一个任务名，就会在同一实验下独立训练该任务的权重。

```bash
python -m pip install -r requirements-train.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python -m training.train --policy act --out run01 --task lift
python -m training.train --policy act --out run01 --task stack
python -m training.train --policy act --out run01 --task sort
```

训练需要 CUDA 版 PyTorch 和匹配的 torchvision，第二条命令应输出 `True`。初次训练使用 torchvision 的 ImageNet ResNet-18 权重，空缓存的机器首次启动时需要能下载权重。租用 GPU 时携带项目代码及完整的 `data/run01/` 即可。

| 参数 | 默认值与用途 |
| --- | --- |
| `--data` | `data/<out>`。若想用同一批示范另开实验，可用 `--out experiment2 --data data/run01`。 |
| `--epochs` / `--batch-size` | 50 / 64。续训时 epochs 表示总轮数，batch size 沿用初次训练的值。 |
| `--workers` | 8。每个数据加载器用于读取 HDF5 和缩放相机图像的进程数，0 表示在训练进程中读取。 |
| `--resume` | 从同名任务实验的 `last.pt` 续训。实验目录已存在时，新训练需要另取名字。 |

```bash
python -m training.train --policy act --out run01 --task lift --resume --epochs 150
```

模型使用共享的 ResNet-18 逐相机编码图像，将实测关节状态和 CVAE 潜变量送入 Transformer，一次预测 32 拍关节目标。Lift 和 Stack 用两路相机、6 维目标；Sort 用三路相机、按左臂再右臂排列的 12 维目标。每局的回位拍也参与监督。

**全图与均匀采样。** 三项任务的每路 640×480 RGB 都整幅缩放到 320×240。每个 epoch 均匀打乱训练控制拍，每拍作为起点一次，动作块沿原始时间轴连续取出。中期 Stack 实验用过前视裁剪和开合爪附近加权采样，历史成绩随原配方保存在中期材料中。正式评估入口会拒绝标有 `crop-front` 的权重。

`--policy act` 默认读取 `configs/act.yaml`。ACT 历史基线看当前一拍，预测 32 拍，执行前 8 拍。`model.n_obs_steps` 控制相邻帧历史长度，`execution_horizon` 控制重新观测前的执行步数。每个样本带任务名和原始指令，当前 ACT 的输入是图像和关节状态。运行目录的 `recipe.json`、`training_data.json` 和权重记录实际配置、划分、归一化及部署协议。

在 Python 脚本或 notebook 中读取示范、构建 ACT 模型时，使用以下导入路径。

```python
from demos.vista_hdf5 import Demonstrations
from policies.act.policy import ACT, ModelConfig
```

每次新训练从已成功导出的示范中按**整局**留约 20% 验证。按 seed 排序后分段固定抽样，让验证集覆盖较早和较晚采集的局。训练集单独计算关节状态与动作的归一化统计。动作片段到本局末尾即填充，填充位置不计入 L1。每轮在留出集上计算 `L1 + 10 × KL`，固定验证的潜变量抽样，按最低验证损失选 `best_loss.pt`，平分取较早轮次。真实执行时潜变量取零。任务成功率须另做闭环评估。[ACT 原论文与示意图](https://tonyzhaozh.github.io/aloha/) · [作者的损失实现](https://github.com/tonyzhaozh/act/blob/main/policy.py)

`output/act/run01/<task>/` 中的 `training_data.json` 保存训练与验证 seed、相对路径、哈希和归一化统计，`epoch_*.json` 保存两组的 L1、KL 与总损失，`best_loss.pt` 用于推理，`last.pt` 同时保存优化器和随机状态。续训读取初次保存的清单并核对哈希；想纳入后来补录的示范时，使用新的实验名。

## 评估 best_loss.pt

在 MuJoCo 里从随机初姿闭环执行 ACT，并为每个测试 seed 保存同步相机录像。准备好 `output/act/run01/lift/best_loss.pt`，从项目根目录运行。独立的评估机器只需要项目代码、依赖和该权重。无窗口 Linux 可先设置 `MUJOCO_GL=egl`。

```bash
python -m pip install -r requirements-train.txt -r requirements.txt
python -m evaluation.rollout --out run01 --task lift
```

把 `lift` 换成 `stack` 或 `sort` 即可评估对应的权重。默认从 seed 1000 到 1099（含两端），共 100 局、100 个 MP4，最多 10 个仿真进程共享一个批量推理模型。有 CUDA 时使用 GPU 推理。小规模试跑可用 `--seed 1000 --episodes 5 --threads 2`。测试 seed 与权重记录的训练或验证 seed 重合时会报错。

每局从第 0 帧的随机臂姿开始，由 ACT 自己完成回位。从实测关节与原始相机图像预测动作，执行训练协议指定的前 8 拍，再观察并重新预测。每个 10 Hz 控制拍调用该场景自己的裁判，成功立即结束。三个任务默认最多 1000 个控制拍（100 秒仿真时间），含第 0 帧的超时录像有 1001 帧。可用 `--max-ticks` 显式复现历史上限。

每次评估都在 `output/eval/<out>/<task>/seeds-<首>-<尾>-<唯一编号>/` 新建目录。每局保存 `seed-1000-success.mp4` 或 `seed-1000-failure.mp4` 和对应的 `seed-1000.json`，后者含实际关节目标与逐拍裁判结果。录像从初始帧录到终态，帧数等于控制拍数加一。全部 seed 完成后才写 `summary.json`，给出成功数、总局数、成功率、逐局结果、录像文件名和权重 SHA-256。中断时已完成的局保留在本次评估目录。

`success_by_tick.png` 按首次成功拍绘制阶梯曲线，超时局一直计入分母。`summary.json` 同时保存策略名、采样随机种子、评估硬件、闭环总耗时及批量推理延迟（中位数和 P95）。要与中期的时限比较，可在同一次评估中指定 `--max-ticks 2000`。`summary.json` 的 `success_by_tick` 列出累计成功数发生变化的拍数，分母包含所有测试 seed。比较两次相同任务、相同时限、相同 seed 的结果：

```bash
python -m evaluation.metrics path/to/first/summary.json path/to/second/summary.json
```

## 仓库文件

```text
.env.example            多服务商配置模板，运行时复制为 .env
requirements.txt        采集与 MuJoCo 仿真依赖
requirements-train.txt  策略训练依赖
contracts.py            观测、关节目标及控制频率等公共约定
run_collect.py          VISTA 示范采集入口
control/                SO-101 接口、MuJoCo 执行器、动作、夹持与稳定性判定
scene/                  桌面与相机、Lift / Stack / Sort、GUI、自检与回放
  tasks.py              采集与闭环评估共用的任务注册表
  assets/so101/         XML、两张方块贴图、18 个模型网格、来源与许可
brains/vista/           决策图、模型适配、工具、经验与文件锁
  prompts/              lift.txt、stack.txt、sort.txt
demos/                  HDF5 校验、整局划分、全图缩放、归一化、相邻拍窗口与均匀采样
policies/
  base.py               策略的训练损失与动作块预测接口
  registry.py           按策略名查找模型与配置类
  chunk_generative.py   共用观测编码、动作块配置、损失和预测入口
  cnn_policy.py         旧版 CNN 导入路径兼容层
  objectives/           共享噪声预测目标、余弦噪声日程和 DDIM 采样
  backbones/            ResNet-18 构造函数、观测编码器、时序 U-Net 和 Transformer 去噪器
  act/                  ACT 模型、视觉 token 与 Transformer 层
  diffusion_cnn/        使用时序 U-Net 的扩散策略
  diffusion_transformer/ 使用因果 Transformer 的扩散策略及优化器分组
training/
  train.py              训练命令入口
  trainer.py            训练循环、验证与断点续训
  checkpoint.py         权重保存、加载与部署协议校验
  runtime.py            硬件环境与 CUDA 同步计时

configs/                act.yaml、diffusion_cnn.yaml、diffusion_transformer.yaml
evaluation/
  rollout.py            闭环评估命令入口
  sweep.py              周期权重验证与逐轮结果表
  select.py             按验证成功率选权重
  protocols/            仿真验证与最终测试配置
experiments/            仿真训练编排、逐组图表和最终测试
  archive.py            校验整组结果并打包录像、轨迹、配置与指标
  runner.py             调度仿真进程与批量策略推理
  sim_worker.py         逐拍执行动作、调用裁判并录制单局
  metrics.py            成功率曲线与同一组 seed 的配对比较
collection/
  batch.py              具名批次、seed、尝试记录与调度规则
  recorder.py           逐拍记录和 HDF5 发布
tests/
  golden/               离线基线检查脚本及在 9fcaf32 上生成的三项任务参考结果
  test_collection_batch.py
  test_tabletop_tasks.py
  test_act_contract.py
  test_act_training.py
  test_act_rollout.py
  test_policy_pipeline.py
  test_archive.py       核对下载包完整性与权重身份
  test_generative.py
  test_training_resume.py
```

运行 `python -m unittest discover -s tests -p "test_collection_batch.py"` 可以在临时目录、使用离线模型验证续录、扩容、补录和导出。运行 `python -m unittest discover -s tests -p "test_tabletop_tasks.py"` 可验证场景和控制边界。安装两份依赖后，`python -m unittest discover -s tests -v` 可运行完整测试，含真实 MuJoCo 环境的多进程评估与逐帧视频校验。实际数据、权重、在线日志及 API 密钥均保存在本地。


有 `data/run01` 即可运行 `tests.golden.training`。历史 `check` 和 `rollouts` 的完整复现还需原中期权重，本地旧权重已清理。

- `python -m tests.golden.check` 在生成参考结果的软件与渲染环境中，复核固定原语、样本及全图关节目标。
- `python -m tests.golden.training` 用真实 Lift 示范的小子集比较两轮 CPU 优化的训练和验证指标。
- `python -m tests.golden.rollouts` 从 Git 读取 9fcaf32，用测试 seed 1000–1002 比较旧版和当前版的完整逐拍动作及裁判。Lift、Sort 用中期全图权重，Stack 用固定初始化的全图模型。
