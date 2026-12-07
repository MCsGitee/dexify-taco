# dexify-taco

基于 Dexify 论文设置和 SuperMimic 世界模型／BPTT 思路的 Sharpa 双手 TACO 物理重定向训练实现。

本仓库是研究项目的**单卡全量训练发布版**。输入是已经经过 IK、场景构建、质量审计与划分的 TACO 参考；输出是能在原生 MuJoCo 物理场景中执行的双手策略。保留完整世界模型、几何、控制记忆、奖励和训练预算，精简的是历史脚本、测试产物和目录组织。它不是原论文作者发布的官方代码，也不包含三卡实验版本。

## 1. 方法与模型

训练循环为：实际物理采集 → 合法连续窗口 Replay → 世界模型 H8 实测监督 → 冻结世界模型内 H24 策略展开／BPTT → 联合 Critic 的实测与想象 TD(lambda) 学习 → 更新策略继续采集。

- **物理状态**：125维，含双手56个关节位置、56个关节速度，以及物体的位置3、四元数4、线速度3和角速度3。世界坐标四元数采用 `wxyz`。
- **世界模型**：422维特征输入，包含手相对状态、实际执行目标与当前关节位置之差、手物SDF几何、支撑面几何和16维对象编码；预测124维增量，由协议层还原下一物理状态。主干为2048–2048–2048，SiLU与LayerNorm。
- **Actor**：双手使用镜像共享权重，每手输出28维残差（腕部6＋手指22）。输入包括10帧历史、10帧未来参考、物体点云、手物几何、局部探针和另一只手的摘要。主要编码／解码MLP宽度2048–1024–512–256；物体点云PointNet宽度64–128–128。策略输出经原生控制器合成位置目标。
- **Critic**：联合观测2198维，隐藏层256–128，输出一个状态价值。历史TD目标在`no_grad`下构造；Actor展开末端的价值保留对状态的梯度，Critic参数在Actor更新时冻结。
- **Controller**：真实仿真与世界模型展开调用相同的参考合成、LPF、腕部速度／加速度限制。控制记忆保存在Replay中，世界模型不独立猜测控制器记忆。
- **几何**：FP32可微正运动学、物体SDF与梯度、水平支撑面几何。接触几何在预测状态上重新计算；不输入未来实测接触，也不添加物体吸附／抬升辅助力。

奖励涉及物体点云／姿态／速度跟踪、手物交互几何、腕部及指尖跟踪、参考动作正则，以及动作幅度、变化率和jerk惩罚。系数定义见`src/paper_config.py`，计算见`src/rewards.py`与`src/packed_reward.py`。世界模型使用实测多步状态误差；几何与姿态误差的具体表示见`src/protocol.py`。

## 2. 完整训练设置

| 设置 | 数值 |
|---|---:|
| 物理频率／控制频率 | 240 Hz／60 Hz |
| 全局物理环境 | 4096 |
| Replay容量 | 1000个向量步 |
| WM batch／展开／每轮Adam | 2048／H8／16次 |
| Actor有效起点／展开／每轮Adam | 4096／H24／1次 |
| Critic | 5 epochs × 4 minibatches＝20次Adam／轮 |
| 初始学习率 | 2e-4 |
| WM预热 | 200轮 |
| 外层总预算 | 40,000轮，包含预热 |
| 实测采集与更新节奏 | 每3轮采集5个向量步 |
| 神经网络／几何精度 | bf16／FP32，关闭TF32 |

默认`paper_equations`不附加梯度裁剪或价值上限。源码也保留显式对照配置，请勿将其他配置的结果混称为同一实验。

40000表示外层迭代次数，既不是40000条轨迹，也不是40000 epoch。前200轮仅更新WM；其余39800轮每轮更新WM、Actor和Critic。环境分配每1000轮重抽，保留全局Replay与严格的对象／片段／reset边界。

## 3. 环境

推荐Linux、Python 3.11和NVIDIA CUDA环境。实验使用RTX4090 24GB、PyTorch 2.7.0+cu128、MuJoCo／MuJoCo-Warp 3.17.0与Warp 1.15.0。先安装与CUDA匹配的PyTorch，再安装其余依赖：

```bash
python -m pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

MuJoCo和MuJoCo-Warp版本必须彼此匹配。项目依赖所列版本的物理数组、图接口和overflow诊断；应使用匹配的运行时，避免被Isaac Sim环境中较旧的包覆盖。`src/physics_capacity.py`只修改本Python进程的数值工作区容量，不修改安装目录；发生碰撞／约束溢出时拒绝该转移并停止。

## 4. 数据和资产

仓库不含TACO数据、IK结果、机器人／物体网格、SDF、权重或视频，也不包含离线数据生成脚本。必须先准备本项目协议兼容的数据；原始人手视频不能直接传给训练入口。

已测试的数据版本：2060个本地TACO源记录，审计与同源隔离后3333条训练参考、134个物体；177条TACO-ZS参考单独留出。双物体分支保留双手原始运动，每个物理场景仅包含一个目标物体，片段在工具与另一目标物体碰撞前截断。参考的覆盖计数不代表每帧都采集了一次。

```text
data_aligned/
├── packed_manifest.json
├── taco_zero_shot.json
├── objects/
│   └── object_005/
│       ├── scene.xml
│       ├── reference.npz
│       └── geometry.npz
└── references/
    └── clip_0001/
        ├── scene.xml
        ├── reference.npz
        └── geometry.npz
```

`packed_manifest.json`至少含`source_count`、`accepted_clips`、`partition`和`objects`。当前全量审计约束要求`source_count=2060`。每个对象行含`object_id`、`scale`、`directory`、`weight`、`activity_class`和`branches`；每个分支含`source`、`frames`和`directory`。不要通过填假计数绕过审计。

`directory`可为绝对路径，也可为相对于manifest所在目录的路径；跨机器移动数据时推荐相对路径。打包前的scene XML内部网格路径同样必须可访问。训练与测试manifest需保持原同源／对象隔离，禁止将留出片段加入训练。

每个物体的`scene.xml`必须符合Sharpa拓扑：`nq=63`、`nv=62`、`nu=56`。`reference.npz`包含关节位置、MANO腕部／关键点／指尖、物体位姿、活动标志和支撑面；打包对象还需`clip_starts`、`clip_lengths`、`clip_supports`、`frame_clip`。具体键以`src/protocol.py`和`src/multiclip.py`为准。

`geometry.npz`包含`points`、`sdf`、`gradient`、`lower`、`upper`。场景提供质量、惯量、摩擦和PD参数。`physics_profile.json`明确记录公开资产基线假设，**不表示这些未公开参数已经与论文作者资产逐项一致**。

## 5. 单卡全量训练

使用唯一主入口`train.py`。运行名必须是新的，当前发布入口从随机权重开始，不载入旧检查点。

下面显式启用实测优化方案；环境、batch、展开长度和Adam更新次数不缩减：

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
python train.py \
  --data /path/to/data_aligned \
  --name taco_full_seed42 \
  --seed 42 \
  --optimization paper_equations \
  --world-graph --world-graph-padding 64 \
  --microbatch 512 --graph-padding 24 \
  --native-streams 2 \
  --vectorized-support \
  --trim-native-graph-cache \
  --shared-neural-pool \
  --historical-chunk-steps 8 \
  --release-critic-sources \
  --alias-reference-buffers
```

微批量512仍对4096起点累积梯度，再做一次Actor Adam。两条物理流在状态读取、奖励和Replay提交前汇合。图外逐步生成噪声，捕获保留／恢复RNG；对象编码在每次WM更新重新计算，Actor阶段使用冻结WM的编码。

如需先执行完整预算预检，将运行名改为新名称并加`--paper-preflight`。预检执行真实采集、16次WM、1次Actor和20次Critic更新，完成后退出，不继续正式训练。预检有自己的少量测试权重；正式训练需新开运行名与进程。

`--world-graph`是显式开关，省略就不会使用图版WM。更换图填充、微批量或物理并发数需要重新检查梯度、RNG、显存和物理重复性。无图回退计数不等于策略成功。

## 6. 输出、时序与评估

```text
runs/taco_full_seed42/
├── contract.json
├── progress.json
├── metrics.jsonl
├── timings.json
├── curves.png
├── latest.pt
├── world_warmup.pt
├── iteration_1000.pt
├── snapshots/
├── physics_failures/
└── source/
```

每100轮保存`latest.pt`与曲线；每1000轮保存命名检查点和完整Replay／物理快照。权重包含网络、Adam、RNG、计数和数据manifest哈希。`source/`只备份实际发布源码，不再强制引用已移除的预处理脚本。保存完整快照不等于当前入口已经实现逐位恢复仿真，发布入口不提供恢复开关。

`metrics.jsonl`记录WM／Actor／Critic损失、梯度统计、覆盖和图回放／回退次数；`timings.json`记录采集、网络更新、场景重建、缓存切换及保存耗时。Actor loss包含想象奖励和末端价值，不能仅凭它判断物体是否被成功拿起。

对单条准备好的片段做原生物理评估：

```bash
CUDA_VISIBLE_DEVICES=0 python evaluate.py \
  --data /path/to/prepared/reference \
  --checkpoint runs/taco_full_seed42/latest.pt \
  --out runs/evaluation_0001
```

训练会在`evaluation_queue/`中生成评估请求。发布版不带绑定私人服务器的自动调度器；在空闲GPU上执行请求即可：

```bash
CUDA_VISIBLE_DEVICES=1 python evaluate_panel.py \
  --request evaluation_queue/taco_full_seed42_before_bptt.json
```

请求包含所用数据目录。批量评估读取固定训练面板与`data_aligned/taco_zero_shot.json`的留出参考，输出原生回放和评估指标。指标是本实现的物理检验，不等于已复现论文最终多种子成绩。

## 7. 代码结构

`train.py`调用`train_graph_execution.py`。核心继承顺序为：

```text
train_full_taco.FullTrainer
  → train_aligned.AlignedTrainer
  → train_b2_fast.FastTrainer
  → train_execution.ExecutionTrainer
  → train_graph_execution.GraphExecutionTrainer
```

这些父类继续提供数据、采样、保存与更新逻辑，不能仅删去旧文件名。GAE已从早期单片段入口抽到`src/returns.py`。

| 模块 | 作用 |
|---|---|
| `src/networks.py` | WM、共享镜像Actor、Critic与对象编码 |
| `src/protocol.py`、`src/packed_protocol.py` | 状态、观测、FK、SDF及混合物体路由 |
| `src/controller.py` | 参考与残差合成、LPF和控制记忆 |
| `src/warp_env.py`、`src/multiclip.py` | 原生物理、片段上下文与reset |
| `src/rewards.py`、`src/packed_reward.py` | 奖励与终止 |
| `src/context_replay.py`、`src/replay.py` | 合法连续实测窗口 |
| `src/graphed_actor.py`、`src/graphed_world.py` | 可微CUDA图 |
| `src/paper_config.py` | 论文报告参数和单独列明的实现选择 |
| `third_party/supermimic/reset_sampling.py` | Return-based RSI困难片段采样 |

## 8. 已有验证与范围

整理前的单卡执行版本在RTX4090上通过1轮捕获＋12轮稳态完整预算短测：平均7.7895秒/轮，采集2.9383秒、WM2.1098秒、Actor2.4509秒、Critic0.2772秒；无OOM、物理溢出或图桶回退。二步采集轮次可以超过8秒，这是按原5/3步节奏计算的平均值。

该数字不包含首次图捕获、长期场景重建、检查点及评估总开销，也不保证其他运行时和训练阶段达到同速。2流物理结果通过已有串行重复性范围检查，未声明逐位物理确定性。仓库清理仅调整发布依赖、源码快照和路径解析；公开发布后的新机器应重新做预检。

精简发布副本已在匹配的PyTorch2.7.0+cu128运行时中通过CPU检查：训练／评估导入、主入口help、GAE与原实现逐值一致、源码快照和相对manifest路径解析。发布副本未重新执行GPU全量训练；正在运行的原实验不受该副本影响。

未包含：数据／权重／网格、离线预处理、性能benchmark、历史启动器、服务器账号与SSH配置、实验日志、视频及三卡实现。原实验资料应保留在独立归档，避免混入源码仓库。

## 9. 论文与第三方代码

方法参数依据Dexify论文`arXiv:2611.41056v1`及项目所用SuperMimic思路独立实现；论文未公开的细节在`src/paper_config.py::IMPLEMENTATION_CHOICES`和`physics_profile.json`明确声明。

保留的SuperMimic `reset_sampling.py`使用其随附Apache License 2.0，完整许可证位于`third_party/supermimic/LICENSE`。该第三方许可证不自动代表本仓库所有原创文件采用同一许可证。
