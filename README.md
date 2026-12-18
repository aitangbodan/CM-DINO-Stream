# CM-DINO-Stream: Cross-Modal DINOv3 Stream for River Surface Velocimetry

完整、可运行的 CM-DINO-Stream 项目代码。实现与论文方法部分对应的两阶段训练与在线推理流程：

1. **源域预训练**：冻结视觉骨干，训练 CNN 运动编码器、跨注意力融合模块和速度场解码头；联合优化源域监督损失、输出空间跨模态一致性损失和教师加权互监督损失。
2. **目标域自训练**：用教师快照生成伪标签，按纹理置信度、前后向一致性置信度和幂律剖面衰减项构建像素权重，可选启用 Fr / CV_lat / FB 三项筛选，执行置信度加权自训练。
3. **测量感知自适应推理**：由像素位移误差模型和分支调度器在 Branch-S / M / H 之间选择，支持 320×320 重叠分块推理和单图推理。

> 说明：本仓库在 CPU 上用合成数据完成了端到端烟雾测试（数据生成 → 源域训练 → 自训练 → 评估 → 推理），全部入口脚本和核心模块均已实际执行通过。论文中 Hohai / Belgium / CDJJB 真实数据与 DINOv3 预训练权重不随仓库分发，需要按 `data/README.md` 准备后运行 `configs/water_a100.yaml`。

---

## 1. 环境要求

- Python ≥ 3.10（本机验证：Python 3.13.16）
- 依赖见 `requirements.txt`：`numpy`、`PyYAML`、`Pillow`、`torch`
- 可选：真实 DINOv3 ViT-B/14 骨干需要 `timm` 及对应预训练权重；不安装时使用内置 `TinyViTBackbone` 完成 CPU 流程验证

安装：

```powershell
cd "C:\Users\79946\DoubaoWork\chats\2026-12-17\new-chat-1\cm_dino_stream"
python -m pip install -r requirements.txt
# 可选：真实 DINOv3
# python -m pip install timm
```

已验证 `torch 2.16.0+cpu` 可用（`configs/smoke_cpu.yaml` 使用 CPU）。

---

## 2. 目录结构

```text
cm_dino_stream/
├── configs/
│   ├── smoke_cpu.yaml            # CPU 合成数据烟雾测试配置
│   └── water_a100.yaml           # 真实实验配置（320×320、DINOv3、A100）
├── cm_dino_stream/
│   ├── __init__.py
│   ├── backbone.py               # TinyViTBackbone / DINOv3Backbone（timm 可选包装）
│   ├── branches.py               # Branch-S/M/H、缩放推理、320 重叠分块推理
│   ├── config.py                 # YAML 配置加载与点路径读取
│   ├── losses.py                 # 式(5)(6)(9)及掩码 L1/L2 损失
│   ├── metrics.py                # 掩码 MAE / RMSE
│   ├── model.py                  # ConvMotionEncoder + CrossAttentionFusion + CMDINOStream
│   ├── physics.py                # 纹理置信度、Horn-Schunck、前后向一致性、幂律项、三项筛选
│   ├── scheduler.py              # 式(10)-(15)误差模型、拉格朗日路由、测量感知推理
│   ├── utils.py                  # 随机种子、设备、参数统计、检查点读写
│   └── data/
│       ├── __init__.py
│       ├── datasets.py           # PairedSourceDataset / TargetUnlabeledDataset / TargetLabeledDataset
│       ├── preprocessing.py      # 图像/掩码/速度标签加载、固定尺度裁剪、式(1)换算
│       └── synthetic.py          # 合成河道风格成对可见光/红外数据生成器
├── scripts/
│   ├── make_demo_data.py         # 生成合成演示数据
│   ├── train_source.py           # 阶段 1：源域预训练
│   ├── self_train.py             # 阶段 2：置信度加权自训练
│   ├── evaluate.py               # 测试集评估（固定分支或自动路由）
│   ├── infer.py                  # 单图/帧对推理，输出 .npy 速度场与预览图
│   └── run_smoke_test.py         # 一键 CPU 端到端烟雾测试
├── tests/
│   └── test_units.py             # 模型形状、分支、损失、物理先验、调度器单元检查
├── data/
│   ├── README.md                 # 真实数据 manifest / 标签 / 掩码格式说明
│   └── demo/                     # 运行烟雾测试后生成的合成数据
├── outputs/
│   └── smoke/                    # 烟雾测试检查点、指标、推理结果
├── requirements.txt
├── pyproject.toml
└── README.md
```

---

## 3. 快速开始（CPU 烟雾测试）

在项目根目录执行：

```powershell
python scripts/run_smoke_test.py
```

该脚本依次执行：

1. `tests/test_units.py`：检查模型输出形状、三分支输出对齐、分块推理、各损失函数、物理先验与筛选、误差模型和路由；
2. `scripts/make_demo_data.py`：生成 64×64 合成源域成对数据与目标域数据；
3. `scripts/train_source.py --config configs/smoke_cpu.yaml`：源域预训练 2 个 epoch；
4. `scripts/self_train.py --config configs/smoke_cpu.yaml --checkpoint outputs/smoke/source.pt`：目标域自训练 1 个 epoch；
5. `scripts/evaluate.py ... --branch M` 与 `--branch auto`：评估目标测试集；
6. `scripts/infer.py ...`：对一帧图像推理，输出速度场 `.npy` 与预览图。

实际运行结果（CPU，约十几秒）：

```text
UNIT TESTS PASSED
[source] device=cpu train=16 val=4 params={'total': 296706, 'trainable': 186978, 'frozen': 109728}
[source] epoch 2/2 loss=0.08255 sup=0.07852 cons=0.00502 stu=0.00505 val_mae=0.05563
[self-train] epoch 1/1 loss=0.032664 weight_sum=133.46
eval branch M: mae=0.0459 rmse=0.0593 n=4
eval auto: mae=0.0442 rmse=0.0542 n=4 branches=['H','H','H','H']
SMOKE TEST PASSED
```

产物位于：

- `outputs/smoke/source.pt`：源域预训练检查点
- `outputs/smoke/target.pt`：自训练后检查点
- `outputs/smoke/source_metrics.json`、`self_train_metrics.json`
- `outputs/smoke/eval_M.json`、`eval_auto.json`
- `outputs/smoke/infer_velocity.npy`、`infer_preview.png`

### 关于合成烟雾测试的说明

- 合成数据使用 64×64 小图、`TinyViTBackbone`（patch=14, embed=32, depth=2）和 16×16 输出网格，仅用于验证代码可运行与梯度/损失路径完整。
- 合成演示使用整幅河道幂律剖面，横向流速梯度空间变异系数会超过论文筛选阈值 `CV_lat ≤ 0.3`，因此 `smoke_cpu.yaml` 中 `screening.enabled: false`；三项筛选逻辑本身在 `tests/test_units.py` 中用构造的均匀亚临界流场（应通过）和超临界流场（应被筛除）单独验证，真实实验配置 `water_a100.yaml` 默认启用筛选。
- 合成烟雾测试中 Horn-Schunck 估计的位移约 1.4 px，按式(15)误差模型自动路由到 Branch-H 是预期行为；固定 `--branch M` 可验证 Branch-M 路径。

---

## 4. 真实实验运行（A100）

### 4.1 准备数据

按 `data/README.md` 准备 manifest 与图像/标签/掩码，放到 `data/field/`，并确认 `configs/water_a100.yaml` 中路径一致：

```text
data/field/
├── source_train.jsonl
├── source_val.jsonl
├── source_test.jsonl
├── target_unlabeled.jsonl
└── target_test.jsonl
```

真实数据图像应为预先裁剪/对齐的 320×320 tile（或由数据集做中心裁剪，标签需同步对应）；速度标签 shape 为 `[2, 80, 80]`（对应 320/4 = 80 输出网格），单位与源域标签一致。

### 4.2 运行

```powershell
# 阶段 1：源域预训练（50 epochs）
python scripts/train_source.py --config configs/water_a100.yaml

# 阶段 2：目标域自训练（10 epochs）
python scripts/self_train.py --config configs/water_a100.yaml --checkpoint outputs/water_a100/source.pt

# 评估：自动分支调度
python scripts/evaluate.py --config configs/water_a100.yaml --checkpoint outputs/water_a100/target.pt --branch auto --output outputs/water_a100/eval_auto.json

# 固定分支评估（M / S / H）
python scripts/evaluate.py --config configs/water_a100.yaml --checkpoint outputs/water_a100/target.pt --branch M --output outputs/water_a100/eval_M.json

# 单帧或无标签帧对推理
python scripts/infer.py --config configs/water_a100.yaml --checkpoint outputs/water_a100/target.pt --image path/to/image.png --next path/to/next.png --out outputs/water_a100/velocity.npy --preview outputs/water_a100/velocity.png
```

`configs/water_a100.yaml` 默认 `model.backbone.type: dinov3_vitb14`，通过 `timm.create_model("vit_base_patch14_dinov3", pretrained=True, ...)` 加载 DINOv3 ViT-B/14，并冻结全部骨干参数；若当前环境没有安装 `timm` 或无法下载权重，可将 `backbone.type` 改为 `tiny_vit` 验证流程，或按同样接口提供本地骨干实现。

训练超参对应论文 4.2 节：320×320 输入、源域 batch size 8 对（16 张图像，配对模式每步 8 对）、自训练 batch size 16 帧、AdamW、初始学习率 `1e-3` + 余弦退火、权重衰减 `1e-4`、源域 50 epochs、自训练 10 epochs、`λ_c = 0.3`、`λ_m = 0.5`。如显存不足，可减小 `train.batch_size` / `train.self_batch_size`（当前脚本不含梯度累积，batch size 直接决定显存占用）。

---

## 5. 核心实现与论文公式对应

| 位置         | 论文内容                                                   | 代码实现                                                                                                         |
| ---------- | ------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------ |
| 式(1)       | 像素位移与物理流速换算，`θ` 为离天底斜视角                                | `cm_dino_stream/data/preprocessing.py` 的 `pixel_displacement_to_velocity` / `velocity_to_pixel_displacement` |
| 2.2 尺度一致性  | 固定尺度 ROI、中心裁剪/填充、掩码最近邻对齐                               | `center_crop_or_pad`、`load_mask`                                                                             |
| 式(5)       | 输出空间双向对称跨模态一致性损失                                       | `losses.consistency_loss`                                                                                    |
| 式(6)       | 教师加权互监督损失（教师分支梯度停止）                                    | `losses.mutual_supervision_loss`                                                                             |
| 式(8)       | 像素置信度 `w = c_tex · c_fb · c_pl`                        | `physics.texture_confidence`、`forward_backward_confidence`、`power_law_profile_term`，脚本中逐项相乘                  |
| 式(9)       | 置信度加权自训练损失，伪标签值不变                                      | `losses.weighted_self_training_loss`                                                                         |
| 3.4 三项筛选   | `Fr ≤ 0.5`、`CV_lat ≤ 0.3`、`FB ≤ 1 px`                  | `physics.screening_mask`（`self_train.py` 由 `screening.enabled` 控制）                                           |
| 式(10)-(13) | 误差模型、最优位移 `Δp*`、稳健区间、帧步长                               | `scheduler.DisplacementErrorModel`                                                                           |
| 式(14)      | 时延预算下的拉格朗日分支调度                                         | `scheduler.LagrangianRouter`                                                                                 |
| 式(15)      | 分支误差 `ε_k(Δp_ref) = σ_n s_k / Δp_ref + β Δp_ref / s_k` | `DisplacementErrorModel.branch_epsilon` / `branch_ratio`                                                     |
| 320 重叠分块   | 320×320 tile、16 px overlap、边界均值融合                      | `branches.tiled_inference`（默认 `tile_size=320, overlap=16`）                                                   |
| 三尺度分支      | `s=2`（下采样，Branch-S）、`s=1`（M）、`s=0.5`（上采样，H）            | `branches.run_branch`、`configs/*.yaml` 的 `model.branches`                                                    |

补充说明：

- 冻结骨干：`build_backbone` 将所有骨干参数 `requires_grad=False` 并置于 `eval()`；训练脚本只将 `requires_grad=True` 的参数交给优化器。
- `ConvMotionEncoder` 输出 1/4、1/8、1/16 特征；跨注意力在 1/8 和 1/16 尺度以 CNN token 为 query、ViT patch token 为 key/value，解码器输出 `[B,2,H/4,W/4]` 速度场。
- 自训练使用每个 epoch 开始时的教师快照模型生成伪标签（`torch.no_grad()`），学生模型输出与 `detach()` 后的伪标签计算加权 L1，避免同模型自监督导致零梯度。
- 评估指标为掩码内逐像素、双分量平均的 MAE/RMSE；掩码自动插值到预测网格。

---

## 6. 配置文件说明

### `configs/smoke_cpu.yaml`

- 64×64 输入、`tile_size: 64`、`device: cpu`
- `TinyViTBackbone`（4×4 patch tokens）、`cnn_base: 16`、`fuse_dim: 32`
- `source_epochs: 2`、`self_epochs: 1`、`batch_size: 2`
- `screening.enabled: false`（原因见第 3 节）

### `configs/water_a100.yaml`

- 320×320 输入、`device: cuda`
- `DINOv3Backbone`（`vit_base_patch14_dinov3`，`pretrained: true`，输入 320）
- `cnn_base: 32`、`fuse_dim: 128`、4 个注意力头
- `source_epochs: 50`、`self_epochs: 10`、`batch_size: 8`（源域 8 对/步）、`self_batch_size: 16`（自训练 16 帧/步）
- `screening.enabled: true`，`fb_iterations: 30`，`flow_iterations: 30`
