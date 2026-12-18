# 数据格式说明

本目录用于放置真实或合成的数据集。仓库不包含 Hohai / Belgium / CDJJB 原始数据；请按下面的 manifest 格式准备自己的数据，或先运行 `python scripts/make_demo_data.py` 查看合成数据示例（`data/demo/`）。

## 1. Manifest 格式（JSONL）

每行一个 JSON 对象。图像、标签、掩码路径可以是相对 manifest 文件所在目录的相对路径，也可以是绝对路径。

### 1.1 源域成对数据：`source_train.jsonl` / `source_val.jsonl` / `source_test.jsonl`

```json
{
  "vis": "images/source_train/0000_vis.png",
  "vis_next": "images/source_train/0000_vis_next.png",
  "ir": "images/source_train/0000_ir.png",
  "ir_next": "images/source_train/0000_ir_next.png",
  "target": "labels/source_train/0000.npy",
  "mask": "masks/source_train/0000.png",
  "depth": 0.30,
  "gsd": 0.004,
  "theta_deg": 30.0,
  "fps": 25.0,
  "frame_step": 1.0,
  "u_s": 0.48
}
```

字段说明：

| 字段 | 必填 | 含义 |
|---|---|---|
| `vis` / `vis_next` | 是 | 当前帧与下一帧可见光图像路径（RGB） |
| `ir` / `ir_next` | 是 | 与可见光同一物理流场的红外图像路径 |
| `target` | 是 | 速度标签 `.npy`，形状 `[2, h, w]` 或 `[h, w, 2]`，通道 `(u, v)`，单位 m/s |
| `mask` | 是 | 水域二值掩码 PNG（非零/大于127为水域） |
| `depth` | 否 | 水深（m），默认 0.30，用于 Froude 数筛选 |
| `gsd` | 否 | 地面采样距离（m/px），默认 0.004 |
| `theta_deg` | 否 | 离天底斜视角（度），默认 0.0；式(1) 使用 `cos(theta)` |
| `fps` | 否 | 帧率，默认 25.0 |
| `frame_step` | 否 | 帧间隔，默认 1.0；`dt = frame_step / fps` |
| `u_s` | 否 | 断面平均/表层特征流速，仅作记录 |

### 1.2 目标域无标签数据：`target_unlabeled.jsonl`

```json
{
  "image": "images/target_unlabeled/0000_image.png",
  "next": "images/target_unlabeled/0000_next.png",
  "mask": "masks/target_unlabeled/0000_mask.png",
  "depth": 0.30,
  "gsd": 0.004,
  "theta_deg": 30.0,
  "fps": 25.0,
  "frame_step": 1.0,
  "modality": "vis"
}
```

- `mask` 可省略；省略时默认全图有效掩码。
- `modality` 建议填 `vis`（白天可见光）或 `ir`（夜间红外），用于记录与后续分析；训练脚本不强制要求。
- `next` 可省略；省略时当前帧会被当作下一帧使用（此时前后向一致性权重退化为 1，不建议用于真实自训练）。

### 1.3 目标域有标签测试集：`target_test.jsonl`

与 `target_unlabeled.jsonl` 相同，额外包含 `target` 标签路径：

```json
{
  "image": "images/target_test/0000_image.png",
  "next": "images/target_test/0000_next.png",
  "target": "labels/target_test/0000.npy",
  "mask": "masks/target_test/0000_mask.png",
  "depth": 0.30,
  "gsd": 0.004,
  "theta_deg": 30.0,
  "fps": 25.0,
  "frame_step": 1.0,
  "modality": "vis"
}
```

## 2. 图像、标签与掩码约定

- 图像：任意尺寸 RGB PNG/JPG，加载时统一做 ImageNet 归一化（`mean=[0.485,0.456,0.406]`，`std=[0.229,0.224,0.225]`）。
- 固定尺度 ROI：`PairedSourceDataset` / `TargetUnlabeledDataset` / `TargetLabeledDataset` 会调用 `center_crop_or_pad(..., tile_size)` 将图像变为 `tile_size × tile_size`（默认 64 或 320）；建议真实数据提前裁剪成对应 tile，避免中心裁剪丢失标签对应关系。
- 标签：`np.ndarray`，形状 `[2, h, w]`（或 `[h, w, 2]` 自动转置），其中 `h = tile_size // 4`、`w = tile_size // 4`（320 输入对应 80×80，64 输入对应 16×16）。
- 掩码：单通道 PNG，任意尺寸，加载时用最近邻缩放到 `[1, h, w]` 并与标签网格对齐。
- 所有路径相对于 manifest 文件所在目录解析；也可以写成绝对路径。

## 3. 合成演示数据

运行：

```powershell
python scripts/make_demo_data.py --out data/demo --image-size 64 --seed 42
```

会在 `data/demo/` 生成：

```text
data/demo/
├── source_train.jsonl / source_val.jsonl / source_test.jsonl
├── target_unlabeled.jsonl / target_test.jsonl
├── dataset_info.json
├── images/{source_train,source_val,source_test,target_unlabeled,target_test}/
├── labels/{source_train,source_val,source_test,target_test}/
└── masks/{source_train,source_val,source_test,target_unlabeled,target_test}/
```

合成数据使用幂律横向流速剖面、粒子纹理和 `grid_sample` 帧间位移渲染，默认参数 `depth=0.30, gsd=0.004, theta_deg=30, fps=25, frame_step=1`，位移大致落在 2–8 px 范围，对应论文 2.2 节的尺度一致性设定。