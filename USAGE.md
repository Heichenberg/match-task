# run_matching.py 使用说明

本文档记录地图匹配主入口 `run_matching.py` 的常用方式，方便后续接入不同模型和复现实验。

## 1. 工程约定

当前工程把功能分成四部分：

```text
models/                 第三方模型源码和权重
matching/models/        模型适配器，统一接入 MatcherBase
preprocess/             图像读取、resize、normalize、yaw 预旋转、增强
matching/dataset.py     数据集读取和 drone/satellite 图像配对
```

`run_matching.py` 不直接调用具体模型源码，而是通过 `matching.registry` 创建模型适配器。新增模型时，优先新增 `matching/models/xxx.py`，不要把模型细节写进主入口。

## 2. 推荐运行方式

推荐使用一个 YAML/JSON 实验配置文件运行：

```bash
python3 run_matching.py --config configs/uav_visloc_example.yaml
```

当前已提供两个真实模型示例：

```bash
conda run -n lightglue python run_matching.py --config configs/sp_lg_test.yaml
conda run -n eloftr python run_matching.py --config configs/eloftr_test.yaml
```

说明：

- `SP+LG` 需要在 `lightglue` 环境中运行。
- `EfficientLoFTR` 需要在 `eloftr` 环境中运行。
- 如果 CUDA 不可用，配置中的 `device: auto` 会自动使用 CPU。

也可以使用旧式命令行参数：

```bash
python3 run_matching.py \
  --dataset-root /home/cjr/GIT_REPO/Dataset/UAV_VisLoc_dataset/12 \
  --model dummy \
  --output-dir outputs/dummy_check
```

命令行参数优先级高于配置文件。例如同时提供 `--config` 和 `--model lightglue` 时，命令行里的 `--model` 会覆盖配置中的 `model.name`。

## 3. 配置文件结构

一个完整配置通常包含四段：

```yaml
dataset:
  type: uav_visloc
  root: /home/cjr/GIT_REPO/Dataset/UAV_VisLoc_dataset/12
  match_strategy: one_to_one_by_order
  max_pairs: 5

preprocess:
  max_long_edge: 1200
  rotate_uav_by_yaw: true
  yaw_field: Phi1
  enhance_point_line: false

model:
  name: lightglue
  weights: null
  options:
    device: auto

output:
  dir: outputs/sp_lg_test
  visualization_dir: visualization/sp_lg_test
  save_json: true
  save_visualization: true
```

### dataset

`root` 是数据集绝对路径，当前主要支持 UAV_VisLoc flight 子目录，例如：

```text
/home/cjr/GIT_REPO/Dataset/UAV_VisLoc_dataset/12/
├── drone/
├── satellite/
├── 12.csv
└── 12_satellite.csv
```

`match_strategy` 可选：

- `one_to_one_by_order`：drone 和 satellite 按文件名排序后一一配对。
- `one_to_one_by_name`：只匹配同名图片。
- `nearest_by_gps`：根据 drone 经纬度寻找最近的 satellite 图。
- `auto`：优先同名匹配，失败后尝试按顺序匹配。

`max_pairs` 用于快速测试，只跑前 N 对图。正式实验可以删除该字段或设为 `null`。

### preprocess

`max_long_edge` 会在保持比例的情况下限制长边。

`rotate_uav_by_yaw` 开启后，会用 metadata 中的 yaw 字段预旋转 UAV 图像。

`yaw_field` 指定 yaw 字段名。UAV_VisLoc 当前常用：

```yaml
yaw_field: Phi1
```

如果不写 `yaw_field`，程序会依次尝试 `yaw`、`Phi1`、`Phi2`。

`enhance_point_line` 用于点线结构增强。当前只对灰度图增强更直接，真实实验建议按模型表现决定是否开启。

### model

`name` 是注册模型名，目前可用：

- `dummy`
- `lightglue`
- `eloftr`

`weights` 是模型权重路径。`lightglue` 当前使用 SuperPoint/LightGlue 默认权重缓存；`eloftr` 使用：

```yaml
weights: models/EfficientLoFTR/weights/eloftr_outdoor.ckpt
```

`options` 是模型私有参数，会直接传给对应适配器。

SP+LG 示例：

```yaml
model:
  name: lightglue
  weights: null
  options:
    device: auto
    features: superpoint
    max_num_keypoints: 2048
    matcher_options:
      depth_confidence: 0.95
      width_confidence: 0.99
```

EfficientLoFTR 示例：

```yaml
model:
  name: eloftr
  weights: models/EfficientLoFTR/weights/eloftr_outdoor.ckpt
  options:
    device: auto
    max_long_edge: 1200
```

### output

`dir` 是主输出目录，会保存：

```text
outputs/xxx/
├── json/
│   └── 每对图片的匹配结果
└── summary.csv
```

如果开启：

```yaml
save_visualization: true
```

则会生成匹配可视化图。默认位置是 `output.dir/visualization/`。也可以单独指定：

```yaml
visualization_dir: visualization/sp_lg_test
```

当前示例结果位置：

```text
visualization/sp_lg_test/
visualization/eloftr_test/
```

## 4. 输出 JSON 字段

每对图像会输出一个 JSON，主要字段包括：

```text
drone_image              UAV 图像路径
satellite_image          卫星图像路径
metadata                 模型、预处理、图像 metadata
keypoints_drone          UAV 图像关键点
keypoints_satellite      卫星图像关键点
matches                  匹配索引，每行为 [drone_kpt_idx, satellite_kpt_idx]
scores                   匹配置信度
transform                预留字段，目前通常为 null
```

`summary.csv` 会汇总每对图像的匹配数量。

## 5. 常用命令

运行 SP+LG 前 5 对测试：

```bash
conda run -n lightglue python run_matching.py --config configs/sp_lg_test.yaml
```

运行 EfficientLoFTR 前 5 对测试：

```bash
conda run -n eloftr python run_matching.py --config configs/eloftr_test.yaml
```

运行 dummy 测试主流程：

```bash
python3 run_matching.py --config configs/uav_visloc_example.yaml
```

临时覆盖输出目录：

```bash
conda run -n lightglue python run_matching.py \
  --config configs/sp_lg_test.yaml \
  --output-dir outputs/my_sp_lg_run
```

临时切换模型：

```bash
python3 run_matching.py \
  --config configs/uav_visloc_example.yaml \
  --model dummy
```

## 6. 新增模型流程

新增模型时建议按以下步骤：

1. 把第三方源码放入顶层 `models/模型名/`。
2. 在 `matching/models/` 新增适配器文件。
3. 继承 `MatcherBase`，实现 `load()`、`prepare_input()`、`match()`。
4. 用 `@register_model("模型名")` 注册。
5. 在 `configs/` 新增对应 YAML 配置。

适配器输出必须统一为 `MatchResult`：

```python
MatchResult(
    keypoints_drone=...,
    keypoints_satellite=...,
    matches=...,
    scores=...,
    transform=None,
    metadata={...},
)
```

这样主流程、输出 JSON、可视化和汇总都可以复用。

## 7. 注意事项

- 当前 `python3` 基础环境没有 PyTorch；真实模型请使用对应 conda 环境。
- `run_matching.py` 支持 YAML，但如果环境没有 `PyYAML`，只支持当前这种简单缩进结构的 YAML。
- `SP+LG` 的 SuperPoint/LightGlue 权重通常来自 PyTorch cache。
- `EfficientLoFTR` 需要确认 `models/EfficientLoFTR/weights/eloftr_outdoor.ckpt` 存在。
- CPU 可以运行示例，但全量数据会较慢；正式实验建议使用 CUDA 环境。
