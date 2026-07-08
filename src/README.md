# EO_Disaster_Agent

本次项目为2026春边缘计算课程期末项目。面向地球观测灾害预警的分层多智能体系统。系统包含 Early Warning、Wildfire Specialist、Flood Specialist 和 Decision Agent 四类节点，支持事件驱动运行和 baseline 全量运行两种模式。

## 文件树架构

```text
EO_Disaster_Agent/
├── README.md
├── requirements.txt
├── host_eo.py
├── eo_disaster_agents/
│   ├── __init__.py
│   ├── agents.py
│   ├── data.py
│   ├── llm_client.py
│   ├── utils.py
│   ├── tools/
│   │   ├── wildfire.py
│   │   └── flood.py
│   └── training/
│       ├── datasets.py
│       └── segmentation_model.py
├── scripts/
│   ├── prepare_sentinel2_fire_indexes.py
│   ├── prepare_senforflood_indexes.py
│   ├── train_segmentation.py
│   ├── test_wildfire_tool.py
│   ├── test_flood_tool.py
│   └── run_single_sample_experiments.py
├── data/
│   ├── demo/
│   ├── indexes/
│   └── raw/
├── checkpoints/
└── outputs/
    ├── reports/
    │   ├── base/
    │   └── prop/
    └── vis/
        ├── base/
        └── prop/
```

## 文件功能

| 路径 | 功能 |
|---|---|
| `host_eo.py` | 主入口，运行完整多智能体流程。支持事件驱动模式和 baseline 全量专家模式。 |
| `eo_disaster_agents/agents.py` | Early Warning、Specialist、Decision Agent 的结构化输出与调度逻辑。 |
| `eo_disaster_agents/llm_client.py` | 本地部署 API 调用配置和智能体提示词。 |
| `eo_disaster_agents/data.py` | 读取 `manifest.json`、RGB、Sentinel-2、Sentinel-1 样本。 |
| `eo_disaster_agents/utils.py` | JSON 写入、图像归一化、mask 面积统计、可视化保存等通用工具。 |
| `eo_disaster_agents/tools/wildfire.py` | 野火检测工具，包含 ML 活动火分割、NHI 指数检测、烧毁/热异常区域分析。 |
| `eo_disaster_agents/tools/flood.py` | 洪水检测工具，包含 Sentinel-1 SAR 三分类滑窗推理与洪水后处理。 |
| `eo_disaster_agents/training/datasets.py` | 训练数据集读取，支持 Sentinel-2 fire 与 SenForFlood。 |
| `eo_disaster_agents/training/segmentation_model.py` | DeepLabV3-ResNet50 分割模型构建与 checkpoint 保存。 |
| `scripts/prepare_sentinel2_fire_indexes.py` | 构建 Sentinel-2 fire 训练/验证 CSV 索引。 |
| `scripts/prepare_senforflood_indexes.py` | 构建 SenForFlood 训练/验证 CSV 索引。 |
| `scripts/train_segmentation.py` | 训练 wildfire / flood 专业分割工具。 |
| `scripts/test_wildfire_tool.py` | 在 wildfire 验证集上测试野火工具并保存可视化。 |
| `scripts/test_flood_tool.py` | 在 SenForFlood 验证集上测试洪水工具并保存可视化。 |
| `scripts/run_single_sample_experiments.py` | 对 20 个 demo 样本分别运行 proposed 和 baseline，生成 40 个单样本 JSON。 |
| `data/demo/` | 20 个演示样本，每个样本包含 RGB、S1、S2 输入。 |
| `data/indexes/` | 训练和验证 CSV 索引。 |
| `data/raw/` | 原始数据集目录|
| `checkpoints/` | 训练后的模型权重目录 |
| `outputs/reports/` | 单样本运行 JSON 结果。`prop` 为事件驱动结果，`base` 为 baseline 结果。 |
| `outputs/vis/` | 工具分割可视化结果。 |

## 运行命令

### 1. 安装依赖

```bash
cd EO_Disaster_Agent
python -m pip install -r requirements.txt
```

### 2. 下载数据集到 `data/raw`

原始数据统一放在 `data/raw/` 下：

```bash
mkdir -p data/raw/Sentinel2
mkdir -p data/raw/SenForFlood
```

目录要求：

```text
data/raw/
├── Sentinel2/
│   └── manual_annotated/
└── SenForFlood/
```

SenForFlood 可用 Hugging Face 下载到本地目录：

```bash
export HF_ENDPOINT=https://hf-mirror.com
huggingface-cli download matosak/SenForFlood \
  --repo-type dataset \
  --local-dir data/raw/SenForFlood
```

Sentinel-2 火灾数据下载或解压后放到：

```text
data/raw/Sentinel2/manual_annotated/
```

### 3. 构建训练索引

Sentinel-2 wildfire：

```bash
python scripts/prepare_sentinel2_fire_indexes.py \
  --root data/raw/Sentinel2/manual_annotated \
  --output data/indexes/sentinel2_fire_train.csv \
  --val_output data/indexes/sentinel2_fire_val.csv \
  --val_ratio 0.2 \
  --seed 42
```

SenForFlood：

```bash
python scripts/prepare_senforflood_indexes.py \
  --root data/raw/SenForFlood \
  --output data/indexes/senforflood_train.csv \
  --val_output data/indexes/senforflood_val.csv \
  --val_ratio 0.15 \
  --seed 42
```

### 4. 训练专业分割模型

训练 wildfire 工具：

```bash
python scripts/train_segmentation.py \
  --task wildfire \
  --train_csv data/indexes/sentinel2_fire_train.csv \
  --val_csv data/indexes/sentinel2_fire_val.csv \
  --output checkpoints/wildfire_deeplabv3.pt \
  --epochs 20 \
  --batch_size 4 \
  --lr 1e-4 \
  --wildfire_positive_weight 30 \
  --wildfire_fire_class_weight 20 \
  --dice_weight 1.0
```

训练 flood 工具：

```bash
python scripts/train_segmentation.py \
  --task flood \
  --train_csv data/indexes/senforflood_train.csv \
  --val_csv data/indexes/senforflood_val.csv \
  --output checkpoints/flood_deeplabv3.pt \
  --epochs 20 \
  --batch_size 4 \
  --lr 1e-4 \
  --flood_patch_size 256 \
  --flood_stride 128
```

训练脚本会强制检查 CUDA；没有 GPU 会直接报错。

### 5. 部署本地 vLLM 模型

`eo_disaster_agents/llm_client.py` 当前使用本地 OpenAI-compatible 接口：

```python
DASHSCOPE_BASE_URL = "http://localhost:8000/v1"
EARLY_WARNING_MODEL = "local-qwen2-vl-2B-int4"
SPECIALIST_MODEL = "local-qwen2.5-ins-3B-int8"
DECISION_MODEL = "local-qwen2.5-ins-3B-int8"
```

API key 在代码中固定为：

```python
self.api_key = "qwen"
```

因此 vLLM 启动时也要使用同一个 key 和模型服务名。最简单的本地部署方式是启动一个支持图文输入的 Qwen-VL 模型，并把两个本地模型名都作为 served name 暴露给 OpenAI-compatible API：

```bash
pip install vllm

vllm serve /path/to/your/Qwen2-VL-2B-Instruct-AWQ \
  --host 0.0.0.0 \
  --port 8000 \
  --api-key qwen \
  --served-model-name local-qwen2-vl-2B-int4 local-qwen2.5-ins-3B-int8 \
  --limit-mm-per-prompt image=1
```

如果分别部署 VLM 和 LLM，需要同步修改 `eo_disaster_agents/llm_client.py` 里的 `DASHSCOPE_BASE_URL` 和三个模型名称，使它们与 vLLM 实际服务一致。

可用下面的命令检查本地服务：

```bash
curl http://localhost:8000/v1/models \
  -H "Authorization: Bearer qwen"
```

### 6. 运行完整多智能体系统

事件驱动模式：

```bash
python host_eo.py \
  --data_root data/demo \
  --manifest data/demo/manifest.json \
  --wildfire_checkpoint checkpoints/wildfire_deeplabv3.pt \
  --flood_checkpoint checkpoints/flood_deeplabv3.pt \
  --visualization_dir outputs/vis/prop \
  --output outputs/routed.json
```

Baseline 全量专家模式：

```bash
python host_eo.py \
  --data_root data/demo \
  --manifest data/demo/manifest.json \
  --baseline_all \
  --wildfire_checkpoint checkpoints/wildfire_deeplabv3.pt \
  --flood_checkpoint checkpoints/flood_deeplabv3.pt \
  --visualization_dir outputs/vis/base \
  --output outputs/baseline.json
```

只运行单个样本：

```bash
python host_eo.py \
  --data_root data/demo \
  --manifest data/demo/manifest.json \
  --sample_id area_001_wildfire \
  --output outputs/one_sample.json
```

### 7. 生成 40 个单样本实验结果

```bash
python scripts/run_single_sample_experiments.py \
  --data_root data/demo \
  --manifest data/demo/manifest.json \
  --output_dir outputs/reports \
  --visualization_dir outputs/vis \
  --modes proposed baseline_all
```

输出位置：

```text
outputs/reports/prop/s01_fire.json  ... s20_flood.json
outputs/reports/base/s01_fire.json  ... s20_flood.json
outputs/reports/summary.json
outputs/reports/summary.csv
```

### 8. 测试专业工具

测试 wildfire：

```bash
python scripts/test_wildfire_tool.py \
  --csv data/indexes/sentinel2_fire_val.csv \
  --checkpoint checkpoints/wildfire_deeplabv3.pt \
  --visualization_dir outputs/vis_test/fire \
  --limit 20 \
  --min_gt_pixels 1
```

测试 flood：

```bash
python scripts/test_flood_tool.py \
  --csv data/indexes/senforflood_val.csv \
  --checkpoint checkpoints/flood_deeplabv3.pt \
  --visualization_dir outputs/vis_test/flood \
  --limit 20
```

### 9. 常用结果查看

```bash
cat outputs/reports/prop/s01_fire.json
cat outputs/reports/base/s01_fire.json
cat outputs/reports/summary.csv
```
