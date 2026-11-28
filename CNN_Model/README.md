# 宝石图像分类 CNN · 独立推理包

这是 25 类宝石图像分类模型 **ResNeXt50-32×4d**，来自原项目 `optimization/resnext_seed_sweep/resnext50_full_seed1234_60ep/`。本包复制的是第 25 轮（`best_epoch=24`，从 0 起算）的完整权重，不是原仓库根目录下较早的同名权重。权重 92,420,268 字节，SHA-256：`809a0352a83396b0e259857590097f0c0d8180ee50933eda9227e3b848223be5`。

GitHub 源码版不附带模型权重、离线依赖包或历史证据。运行下列命令前，请先按[项目 README](../README.md#源码发布说明)补齐权重并准备相应的 Python 环境。

## 在已有部署环境中运行（PowerShell）

从仓库根目录执行。示例假设根目录已有 `.venv`，不必激活：

```powershell
Set-Location .\CNN_Model
..\.venv\Scripts\python.exe .\predict_example.py .\demo.png --top-k 3
..\.venv\Scripts\python.exe .\predict_example.py 'D:\你的图片\gem.jpg' --top-k 3
```

`demo.png` 是合成图，只用于确认推理能运行，不代表识别效果。结果是 JSON，`class_id` 从 0 起算，`class_name` 对应 `labels.json`，`score` 是模型的 softmax 分数，不是校准后的正确率，也不能替代宝石鉴定。模型只会在已知 25 类中作答。

## 换电脑或重建环境

若已有包含权重及 `wheelhouse/` 的完整本地 `CNN_Model` 包，复制该目录即可，不需要复制原项目或上一层 `.venv`。使用 **64 位 Python 3.12**（Windows CPU 环境），在 `CNN_Model` 内执行：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --no-index --find-links .\wheelhouse -r .\requirements.txt
.\.venv\Scripts\python.exe .\predict_example.py .\demo.png
```

`wheelhouse/` 包含已核验的 Windows x64 / Python 3.12 CPU 安装包，可离线安装。推理时不会下载预训练权重，不读取原项目 `dataset/`，也不需要 GPU、Notebook、Git LFS 或密钥。

## 后续网页后端怎么调用

从仓库根目录启动。每个后端进程初始化一次；每次调用传入已打开的 Pillow 图像：

```python
from PIL import Image
from CNN_Model.predict_example import GemstoneClassifier

classifier = GemstoneClassifier()
with Image.open("gem.jpg") as image:
    predictions = classifier.predict(image, top_k=3)
```

`predict_example.py` 复用原评估预处理：RGB → 短边缩放到 256 → 224×224 中心裁剪 → 张量和 ImageNet 归一化；单次前向，不使用测试时翻转或集成。`config.json` 是原始训练配置，其中的 `gpu:0` 和 `pretrained: true` 仅描述训练；推理入口默认 CPU，只加载本地权重。本工作区的入口支持显式传入 `device="gpu:0"`（CLI：`--device gpu:0`）；需使用已验证的 GPU 环境。预处理、模型结构、类别和权重未变。架构由固定版本的 PaddlePaddle 提供。

## 为什么选了这份权重？

在原项目归档中，按原 `eval.txt` 比较有完整权重的单模型，不把其他划分上的开发分数、集成分数混入排名。用原项目只读评分脚本复核 4 个并列候选，结果如下：

| 候选 seed | 原评估准确率 | 按图像字节哈希过滤后 | 原评估 Macro-F1 | 过滤后 Macro-F1 |
|---|---:|---:|---:|---:|
| 42 | 75/81 | 71/75 | 0.9290 | 0.9515 |
| 7 | 75/81 | 71/75 | 0.9268 | 0.9501 |
| **1234** | **75/81** | **71/75** | **0.9298** | **0.9523** |
| 8888 | 75/81 | 71/75 | 0.9268 | 0.9501 |

四者准确率并列（原评估 92.59%，过滤后 94.67%），因此选两个口径下 Macro-F1 都最高的 seed 1234。原评估清单参与过权重选择，过滤只排除字节级重叠等问题，两项都不能当作独立测试成绩。

## 文件与核验

- `best_model.pdparams`、`config.json`、`labels.json`：实际权重、原配置和类别顺序。
- `optimization/`：原仓库的模型构建、预处理和评估代码。通用训练脚本包含其它实验分支；本包不包含其它模型或重训数据。
- `predict_example.py`、`demo.png`、`requirements.txt`：单图推理示例、合成测试图和安装依赖。
- `evidence/`：历史运行摘要、指标、候选复核和拷贝后验收。历史复核报告记录的是原数据路径，只用于追溯，不是推理依赖。
- `SHA256SUMS.txt`：交付文件校验清单，使用 `Get-FileHash -Algorithm SHA256 .\best_model.pdparams` 可核对权重。
