# 多类别文本分类-工程化标准项目

基于 Hugging Face Transformers 的中文文本分类项目，使用 `chinese-roberta-wwm-ext-large` 模型，支持单GPU/多GPU训练、实验跟踪和超参数调优。

## 项目结构

```
text_classification/
│
├── data/                          # 数据目录
│   ├── train.jsonl                # 训练集（JSONL格式）
│   ├── dev.jsonl                  # 验证集
│   ├── test.jsonl                 # 测试集（可选）
│   └── labels.txt                 # 标签文件，每行一个标签
│
├── models/                        # 模型保存目录
│   └── best_model/                # 最佳模型
│
├── src/                           # 源代码
│   ├── dataset.py                 # 数据加载和预处理
│   ├── model.py                   # 模型定义
│   ├── train.py                   # 训练脚本
│   ├── evaluate.py                # 评估脚本（待实现）
│   └── predict.py                 # 预测脚本
│
├── config.yaml                    # YAML配置文件
├── config.py                      # 配置加载脚本
├── requirements.txt               # 依赖列表
├── run_train.sh                   # 训练启动脚本
├── sweep.py                       # 超参数搜索脚本
├── reproduce_best.py              # 复现最佳配置脚本
└── README.md                      # 项目文档
```

## 快速开始

### 1. 环境准备
- Python >= 3.8
- 推荐使用 conda 创建环境：
  ```bash
  conda create -n text_cls python=3.10
  conda activate text_cls
  ```

### 2. 安装依赖
```bash
pip install -r requirements.txt
```

### 3. 准备数据
- 将训练/验证/测试数据放入 `data/` 目录。
- 数据格式：JSONL，每行一个 JSON 对象，如 `{"text": "示例文本", "label": 0}`。
- 标签文件 `labels.txt`：每行一个类别名称。

### 4. 运行训练
```bash
# 基本训练
python src/train.py

# 或使用脚本
./run_train.sh
```

## 已完成功能

### ✅ 核心功能
- **数据加载**：支持 JSONL 格式，自动标签映射。
- **模型训练**：基于 BERT 的序列分类，支持多类别。
- **评估**：计算准确率、Macro F1、Weighted F1 等指标。
- **模型保存**：自动保存最佳模型（基于 Macro F1）。

### ✅ 配置管理
- **YAML 配置**：灵活的参数管理，支持命令行覆盖。
- **GPU 支持**：
  - 单GPU：`gpu_ids: [0]`
  - 多GPU（DataParallel）：`gpu_ids: [0,1]`, `use_distributed: false`
  - 多GPU（DDP）：`gpu_ids: [0,1]`, `use_distributed: true`（推荐）

### ✅ 实验跟踪与调优
- **Weights & Biases 集成**：自动记录超参数、指标、模型 artifact。
- **超参数搜索**：`python sweep.py` 运行随机搜索。
- **复现最佳配置**：`python reproduce_best.py` 自动获取并运行最佳实验。

### ✅ 脚本与自动化
- **训练脚本**：`run_train.sh` 自动检测配置启动训练。
- **依赖管理**：最小化 requirements.txt，支持 Python 3.10。

## TODO 功能（待实现）

### 🔄 测试与质量保证
- [ ] 添加单元测试（pytest）：测试 `dataset.py`、`model.py` 等。
- [ ] 集成测试：验证端到端训练流程。
- [ ] 代码覆盖率检查。

### 🔄 CI/CD 与自动化
- [ ] GitHub Actions：自动化测试、linting、构建。
- [ ] 代码质量：集成 flake8、black 进行代码检查。

### 🔄 部署与生产化
- [ ] Docker 容器化：添加 Dockerfile，支持容器化部署。
- [ ] 模型服务 API：使用 FastAPI 提供推理接口。
- [ ] 云部署：支持 AWS/GCP 等云平台。

### 🔄 数据处理与增强
- [ ] 数据预处理脚本：清洗、增强、分词。
- [ ] 数据验证：检查格式、分布、异常值。

### 🔄 性能优化
- [ ] 混合精度训练：集成 `torch.cuda.amp`。
- [ ] 分布式扩展：支持多节点 DDP。
- [ ] 模型优化：量化、剪枝。

### 🔄 安全与合规
- [ ] 数据隐私：脱敏处理。
- [ ] 模型安全：对抗样本检测。

### 🔄 文档与维护
- [ ] API 文档：使用 Sphinx 生成详细文档。
- [ ] 贡献指南：添加 CONTRIBUTING.md。
- [ ] 许可证：添加 LICENSE 文件。

## 使用示例

### 自定义配置
编辑 `config.yaml` 或命令行覆盖：
```bash
python src/train.py --epochs 5 --learning_rate 3e-5
```

### 超参数搜索
```bash
python sweep.py  # 运行 10 次随机搜索
```

### 复现最佳
```bash
python reproduce_best.py
```

### 查看实验
登录 [wandb.ai](https://wandb.ai) 查看 "text-classification" 项目。

## 贡献

欢迎提交 Issue 和 Pull Request！请确保代码通过测试。

## 许可证

MIT License