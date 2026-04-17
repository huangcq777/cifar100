# CIFAR-100分类项目

基于PyTorch实现的CIFAR-100图像分类项目，对比MLP、CNN、RNN三种网络架构，分析学习率、优化器等超参数的影响。

## 项目结构

```
cifar100/
├── README.md                    # 项目说明
├── requirements.txt             # 依赖包
├── run_all.py                   # 批量运行脚本（Python）
├── run_all.sh                   # 批量运行脚本（Shell）
├── config.py                    # 配置文件
├── main.py                      # 训练脚本
├── test.py                      # 测试脚本
├── visualize.py                 # 可视化脚本
├── models/
│   ├── __init__.py
│   ├── mlp.py                   # MLP模型
│   ├── cnn.py                   # CNN模型
│   └── rnn.py                   # RNN/LSTM/GRU模型
├── utils.py                     # 工具函数
├── checkpoint/                  # 模型保存目录
├── runs/                        # 实验结果目录
└── figures/                     # 生成图表保存目录
```

## 环境配置

### 要求
- Python 3.8+
- PyTorch 1.12+
- CUDA (可选，用于GPU加速)

### 安装
```bash
pip install -r requirements.txt
```

## 数据准备

CIFAR-100数据集将在首次运行时自动下载到 `./data/` 目录。

## 训练

### 批量运行所有实验

推荐使用批量运行脚本来执行所有实验：

```bash
# 使用Python脚本（推荐，跨平台）
python run_all.py

# 或使用Shell脚本（Linux/Mac）
./run_all.sh
```

**Python脚本选项：**
```bash
# 运行所有实验（默认）
python run_all.py

# 只运行特定模型的实验
python run_all.py --model cnn

# 只运行特定优化器的实验
python run_all.py --optimizer adam

# 只运行特定学习率的实验
python run_all.py --lr 0.001 --lr 0.01

# 减少训练轮数（快速测试）
python run_all.py --epochs 50

# 跳过已存在的实验
python run_all.py --skip-existing

# 强制重新运行所有实验
python run_all.py --no-skip-existing

# 只生成可视化（不训练）
python run_all.py --only-visualize
```

该脚本会自动运行以下18组实验：
- 3组基线模型对比（MLP, CNN, LSTM）
- 6组学习率消融实验
- 3组优化器对比实验
- 3组RNN变体实验

完成后自动生成所有对比图表。

### 单个实验运行

```bash
# MLP模型
python main.py --model mlp --lr 0.001 --optimizer sgd --batch_size 128 --epochs 100 --name mlp_sgd_001

# CNN模型
python main.py --model cnn --lr 0.001 --optimizer sgd --batch_size 128 --epochs 100 --name cnn_sgd_001

# LSTM模型（按行处理图像）
python main.py --model lstm --lr 0.001 --optimizer sgd --batch_size 128 --epochs 100 --rnn_mode row --name lstm_row_sgd_001

# LSTM模型（按列处理图像）
python main.py --model lstm --lr 0.001 --optimizer sgd --batch_size 128 --epochs 100 --rnn_mode col --name lstm_col_sgd_001

# GRU模型
python main.py --model gru --lr 0.001 --optimizer sgd --batch_size 128 --epochs 100 --rnn_mode row --name gru_row_sgd_001

# 简单RNN模型
python main.py --model rnn --lr 0.001 --optimizer sgd --batch_size 128 --epochs 100 --rnn_mode row --name rnn_row_sgd_001
```

### 参数说明

| 参数 | 说明 | 默认值 | 可选值 |
|------|------|--------|--------|
| `--model` | 模型类型 | `mlp` | `mlp`, `cnn`, `lstm`, `gru`, `rnn` |
| `--lr` | 学习率 | `0.001` | float |
| `--optimizer` | 优化器 | `sgd` | `sgd`, `adam` |
| `--batch-size` | 批大小 | `128` | int |
| `--epochs` | 训练轮数 | `100` | int |
| `--momentum` | SGD动量 | `0.9` | float |
| `--weight-decay` | 权重衰减 | `5e-4` | float |
| `--dropout` | Dropout概率 | `0.0` | float |
| `--rnn-mode` | RNN序列模式 | `row` | `row`, `col` |
| `--hidden-dim` | RNN隐藏层维度 | `256` | int |
| `--num-layers` | RNN层数 | `2` | int |
| `--name` | 实验名称 | `auto` | string |
| `--resume` | 从检查点恢复 | `False` | - |

### 恢复训练

```bash
python main.py --name mlp_sgd_001 --resume
```

## 测试

```bash
# 基础测试
python test.py --checkpoint checkpoint/cnn_sgd_001.pth

# 测试并生成可视化
python test.py --checkpoint checkpoint/cnn_sgd_001.pth --visualize --num-samples 50 --save-dir figures
```

## 可视化

### 生成所有图表

```bash
python visualize.py --all --output figures
```

### 生成特定图表

```bash
# Loss曲线对比
python visualize.py --plot-loss --output figures

# 准确率曲线对比
python visualize.py --plot-acc --output figures

# 模型性能对比
python visualize.py --plot-model-comparison --output figures

# 学习率影响分析（针对特定模型）
python visualize.py --plot-lr cnn --output figures

# 优化器影响分析（针对特定模型）
python visualize.py --plot-optimizer mlp --output figures

# 指定实验进行可视化
python visualize.py --runs mlp_sgd_001 cnn_sgd_001 lstm_row_sgd_001 --output figures
```

## 实验示例

### 1. 三种模型对比

```bash
python main.py --model mlp --lr 0.001 --optimizer sgd --name mlp_baseline
python main.py --model cnn --lr 0.001 --optimizer sgd --name cnn_baseline
python main.py --model lstm --lr 0.001 --optimizer sgd --rnn_mode row --name lstm_baseline
```

### 2. 学习率消融实验

```bash
# MLP
python main.py --model mlp --lr 0.0001 --optimizer sgd --name mlp_lr_0001
python main.py --model mlp --lr 0.001 --optimizer sgd --name mlp_lr_001
python main.py --model mlp --lr 0.01 --optimizer sgd --name mlp_lr_01

# CNN
python main.py --model cnn --lr 0.0001 --optimizer sgd --name cnn_lr_0001
python main.py --model cnn --lr 0.001 --optimizer sgd --name cnn_lr_001
python main.py --model cnn --lr 0.01 --optimizer sgd --name cnn_lr_01
```

### 3. 优化器对比实验

```bash
# MLP
python main.py --model mlp --lr 0.001 --optimizer sgd --name mlp_sgd
python main.py --model mlp --lr 0.001 --optimizer adam --name mlp_adam

# CNN
python main.py --model cnn --lr 0.001 --optimizer sgd --name cnn_sgd
python main.py --model cnn --lr 0.001 --optimizer adam --name cnn_adam

# LSTM
python main.py --model lstm --lr 0.001 --optimizer sgd --rnn_mode row --name lstm_sgd
python main.py --model lstm --lr 0.001 --optimizer adam --rnn_mode row --name lstm_adam
```

### 4. RNN变体实验

```bash
# LSTM按行 vs 按列
python main.py --model lstm --lr 0.001 --optimizer sgd --rnn_mode row --name lstm_row
python main.py --model lstm --lr 0.001 --optimizer sgd --rnn_mode col --name lstm_col

# GRU
python main.py --model gru --lr 0.001 --optimizer sgd --rnn_mode row --name gru_row

# 简单RNN
python main.py --model rnn --lr 0.001 --optimizer sgd --rnn_mode row --name rnn_row
```

## 模型架构

### MLP
```
输入: 32x32x3 = 3072维
结构: Flatten -> Linear(3072, 512) -> ReLU -> Linear(512, 256) -> ReLU -> Linear(256, 100)
参数量: ~1.7M
```

### CNN
```
结构:
  ConvBlock(3, 64) -> ConvBlock(64, 128) -> ConvBlock(128, 256)
  -> AdaptiveAvgPool(4, 4) -> Flatten -> Linear(4096, 512) -> ReLU -> Dropout -> Linear(512, 100)

ConvBlock = Conv2d -> BatchNorm -> ReLU -> MaxPool2d
参数量: ~2.2M
```

### LSTM
```
输入: 图像按行展开为32个时间步，每步96维 (32x3)
结构: LSTM(96, 256, num_layers=2) -> Linear(256, 100)
参数量: ~0.9M
```

## 输出文件

### 训练过程
- `checkpoint/{name}.pth` - 模型检查点（包含模型权重、训练历史等）
- `runs/{name}/history.json` - 训练历史（loss和准确率）
- `runs/{name}/config.json` - 实验配置

### 测试结果
- `figures/{model}_predictions.png` - 测试集预测可视化
- `figures/{model}_history.png` - 训练历史曲线
- `figures/{model}_test_results.json` - 测试结果统计

### 对比分析
- `figures/loss_comparison.png` - Loss曲线对比
- `figures/acc_comparison.png` - 准确率曲线对比
- `figures/model_comparison.png` - 模型性能对比
- `figures/lr_effect_{model}.png` - 学习率影响分析
- `figures/optimizer_effect_{model}.png` - 优化器影响分析
- `figures/comparison_table.txt` - 数值结果对比表

## 常见问题

### GPU内存不足
- 减小 `--batch-size`，如 `--batch-size 64`
- 使用更小的模型（MLP比CNN占内存少）

### 训练速度慢
- 确保安装了GPU版本的PyTorch
- 增加 `--batch-size` 以更好地利用GPU

### 收敛不佳
- 尝试不同的学习率（0.0001, 0.001, 0.01）
- 尝试不同的优化器（SGD vs Adam）
- 增加训练轮数 `--epochs`

## 参考文献

- [Krizhevsky, A. (2009). Learning multiple layers of features from tiny images.](https://www.cs.toronto.edu/~kriz/learning-features-2009-TR.pdf)
- [pytorch-cifar](https://github.com/kuangliu/pytorch-cifar) - 参考项目结构

## License

MIT License
