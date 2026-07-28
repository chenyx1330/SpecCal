# Chemprop 预测模式修改指南

## 概述

已修改项目以支持**单条分子预测模式**，无需使用 CSV 文件。支持两种使用方式：

### 模式对比

| 特性 | 原始 CSV 模式 | 新增单条模式 |
|------|-------------|-----------|
| 输入格式 | CSV 文件 | SMILES 字符串 |
| 特征输入 | CSV 文件 | 命令行或 Python 函数参数 |
| 输出格式 | CSV 文件 | 控制台打印或直接返回 |
| 处理方式 | 批量 | 单条 |
| 适用场景 | 批量预测 | 单分子预测、Web API |

---

## 使用方法

### 1. 命令行模式

#### 方式 A：仅使用 SMILES（无额外特征）

```bash
python predict.py --test_smiles "CCO" --checkpoint_dir ir_checkpoints
```

**输出示例：**
```
==================================================
PREDICTION RESULT
==================================================
SMILES: CCO
Predictions: [0.123, 0.456, 0.789]
==================================================
```

#### 方式 B：SMILES + 额外特征

```bash
python predict.py --test_smiles "CCO" --test_features 0.5 0.3 0.2 --checkpoint_dir ir_checkpoints
```

#### 方式 C：使用单个检查点文件（不用集成）

```bash
python predict.py --test_smiles "CCO" --checkpoint_path ir_checkpoints/model_0.pt
```

#### 方式 D：指定 GPU

```bash
python predict.py --test_smiles "CCO" --checkpoint_dir ir_checkpoints --gpu 0
```

#### 方式 E：禁用 CUDA（使用 CPU）

```bash
python predict.py --test_smiles "CCO" --checkpoint_dir ir_checkpoints --no_cuda
```

#### 原始 CSV 模式（向后兼容）

```bash
python predict.py --test_path ir_models_data/solvation_example/solvation_spectra.csv \
    --features_path ir_models_data/solvation_example/solvation_phases.csv \
    --checkpoint_dir ir_checkpoints \
    --preds_path ir_preds.csv
```

---

### 2. Python API 直接调用

#### 方式 A：单分子预测

```python
from chemprop.train.predict_single import predict_single

# 简单预测
result = predict_single(
    test_smiles="CCO",
    test_features=None,
    checkpoint_dir="ir_checkpoints"
)
print(f"预测结果: {result}")
# 输出: 预测结果: [0.123, 0.456, 0.789]

# 带额外特征
result = predict_single(
    test_smiles="CCO",
    test_features=[0.5, 0.3, 0.2],
    checkpoint_dir="ir_checkpoints",
    cuda=True,
    gpu=0
)
```

#### 方式 B：批量预测（不保存为 CSV）

```python
from chemprop.train.predict_single import predict_single_batch

smiles_list = ["CCO", "CC(C)O", "c1ccccc1"]
features_list = [
    [0.5, 0.3, 0.2],
    [0.4, 0.4, 0.2],
    [0.6, 0.2, 0.2]
]

results = predict_single_batch(
    test_smiles_list=smiles_list,
    test_features_list=features_list,
    checkpoint_dir="ir_checkpoints",
    batch_size=50
)

# 逐个处理结果
for smiles, pred in zip(smiles_list, results):
    if pred is not None:
        print(f"SMILES: {smiles} -> 预测: {pred}")
    else:
        print(f"SMILES: {smiles} -> 无效的 SMILES")
```

#### 方式 C：在循环中处理多个分子

```python
from chemprop.train.predict_single import predict_single

smiles_data = [
    ("CCO", [0.5, 0.3, 0.2]),
    ("CC(C)O", [0.4, 0.4, 0.2]),
    ("c1ccccc1", [0.6, 0.2, 0.2])
]

for smiles, features in smiles_data:
    result = predict_single(
        test_smiles=smiles,
        test_features=features,
        checkpoint_dir="ir_checkpoints"
    )
    print(f"{smiles}: {result}")
```

---

## 修改详解

### 新增/修改的文件

#### 1. `chemprop/train/predict_single.py` ✅ 新增

包含两个主要函数：

- **`predict_single()`**: 单分子预测
  - 参数：`test_smiles`, `test_features`, `checkpoint_dir`, `cuda`, `gpu`
  - 返回：预测列表或 `None`（无效 SMILES）

- **`predict_single_batch()`**: 批量预测（无 CSV）
  - 参数：`test_smiles_list`, `test_features_list`, `checkpoint_dir`, ...
  - 返回：预测列表的列表

#### 2. `chemprop/parsing.py` ✅ 修改

添加新的参数解析函数：

- **`add_single_predict_args()`**: 添加单条预测参数
- **`modify_single_predict_args()`**: 验证单条预测参数
- **`parse_single_predict_args()`**: 解析命令行参数（单条模式）

新增的命令行参数：
- `--test_smiles`: SMILES 字符串
- `--test_features`: 额外特征（可选，空格分隔）

#### 3. `predict.py` ✅ 修改

改进了主脚本以自动检测模式：

- 检查 `--test_smiles` 是否存在
- 如果存在：使用单条预测模式
- 如果不存在：使用原始 CSV 模式（向后兼容）

#### 4. `examples_predict_usage.py` ✅ 新增

包含 5 个完整的使用示例和对比

---

## 核心特性

### ✅ 支持的功能

- [x] 单条 SMILES 预测
- [x] 可选的额外特征输入
- [x] 模型集成（多个检查点）
- [x] GPU 支持（带 GPU 选择）
- [x] 无效 SMILES 检测
- [x] 直接返回结果（无 CSV 文件）
- [x] Python API 和命令行两种使用方式
- [x] 与原始 CSV 模式向后兼容

### 工作流程

```
命令行输入/Python 参数
        ↓
检查 SMILES 有效性
        ↓
加载检查点和模型
        ↓
加载模型参数和特征缩放器
        ↓
创建 MoleculeDatapoint
        ↓
集成多个模型进行预测
        ↓
平均预测结果
        ↓
返回/打印结果（无 CSV 保存）
```

---

## 常见问题

### Q1: 如何实现循环预测而不是批量操作？

**方案 A：使用循环 + `predict_single()`**（推荐）
```python
for smiles in smiles_list:
    result = predict_single(smiles, None, "ir_checkpoints")
```

**方案 B：使用 `predict_single_batch()`**（更高效）
```python
results = predict_single_batch(smiles_list, None, "ir_checkpoints")
for smiles, result in zip(smiles_list, results):
    # 处理单个结果
```

### Q2: 特征是可选的吗？

是的。如果不提供特征：
- 命令行：不添加 `--test_features` 参数
- Python API：传入 `test_features=None`

### Q3: 如何使用 CPU 而不是 GPU？

```bash
python predict.py --test_smiles "CCO" --checkpoint_dir ir_checkpoints --no_cuda
```

或 Python API：
```python
result = predict_single(..., cuda=False)
```

### Q4: 可以混合使用 CSV 模式和单条模式吗？

是的！同一个 `predict.py` 脚本自动检测使用哪种模式：
- 如果有 `--test_smiles` → 单条模式
- 如果有 `--test_path` → CSV 模式

### Q5: 原始 CSV 模式是否仍然有效？

完全有效。所有原始 CSV 功能保持不变，这只是增加了新的单条预测模式。

---

## 错误处理

### 无效的 SMILES
```python
result = predict_single("invalid_smiles_xyz", None, "ir_checkpoints")
# 返回: None
# 控制台输出: "Invalid SMILES: invalid_smiles_xyz"
```

### 未找到检查点
```python
result = predict_single("CCO", None, "/non/existent/path")
# 抛出: ValueError("No checkpoint files found in /non/existent/path")
```

---

## 性能建议

1. **单分子预测**：使用 `predict_single()`
2. **多分子预测**：
   - 如果需要实时处理：使用循环 + `predict_single()`
   - 如果是批处理：使用 `predict_single_batch()`
3. **GPU**：对大量预测启用 GPU 加速
4. **特征缩放**：自动处理，无需手动操作

---

## 总结

这些修改允许您：

✅ 一条一条地进行预测，无需 CSV 文件  
✅ 在 Python 代码中直接使用预测函数  
✅ 构建 Web API 或实时预测服务  
✅ 保持与原始 CSV 模式的完全兼容性

所有新的功能都已集成到现有代码中，不破坏任何现有的功能。
