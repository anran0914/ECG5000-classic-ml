# ECG5000 经典机器学习分类实验

本目录对应课程大作业的必做基础题：在 ECG5000 数据集上完成分类任务，比较 3 种有监督经典机器学习方法和 1 种无监督聚类方法，并对最优有监督模型进行 PCA 降维与参数优化。

## 数据

- `data/ECG5000_TRAIN.csv`：500 条训练样本。
- `data/ECG5000_TEST.csv`：4500 条测试样本。
- 每条样本包含 140 个时间点，`target` 为 1 到 5 的类别编号。
- 数据镜像来源：
  - <https://github.com/Rjangra13/ECG5000_TRAIN>
  - <https://github.com/Rjangra13/ECG5000_TEST>

类别分布严重不均衡，训练集中第 5 类只有 2 条样本。因此实验同时报告准确率和宏平均 F1，并以重复交叉验证的宏平均 F1 选择基础模型，避免多数类完全掩盖少数类表现。

## 方法

- Logistic Regression：标准化后的多分类逻辑回归，使用类别平衡权重。
- Random Forest：300 棵树，使用平衡子采样权重。
- RBF SVM：标准化后的径向基核支持向量机，使用类别平衡权重。
- K-Means：标准化的 5 类无监督聚类；聚类编号仅使用训练集统计进行匈牙利匹配，再用于测试集评估。
- 模型优化：对基础模型中宏平均 F1 最高者执行网格搜索，同时比较 PCA 维度和模型参数。由于训练集第 5 类只有 2 条，交叉验证采用 2 折分层划分并重复 10 次，以降低单次划分带来的随机波动。

经典模型不存在按 epoch 反向传播的训练过程，所以训练曲线采用随训练样本数变化的训练集/验证集宏平均 F1 曲线，而不是伪造逐轮 loss 曲线。

## 运行

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe src\run_experiment.py
```

脚本固定随机种子为 42，并重新生成 `results/` 中的指标表和 `figures/` 中的图片。

## 目录

- `src/run_experiment.py`：完整、可复现的实验代码。
- `results/baseline_metrics.csv`：全部方法的总体指标。
- `results/class_reports.json`：各方法的逐类别 precision、recall、F1-score 和 support。
- `results/optimization_metrics.csv`：最优基础模型优化前后的指标。
- `results/optimization_summary.json`：网格搜索参数、交叉验证得分和候选数量。
- `results/learning_curve_values.csv`：训练曲线的原始数值。
- `figures/`：数据分布、训练曲线、混淆矩阵和模型对比图。
