# ECG5000 经典机器学习分类实验

本仓库是课程大作业基础题（80 分）的完整提交材料，内容包括实验代码、训练数据、测试数据、实验结果、可视化图表和 Word 实验报告。

## 实验结果

- 数据集：ECG5000，共 5000 条五分类心电时间序列
- 数据划分：训练集 500 条，测试集 4500 条
- 有监督模型：Logistic Regression、Random Forest、RBF SVM
- 无监督对照：K-Means
- 基础最优模型：RBF SVM
- 优化方法：PCA 降维与网格参数搜索
- 优化后测试集准确率：93.78%
- 优化后测试集宏平均 F1：0.5928

## 目录结构

```text
.
├── experiment/
│   ├── data/                训练数据和测试数据
│   ├── figures/             实验图表
│   ├── results/             指标、分类报告和优化参数
│   ├── src/                 完整实验代码
│   ├── requirements.txt     Python 依赖
│   └── README.md            实验运行说明
├── report/
│   └── ECG5000_经典机器学习分类实验报告.docx
└── README.md
```

## 本地复现

在 `experiment` 目录中执行：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe src\run_experiment.py
```

脚本固定随机种子为 42，会重新生成指标表、逐类别分类报告、优化结果和全部图表。

## 数据来源

- <https://github.com/Rjangra13/ECG5000_TRAIN>
- <https://github.com/Rjangra13/ECG5000_TEST>

ECG5000 的原始数据集介绍见 UCR Time Series Classification Archive：

- <https://www.timeseriesclassification.com/description.php?Dataset=ECG5000>
