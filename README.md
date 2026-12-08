# 第 5 章 · 机器学习实验：8 种常见算法的实现与对照

《人工智能导论》第 5 章实验四。动手玩课程网站上的 playground 后，用 **Python 标准库**从零实现了
8 种常见机器学习算法，并在 5 个教学场景上做对照实验，写成实验报告。

> 本实验数据为课堂合成 / 自编教学数据，结论只描述本次小规模实验，不代表真实业务效果。

## 实验内容

| 场景 | 数据 | 算法 | 关键结论 |
|---|---|---|---|
| 二手房价格回归 | 30 条（面积 → 价格） | 线性回归（梯度下降 + 闭式解） | 清洗异常值后 MSE 51 / R² 0.99；一个笔误样本让 MSE 涨到 202 |
| 数字字形 0/1 | 40 条（5×7 像素 → 2 维特征） | KNN、感知机、SVM | 三种分类器交叉验证都 100%；差异在训练方式与模型复杂度 |
| 同心环 | 40 条二维坐标 | SVM（线性核 vs RBF 核） | 线性核 57.5%，RBF 核 100%——核函数的作用一目了然 |
| 影评情感 | 24 条（词频） | 决策树、朴素贝叶斯 | 朴素贝叶斯 95.8% > 决策树 79.2%，但决策树规则可读 |
| 门店聚类 | 40 个坐标 | K-means、DBSCAN | 肘部法 k=3；DBSCAN 在 eps=0.22、MinPts=4 得到 3 簇 + 4 噪声 |

所有算法只用 Python 标准库（`src/`），没有调用 scikit-learn 等机器学习库。
参数选择以**分层 5 折交叉验证**为准（教学数据只有 20～40 条，单次留出集波动太大），
官方留出集结果同时报告。

## 目录结构

```
ml-lab/
├── data/data.json          # 5 个教学场景的数据（原样保存）
├── src/
│   ├── loader.py           # 读数据与预处理（缺失值、标准化、特征压缩）
│   ├── metrics.py          # 准确率、MSE/R²、分层 K 折交叉验证
│   ├── regression.py       # 线性回归（梯度下降 + 闭式解）
│   ├── knn.py              # K 近邻
│   ├── perceptron.py       # 感知机
│   ├── svm.py              # 简化 SMO 的 SVM（线性核 / RBF 核）
│   ├── tree.py             # 决策树（基尼指数 + 深度上限 + 规则抽取）
│   ├── bayes.py            # 多项式朴素贝叶斯（拉普拉斯平滑）
│   ├── clustering.py       # K-means（k-means++）与 DBSCAN
│   └── experiments.py      # 8 组实验与参数扫描
├── run.py                  # 一键运行 + 生成图表 + HTML 报告
├── charts.py               # matplotlib 可视化（14 张图）
├── report_html.py          # 离线 HTML 报告
├── tools/screenshot_html.py# 无头 Edge 截取 HTML 报告（可选）
├── report/build_report.py  # 生成课程报告 docx
├── tests/test_algorithms.py# 算法自测（14 个用例）
├── figures/ · outputs/     # 运行产物
└── README.md
```

## 快速开始

环境：**Python 3.9+**。算法本体只用标准库；画图与报告生成额外需要 `matplotlib`、`python-docx`（可选）。

```bash
# 1) 跑全部实验 + 生成图表 + HTML 报告（约 15 秒）
python run.py --all

# 2) 生成课程报告 docx（可选带仓库链接）
python report/build_report.py

# 3) 算法自测
python -m unittest discover -s tests -v

# 4) 截取 HTML 报告截图（可选，需要 Windows + Microsoft Edge）
python tools/screenshot_html.py
```

产物：`outputs/results.json`（全部实验数据）、`outputs/report.html`（离线可视化报告）、
`report/*.docx`（课程报告）、`figures/*.png`（全部图表）。

## 数据来源与声明

数据来自课程第 5 章机器学习实验室自带的 `data.json`。网站说明这些数据是「本章生成或自编的
教学数据」：数字字形是 5×7 模板加随机扰动，影评是自编词句，房价与门店是合成数据。
本实验只把它用于课堂学习，不涉及任何真实个人信息；结论只描述这份小规模教学数据。

## 工具使用说明

本项目在 AI 编程助手辅助下完成：题目拆解、算法理解与代码初版、报告初稿由作者与助手共同推进；
所有代码在本机实际运行，报告中的数字与图都由 `python run.py --all` 现场计算并保存到
`outputs/results.json`，可逐项复核。
