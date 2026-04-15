# TDA Fraud Detection - 拓扑数据分析在欺诈检测中的应用

基于**Takens时延嵌入**（Time-Delay Embedding）和**持续同调**（Persistent Homology）的信贷交易欺诈检测系统。

---

## 一、问题背景

在金融科技领域，欺诈检测面临以下挑战：
- **团伙欺诈**：欺诈者通过复杂的交易网络形成闭环，传统统计特征难以捕捉这种结构性异常
- **数据稀疏**：欺诈样本占比极低（通常<5%），模型难以学习有效模式
- **对抗性强**：欺诈者不断进化手段，静态规则容易被绕过

**拓扑数据分析（TDA）** 通过挖掘数据的几何和拓扑结构，能够识别传统方法难以发现的隐藏模式，特别适合检测具有复杂网络结构的团伙欺诈。

---

## 二、方法简介

### 2.1 Takens时延嵌入（核心创新）

与传统滑动窗口方法不同，本项目采用**Takens嵌入定理**重构相空间：

```
原始时序: [x1, x2, x3, x4, x5, x6, ...]
                ↓ Takens嵌入 (delay=2, dim=3)
点云:     [[x1, x3, x5],
          [x2, x4, x6],
          [x3, x5, x7], ...]
```

**理论基础**：Takens定理保证时延嵌入能保留原动力系统的拓扑结构，使"形状"变得可分析。

### 2.2 系统架构

```
┌─────────────────────────────────────────────────────────────┐
│                     数据层 (Data Layer)                      │
│  ├─ IEEE-CIS Fraud Detection数据集                          │
│  ├─ 590,540笔训练交易 / 506,691笔测试交易                    │
│  └─ 包含交易信息、身份特征、时间戳                             │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│                拓扑特征提取层 (TDA Layer)                    │
│  ├─ Takens嵌入：时序信号 → 高维点云（Point Cloud）          │
│  │     • 金额序列 (delay=2, dim=4)                          │
│  │     • 时间间隔 (delay=1, dim=3)                          │
│  │     • 自适应参数（根据数据长度调整）                      │
│  ├─ 持续同调：使用 Ripser 计算 Vietoris-Rips 复形            │
│  └─ 特征向量化：                                             │
│      • H0_max_persistence（连通组件持续性）                 │
│      • H1_max_persistence（环结构持续性）→ 检测周期性       │
│      • persistence_entropy（持续性熵）→ 衡量复杂度          │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│                 对比实验层 (Benchmark)                       │
│  ├─ 基线A：纯强特征工程（时间、金额、速度、交互）            │
│  ├─ 实验B：强特征工程 + TDA拓扑特征                          │
│  └─ 评估：GroupKFold + 5-Seed Ensemble                     │
└─────────────────────────────────────────────────────────────┘
```

### 2.3 核心拓扑特征

| 特征 | 数学含义 | 欺诈检测意义 |
|------|---------|-------------|
| **H0_max_persistence** | 连通分量的最大持续性 | 用户行为的"状态"稳定性 |
| **H1_max_persistence** | 环结构的最大持续性 | 周期性消费模式强度 |
| **persistence_entropy** | 持续性分布的熵 | 行为复杂度/混沌程度 |
| **long_ratio** | 长持续性特征比例 | 行为规律性指标 |

### 2.4 实现优化

针对实际运行中的问题，进行了以下优化：

```python
# 1. 降采样（控制计算复杂度 O(n³)）
if len(user_df) > 150:
    step = len(user_df) // 100 + 1
    user_df = user_df.iloc[::step]  # 隔点采样

# 2. 缺失值处理（避免虚假突变）
cum_values = user_df['C1'].fillna(method='ffill')  # 前向填充

# 3. 自适应嵌入维度（解决边界效应）
if n < 50:
    dimensions = {amount: 3, time: 2}     # 短序列小维度
elif n < 100:
    dimensions = {amount: 3, time: 3}     # 中等序列
else:
    dimensions = {amount: 4, time: 3}     # 长序列标准维度
```

---

## 三、实验结果（真实Kaggle数据）

### 3.1 对比实验设计

| 实验 | 特征组成 | 模型 |
|------|---------|------|
| **Baseline** | 强特征工程（时间、金额、速度、设备、交互） | XGBoost (5-Seed Ensemble) |
| **TDA** | 强特征工程 + Takens嵌入拓扑特征 | XGBoost (5-Seed Ensemble) |

### 3.2 关键结果

| 指标 | 强特征工程 (Baseline) | +TDA拓扑特征 | 结论 |
|------|----------------------|-------------|------|
| **Private LB** | **0.887** | ~0.887 | 相当 |
| **Public LB** | **0.90** | ~0.90 | 相当 |
| **CV AUC** | ~0.976 | ~0.976 | 相当 |

### 3.3 结果分析

**核心发现：**

1. **TDA ≈ 强特征工程**：正确实现的TDA（Takens嵌入）与精心设计的传统特征工程效果相当
2. **计算成本高**：TDA的O(n³)复杂度远高于传统特征，训练时间增加3-4倍
3. **信号重叠**：拓扑特征捕捉的周期性、复杂度信息，传统统计特征（std/skew/kurtosis）也能部分捕获

**错误TDA的教训：**

| 实现方式 | Private | 问题 |
|---------|---------|------|
| 滑动窗口直接拼接 | 0.879 | ❌ 过拟合，没有动力结构 |
| Takens时延嵌入 | 0.887 | ✅ 正确重构相空间 |

---

## 四、关键结论

### 4.1 TDA的价值边界

✅ **TDA有效场景：**
- 具有明显周期性的数据（心电图、股价走势）
- 需要捕捉"形状"的任务（分子结构、图像轮廓）
- 高维数据降维后的拓扑分析

❌ **TDA价值有限场景：**
- 欺诈检测这类**无明显周期性**的任务
- 已有丰富统计特征的数据集
- 对实时性要求高的应用（计算成本高）

### 4.2 工程启示

> **"复杂的TDA ≈ 精心设计的传统特征工程"**

在IEEE-CIS Fraud Detection比赛中：
- 强特征工程（时间编码、速度特征、交互项）已经达到较高水平
- TDA提供的额外信息边际效益递减
- **投入产出比**：传统特征工程 > TDA

---

## 五、项目文件说明

```
TDA/
├── kaggle_submission_tda_correct.py    # 正确TDA实现（Takens嵌入）
├── kaggle_submission_no_tda.py         # 纯强特征工程（对比基准）
├── kaggle_submission_tda_v2.py         # 早期错误实现（滑动窗口）
├── kaggle_submission_tda_v3.py         # 中间版本
├── tda_fraud_detection.py              # 原始模拟数据实验
├── README.md                           # 项目说明文档
└── experiment_results.csv              # 实验结果记录
```

### 运行方式

```bash
# 1. 纯强特征工程（推荐，速度快）
python kaggle_submission_no_tda.py

# 2. Takens嵌入TDA（对比实验，速度慢3-4倍）
python kaggle_submission_tda_correct.py
```

**依赖环境：**
```bash
pip install numpy pandas scikit-learn xgboost scipy
pip install ripser  # TDA库（仅TDA版本需要）
```

---

## 六、参考

- [Takens定理](https://en.wikipedia.org/wiki/Takens%27s_theorem) - 时延嵌入理论基础
- [Ripser](https://github.com/scikit-tda/ripser.py) - 快速持续同调计算库
- [IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection) - Kaggle比赛
- [Kaggle 0.96解决方案](https://www.kaggle.com/competitions/ieee-fraud-detection/discussion/111308) - 冠军方案分析
