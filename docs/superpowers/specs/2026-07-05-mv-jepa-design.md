# Multi-View Consistency JEPA 设计文档

**项目**：胸部CT世界模型 scaling law 突破
**日期**：2026-07-05
**版本**：v1.0

---

## 1. 概述

### 1.1 目标

在胸部CT自监督预训练中引入多视图一致性约束，实现**域不变表征学习**，突破传统scaling law：

1. **泛化突破（核心）**：跨设备/跨中心泛化能力显著超越传统方法
2. **表征质量突破**：表征空间更丰富，支持零样本/少样本下游任务

### 1.2 核心创新

- **Multi-View Consistency Loss**：对同一CT生成多个"域变视图"，强制latent space对这些视图保持一致
- **与现有架构兼容**：在V-JEPA基础上扩展，保留病灶感知掩码和Grounded-JEPA
- **无需域标签**：从数据自动学习域变因素

### 1.3 约束条件

- **数据**：约60k例胸部CT（Tier-1），目标扩展至90k（Tier-2）
- **计算**：4×RTX4090，训练时间2-4周
- **现有基础**：ViT-B V-JEPA已跑通（300 epoch, loss 0.196）

---

## 2. 架构设计

### 2.1 整体架构

```
输入 CT Volume (D, H, W)
    │
    ├─────────────────────────────────────────┐
    │                                         │
    ▼                                         ▼
View Generator 1                    View Generator 2
(原始)                             (窗宽窗位变化)
    │                                         │
    ▼                                         ▼
  z₁ = Encoder(x₁)                      z₂ = Encoder(x₂)
    │                                         │
    ├─────────────────┬───────────────────────┤
    │                 │                       │
    ▼                 ▼                       ▼
 Predictor    Grounding Head          Consistency Head
(z₁ → z₁_mask) (z ↔ Text Embed)    L_cons(z₁, z₂)
    │                 │
    ▼                 ▼
L_JEPA(z₁, z₁_mask)   L_grounding(z, text)
```

### 2.2 组件说明

#### 2.2.1 Multi-View Generator

**功能**：对原始CT生成多个"域变视图"，模拟不同设备/协议/噪声条件

**视图类型**：

| 视图ID | 变换类型 | 参数 | 对应域变因素 |
|--------|---------|------|-------------|
| V0 | Identity | - | 原始 |
| V1 | 窗宽窗位变化 | WW: ±100, WL: ±50 | 显示协议 |
| V2 | 高斯噪声 | σ∈[0.005, 0.02] | 设备噪声 |
| V3 | 伪影模拟 | 条纹/环形伪影 | 设备伪影 |
| V4 | 强度归一化 | 不同归一化范围 | 协议差异 |

**实现方式**：
- 训练时随机选择2-3个视图
- inference时仅使用V0（原始）

#### 2.2.2 Encoder (ViT)

**基础架构**：基于现有V-JEPA的ViT

**关键参数**：
- Patch size: 16×16×4 (D×H×W)
- Embedding dim: 768 (ViT-B) / 384 (ViT-S, 用于baseline)
- Depth: 12 layers
- Heads: 12

**与现有代码的关系**：
- 复用 `ggo_inf/models/ViT.py` 作为基础
- 支持模型规模切换（S/B/L）

#### 2.2.3 Predictor

**功能**：在latent space预测被mask掉的表征

**与现有代码的关系**：
- 保持V-JEPA的predictor架构
- 输入：被mask的表征
- 输出：预测的表征
- Loss: L1 loss (已有)

#### 2.2.4 Consistency Head

**功能**：约束不同视图的表征对齐

**实现选项**：

**选项A：Contrastive Loss**
```python
L_cons = -log(exp(sim(z_i, z_j)/τ) / Σ_k exp(sim(z_i, z_k)/τ))
```

**选项B：MSE Consistency**
```python
L_cons = ||z_i - z_j||²
```

**选项C：BYOL风格 Momentum Encoder**
```python
z_j_online = f_θ(EMA(x_j))
z_i_target = g_θ(EMA(x_i))
L_cons = 2 - 2 * (z_i_target · z_j_online) / (||z_i_target|| * ||z_j_online||)
```

**推荐**：选项B（MSE Consistency）+ EMA

**理由**：
- 简单稳定
- EMA提供平滑的target，避免模式崩塌
- 训练效率高

#### 2.2.5 Grounding Head

**功能**：影像表征对齐到报告/语义嵌入（保留原有设计）

**与现有代码的关系**：
- 保持Grounded-JEPA的设计
- 输入：表征 z
- 输出：语义嵌入
- Loss: 语义对齐loss

### 2.3 数据流

```
DataLoader → Multi-View Generator → Encoder → [Predictor | Consistency | Grounding]
                                            │
                                            ▼
                                    Loss Computation
                                    L = L_JEPA + L_cons + L_ground
```

---

## 3. 训练设计

### 3.1 损失函数

总损失函数：
```python
L_total = α * L_JEPA + β * L_consistency + γ * L_grounding
```

**超参数**：
- `α = 1.0` (JEPA loss权重)
- `β = 0.1` (consistency loss权重，可调)
- `γ = 0.05` (grounding loss权重，可调)

### 3.2 训练策略

#### 3.2.1 预训练阶段

**数据**：60k例 CT (Tier-1)

**配置**：
- 模型：ViT-B (baseline: ViT-S)
- Batch size: 32 (per GPU) → 128 total
- Epochs: 300
- Optimizer: AdamW
- LR: 3e-4 (cosine decay)
- Warmup: 10 epochs

**Mask策略**：
- 病灶感知掩码（保留原有设计）
- Mask ratio: 50-75%

#### 3.2.2 下游微调阶段

**任务**：结节检测、良恶性分类

**微调策略**：
- Frozen encoder + train head → Full fine-tuning
- LR: 1e-5 (比预训练低)
- Epochs: 50

### 3.3 Baseline设计

| 组别 | 模型 | 数据 | 视图 | 目的 |
|------|------|------|------|------|
| B1 | ViT-S | 30k | 无 | 传统方法小数据 |
| B2 | ViT-B | 30k | 无 | 传统方法小数据 |
| B3 | ViT-B | 60k | 无 | 传统方法大数据 |
| **O1** | ViT-S | 30k | Multi-View | 方法A（模型规模） |
| **O2** | ViT-B | 30k | Multi-View | 方法B（数据量） |
| **O3** | ViT-B | 60k | Multi-View | 完整方法 |

**评估维度**：
1. 模型规模：O1 vs B2 (ViT-S + MV vs ViT-B)
2. 数据量：O2 vs B3 (30k vs 60k)
3. 训练效率：O1 vs B1 (相同配置，MV加速)
4. 跨域性能：所有组在未见设备上的测试

---

## 4. 实现细节

### 4.1 目录结构

```
DeepGGO/
├── mv_jepa/                    # 新建 - Multi-View JEPA模块
│   ├── models/
│   │   ├── __init__.py
│   │   ├── encoder.py          # ViT encoder (复用ggo_inf/models/ViT.py并扩展)
│   │   ├── predictor.py        # JEPA predictor (复用ggo_inf/models/ViT.py的逻辑)
│   │   ├── consistency_head.py # Consistency Head (新建)
│   │   └── multi_view.py       # View Generator (新建)
│   ├── data/
│   │   ├── __init__.py
│   │   ├── ct_dataset.py       # CT Dataset (基于ggo_inf/DataIter.py扩展)
│   │   └── view_transforms.py  # 多视图变换 (新建)
│   ├── losses/
│   │   ├── __init__.py
│   │   ├── jepa_loss.py        # JEPA loss (复用现有逻辑)
│   │   └── consistency_loss.py # Consistency loss (新建)
│   ├── train.py                # 训练脚本 (新建，参考ggo_inf/Test_Class.py)
│   ├── eval.py                 # 评估脚本 (新建)
│   ├── utils.py                # 工具函数 (新建)
│   └── configs/                # 配置文件
│       ├── mv_jepa_vitb.yaml   # ViT-B配置
│       ├── mv_jepa_vits.yaml   # ViT-S配置
│       └── baseline_vanilla.yaml # Vanilla V-JEPA配置
├── ggo_inf/                    # 现有代码 - 参考基础
│   ├── models/ViT.py           # 复用ViT实现
│   ├── DataIter.py             # 参考数据加载
│   ├── layers.py               # 复用层定义
│   ├── opts.py                 # 参考参数定义
│   └── ...
└── data/                       # 数据目录
    ├── tier1/                  # Tier-1数据 (60k)
    └── tier2/                  # Tier-2数据 (规划中)
```

### 4.2 关键文件

| 文件 | 功能 | 依赖 |
|------|------|------|
| `mv_jepa/models/encoder.py` | ViT Encoder | `torch`, `torch.nn` |
| `mv_jepa/models/consistency.py` | Consistency Head | `torch` |
| `mv_jepa/data/transforms.py` | 多视图变换 | `torchvision`, `numpy` |
| `mv_jepa/train.py` | 训练主循环 | PyTorch, NVIDIA apex |
| `mv_jepa/config.py` | 配置管理 | `dataclasses`, `yaml` |

---

## 5. 评估与验证

### 5.1 评估指标

#### 5.1.1 预训练阶段

| 指标 | 说明 |
|------|------|
| Loss收敛曲线 | L_JEPA, L_cons, L_grounding |
| 表征塌缩检测 | latent space分布统计 |
| 设备间相似度 | 不同设备CT的表征相似度 |

#### 5.1.2 下游任务

| 任务 | 指标 |
|------|------|
| 结节检测 | Sensitivity, F1, FROC |
| 良恶性分类 | AUC, Accuracy, Sensitivity, Specificity |

#### 5.1.3 泛化能力

| 维度 | 评估方式 |
|------|---------|
| 跨设备泛化 | 在未见设备上测试 |
| 跨中心泛化 | Leave-one-center-out |
| OOD检测 | OOD score, AUROC |

### 5.2 验证流程

```
1. 单视图验证 (V0 only)
   └─ 确保基础V-JEPA复现

2. 双视图验证 (V0 + V1)
   └─ 确保consistency loss有效

3. 多视图验证 (V0-V4)
   └─ 完整pipeline

4. Baseline对比
   └─ 6个组别训练+评估

5. 泛化测试
   └─ 跨设备/跨中心评估
```

---

## 6. 错误处理与容错

### 6.1 训练稳定性

| 问题 | 解决方案 |
|------|---------|
| Consistency loss过大 | 调节β权重，使用EMA平滑 |
| 表征塌缩 | 添加stop gradient, 调整τ |
| 视图变换失败 | 回退到identity，记录日志 |
| OOM | 减小batch size, gradient checkpointing |

### 6.2 数据处理

| 问题 | 解决方案 |
|------|---------|
| 数据损坏 | 跳过，记录日志 |
| DICOM读取失败 | 重试3次，失败则跳过 |
| 标注缺失 | 跳过（预训练阶段不需要标注） |

### 6.3 日志与监控

| 项目 | 记录内容 |
|------|---------|
| Training log | Loss, LR, epoch, time |
| Model checkpoint | 每10epoch保存 |
| Evaluation log | 各指标详细结果 |
| Error log | 异常、跳过的数据 |

---

## 7. 工程实现

### 7.1 依赖项

```python
# 核心依赖
torch >= 2.0.0
torchvision >= 0.15.0
numpy >= 1.24.0
nibabel >= 5.0.0  # 医学影像IO

# 训练加速
nvidia-apex  # 混合精度训练
torch-ema     # EMA权重管理

# 配置与日志
pyyaml >= 6.0
tensorboard >= 2.12.0
wandb >= 0.15.0  # 可选

# 评估
scikit-learn >= 1.3.0
scikit-image >= 0.21.0
```

### 7.2 环境配置

```bash
# GPU要求
- 4×RTX4090 (24GB VRAM each)
- CUDA 11.8+
- cuDNN 8.6+

# 磁盘要求
- 数据存储: ~2TB (原始CT + 缓存)
- Checkpoint: ~100GB
- 日志: ~50GB

# 内存要求
- 64GB+ (data loading)
```

### 7.3 训练脚本示例

```bash
# 单节点多卡
python mv_jepa/train.py \
    --config configs/mv_jepa_vitb.yaml \
    --data_dir /path/to/data \
    --output_dir /path/to/output \
    --gpus 0,1,2,3 \
    --distributed \
    --mixed_precision
```

---

## 8. 时间规划（2-4周）

| 周次 | 任务 | 交付物 |
|------|------|--------|
| Week 1 | 架构实现 + 单视图验证 | Encoder, Predictor, 单视图训练 |
| Week 2 | Consistency + 多视图 + Baseline B1-B3 | Consistency模块, 3个baseline |
| Week 3 | 方法O1-O3训练 + 初步评估 | 3个方法组，初步结果 |
| Week 4 | 泛化测试 + 结果整理 | 完整评估，报告/论文材料 |

---

## 9. 风险与应对

| 风险 | 概率 | 影响 | 应对 |
|------|------|------|------|
| Consistency loss无效 | 中 | 高 | 尝试不同loss（contrastive/BYOL） |
| 训练不稳定 | 中 | 中 | 降低β权重，EMA增强 |
| 泛化提升不明显 | 低 | 高 | 调整视图设计，增加域变因素 |
| 计算资源不足 | 低 | 中 | 减小batch size，延长训练 |
| 数据质量问题 | 中 | 中 | 数据清洗pipeline |

---

## 10. 待确认项

- [ ] Tier-2数据集（NLST, STOIC, COPDGene）的获取进度
- [ ] 设备元数据（用于验证域不变性）
- [ ] 具体的下游任务和评估数据集
- [ ] 是否使用wandb/tensorboard进行监控
- [ ] 预期发表的目标会议/期刊

---

*设计文档 v1.0 | 2026-07-05*