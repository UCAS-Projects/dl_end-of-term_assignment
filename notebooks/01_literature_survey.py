"""
文献调研：知识蒸馏（Knowledge Distillation）方法综述
生成文献对比表格和可视化
"""

# %% [markdown]
# # 知识蒸馏（Knowledge Distillation）文献调研
#
# ## 1. 引言
# 知识蒸馏是一种模型压缩技术，旨在将大型"教师"模型的知识迁移到小型"学生"模型中。
# 自 Hinton et al. (2015) 提出以来，该领域已发展出多种方法。
#
# ## 2. 核心方法分类

import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

# %% [markdown]
# ## 3. 文献汇总表
#
# 以下是知识蒸馏领域主要论文的系统对比：

papers = [
    {
        "paper": "Hinton et al. (2015)\nDistilling the Knowledge\nin a Neural Network",
        "method": "Logit-based KD",
        "key_idea": "使用 KL 散度匹配教师和学生的软化输出概率分布",
        "cifar100_gain": "+1.3% ~ +2.5%",
        "strengths": "简单、通用、无需中间层匹配",
        "limitations": "忽略中间特征表示；Teacher-Student 容量差距过大时效果差",
        "year": 2015,
    },
    {
        "paper": "Romero et al. (2015)\nFitNets: Hints for Thin\nDeep Nets",
        "method": "Hint-based (FitNets)",
        "key_idea": "匹配中间层特征图，分两阶段：先训练 Hint 层，再进行 logit 蒸馏",
        "cifar100_gain": "+2.0% ~ +3.5%",
        "strengths": "利用中间层监督信号，适合深度网络",
        "limitations": "需要手动选择 Hint 层；调节器设计敏感",
        "year": 2015,
    },
    {
        "paper": "Zagoruyko & Komodakis\n(2017)\nPaying More Attention\nto Attention",
        "method": "Attention Transfer (AT)",
        "key_idea": "匹配教师和学生的空间注意力图 (sum of squared activations)",
        "cifar100_gain": "+2.0% ~ +3.0%",
        "strengths": "与 logit KD 互补，组合效果更好",
        "limitations": "注意力图定义是启发式的；对深层语义匹配不够精确",
        "year": 2017,
    },
    {
        "paper": "Tian et al. (2020)\nContrastive Representation\nDistillation (CRD)",
        "method": "Contrastive Learning",
        "key_idea": "使用对比学习最大化教师-学生表示的互信息",
        "cifar100_gain": "+3.0% ~ +5.5%",
        "strengths": "SOTA 效果；适合大容量差距场景",
        "limitations": "计算开销大；需要大 batch size 和负样本采样",
        "year": 2020,
    },
    {
        "paper": "Chen et al. (2021)\nReviewKD: Distilling\nKnowledge via Review",
        "method": "Review Mechanism",
        "key_idea": "多层次特征回顾：用更深层的特征指导浅层的学习",
        "cifar100_gain": "+3.5% ~ +5.0%",
        "strengths": "CIFAR/ImageNet SOTA；层次化特征利用",
        "limitations": "FLOPs 和内存开销大；结构较复杂",
        "year": 2021,
    },
    {
        "paper": "Cho & Hariharan (2019)\nOn the Efficacy of\nKnowledge Distillation",
        "method": "Analysis (实证分析)",
        "key_idea": "系统分析 KD 在什么条件下有效/失效；发现容量差距是关键因素",
        "cifar100_gain": "N/A (分析论文)",
        "strengths": "揭示 KD 失效的关键原因：Teacher 过强时 Student 无法模仿",
        "limitations": "只分析了问题，未提出系统性解决方案",
        "year": 2019,
    },
    {
        "paper": "Stanton et al. (2021)\nDoes Knowledge Distillation\nReally Work?",
        "method": "Analysis (实证分析)",
        "key_idea": "KD 的效果主要来自标签平滑正则化，而非暗知识迁移",
        "cifar100_gain": "N/A (分析论文)",
        "strengths": "提供了对 KD 机制的新理解：正则化 vs 知识迁移",
        "limitations": "实验设置可能低估了暗知识的作用",
        "year": 2021,
    },
]

# %% [markdown]
# ## 4. 代表性结果对比 (CIFAR-100)
#
# 以 WRN-40-2 → WRN-16-2 为基准：

benchmark = {
    "Teacher (WRN-40-2)": 75.8,
    "Student Only (WRN-16-2)": 73.2,
    "KD (Hinton 2015)": 74.9,
    "FitNets (Romero 2015)": 75.1,
    "AT (Zagoruyko 2017)": 75.2,
    "CRD (Tian 2020)": 75.6,
    "ReviewKD (Chen 2021)": 76.0,
}

# %% Plot comparison
fig, ax = plt.subplots(figsize=(10, 5))
names = list(benchmark.keys())
accs = list(benchmark.values())
colors = ["#2ecc71", "#3498db", "#e74c3c", "#e67e22", "#9b59b6", "#1abc9c", "#f39c12"]
bars = ax.barh(names, accs, color=colors)

# Annotate
for bar, acc in zip(bars, accs):
    ax.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height() / 2, f"{acc:.1f}%", va="center")

ax.set_xlabel("Top-1 Accuracy (%)")
ax.set_title("CIFAR-100 上各知识蒸馏方法性能对比\n(Teacher: WRN-40-2, Student: WRN-16-2)")
ax.set_xlim(70, 78)
ax.axvline(benchmark["Student Only (WRN-16-2)"], color="gray", linestyle="--", alpha=0.5, label="Student Baseline")
ax.legend(loc="lower right")
plt.tight_layout()
Path("results/figures/literature").mkdir(parents=True, exist_ok=True)
plt.savefig("results/figures/literature/benchmark_comparison.png", dpi=150, bbox_inches="tight")
plt.close()
print("文献对比图已保存")

# %% [markdown]
# ## 5. 适用性与不适用性分析
#
# ### 5.1 KD 适用的场景
# - **同架构蒸馏 (Same-family)**: WRN-40-2 → WRN-16-2，ResNet-50 → ResNet-18
#   - Student 可以利用教师学到的特征表示层次
# - **教师准确率适中高于学生**: 差距在 2-5% 内，KD 效果最佳
# - **数据量有限时**: KD 提供额外的正则化，减少过拟合
# - **模型部署需压缩**: 将大模型部署到移动端/边缘设备时
#
# ### 5.2 KD 不适用的场景
# - **教师-学生容量差距过大**: Cho & Hariharan (2019) 发现当教师远强于学生时，
#   KD 可能不如学生独立训练
# - **跨架构差异过大**: CNN → MLP 或 Transformer → 小型 CNN 时，特征空间不匹配
# - **教师本身质量差**: 如果教师准确率不高，蒸馏可能传递错误知识
# - **温度参数选择不当**: 过高 (信息噪声) 或过低 (丢失暗知识) 都会降低效果
#
# ### 5.3 针对不适用场景的新思路
# 1. **自适应温度调度**: 训练早期用高 T 探索类间关系，后期用低 T 聚焦细粒度判别
# 2. **渐进式蒸馏**: 先用中等大小模型作中介，分步蒸馏
# 3. **多教师蒸馏**: 融合多个教师的互补知识
# 4. **特征空间对齐**: 在蒸馏前通过投影层对齐特征空间

# Print paper table
print("\n" + "="*80)
print("文献对比表")
print("="*80)
for p in papers:
    print(f"\n【{p['method']}】{p['paper'].split(chr(10))[0]}")
    print(f"  核心思想: {p['key_idea']}")
    print(f"  CIFAR-100提升: {p['cifar100_gain']}")
    print(f"  适用场景: {p['strengths']}")
    print(f"  不适用场景: {p['limitations']}")
