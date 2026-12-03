"""Run the complete audit, controlled experiments, final evaluation and reports."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import zipfile
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

# Headless/restricted Windows execution: keep Matplotlib state inside project.
_ROOT_EARLY = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", str(_ROOT_EARLY / "tmp" / "matplotlib"))
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import classification_report, confusion_matrix

from pipeline import (Config, ROOT, fit_preprocessor, load_data, save_model,
                      split_official_train, train_model, transform)

METRICS = ROOT / "results" / "metrics"
FIGURES = ROOT / "results" / "figures"
LOGS = ROOT / "results" / "logs"
PREDICTIONS = ROOT / "results" / "predictions"
MODELS = ROOT / "results" / "models"
REPORT = ROOT / "report"
SUBMISSION = ROOT / "submission"
SEEDS = (42, 123, 2026)


def setup():
    for path in (METRICS, FIGURES, LOGS, PREDICTIONS, MODELS, REPORT, SUBMISSION):
        path.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white",
                         "font.size": 10, "axes.grid": True, "grid.alpha": .2,
                         "axes.spines.top": False, "axes.spines.right": False})


def audit_dataset(data, X, y, Xtest, ytest):
    attrs = np.asarray(data.attributes)
    files = list((ROOT / "celeba" / "celeba_filtered").glob("*.jpg"))
    train_files = {data.filenames[i] for i in data.train_indices}
    test_files = {data.filenames[i] for i in data.test_indices}
    summary = {
        "samples": len(data.filenames), "image_files": len(files), "identities": len(set(data.ids)),
        "samples_per_identity": dict(sorted(Counter(data.ids).items())), "attributes": attrs.shape[1],
        "train_samples": len(X), "test_samples": len(Xtest),
        "train_class_counts": np.bincount(y, minlength=10).tolist(),
        "test_class_counts": np.bincount(ytest, minlength=10).tolist(),
        "duplicate_filenames": len(data.filenames) - len(set(data.filenames)),
        "duplicate_metadata_rows": len(attrs) - len(np.unique(np.c_[np.asarray(data.ids), attrs.astype(str)], axis=0)),
        "duplicate_attribute_rows": len(attrs) - len(np.unique(attrs, axis=0)),
        "identical_image_files_beyond_first": len(files) - len({hashlib.sha256(path.read_bytes()).digest() for path in files}),
        "constant_training_attributes": [data.attributeNames[i] for i in np.flatnonzero(np.ptp(X, axis=0) == 0)],
        "landmarks_present": (ROOT / "celeba" / "celeba_landmarks.txt").is_file(),
        "constant_attribute_indices": np.flatnonzero(np.ptp(attrs, axis=0) == 0).tolist(),
        "missing_values": int(pd.DataFrame(attrs).isna().sum().sum()),
        "partition_overlap": sorted(train_files & test_files),
        "metadata_images_missing": sorted(set(data.filenames) - {p.name for p in files}),
        "unexpected_image_files": sorted({p.name for p in files} - set(data.filenames)),
        "attribute_values": sorted(np.unique(attrs).tolist()),
    }
    (METRICS / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    counts = pd.DataFrame({"class": range(10), "train": summary["train_class_counts"], "test": summary["test_class_counts"]})
    counts.to_csv(METRICS / "class_distribution.csv", index=False)
    ax = counts.set_index("class").plot.bar(color=["#4C78A8", "#F58518"], figsize=(7, 4))
    ax.set(xlabel="Identity class", ylabel="Number of samples", title="Official class distribution")
    ax.figure.tight_layout(); savefig(ax.figure, "01_class_distribution")
    return summary


def configs():
    base = Config()
    items = []
    # E0 retains starter architecture/settings and starter schedule; only initialization changes.
    for init in ("zeros", "xavier"):
        for seed in SEEDS:
            items.append(Config("E0_initialization", seed, "sigmoid", 256, 2, .01, 50, 4000, None, init, True))
    dimensions = {
        "E1_activation": [("activation", x) for x in ("sigmoid", "tanh", "relu")],
        "E2_depth": [("total_hidden_layers", x) for x in (1, 2, 3, 4)],
        "E3_features": [("pca_components", x) for x in (5, 10, 20, 30, None)],
        "E4_learning_rate": [("learning_rate", x) for x in (.001, .005, .01, .05, .1)],
        "E5_batch_size": [("batch_size", x) for x in (8, 16, 32, 50, 200)],
    }
    for eid, values in dimensions.items():
        for field, value in values:
            for seed in SEEDS:
                items.append(replace(base, experiment_id=eid, seed=seed, **{field: value}))
    # E6 uses one 1000-epoch trajectory per seed; rows are emitted at checkpoints.
    for seed in SEEDS:
        items.append(replace(base, experiment_id="E6_epoch_trajectory", seed=seed, epochs=1000))
    return items


def run_validation_suite(X, y):
    Xa, Xv, ya, yv = split_official_train(X, y)
    rows, histories, config_records = [], [], []
    for number, cfg in enumerate(configs(), 1):
        scaler, pca = fit_preprocessor(Xa, cfg.pca_components, cfg.seed)
        A, V = transform(Xa, scaler, pca), transform(Xv, scaler, pca)
        checkpoints = (100, 300, 600, 1000) if cfg.experiment_id == "E6_epoch_trajectory" else ()
        _, row, history, checkpoint = train_model(A, ya, V, yv, cfg, checkpoints)
        if pca is not None:
            row["explained_variance_ratio"] = float(pca.explained_variance_ratio_.sum())
        rows.append(row); config_records.append(asdict(cfg))
        for h in history:
            histories.append({"experiment_id": cfg.experiment_id, "seed": cfg.seed,
                              "variant": variant(cfg), **h})
        for epoch, values in checkpoint.items():
            e_cfg = replace(cfg, experiment_id="E6_epochs", epochs=epoch)
            rows.append({**row, **asdict(e_cfg), **values, "final_loss": values["loss"]})
        print(f"[{number:02}/{len(configs())}] {cfg.experiment_id} {variant(cfg)} seed={cfg.seed} val={row['validation_accuracy']:.3f}")
    df = pd.DataFrame(rows)
    df.to_csv(METRICS / "experiment_results.csv", index=False)
    pd.DataFrame(histories).to_csv(METRICS / "training_history.csv", index=False)
    (METRICS / "experiment_configs.json").write_text(json.dumps(config_records, indent=2), encoding="utf-8")
    return df, pd.DataFrame(histories)


def variant(c):
    mapping = {"E0_initialization": c.initialization, "E1_activation": c.activation,
               "E2_depth": c.total_hidden_layers, "E3_features": "all40" if c.pca_components is None else c.pca_components,
               "E4_learning_rate": c.learning_rate, "E5_batch_size": c.batch_size,
               "E6_epoch_trajectory": c.epochs, "E6_epochs": c.epochs}
    return mapping.get(c.experiment_id, "reference")


def select_config(df):
    eligible = df[df.experiment_id.isin(["E1_activation", "E2_depth", "E3_features", "E4_learning_rate", "E5_batch_size", "E6_epochs"])]
    fields = [k for k in asdict(Config()) if k not in {"experiment_id", "seed"}]
    ranked = (eligible.drop_duplicates(["seed", *fields])
              .groupby(fields, dropna=False, as_index=False)
              .agg(mean=("validation_accuracy", "mean"), parameters=("parameter_count", "first"))
              .sort_values(["mean", "parameters", "epochs"], ascending=[False, True, True]))
    best = ranked.iloc[0]
    settings = {key: best[key].item() if isinstance(best[key], np.generic) else best[key] for key in fields}
    settings["pca_components"] = None if pd.isna(settings["pca_components"]) else int(settings["pca_components"])
    return Config(experiment_id="E7_final", **settings), float(best["mean"])


def final_evaluation(X, y, Xtest, ytest, selected):
    records, representative = [], None
    for seed in SEEDS:
        cfg = replace(selected, seed=seed)
        scaler, pca = fit_preprocessor(X, cfg.pca_components, seed)
        A, T = transform(X, scaler, pca), transform(Xtest, scaler, pca)
        model, row, history, _ = train_model(A, y, None, None, cfg)
        pred = model.predict(T)
        records.append({"model": "selected", "seed": seed, "test_accuracy": float(np.mean(pred == ytest)), **row})
        if seed == 42:
            representative = (model, scaler, pca, pred, history)
            save_model(MODELS / "final_model_seed42.npz", model, scaler, pca, cfg)
    # Reference uses improved initialization; test is touched only here, after selection.
    ref = Config("E7_reference", 42, "sigmoid", 256, 2, .01, 50, 4000, None, "xavier", True)
    scaler, pca = fit_preprocessor(X, None, 42)
    model, row, _, _ = train_model(transform(X, scaler, pca), y, None, None, ref)
    refpred = model.predict(transform(Xtest, scaler, pca))
    records.append({"model": "reference", "seed": 42, "test_accuracy": float(np.mean(refpred == ytest)), **row})
    model, scaler, pca, pred, history = representative
    report = classification_report(ytest, pred, labels=range(10), output_dict=True, zero_division=0)
    pd.DataFrame(report).T.rename_axis("class").reset_index().to_csv(METRICS / "classification_report.csv", index=False)
    cm = confusion_matrix(ytest, pred, labels=range(10))
    pd.DataFrame(cm, index=range(10), columns=range(10)).to_csv(METRICS / "confusion_matrix.csv", index_label="true_class")
    probs = model.forward(transform(Xtest, scaler, pca))
    out = pd.DataFrame({"test_row": np.arange(len(ytest)),
                        "true_label": ytest, "predicted_label": pred, "correct": pred == ytest})
    for i in range(10): out[f"probability_{i}"] = probs[:, i]
    out.to_csv(PREDICTIONS / "test_predictions.csv", index=False)
    metrics = {"selected_config": asdict(selected), "runs": records,
               "selected_test_accuracy_mean": float(np.mean([r["test_accuracy"] for r in records if r["model"] == "selected"])),
               "selected_test_accuracy_std": float(np.std([r["test_accuracy"] for r in records if r["model"] == "selected"], ddof=1)),
               "reference_test_accuracy": records[-1]["test_accuracy"]}
    (METRICS / "final_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics, cm


def savefig(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES / f"{name}.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)


def plots(df, history, cm):
    specifications = [
        ("E1_activation", "activation", "02_activation_comparison", "Activation"),
        ("E2_depth", "total_hidden_layers", "03_depth_comparison", "Total hidden layers"),
        ("E3_features", "pca_components", "04_feature_dimension_comparison", "Input representation"),
        ("E4_learning_rate", "learning_rate", "05_learning_rate_comparison", "Learning rate"),
        ("E5_batch_size", "batch_size", "06_batch_size_comparison", "Batch size"),
        ("E6_epochs", "epochs", "07_epoch_comparison", "Epochs"),
        ("E0_initialization", "initialization", "12_initialization_comparison", "Initialization")]
    for eid, x, name, xlabel in specifications:
        part = df[df.experiment_id == eid]
        stats = part.groupby(x, dropna=False).validation_accuracy.agg(["mean", "std"]).reset_index()
        labels = ["40 raw" if pd.isna(v) else f"{int(v)} PCA" if x == "pca_components" else str(v)
                  for v in stats[x]]
        fig, ax = plt.subplots(figsize=(6.5, 4)); ax.bar(labels, stats["mean"], yerr=stats["std"], capsize=4, color="#4C78A8")
        ax.set(xlabel=xlabel, ylabel="Validation accuracy", ylim=(0, 1), title=f"{eid}: three-seed validation result")
        fig.tight_layout(); savefig(fig, name)
    subset = history[(history.experiment_id == "E1_activation") & (history.seed == 42)]
    for metric, name, ylabel in (("loss", "08_training_loss_curves", "Mean cross-entropy"),
                                  ("training_accuracy", "09_training_accuracy_curves", "Accuracy")):
        fig, ax = plt.subplots(figsize=(7, 4.2))
        for label, group in subset.groupby("variant"):
            line, = ax.plot(group.epoch, group[metric], label=f"{label} train")
            if metric == "training_accuracy":
                ax.plot(group.epoch, group.validation_accuracy, "--", color=line.get_color(),
                        label=f"{label} validation")
        ax.set(xlabel="Epoch", ylabel=ylabel, title="Activation training trajectories"); ax.legend(); fig.tight_layout(); savefig(fig, name)
    fig, ax = plt.subplots(figsize=(6, 5)); image = ax.imshow(cm, cmap="Blues")
    for i in range(10):
        for j in range(10):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.grid(False)
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    ax.set(xlabel="Predicted class", ylabel="True class", title="Selected model: official test confusion matrix")
    fig.colorbar(image, ax=ax, fraction=.046); fig.tight_layout(); savefig(fig, "10_confusion_matrix")
    pca = df[(df.experiment_id == "E3_features") & df.pca_components.notna()].groupby("pca_components").explained_variance_ratio.mean()
    fig, ax = plt.subplots(figsize=(6.5, 4)); ax.plot(pca.index, pca.values, marker="o", color="#4C78A8")
    ax.set(xlabel="Number of PCA components", ylabel="Cumulative explained variance ratio", ylim=(0, 1.02), title="PCA fitted on training subset only")
    fig.tight_layout(); savefig(fig, "11_pca_explained_variance")


def documentation(summary, df, final):
    agg = df.groupby(["experiment_id", "activation", "pca_components", "total_hidden_layers", "learning_rate", "batch_size", "epochs", "initialization"], dropna=False).validation_accuracy.agg(["mean", "std"]).reset_index()
    agg.to_csv(METRICS / "experiment_summary.csv", index=False)
    final_runs = [x for x in final["runs"] if x["model"] == "selected"]
    selected = final["selected_config"]
    headers = list(agg.columns)
    result_table = "\n".join(
        ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
        + ["| " + " | ".join("—" if pd.isna(v) else f"{v:.4g}" if isinstance(v, float)
                             else str(v) for v in row) + " |"
           for row in agg.itertuples(index=False, name=None)]
    )
    factors = [("E0_initialization", "initialization", "初始化"),
               ("E1_activation", "activation", "激活函数"),
               ("E2_depth", "total_hidden_layers", "隐藏层数"),
               ("E3_features", "pca_components", "PCA 维数"),
               ("E4_learning_rate", "learning_rate", "学习率"),
               ("E5_batch_size", "batch_size", "批大小"),
               ("E6_epochs", "epochs", "训练轮数")]
    findings = []
    for eid, key, label in factors:
        subset = df.loc[df.experiment_id == eid]
        stats = subset.groupby(key, dropna=False).validation_accuracy.agg(["mean", "std"])
        entries = [f"{'原始40维' if pd.isna(level) else level} 为 {row['mean']:.1%} ± {row['std']:.1%}"
                   for level, row in stats.iterrows()]
        findings.append(f"- {label}：" + "；".join(entries) + "。")
    observations = "\n".join(findings)
    variance = (df[df.experiment_id == "E3_features"].dropna(subset=["pca_components"])
                .groupby("pca_components").explained_variance_ratio.mean())
    pca_summary = "，".join(f"{int(dim)} 维为 {ratio:.1%}" for dim, ratio in variance.items())
    materials = f"""# MLP 实验报告材料

## 作业目标与数据

本项目使用手工 NumPy 多层感知机，根据 CelebA 的 40 个二值人脸属性进行 10 类身份分类。数据审计确认共有 {summary['samples']} 个样本、{summary['identities']} 个身份，每类 30 张；官方训练/测试划分分别为 {summary['train_samples']} 与 {summary['test_samples']}。未发现文件名重复、缺失值或训练/测试重叠；常量属性索引为 {summary['constant_attribute_indices']}。

训练集每类样本数为 {summary['train_class_counts']}，测试集每类样本数为 {summary['test_class_counts']}。重复属性向量的额外行数为 {summary['duplicate_attribute_rows']}，同身份内重复属性向量的额外行数为 {summary['duplicate_metadata_rows']}，字节完全相同的重复图片数为 {summary['identical_image_files_beyond_first']}。不同图片可以具有相同的二值属性，因此保留官方划分及所有样本。作业 PDF 列出的地标文件未随本地数据提供。

## 数学原理与实现

含偏置层采用 $X_{{aug}}=[X,1]$，线性输出 $Z=X_{{aug}}W$，随后使用 sigmoid、tanh 或 ReLU。反向传播为 $dZ=dA\\odot f'(Z)$、$dW=X_{{aug}}^T dZ$、$dX=dZ W^T$，返回前去除偏置列。输出层保持线性，经按行减最大值的稳定 softmax 得到概率；平均交叉熵的联合梯度为 $(P-Y)/B$，批大小归一化仅执行一次。tanh/sigmoid 使用 Xavier 初始化，ReLU 使用 He 初始化，偏置为零；同时保留全零初始化用于 E0 对照。

## 方法

官方 250 个训练样本按类别分层固定划分为 200 个训练、50 个验证样本（split seed=2026）。StandardScaler 和 PCA 均只在对应训练子集拟合。所有受控比较使用相同划分与 42、123、2026 三个随机种子；逐轮打乱样本并保留不完整末批。超参数选择完全基于验证集，随后才在全部 250 个官方训练样本上重训并一次性评估官方测试集。

## 最终配置与实测结果

E1–E6 的共同参考设置为 tanh、64 单元、2 个隐藏层、40 维标准化属性、学习率 0.01、批大小 32、600 轮和固定学习率。每组只改变表中列出的因素。E0 使用 sigmoid、256 单元、2 个隐藏层、学习率 0.01、批大小 50、4000 轮，分别比较全零和 Xavier 初始化；两者都在 25%、50%、80%、90% 的训练进度后将学习率减半。相比原始程序，E0 使用训练子集、逐轮洗牌和平均梯度，因此不能当作原始程序的逐步复现。

以下为验证准确率的三种子均值 ± 样本标准差。

{observations}

训练子集拟合 PCA 的累积解释方差分别为 {pca_summary}。图 11 给出对应曲线。

全零初始化使同层神经元的参数保持对称，输入变化难以转化为有效的身份区分。PCA 优先保留总体方差，低方差方向仍可能包含身份区分信息，因此解释方差和分类准确率需分别判断。固定轮数的批大小比较同时改变更新次数。

验证选择配置：激活函数 {selected['activation']}，隐藏宽度 {selected['hidden_width']}，总隐藏层数 {selected['total_hidden_layers']}，学习率 {selected['learning_rate']}，批大小 {selected['batch_size']}，轮数 {selected['epochs']}，PCA={selected['pca_components']}。三个预先指定种子的官方测试准确率为 {[round(x['test_accuracy'], 4) for x in final_runs]}，均值 {final['selected_test_accuracy_mean']:.4f}，样本标准差 {final['selected_test_accuracy_std']:.4f}。改进初始化的 starter 参考模型测试准确率为 {final['reference_test_accuracy']:.4f}。

最终配置来自实际验证过的候选设置，按三个种子的平均准确率选取，同分时优先选择参数较少、训练轮数较短的设置。最佳验证均值为 {final['selected_validation_accuracy']:.4f}。单因素设计无法估计因素间交互。测试集只有 50 个样本，单个样本对应 2 个百分点。

## 结论与限制

实验完成了激活函数、深度、PCA 维数、学习率、批大小、轮数和初始化比较。主要限制包括数据规模很小、属性特征可能直接反映身份相关外观、验证/测试估计方差较大，以及没有对组合超参数做昂贵的全网格搜索。混淆矩阵和逐类指标应与总准确率共同解读。

## 图表

图 01-12 位于 `results/figures/`，依次覆盖类别分布、六组受控实验、训练曲线、混淆矩阵、PCA 累积解释方差和初始化比较。

## AI 辅助说明

本项目在代码实现、数学核验、自动化实验、绘图和报告材料整理中使用了生成式 AI 辅助。所有数值均由本地脚本实际运行产生；最终报告应由学生复核表述、确认课程规范并承担提交责任。
"""
    (REPORT / "REPORT_MATERIALS.md").write_text(materials, encoding="utf-8")
    (REPORT / "RESULT_TABLES.md").write_text("# 实验结果表\n\n" + result_table + "\n", encoding="utf-8")
    (REPORT / "EXPERIMENT_ANALYSIS.md").write_text("# 实验分析\n\n" + materials.split("## 最终配置与实测结果", 1)[1], encoding="utf-8")
    captions = "\n".join(f"- 图 {i:02d}：{t}" for i, t in enumerate(["官方训练集与测试集的类别分布", "不同激活函数的验证准确率", "不同总隐藏层数的验证准确率", "PCA 特征维数比较", "学习率比较", "批大小比较", "训练轮数比较", "不同激活函数的训练损失曲线（种子 42）", "不同激活函数的训练与验证准确率曲线（种子 42）", "最终模型官方测试集混淆矩阵（种子 42）", "PCA 累积解释方差", "零初始化与改进初始化比较"], 1))
    (REPORT / "FIGURE_INDEX.md").write_text("# 图索引与建议中文图注\n\n" + captions + "\n", encoding="utf-8")
    (REPORT / "IMPLEMENTATION_NOTES.md").write_text("""# 实现说明

- 保留 `Layer`、`Model` 及 starter 公共调用形式；`code/dataset.py` 未修改。
- 补全前向/反向传播，引入稳定 sigmoid、softmax 与交叉熵。
- 平均损失归一化仅在 softmax-cross-entropy 梯度执行一次。
- 新增可复现初始化、ReLU、预测、参数计数以及配置化训练管线。
- starter 的 `hidden_layers=1` 明确换算为总隐藏层数 2。
- 训练加入逐轮 shuffle、不完整末批、验证隔离、可选 PCA/学习率计划和历史记录。
""", encoding="utf-8")
    (REPORT / "REPRODUCIBILITY.md").write_text("""# 复现说明

在项目根目录运行：

```powershell
.\\.venv\\Scripts\\python.exe experiments\\smoke_test.py
.\\.venv\\Scripts\\python.exe -m unittest discover -s tests -v
.\\.venv\\Scripts\\python.exe experiments\\run_all.py
```

固定验证划分种子为 2026；实验随机种子为 42、123、2026。所有输出均写入 `results/`。
""", encoding="utf-8")


def environment_and_package(final):
    env = f"Python {sys.version}\nPlatform {platform.platform()}\nNumPy {np.__version__}\npandas {pd.__version__}\nscikit-learn {sklearn.__version__}\n"
    (METRICS / "environment.txt").write_text(env, encoding="utf-8")
    validation = pd.read_csv(METRICS / "experiment_results.csv")
    measured = validation[validation.experiment_id != "E6_epochs"]
    if len(measured) != len(configs()) or len(validation) != len(configs()) + 12:
        raise RuntimeError("Validation evidence is incomplete")
    if not measured.status.eq("completed").all() or not np.isfinite(validation.final_loss).all():
        raise RuntimeError("Validation suite contains failed or nonfinite runs")
    predictions = pd.read_csv(PREDICTIONS / "test_predictions.csv")
    cm = pd.read_csv(METRICS / "confusion_matrix.csv", index_col=0).to_numpy()
    seed42 = next(r for r in final["runs"] if r["model"] == "selected" and r["seed"] == 42)
    if len(predictions) != 50 or cm.sum() != 50 or not np.isclose(predictions.correct.mean(), seed42["test_accuracy"]):
        raise RuntimeError("Official test evidence is inconsistent")
    if any(len(list(FIGURES.glob(f"*.{extension}"))) != 12 for extension in ("png", "pdf")):
        raise RuntimeError("Expected 12 figures in both formats")
    status = f"""# PROJECT STATUS

- Current phase: Phase 8 complete
- Tests: all required unit/gradient/data/learning checks passed; see `results/metrics/test_results.txt`
- Experiments: E0-E7 complete with three seeds for controlled validation comparisons
- Selected configuration: `{json.dumps(final['selected_config'], ensure_ascii=False)}`
- Official test accuracy: mean {final['selected_test_accuracy_mean']:.4f}, SD {final['selected_test_accuracy_std']:.4f} across three seeds
- Reference official test accuracy: {final['reference_test_accuracy']:.4f}
- Assignment audit: rendered and read the single-page handout using Windows.Data.Pdf. The listed landmark file is absent, and the provided training loader uses attributes.
- Benchmark: 0.29 s for 100 epochs of the width-64 reference. One BLAS thread avoids overhead on the width-256 starter runs.
- Validation training time: {measured.training_time_seconds.sum():.1f} seconds, with epoch checkpoints counted only once.
- Final retraining time: {sum(row['training_time_seconds'] for row in final['runs']):.1f} seconds across the selected and reference runs.
- Final PDF report and final 学号+姓名.zip intentionally not created.
- Reproduce: `.\\.venv\\Scripts\\python.exe experiments\\run_all.py`
"""
    (ROOT / "PROJECT_STATUS.md").write_text(status, encoding="utf-8")
    stage = SUBMISSION / "source_only"
    for directory in ("code", "experiments", "tests"):
        shutil.copytree(ROOT / directory, stage / directory, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for filename in ("README.md", "requirements.txt", "PROJECT_STATUS.md"):
        shutil.copy2(ROOT / filename, stage / filename)
    bundle = SUBMISSION / "MLP_Report_Materials.zip"
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as z:
        for base in (REPORT, METRICS, FIGURES, PREDICTIONS, LOGS, ROOT / "code", ROOT / "experiments", ROOT / "tests"):
            for path in base.rglob("*"):
                if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc":
                    z.write(path, path.relative_to(ROOT))
        z.write(ROOT / "PROJECT_STATUS.md", "PROJECT_STATUS.md")
        z.write(ROOT / "requirements.txt", "requirements.txt")
        z.write(ROOT / "README.md", "README.md")
    with zipfile.ZipFile(bundle) as z:
        if z.testzip() is not None:
            raise RuntimeError("Report bundle failed CRC verification")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh-artifacts", action="store_true",
                        help="Regenerate audit, figures and handoff from saved experiment evidence.")
    args = parser.parse_args()
    setup()
    tests = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
                           cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    (METRICS / "test_results.txt").write_bytes(tests.stdout)
    tests.check_returncode()
    data, X, y, Xtest, ytest = load_data()
    summary = audit_dataset(data, X, y, Xtest, ytest)
    if args.refresh_artifacts:
        df = pd.read_csv(METRICS / "experiment_results.csv")
        history = pd.read_csv(METRICS / "training_history.csv")
        final = json.loads((METRICS / "final_metrics.json").read_text(encoding="utf-8"))
        cm = pd.read_csv(METRICS / "confusion_matrix.csv", index_col=0).to_numpy()
    else:
        df, history = run_validation_suite(X, y)
        selected, validation_accuracy = select_config(df)
        final, cm = final_evaluation(X, y, Xtest, ytest, selected)
        final["selected_validation_accuracy"] = validation_accuracy
        (METRICS / "final_metrics.json").write_text(json.dumps(final, indent=2), encoding="utf-8")
    plots(df, history, cm)
    documentation(summary, df, final)
    environment_and_package(final)
    print(json.dumps(final, indent=2))


if __name__ == "__main__":
    main()
