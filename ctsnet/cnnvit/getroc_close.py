import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
from sklearn.metrics import roc_curve, auc, precision_recall_curve, f1_score, accuracy_score

plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['axes.unicode_minus'] = False

# ========= 路径配置 =========
SCORE_DIR = r"D:\PythonProject3\ctsnet\cnnvit\result\score_files"
OUT_DIR = r"D:\PythonProject3\ctsnet\cnnvit\ROC\ROC_7_effi_backbone"
os.makedirs(OUT_DIR, exist_ok=True)

dataset_list = ["Tongji", "IITD", "CASIA", "COEP", "REST"]
model_names = ["resnet18", "efficientnet", "convnextv2", "inceptionv3", "mobilenetv3", "shuffletransformer", "swinv2"]


def load_score_txt(path):
    """加载分数文件"""
    sims = []
    labels = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            s, l = line.split()
            sims.append(float(s))
            labels.append(int(l))
    return np.array(sims, dtype=np.float64), np.array(labels, dtype=np.int32)


def compute_metrics(sims, labels):
    """
    计算所有评估指标
    返回: (far, frr, roc_auc, precision, recall, f1)
    """
    genuine = sims[labels == 1]
    impostor = sims[labels == -1]

    if len(genuine) == 0 or len(impostor) == 0:
        return np.array([]), np.array([]), np.nan, np.nan, np.nan, np.nan

    # 计算 FAR 和 FRR
    g_sorted = np.sort(genuine)
    i_sorted = np.sort(impostor)
    all_thresh = np.unique(sims)
    all_thresh = np.sort(all_thresh)[::-1]

    frr = np.searchsorted(g_sorted, all_thresh, side="right") / len(g_sorted)
    far = (len(i_sorted) - np.searchsorted(i_sorted, all_thresh, side="right")) / len(i_sorted)

    # 计算 ROC AUC
    # 将相似度转换为概率分数（归一化到[0,1]）
    scores = (sims - sims.min()) / (sims.max() - sims.min() + 1e-8)
    fpr, tpr, _ = roc_curve(labels, scores)
    roc_auc = auc(fpr, tpr)

    # 计算 Precision, Recall, F1 (使用最优阈值)
    precision, recall, _ = precision_recall_curve(labels, scores)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)
    best_f1 = np.nanmax(f1[:-1]) if len(f1) > 1 else np.nan

    # 计算最佳阈值下的 Precision 和 Recall
    best_idx = np.nanargmax(f1[:-1]) if len(f1) > 1 else 0
    best_precision = precision[best_idx] if len(precision) > best_idx else np.nan
    best_recall = recall[best_idx] if len(recall) > best_idx else np.nan

    return far, frr, roc_auc, best_precision, best_recall, best_f1


def compute_eer(far, frr):
    """计算EER"""
    if len(far) == 0 or len(frr) == 0:
        return np.nan
    diff = far - frr
    idx = np.argwhere(np.diff(np.sign(diff))).flatten()
    if len(idx) == 0:
        return np.nan
    i = idx[0]
    x1, y1 = far[i], frr[i]
    x2, y2 = far[i + 1], frr[i + 1]
    if (x2 - x1) - (y2 - y1) == 0:
        return (x1 + y1) / 2
    t = (y1 - x1) / ((x2 - x1) - (y2 - y1))
    eer = x1 + t * (x2 - x1)
    return eer


def smooth_roc_curve(far, frr, num_points=500):
    """对数空间插值平滑ROC曲线"""
    tpr = 1.0 - frr
    mask = (far > 0) & np.isfinite(far) & np.isfinite(tpr)
    far = far[mask]
    tpr = tpr[mask]
    if len(far) < 3:
        return far, tpr
    log_far = np.log10(far)
    log_far_new = np.linspace(log_far.min(), log_far.max(), num_points)
    far_new = 10 ** log_far_new
    interp_func = interp1d(log_far, tpr, kind="linear", fill_value="extrapolate")
    tpr_new = interp_func(log_far_new)
    tpr_new = np.clip(tpr_new, 0.0, 1.0)
    return far_new, tpr_new


def plot_roc_for_dataset(dataset_name, model_curves, metrics_dict, save_path):
    """绘制ROC曲线（闭集）"""
    plt.figure(figsize=(7, 6))

    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2"]
    markers = ["o", "s", "^", "D", "v", "<", ">"]

    for idx, (mname, (far, frr)) in enumerate(model_curves.items()):
        if len(far) == 0:
            continue
        far_smooth, tpr_smooth = smooth_roc_curve(far, frr)

        # 获取指标
        eer = metrics_dict[mname]['eer']
        roc_auc = metrics_dict[mname]['auc']
        precision = metrics_dict[mname]['precision']
        recall = metrics_dict[mname]['recall']
        f1 = metrics_dict[mname]['f1']

        # 构建图例标签
        label = f"{mname}\n(EER={eer:.4f}, AUC={roc_auc:.4f})"

        # 使用实线
        plt.plot(far_smooth, tpr_smooth, label=label, color=colors[idx % len(colors)],
                 linestyle='-', linewidth=1.8, marker=markers[idx % len(markers)],
                 markevery=20, markersize=4)

    # 对角线
    plt.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.6, label="Random")

    plt.xscale("log")
    plt.xlim(1e-4, 1)
    plt.ylim(0, 1)

    plt.xlabel("False Positive Rate (FPR)", fontsize=12)
    plt.ylabel("True Positive Rate (TPR)", fontsize=12)
    plt.title(f"{dataset_name} ROC", fontsize=14)
    plt.legend(loc="lower right", fontsize=8, ncol=2)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight", format="pdf")
    plt.close()


def save_metrics_table(dataset_name, metrics_dict, save_path):
    """保存所有指标到CSV文件"""
    import csv

    with open(save_path, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(['Model', 'EER', 'AUC', 'Precision', 'Recall', 'F1-Score'])

        for mname in model_names:
            if mname in metrics_dict:
                m = metrics_dict[mname]
                writer.writerow([
                    mname,
                    f"{m['eer']:.4f}",
                    f"{m['auc']:.4f}",
                    f"{m['precision']:.4f}",
                    f"{m['recall']:.4f}",
                    f"{m['f1']:.4f}"
                ])


if __name__ == "__main__":
    for ds in dataset_list:
        print(f"\n========== Processing {ds} ==========")
        curve_dict = {}
        metrics_dict = {}

        for m in model_names:
            # 闭集：源=目标
            fname = f"{ds}_{ds}_{m}_score.txt"
            fpath = os.path.join(SCORE_DIR, fname)

            if not os.path.exists(fpath):
                print(f"Skip missing: {fpath}")
                continue

            sims, labels = load_score_txt(fpath)
            far, frr, roc_auc, precision, recall, f1 = compute_metrics(sims, labels)

            curve_dict[m] = (far, frr)
            metrics_dict[m] = {
                'eer': compute_eer(far, frr),
                'auc': roc_auc,
                'precision': precision,
                'recall': recall,
                'f1': f1
            }

            print(f"{m}: EER={metrics_dict[m]['eer']:.4f}, AUC={roc_auc:.4f}, "
                  f"P={precision:.4f}, R={recall:.4f}, F1={f1:.4f}")

        if len(curve_dict) == 0:
            print(f"No data for {ds}, skipping...")
            continue

        # 保存ROC曲线
        roc_path = os.path.join(OUT_DIR, f"ROC_{ds}_closed_set.pdf")
        plot_roc_for_dataset(ds, curve_dict, metrics_dict, roc_path)
        print(f"Saved: {roc_path}")

        # 保存指标表格
        csv_path = os.path.join(OUT_DIR, f"metrics_{ds}_closed_set.csv")
        save_metrics_table(ds, metrics_dict, csv_path)
        print(f"Saved: {csv_path}")

    print("\n===== All Done =====")