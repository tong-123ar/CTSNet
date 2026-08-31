import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['axes.unicode_minus'] = False

SCORE_DIR = r"D:\PythonProject3\ctsnet\cnnvit\result\score_files"
OUT_DIR_GI = r"D:\PythonProject3\ctsnet\cnnvit\ROC\GI_curves_all_models"
os.makedirs(OUT_DIR_GI, exist_ok=True)

dataset_list = ["Tongji", "IITD", "CASIA", "COEP", "REST"]
model_names = ["resnet18", "efficientnet", "convnextv2", "inceptionv3", "mobilenetv3", "shuffletransformer", "swinv2"]
pretty_names = {
    "resnet18":"ResNet‑18",
    "efficientnet":"EfficientNet",
    "convnextv2":"ConvNeXt‑V2",
    "inceptionv3":"Inception‑V3",
    "mobilenetv3":"MobileNet‑V3",
    "shuffletransformer":"Shuffle‑Transformer",
    "swinv2":"Swin‑V2"
}

colors = ["#1f77b4","#ff7f0e","#2ca02c","#d62728","#9467bd","#8c564b","#e377c2"]

def load_score_txt(path):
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


def calc_overlap_area(x, y_g, y_i):
    """计算两条概率密度曲线的重叠面积: integral(min(y_g,y_i)) dx"""
    y_min = np.minimum(y_g, y_i)
    dx = x[1] - x[0]
    area = np.sum(y_min) * dx
    return area


def plot_one_dataset_gi(dataset_name, model_data, save_path):
    plt.figure(figsize=(6.6,5.2))
    overlap_records = []

    for idx, mname in enumerate(model_names):
        if mname not in model_data:
            continue
        genuine, impostor = model_data[mname]
        if len(genuine) < 10 or len(impostor) <10:
            continue

        kde_g = gaussian_kde(genuine)
        kde_i = gaussian_kde(impostor)
        score_min = min(np.min(genuine), np.min(impostor))
        score_max = max(np.max(genuine), np.max(impostor))
        x = np.linspace(score_min, score_max, 800)
        y_g = kde_g(x)
        y_i = kde_i(x)

        c = colors[idx]
        # 绘制曲线
        plt.plot(x, y_g, color=c, linestyle="-", linewidth=1.4, label=pretty_names[mname])
        plt.plot(x, y_i, color=c, linestyle="--", linewidth=1.4)
        # 填充重叠区域 min(y_g,y_i)
        y_min = np.minimum(y_g, y_i)
        plt.fill_between(x, 0, y_min, color=c, alpha=0.18)

        area = calc_overlap_area(x, y_g, y_i)
        overlap_records.append((pretty_names[mname], area))

    plt.xlabel("Similarity Score")
    plt.ylabel("Probability Density")
    plt.title(f"GI Distribution: {dataset_name}")
    plt.grid(alpha=0.3)
    plt.legend(loc="upper right", fontsize=8)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight", format="pdf")
    plt.close()
    print(f"saved GI pdf -> {save_path}")
    # 打印重叠面积
    print(f"==== Overlap Area [{dataset_name}] ====")
    for name, a in overlap_records:
        print(f"{name:18s} overlap area = {a:.4f}")
    return overlap_records


if __name__ == "__main__":
    all_overlap = {}
    for ds in dataset_list:
        model_gi = {}
        for m in model_names:
            filename = f"{ds}_{ds}_{m}_score.txt"
            fp = os.path.join(SCORE_DIR, filename)
            if not os.path.exists(fp):
                print(f"skip missing file {fp}")
                continue
            sims, labels = load_score_txt(fp)
            genuine = sims[labels == 1]
            impostor = sims[labels == -1]
            model_gi[m] = (genuine, impostor)
        if len(model_gi) ==0:
            continue
        out_pdf = os.path.join(OUT_DIR_GI, f"GI_{ds}.pdf")
        rec = plot_one_dataset_gi(ds, model_gi, out_pdf)
        all_overlap[ds] = rec