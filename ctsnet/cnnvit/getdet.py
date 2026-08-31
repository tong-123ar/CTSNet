# plot_det_closed_only.py
import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d

plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['axes.unicode_minus'] = False

# ===================== 配置区，请修改为你的实际路径 =====================
SCORE_DIR = r"D:\PythonProject3\ctsnet\cnnvit\result\score_files"
OUT_DET_DIR = r"D:\PythonProject3\ctsnet\cnnvit\ROC\DET_closedset_only"
source_list = ["Tongji", "IITD", "CASIA", "COEP", "REST"]
target_list = ["Tongji", "IITD", "CASIA", "COEP", "REST"]
model_names = ["resnet18", "efficientnet", "convnextv2", "inceptionv3", "mobilenetv3", "shuffletransformer", "swinv2"]
# =====================================================================

os.makedirs(OUT_DET_DIR, exist_ok=True)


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


def sim_label_to_far_frr_fast(sims, labels):
    genuine = sims[labels == 1]
    impostor = sims[labels == -1]
    if len(genuine) == 0 or len(impostor) == 0:
        return np.array([]), np.array([])

    g_sorted = np.sort(genuine)
    i_sorted = np.sort(impostor)
    all_thresh = np.unique(sims)
    all_thresh = np.sort(all_thresh)[::-1]

    frr = np.searchsorted(g_sorted, all_thresh, side="right") / len(g_sorted)
    far = (len(i_sorted) - np.searchsorted(i_sorted, all_thresh, side="right")) / len(i_sorted)
    return far, frr


def compute_eer(far, frr):
    if len(far) == 0 or len(frr) == 0:
        return np.nan
    diff = far - frr
    idx = np.argwhere(np.diff(np.sign(diff))).flatten()
    if len(idx) == 0:
        return np.nan
    i = idx[0]
    x1, y1 = far[i], frr[i]
    x2, y2 = far[i+1], frr[i+1]
    if abs((x2 - x1) - (y2 - y1)) < 1e-12:
        return (x1 + y1) / 2
    t = (y1 - x1) / ((x2 - x1) - (y2 - y1))
    eer = x1 + t * (x2 - x1)
    return eer


def smooth_det_curve(far, frr, num_points=500):
    """DET双对数空间插值平滑，输入far,frr原始点"""
    mask = (far > 1e-6) & (frr > 1e-6) & np.isfinite(far) & np.isfinite(frr)
    far = far[mask]
    frr = frr[mask]
    if len(far) < 3:
        return far, frr

    log_far = np.log10(far)
    log_frr = np.log10(frr)

    log_far_new = np.linspace(log_far.min(), log_far.max(), num_points)
    interp = interp1d(log_far, log_frr, kind="linear", fill_value="extrapolate")
    log_frr_new = interp(log_far_new)

    far_new = 10.0 ** log_far_new
    frr_new = 10.0 ** log_frr_new

    far_new = np.clip(far_new, 1e-6, 1.0)
    frr_new = np.clip(frr_new, 1e-6, 1.0)
    return far_new, frr_new


def plot_det_closed(tgt_ds, model_curves, save_path):
    plt.figure(figsize=(6, 5))
    colors = ["#1f77b4","#ff7f0e","#2ca02c","#d62728","#9467bd","#8c564b","#e377c2"]
    linestyle = "-"   # 全部实线

    for idx, (mname, (far, frr)) in enumerate(model_curves.items()):
        if len(far) == 0:
            continue
        far_smooth, frr_smooth = smooth_det_curve(far, frr)
        plt.plot(far_smooth, frr_smooth, label=mname,
                 color=colors[idx], linestyle=linestyle, linewidth=1.4)

    plt.xscale("log")
    plt.yscale("log")
    plt.xlim([1e-4, 1.0])
    plt.ylim([1e-4, 1.0])

    plt.xlabel("FAR")
    plt.ylabel("FRR")
    plt.title(f"{tgt_ds} DET")
    plt.legend(loc="upper right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight", format="pdf")
    plt.close()


if __name__ == "__main__":
    # 只处理闭集 src == tgt，跨域全部跳过
    for src in source_list:
        for tgt in target_list:
            if src != tgt:
                continue
            curve_dict = {}
            eer_dict = {}
            for m in model_names:
                fname = f"{src}_{tgt}_{m}_score.txt"
                fpath = os.path.join(SCORE_DIR, fname)
                if not os.path.exists(fpath):
                    print(f"Missing score file: {fpath}")
                    continue
                sims, labels = load_score_txt(fpath)
                far, frr = sim_label_to_far_frr_fast(sims, labels)
                curve_dict[m] = (far, frr)
                eer_dict[m] = compute_eer(far, frr)
            if len(curve_dict) == 0:
                continue
            out_pdf = os.path.join(OUT_DET_DIR, f"DET_closed_{tgt}.pdf")
            plot_det_closed(tgt, curve_dict, out_pdf)
            print(f"Saved closed‑set DET: {out_pdf}")
            print(f"Closed‑set EER {tgt}: {eer_dict}\n")