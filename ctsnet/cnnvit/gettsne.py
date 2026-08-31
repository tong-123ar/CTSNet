# eval_tsne_only_fixed_sample.py
import os
import csv
import torch
import numpy as np
from PIL import Image
from torchvision import transforms
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt

from MobileNetV3 import mobilenetv3
from convnextv2 import ConvNeXtV2
from ctsnet.cnnvit.efficientnet import EfficientNet
from inceptionv3 import InceptionV3
from resnet import ResNet18
from ShuffleTransformer import ShuffleTransformer
from swin_transformer_v2 import SwinTransformerV2

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

MODEL_INPUT_CFG = {
    "resnet18":         {"in_channels":3, "img_size":[224,224]},
    "convnextv2":       {"in_channels":3, "img_size":[224,224]},
    "inceptionv3":      {"in_channels":3, "img_size":[299,299]},
    "mobilenetv3":      {"in_channels":3, "img_size":[224,224]},
    "shuffletransformer":{"in_channels":3, "img_size":[224,224]},
    "swinv2":           {"in_channels":1, "img_size":[128,128]},
    "efficientnet": {"in_channels": 3, "img_size": [224, 224]}
}

plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['axes.unicode_minus'] = False

def build_transform(in_channels, img_size):
    if in_channels == 3:
        mean = [0.485, 0.456, 0.406]
        std = [0.229, 0.224, 0.225]
    else:
        mean = [0.5]
        std = [0.5]
    if in_channels == 1:
        return transforms.Compose([
            transforms.Resize(img_size),
            transforms.Grayscale(num_output_channels=1),
            transforms.ToTensor(),
            transforms.Normalize(mean, std)
        ])
    else:
        return transforms.Compose([
            transforms.Resize(img_size),
            transforms.Grayscale(num_output_channels=3),
            transforms.ToTensor(),
            transforms.Normalize(mean, std)
        ])


def txt_to_matrix(txt_path, model, device, transform):
    model.eval()
    feats_list = []
    labels_list = []
    with open(txt_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            img_p, cls_id_str = line.split()
            cls_id = int(cls_id_str)
            img = Image.open(img_p)
            img_tensor = transform(img).unsqueeze(0).to(device)
            with torch.no_grad():
                feat = model.get_embedding(img_tensor)
                feat = torch.nn.functional.normalize(feat, p=2, dim=1)
            feats_list.append(feat.squeeze(0))
            labels_list.append(cls_id)
    feats = torch.stack(feats_list, dim=0)
    labels = torch.tensor(labels_list, dtype=torch.long, device=device)
    return feats, labels


def get_fixed_sample_mask(txt_path, num_vis_class=12, seed=42):
    """
    只解析txt，不跑模型；采样固定身份，返回布尔mask，给该数据集所有模型共用
    """
    label_list = []
    with open(txt_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            _, cls_id_str = line.split()
            label_list.append(int(cls_id_str))
    labels_np = np.array(label_list)
    rng = np.random.default_rng(seed)
    unique_ids = np.unique(labels_np)
    selected_ids = rng.choice(unique_ids, size=num_vis_class, replace=False)
    mask = np.isin(labels_np, selected_ids)
    return mask, selected_ids


def calc_embedding_quality(feats_np, labels_np):
    """
    在原始高维L2归一化特征上计算：类内距离、类间距离、比值
    feats_np: N,D L2‑normalized
    """
    unique_labels = np.unique(labels_np)
    intra_dists = []
    inter_dists = []
    for lbl in unique_labels:
        cls_feats = feats_np[labels_np == lbl]
        if cls_feats.shape[0] < 2:
            continue
        sim_mat = cls_feats @ cls_feats.T
        dist_mat = 1.0 - sim_mat
        upper = dist_mat[np.triu_indices_from(dist_mat, k=1)]
        intra_dists.append(np.mean(upper))

    for i, l1 in enumerate(unique_labels):
        f1 = feats_np[labels_np == l1]
        for l2 in unique_labels[i+1:]:
            f2 = feats_np[labels_np == l2]
            sim = f1 @ f2.T
            dist = 1.0 - sim
            inter_dists.append(np.mean(dist))

    intra_mean = float(np.mean(intra_dists)) if intra_dists else np.nan
    inter_mean = float(np.mean(inter_dists)) if inter_dists else np.nan
    ratio = inter_mean / intra_mean if (intra_mean>1e-8 and not np.isnan(intra_mean)) else np.nan
    return intra_mean, inter_mean, ratio


def plot_tsne_fixed(feats_np, labels_np, save_pdf, perplexity=30):
    tsne = TSNE(n_components=2, perplexity=perplexity, random_state=42, init="pca")
    feats_2d = tsne.fit_transform(feats_np)
    plt.figure(figsize=(7, 6))
    plt.scatter(feats_2d[:, 0], feats_2d[:, 1], c=labels_np,
                cmap="tab20", s=20, alpha=0.75)
    plt.xlabel("t‑SNE Dimension 1")
    plt.ylabel("t‑SNE Dimension 2")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_pdf, dpi=300, bbox_inches="tight", format="pdf")
    plt.close()
    print(f"t‑SNE saved: {save_pdf}")


def extract_and_tsne_fixed(
    dataset_name, model_cls, model_name, num_classes,
    weights_root, data_root, fixed_mask, gallery_name="val.txt"
):
    weight_path = os.path.join(weights_root, dataset_name, model_name, "ckpts", "best.pth")
    gallery_txt = os.path.join(data_root, dataset_name, gallery_name)

    print(f"\n【Extract Embedding + t‑SNE】Dataset:{dataset_name} | Model:{model_name}")
    print(f"Weight: {weight_path}")

    model = model_cls(num_classes=num_classes).to(DEVICE)
    ckpt = torch.load(weight_path, map_location=DEVICE)
    if "model" in ckpt:
        model.load_state_dict(ckpt["model"])
    elif "state_dict" in ckpt:
        model.load_state_dict(ckpt["state_dict"])
    else:
        model.load_state_dict(ckpt)
    model.eval()

    cfg = MODEL_INPUT_CFG[model_name]
    transform = build_transform(cfg["in_channels"], cfg["img_size"])

    feats_all, labels_all = txt_to_matrix(gallery_txt, model, DEVICE, transform)
    feats_np_all = feats_all.cpu().numpy()
    labels_np_all = labels_all.cpu().numpy()

    out_npz = os.path.join(output_dir, f"tsne_emb_{dataset_name}_{model_name}.npz")
    np.savez(out_npz, feats=feats_np_all, labels=labels_np_all)
    print(f"Embedding npz saved: {out_npz}")

    # 使用全局固定mask，所有模型相同样本
    feats_sub_np = feats_np_all[fixed_mask]
    labels_sub_np = labels_np_all[fixed_mask]

    intra, inter, ratio = calc_embedding_quality(feats_sub_np, labels_sub_np)

    out_pdf = os.path.join(output_dir, f"tsne_{dataset_name}_{model_name}.pdf")
    plot_tsne_fixed(feats_sub_np, labels_sub_np, out_pdf, perplexity=30)

    return {
        "dataset": dataset_name,
        "model": model_name,
        "npz": out_npz,
        "pdf": out_pdf,
        "intra_class_dist": intra,
        "inter_class_dist": inter,
        "inter_intra_ratio": ratio
    }


if __name__ == "__main__":
    model_map = {
        "resnet18": ResNet18,
        "convnextv2": ConvNeXtV2,
        "inceptionv3": InceptionV3,
        "mobilenetv3": mobilenetv3,
        "shuffletransformer": ShuffleTransformer,
        "swinv2": SwinTransformerV2,
        "efficientnet": EfficientNet
    }

    dataset_num_classes = {
        "CASIA": 620,
        "COEP": 163,
        "Tongji": 600,
        "IITD": 460,
        "REST": 358
    }

    data_root = r"D:\PythonProject3\ctsnet\cnnvit\dataset"
    weights_root = r"D:\PythonProject3\ctsnet\cnnvit\weights"
    output_dir = r"D:\PythonProject3\ctsnet\cnnvit\result\tsne_out"
    os.makedirs(output_dir, exist_ok=True)

    dataset_list = ["Tongji", "IITD", "CASIA", "COEP", "REST"]

    rows_filelist = []
    rows_quality = []

    for ds_name in dataset_list:
        gallery_txt = os.path.join(data_root, ds_name, "val.txt")
        # 每个数据集仅一次采样固定mask，全部模型复用
        ds_fixed_mask, sel_ids = get_fixed_sample_mask(gallery_txt, num_vis_class=12, seed=42)
        print(f"\nDataset {ds_name}: fixed visualized identities: {sel_ids.tolist()}")

        for model_name, model_cls in model_map.items():
            num_cls = dataset_num_classes[ds_name]
            try:
                res = extract_and_tsne_fixed(
                    dataset_name=ds_name,
                    model_cls=model_cls,
                    model_name=model_name,
                    num_classes=num_cls,
                    weights_root=weights_root,
                    data_root=data_root,
                    fixed_mask=ds_fixed_mask,
                    gallery_name="val.txt"
                )
                rows_filelist.append({"dataset":res["dataset"],"model":res["model"],"npz":res["npz"],"pdf":res["pdf"]})
                rows_quality.append({
                    "dataset": res["dataset"],
                    "model": res["model"],
                    "intra_class_dist": res["intra_class_dist"],
                    "inter_class_dist": res["inter_class_dist"],
                    "inter_intra_ratio": res["inter_intra_ratio"]
                })
            except Exception as e:
                print(f"FAIL {ds_name} {model_name}: {e}")
                rows_filelist.append({"dataset":ds_name,"model":model_name,"npz":None,"pdf":None})
                rows_quality.append({
                    "dataset": ds_name,
                    "model": model_name,
                    "intra_class_dist": None,
                    "inter_class_dist": None,
                    "inter_intra_ratio": None
                })

    csv_filelist = os.path.join(output_dir, "tsne_filelist.csv")
    with open(csv_filelist, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["dataset","model","npz","pdf"])
        writer.writeheader()
        writer.writerows(rows_filelist)

    csv_quality = os.path.join(output_dir, "emb_quality.csv")
    with open(csv_quality, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["dataset","model","intra_class_dist","inter_class_dist","inter_intra_ratio"])
        writer.writeheader()
        writer.writerows(rows_quality)

    print(f"\nAll done.")
    print(f"File list: {csv_filelist}")
    print(f"Embedding quality metrics(intra/inter): {csv_quality}")