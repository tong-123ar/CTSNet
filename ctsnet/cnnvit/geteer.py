import os
import csv
import torch
import numpy as np
from PIL import Image
from torchvision import transforms

from convnextv2 import ConvNeXtV2
from MobileNetV3 import mobilenetv3
from ctsnet.cnnvit.efficientnet import EfficientNet
from inceptionv3 import InceptionV3
from resnet import ResNet18
from ShuffleTransformer import ShuffleTransformer
from swin_transformer_v2 import SwinTransformerV2
from vgg16 import VGG16

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# 新增：每个模型独立的通道与尺寸配置
MODEL_INPUT_CFG = {
    "resnet18": {"in_channels": 3, "img_size": [224, 224]},
    "vgg16": {"in_channels": 3, "img_size": [224, 224]},
    "convnextv2": {"in_channels": 3, "img_size": [224, 224]},
    "inceptionv3": {"in_channels": 3, "img_size": [224, 224]},
    "mobilenetv3": {"in_channels": 3, "img_size": [224, 224]},
    "shuffletransformer": {"in_channels": 3, "img_size": [224, 224]},
    "swinv2": {"in_channels": 1, "img_size": [128, 128]},
    "efficientnet": {"in_channels": 3, "img_size": [224, 224]}
}


# 修改：根据模型配置生成对应的transform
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
            transforms.ToTensor(),
            transforms.Normalize(mean, std)
        ])
    else:
        return transforms.Compose([
            transforms.Resize(img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean, std)
        ])

def txt_to_raw_feats(txt_path, model, device, transform):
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

            # 修改：按配置决定灰度还是彩色
            if transform.grayscale_for_model:
                img = img.convert("L")
            else:
                img = img.convert("RGB")

            img_tensor = transform(img).unsqueeze(0).to(device)
            with torch.no_grad():
                feat = model.get_embedding(img_tensor)
                feat = torch.nn.functional.normalize(feat, p=2, dim=1)
            feats_list.append(feat.squeeze(0))
            labels_list.append(cls_id)
    feats = torch.stack(feats_list, dim=0)
    labels = torch.tensor(labels_list, dtype=torch.long, device=device)
    return feats, labels


def raw_to_grouped_features(gallery_feats, gallery_labels, probe_feats, probe_labels):
    all_feats = torch.cat([gallery_feats, probe_feats], dim=0)
    all_labels = torch.cat([gallery_labels, probe_labels], dim=0)

    cls2feats = {}
    for feat, lab in zip(all_feats, all_labels):
        lab = int(lab.item())
        if lab not in cls2feats:
            cls2feats[lab] = []
        cls2feats[lab].append(feat)

    class_ids = sorted(cls2feats.keys())
    min_sample = min(len(v) for v in cls2feats.values())
    grouped_list = []
    for cid in class_ids:
        arr = torch.stack(cls2feats[cid][:min_sample], dim=0)
        grouped_list.append(arr)
    grouped = torch.stack(grouped_list, dim=0)
    return class_ids, grouped


def compute_eer(sims, labels):
    pos = sims[labels == 1]
    neg = sims[labels == -1]
    pos = np.sort(pos)
    neg = np.sort(neg)
    n_pos = len(pos)
    n_neg = len(neg)

    frr = []
    far = []
    for p in pos:
        frr.append(np.sum(pos <= p) / n_pos)
        far.append(np.sum(neg >= p) / n_neg)
    frr = np.array(frr)
    far = np.array(far)

    idx = np.argmin(np.abs(frr - far))
    eer = (frr[idx] + far[idx]) / 2.0
    return eer


def grouped_to_score_file_and_eer(grouped, score_txt_path):
    C, S, D = grouped.shape
    all_feats = grouped.reshape(-1, D)
    sim = all_feats @ all_feats.T
    N = C * S

    cls_ids = torch.arange(C).unsqueeze(1).repeat(1, S).reshape(-1)
    same_cls = (cls_ids.unsqueeze(1) == cls_ids.unsqueeze(0)).float()
    label_mat = torch.where(same_cls > 0, torch.tensor(1.0), torch.tensor(-1.0))

    i, j = torch.triu_indices(N, N, offset=1)
    sim_flat = sim[i, j].cpu().numpy()
    lab_flat = label_mat[i, j].cpu().numpy()

    with open(score_txt_path, "w", encoding="utf-8") as f:
        for s, l in zip(sim_flat, lab_flat):
            f.write(f"{s:.8f} {int(l)}\n")

    eer = compute_eer(sim_flat, lab_flat)
    return eer


def cross_dataset_eval_eer(
        source_dataset, target_dataset, model_cls, model_name, num_classes,
        weights_root, data_root, gallery_name="val.txt", probe_name="test.txt",
        score_dir="./score"
):
    weight_path = os.path.join(weights_root, source_dataset, model_name, "ckpts", "best.pth")
    gallery_txt = os.path.join(data_root, target_dataset, gallery_name)
    probe_txt = os.path.join(data_root, target_dataset, probe_name)

    print(f"\n【Cross Test】Source:{source_dataset} -> Target:{target_dataset} | Model:{model_name}")
    print(f"Weight: {weight_path}")
    print(f"Gallery: {gallery_txt}")
    print(f"Probe: {probe_txt}")

    model = model_cls(num_classes=num_classes).to(DEVICE)
    ckpt = torch.load(weight_path, map_location=DEVICE)
    if "model" in ckpt:
        model.load_state_dict(ckpt["model"])
    elif "state_dict" in ckpt:
        model.load_state_dict(ckpt["state_dict"])
    else:
        model.load_state_dict(ckpt)
    model.eval()

    # 修改：使用当前模型对应的通道和尺寸
    cfg = MODEL_INPUT_CFG[model_name]
    transform = build_transform(cfg["in_channels"], cfg["img_size"])
    transform.grayscale_for_model = (cfg["in_channels"] == 1)

    gallery_feats, gallery_labels = txt_to_raw_feats(gallery_txt, model, DEVICE, transform)
    probe_feats, probe_labels = txt_to_raw_feats(probe_txt, model, DEVICE, transform)

    class_ids, grouped = raw_to_grouped_features(gallery_feats, gallery_labels, probe_feats, probe_labels)
    os.makedirs(score_dir, exist_ok=True)
    score_txt_path = os.path.join(score_dir, f"{source_dataset}_{target_dataset}_{model_name}_score.txt")

    eer = grouped_to_score_file_and_eer(grouped, score_txt_path)
    print(f"EER = {eer:.4f}, score saved to {score_txt_path}")
    return {
        "source": source_dataset,
        "target": target_dataset,
        "model": model_name,
        "eer": eer
    }


if __name__ == "__main__":
    model_map = {
        "resnet18": ResNet18,
        "convnextv2": ConvNeXtV2,
        "inceptionv3": InceptionV3,
        "mobilenetv3": mobilenetv3,
        "shuffletransformer": ShuffleTransformer,
        "swinv2": SwinTransformerV2,
        "efficientnet": EfficientNet,
    }

    source_num_classes = {
        "CASIA": 620,
        "COEP": 163,
        "IITD": 460,
        "REST": 358,
        "Tongji": 600
    }

    data_root = r"D:\PythonProject3\ctsnet\cnnvit\dataset"
    weights_root = r"D:\PythonProject3\ctsnet\cnnvit\weights"
    output_dir = r"D:\PythonProject3\ctsnet\cnnvit\result"
    os.makedirs(output_dir, exist_ok=True)
    csv_out_path = os.path.join(output_dir, "cross_eer_result_baseline.csv")
    score_dir = os.path.join(output_dir, "score_files")

    # 新增：用于存储EER < 10%的结果的txt文件路径
    good_results_txt = os.path.join(output_dir, "eer_below_10_percent.txt")

    rows = []
    source_list = ["CASIA", "COEP", "IITD", "REST", "Tongji"]

    for src_ds in source_list:
        # 只跑 source == target，即本数据集测试
        tgt_ds = src_ds
        for model_name, model_cls in model_map.items():
            num_cls = source_num_classes[src_ds]
            try:
                res = cross_dataset_eval_eer(
                    source_dataset=src_ds,
                    target_dataset=tgt_ds,  # 和 source 一样
                    model_cls=model_cls,
                    model_name=model_name,
                    num_classes=num_cls,
                    weights_root=weights_root,
                    data_root=data_root,
                    score_dir=score_dir
                )
                rows.append(res)
            except Exception as e:
                print(f"FAIL {src_ds}->{tgt_ds} {model_name}: {e}")

    # 保存所有结果到CSV
    fieldnames = ["source", "target", "model", "eer"]
    with open(csv_out_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nAll done. EER result saved to {csv_out_path}")

    # 新增：筛选EER > 0.10 (即小于10%)的结果并写入txt文件
    good_results = [row for row in rows if row["eer"] > 0.20]

    if good_results:
        with open(good_results_txt, "w", encoding="utf-8") as f:
            f.write("=" * 80 + "\n")
            f.write("Models with EER > 10%\n")
            f.write("=" * 80 + "\n\n")

            # 按EER从小到大排序
            sorted_results = sorted(good_results, key=lambda x: x["eer"])

            for idx, row in enumerate(sorted_results, 1):
                f.write(f"{idx}. Source: {row['source']:8s} | Target: {row['target']:8s} | ")
                f.write(f"Model: {row['model']:16s} | EER: {row['eer']:.4f} ({row['eer'] * 100:.2f}%)\n")

            f.write("\n" + "=" * 80 + "\n")
            f.write(f"Total: {len(good_results)} out of {len(rows)} results meet the criterion.\n")
            f.write("=" * 80 + "\n")

        print(f"Good results (EER > 10%) saved to {good_results_txt}")
        print(f"Found {len(good_results)} results with EER > 10%")

        # 同时在控制台打印这些好结果
        print("\n" + "-" * 60)
        print("EER > 10% results:")
        print("-" * 60)
        for row in sorted(good_results, key=lambda x: x["eer"]):
            print(
                f"{row['source']:8s} -> {row['target']:8s} | {row['model']:16s} | EER = {row['eer']:.4f} ({row['eer'] * 100:.2f}%)")
        print("-" * 60)
    else:
        print(f"\nNo results with EER > 10% found.")