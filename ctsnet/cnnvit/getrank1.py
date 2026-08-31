# txt_to_matrix:path1.txt,path2.txt->gallery_matrix,probe_matrix
# get_rank:gallery_matrix,probe_matrix->rank1
# txt_structure:
# D:\palmprintrecognition\dataset\IITD_dataset_official_renamed\0003\0003_0004.bmp 2
# D:\palmprintrecognition\dataset\IITD_dataset_official_renamed\0003\0003_0005.bmp 2
import os
import csv
import torch
from PIL import Image
from torchvision import transforms

from MobileNetV3 import mobilenetv3
from convnextv2 import ConvNeXtV2
from ctsnet.cnnvit.efficientnet import EfficientNet

from inceptionv3 import InceptionV3
from resnet import ResNet18
from ShuffleTransformer import ShuffleTransformer
from swin_transformer_v2 import SwinTransformerV2
from vgg16 import VGG16

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# 模型输入配置
MODEL_INPUT_CFG = {
    "resnet18":         {"in_channels":3, "img_size":[224,224]},
    "convnextv2":       {"in_channels":3, "img_size":[224,224]},
    "inceptionv3":      {"in_channels":3, "img_size":[299,299]},
    "mobilenetv3":      {"in_channels":3, "img_size":[224,224]},
    "shuffletransformer":{"in_channels":3, "img_size":[224,224]},
    "swinv2":           {"in_channels":1, "img_size":[128,128]},
    "efficientnet": {"in_channels": 3, "img_size": [224, 224]}
}

def build_transform(in_channels, img_size):
    if in_channels == 3:
        mean = [0.485, 0.456, 0.406]
        std = [0.229, 0.224, 0.225]
    else:
        mean = [0.5]
        std = [0.5]
        # ========== 关键修改：统一使用Grayscale ==========
    if in_channels == 1:
        return transforms.Compose([
            transforms.Resize(img_size),
            transforms.Grayscale(num_output_channels=1),  # 强制转灰度
            transforms.ToTensor(),
            transforms.Normalize(mean, std)
        ])
    else:
        return transforms.Compose([
            transforms.Resize(img_size),
            transforms.Grayscale(num_output_channels=3),  # 强制转3通道灰度
            transforms.ToTensor(),
            transforms.Normalize(mean, std)
        ])

def txt_to_matrix(txt_path, model, device, transform, in_channels):
    """
    读txt（img_path class_id），批量提取L2归一化特征
    return feats(N,D), labels(N,)
    """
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


def get_rank_vectorized(gallery_feats, gallery_labels, probe_feats, probe_labels):
    """
    完全向量化计算Rank‑1，无probe内for循环
    gallery_feats: G × D, L2归一化
    gallery_labels: (G,)
    probe_feats: P × D, L2归一化
    probe_labels: (P,)
    return rank1_acc
    """
    sim = probe_feats @ gallery_feats.T
    _, sort_idx = torch.sort(sim, dim=1, descending=True)
    sorted_g_labels = gallery_labels[sort_idx]
    top1_label = sorted_g_labels[:, 0]
    hit = (top1_label == probe_labels).float()
    rank1_acc = hit.mean().item()
    return rank1_acc


def self_dataset_eval(
    dataset_name, model_cls, model_name, num_classes,
    weights_root, data_root, gallery_name="val.txt", probe_name="test.txt"
):
    """
    Self‑dataset evaluation: train & test on the same dataset
    """
    weight_path = os.path.join(weights_root, dataset_name, model_name, "ckpts", "best.pth")
    gallery_txt = os.path.join(data_root, dataset_name, gallery_name)
    probe_txt = os.path.join(data_root, dataset_name, probe_name)

    print(f"\n【Self‑Dataset Test】Dataset:{dataset_name} | Model:{model_name}")
    print(f"Weight: {weight_path}")
    print(f"Gallery: {gallery_txt}")
    print(f"Probe: {probe_txt}")

    # build model with dataset‑specific num_classes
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

    gallery_feats, gallery_labels = txt_to_matrix(gallery_txt, model, DEVICE, transform, cfg["in_channels"])
    probe_feats, probe_labels = txt_to_matrix(probe_txt, model, DEVICE, transform, cfg["in_channels"])

    rank1 = get_rank_vectorized(gallery_feats, gallery_labels, probe_feats, probe_labels)
    print(f"Rank‑1 = {rank1:.4f}")
    return {
        "dataset": dataset_name,
        "model": model_name,
        "rank1": rank1
    }


if __name__ == "__main__":
    # 和build_model完全对齐：7个模型
    model_map = {
        "resnet18": ResNet18,
        "convnextv2": ConvNeXtV2,
        "inceptionv3": InceptionV3,
        "mobilenetv3": mobilenetv3,
        "shuffletransformer": ShuffleTransformer,
        "swinv2": SwinTransformerV2,
        "efficientnet":EfficientNet

    }

    dataset_num_classes = {
        "CASIA": 620,
        "COEP": 163,
        "Tongji": 600,
        "IITD": 460,
        "REST": 358
    }

    # ========== 路径 ==========
    data_root = r"D:\PythonProject3\ctsnet\cnnvit\dataset"
    weights_root = r"D:\PythonProject3\ctsnet\cnnvit\weights"
    output_dir = r"D:\PythonProject3\ctsnet\cnnvit\result"
    os.makedirs(output_dir, exist_ok=True)
    csv_out_path = os.path.join(output_dir, "self_rank1_result_baseline.csv")

    dataset_list = ["Tongji", "IITD", "CASIA", "COEP", "REST"]

    rows = []
    for ds_name in dataset_list:
        for model_name, model_cls in model_map.items():
            num_cls = dataset_num_classes[ds_name]
            try:
                res = self_dataset_eval(
                    dataset_name=ds_name,
                    model_cls=model_cls,
                    model_name=model_name,
                    num_classes=num_cls,
                    weights_root=weights_root,
                    data_root=data_root,
                    gallery_name="val.txt",
                    probe_name="test.txt"
                )
                rows.append(res)
            except Exception as e:
                print(f"FAIL {ds_name} {model_name}: {e}")
                rows.append({
                    "dataset": ds_name,
                    "model": model_name,
                    "rank1": None
                })

    fieldnames = ["dataset","model","rank1"]
    with open(csv_out_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nAll done. Result saved to {csv_out_path}")