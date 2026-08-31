import os
import csv
import torch
from PIL import Image
from torch import nn
from torchvision import transforms
from tqdm import tqdm

# ===================== 导入 backbone 模型构建函数 =====================
# 从你的 train_backbone.py 中导入
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(MODEL_DIR))

# 导入 backbone 构建函数（从 train_backbone.py 复制或直接导入）
from train_backbone import build_backbone_model, BACKBONE_MODELS

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

transform = transforms.Compose([
    transforms.Resize((224, 224)),  # ✅ backbone 使用 224x224
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])


# ===================== 单通道转三通道 =====================
class ChannelAdapter(nn.Module):
    """将单通道图像复制为三通道"""

    def forward(self, x):
        return x.repeat(1, 3, 1, 1)


def txt_to_matrix(txt_path, model, adapter, device, transform):
    """
    读txt（img_path class_id），批量提取L2归一化特征
    return feats(N,D), labels(N,)
    """
    model.eval()
    adapter.eval()
    feats_list = []
    labels_list = []

    with open(txt_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    print(f"  Loading {len(lines)} images from {os.path.basename(txt_path)}...")

    for line in tqdm(lines, desc="  Extracting features"):
        line = line.strip()
        if not line:
            continue
        img_p, cls_id_str = line.split()
        cls_id = int(cls_id_str)
        try:
            img = Image.open(img_p).convert("L")
            img_tensor = transform(img).unsqueeze(0).to(device)
            # 单通道转三通道
            img_tensor = adapter(img_tensor)

            with torch.no_grad():
                feat = model(img_tensor)
                # 处理可能的输出格式
                if isinstance(feat, tuple):
                    feat = feat[0]
                feat = torch.nn.functional.normalize(feat, p=2, dim=1)
            feats_list.append(feat.squeeze(0).cpu())
            labels_list.append(cls_id)
        except Exception as e:
            print(f"    Warning: Failed to load {img_p}: {e}")
            continue

    feats = torch.stack(feats_list, dim=0)
    labels = torch.tensor(labels_list, dtype=torch.long)
    return feats, labels


def get_rank_vectorized(gallery_feats, gallery_labels, probe_feats, probe_labels):
    """
    完全向量化计算Rank-1
    """
    sim = probe_feats @ gallery_feats.T
    _, sort_idx = torch.sort(sim, dim=1, descending=True)
    sorted_g_labels = gallery_labels[sort_idx]
    top1_label = sorted_g_labels[:, 0]
    hit = (top1_label == probe_labels).float()
    rank1_acc = hit.mean().item()
    return rank1_acc


def get_rank1_with_threshold(gallery_feats, gallery_labels, probe_feats, probe_labels, threshold=0.0):
    """
    带阈值的Rank-1计算
    """
    sim = probe_feats @ gallery_feats.T
    max_sim, max_idx = torch.max(sim, dim=1)
    valid_mask = max_sim >= threshold
    top1_label = gallery_labels[max_idx]
    hit = (top1_label == probe_labels) & valid_mask
    rank1_acc = hit.float().mean().item()
    return rank1_acc


def cross_dataset_eval(
        source_dataset, target_dataset, model_name, num_classes,
        weights_root, data_root, gallery_name="val.txt", probe_name="test.txt"
):
    """
    source_dataset: 训练集名称（权重所属）
    target_dataset: 测试集名称（gallery/probe所在）
    model_name: 模型名称
    """
    # 权重路径
    weight_dir = os.path.join(weights_root, source_dataset, model_name, "ckpts")
    weight_path = os.path.join(weight_dir, "best.pth")

    if not os.path.exists(weight_path):
        weight_path = os.path.join(weight_dir, "last.pth")

    gallery_txt = os.path.join(data_root, target_dataset, gallery_name)
    probe_txt = os.path.join(data_root, target_dataset, probe_name)

    print(f"\n{'=' * 70}")
    print(f"【Cross Test】{source_dataset} -> {target_dataset}")
    print(f"Model: {model_name}")
    print(f"Weight: {weight_path}")
    print(f"Gallery: {gallery_txt}")
    print(f"Probe: {probe_txt}")
    print(f"{'=' * 70}")

    if not os.path.exists(weight_path):
        raise FileNotFoundError(f"Weight not found: {weight_path}")
    if not os.path.exists(gallery_txt):
        raise FileNotFoundError(f"Gallery not found: {gallery_txt}")
    if not os.path.exists(probe_txt):
        raise FileNotFoundError(f"Probe not found: {probe_txt}")

    # 构建模型
    try:
        model = build_backbone_model(model_name, num_classes)
    except Exception as e:
        raise RuntimeError(f"Failed to build model {model_name}: {e}")

    adapter = ChannelAdapter()
    model = model.to(DEVICE)
    adapter = adapter.to(DEVICE)

    # 加载权重
    ckpt = torch.load(weight_path, map_location=DEVICE)
    if "model" in ckpt:
        model.load_state_dict(ckpt["model"])
    elif "state_dict" in ckpt:
        model.load_state_dict(ckpt["state_dict"])
    else:
        model.load_state_dict(ckpt)
    model.eval()

    gallery_feats, gallery_labels = txt_to_matrix(gallery_txt, model, adapter, DEVICE, transform)
    probe_feats, probe_labels = txt_to_matrix(probe_txt, model, adapter, DEVICE, transform)

    print(f"  Gallery: {gallery_feats.shape[0]} samples, {gallery_feats.shape[1]} dims")
    print(f"  Probe: {probe_feats.shape[0]} samples, {probe_feats.shape[1]} dims")

    rank1 = get_rank_vectorized(gallery_feats, gallery_labels, probe_feats, probe_labels)
    print(f"  ✅ Rank-1 = {rank1:.4f} ({rank1 * 100:.2f}%)")

    return {
        "source": source_dataset,
        "target": target_dataset,
        "model": model_name,
        "rank1": rank1,
        "gallery_size": gallery_feats.shape[0],
        "probe_size": probe_feats.shape[0]
    }


# ===================== 写入CSV（追加模式） =====================
def write_result_to_csv(result, csv_path):
    """追加写入单条结果到CSV文件"""
    fieldnames = ["source", "target", "model", "rank1", "gallery_size", "probe_size"]

    file_exists = os.path.exists(csv_path)

    with open(csv_path, "a", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(result)


# ===================== 主函数 =====================
def main():
    # 训练集对应的类别数
    source_num_classes = {
        "CASIA": 620,
        "COEP": 163,
        "Tongji": 600,
        "IITD": 460
    }

    # ===================== 要测试的 backbone 模型列表 =====================
    # 使用所有 backbone 模型，或者只选择已经训练好的
    BACKBONE_MODELS_TO_TEST = [
        "CaiT", "CeiT", "CoaT", "ConTNet", "ConViT",
        "ConvMixer", "convnextv2", "CPVT", "DeiT",
        "HATNet", "LeViT", "MobileViT", "PIT", "PVT",
        "resnet", "resnext", "TnT", "VOLO"
    ]
    # 或者只测试通过预训练的模型
    # BACKBONE_MODELS_TO_TEST = ["CaiT", "CeiT", "CoaT", "ConTNet", "ConViT", "convnextv2", "TnT"]

    data_root = r"D:\PythonProject3\ctsnet\dataset\data_x_1_!"
    weights_root = r"D:\PythonProject3\ctsnet\work\train_convattn\backbone_weights"
    output_dir = r"D:\PythonProject3\ctsnet\work\result_backbone"
    os.makedirs(output_dir, exist_ok=True)

    csv_out_path = os.path.join(output_dir, "cross_rank1_results_backbone.csv")

    # 测试配置：源数据集 -> 目标数据集列表
    test_configs = {
        "Tongji": ["CASIA", "COEP", "Tongji", "IITD"],
    }

    print("=" * 70)
    print("🔬 Cross-Dataset Evaluation with Backbone Models")
    print("=" * 70)
    print(f"Backbone models: {BACKBONE_MODELS_TO_TEST}")
    print("=" * 70)

    for src_ds, target_list in test_configs.items():
        for tgt_ds in target_list:
            num_cls = source_num_classes[src_ds]

            for model_name in BACKBONE_MODELS_TO_TEST:
                print(f"\n{'=' * 70}")
                print(f"Testing: {src_ds}->{tgt_ds} | model={model_name}")
                print(f"{'=' * 70}")

                try:
                    res = cross_dataset_eval(
                        source_dataset=src_ds,
                        target_dataset=tgt_ds,
                        model_name=model_name,
                        num_classes=num_cls,
                        weights_root=weights_root,
                        data_root=data_root,
                        gallery_name="val.txt",
                        probe_name="test.txt"
                    )
                    write_result_to_csv(res, csv_out_path)
                    print(f"  💾 Result appended to CSV")

                except FileNotFoundError as e:
                    print(f"  ⚠️  Skipping: {e}")
                    fail_res = {
                        "source": src_ds,
                        "target": tgt_ds,
                        "model": model_name,
                        "rank1": None,
                        "gallery_size": None,
                        "probe_size": None
                    }
                    write_result_to_csv(fail_res, csv_out_path)
                    continue

                except Exception as e:
                    print(f"  ❌ Failed: {e}")
                    fail_res = {
                        "source": src_ds,
                        "target": tgt_ds,
                        "model": model_name,
                        "rank1": None,
                        "gallery_size": None,
                        "probe_size": None
                    }
                    write_result_to_csv(fail_res, csv_out_path)

    print(f"\n{'=' * 70}")
    print(f"📁 All results appended to: {csv_out_path}")
    print(f"{'=' * 70}")

    # 打印汇总统计
    print("\n📊 Summary Statistics:")
    print("-" * 70)

    all_rows = []
    if os.path.exists(csv_out_path):
        with open(csv_out_path, "r", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            all_rows = list(reader)

    model_stats = {}
    valid_rows = []

    for row in all_rows:
        rank1_str = row.get("rank1", "")
        if rank1_str is None or rank1_str == "" or rank1_str == "None":
            continue
        try:
            rank1 = float(rank1_str)
        except ValueError:
            continue

        valid_rows.append(row)
        model_name = row.get("model", "unknown")
        if model_name not in model_stats:
            model_stats[model_name] = {"sum": 0, "count": 0}
        model_stats[model_name]["sum"] += rank1
        model_stats[model_name]["count"] += 1

    if model_stats:
        print("\nAverage Rank-1 by Backbone Model:")
        for model_name, stats in sorted(model_stats.items(), key=lambda x: x[1]["sum"] / x[1]["count"], reverse=True):
            avg = stats["sum"] / stats["count"]
            print(f"  {model_name:<15}: {avg:.4f} ({avg * 100:.2f}%)")

        if valid_rows:
            best = max(valid_rows, key=lambda x: float(x["rank1"]))
            print(f"\n🏆 Best Result:")
            print(f"  {best['source']}->{best['target']} | model={best['model']}")
            print(f"  Rank-1: {float(best['rank1']):.4f} ({float(best['rank1']) * 100:.2f}%)")
    else:
        print("  ⚠️  No valid results found in CSV.")


if __name__ == "__main__":
    import torch.nn as nn  # 需要导入 nn 用于 ChannelAdapter

    main()