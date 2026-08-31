import os
import csv
import torch
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

from compnew import compnew

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])


def txt_to_matrix(txt_path, model, device, transform):
    """
    读txt（img_path class_id），批量提取L2归一化特征
    return feats(N,D), labels(N,)
    """
    model.eval()
    feats_list = []
    labels_list = []

    # 读取所有行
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
            with torch.no_grad():
                feat = model.get_embedding(img_tensor)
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
    完全向量化计算Rank-1，无probe内for循环
    gallery_feats: G × D, L2归一化
    gallery_labels: (G,)
    probe_feats: P × D, L2归一化
    probe_labels: (P,)
    return rank1_acc
    """
    # P×G 余弦相似度矩阵
    sim = probe_feats @ gallery_feats.T
    # 每行按相似度降序，得到gallery索引 P×G
    _, sort_idx = torch.sort(sim, dim=1, descending=True)
    # P×G：按相似度排序后的gallery标签
    sorted_g_labels = gallery_labels[sort_idx]
    # 取每个probe最相似的gallery标签（第一列）
    top1_label = sorted_g_labels[:, 0]
    # 与probe真实标签对比
    hit = (top1_label == probe_labels).float()
    rank1_acc = hit.mean().item()
    return rank1_acc


def get_rank1_with_threshold(gallery_feats, gallery_labels, probe_feats, probe_labels, threshold=0.0):
    """
    带阈值的Rank-1计算：如果最高相似度低于阈值，则拒绝识别
    """
    sim = probe_feats @ gallery_feats.T
    max_sim, max_idx = torch.max(sim, dim=1)

    # 低于阈值的视为错误
    valid_mask = max_sim >= threshold
    top1_label = gallery_labels[max_idx]
    hit = (top1_label == probe_labels) & valid_mask
    rank1_acc = hit.float().mean().item()
    return rank1_acc


def cross_dataset_eval(
        source_dataset, target_dataset, model_cls, model_name, num_classes,
        weights_root, data_root, gallery_name="val.txt", probe_name="test.txt",
        att_type="eca"
):
    """
    source_dataset: 训练集名称（权重所属）
    target_dataset: 测试集名称（gallery/probe所在）
    model_cls: 模型构造类/函数
    model_name: 字符串标识，用于找权重目录
    att_type: 注意力类型
    """
    # 权重路径：支持不同注意力类型
    weight_dir = os.path.join(weights_root, source_dataset, f"{model_name}_{att_type}", "ckpts")
    weight_path = os.path.join(weight_dir, "best.pth")

    # 如果best.pth不存在，尝试last.pth
    if not os.path.exists(weight_path):
        weight_path = os.path.join(weight_dir, "last.pth")

    gallery_txt = os.path.join(data_root, target_dataset, gallery_name)
    probe_txt = os.path.join(data_root, target_dataset, probe_name)

    print(f"\n{'=' * 70}")
    print(f"【Cross Test】{source_dataset} -> {target_dataset}")
    print(f"Model: {model_name} (att={att_type})")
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

    # build & load model
    model = model_cls(num_classes=num_classes, att_type=att_type).to(DEVICE)
    ckpt = torch.load(weight_path, map_location=DEVICE)

    if "model" in ckpt:
        model.load_state_dict(ckpt["model"])
    elif "state_dict" in ckpt:
        model.load_state_dict(ckpt["state_dict"])
    else:
        model.load_state_dict(ckpt)
    model.eval()

    gallery_feats, gallery_labels = txt_to_matrix(gallery_txt, model, DEVICE, transform)
    probe_feats, probe_labels = txt_to_matrix(probe_txt, model, DEVICE, transform)

    print(f"  Gallery: {gallery_feats.shape[0]} samples, {gallery_feats.shape[1]} dims")
    print(f"  Probe: {probe_feats.shape[0]} samples, {probe_feats.shape[1]} dims")

    rank1 = get_rank_vectorized(gallery_feats, gallery_labels, probe_feats, probe_labels)
    print(f"  ✅ Rank-1 = {rank1:.4f} ({rank1 * 100:.2f}%)")

    return {
        "source": source_dataset,
        "target": target_dataset,
        "model": model_name,
        "att_type": att_type,
        "rank1": rank1,
        "gallery_size": gallery_feats.shape[0],
        "probe_size": probe_feats.shape[0]
    }


# ===================== 写入CSV（追加模式） =====================
def write_result_to_csv(result, csv_path):
    """追加写入单条结果到CSV文件"""
    fieldnames = ["source", "target", "model", "att_type", "rank1", "gallery_size", "probe_size"]

    # 判断文件是否存在，决定是否写入header
    file_exists = os.path.exists(csv_path)

    with open(csv_path, "a", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(result)


# ===================== 主函数 =====================
def main():
    # 模型映射
    model_map = {
        "compnew": compnew
    }

    # 训练集对应的类别数
    source_num_classes = {
        "CASIA": 620,
        "COEP": 163,
        "Tongji": 600,
        "IITD": 460
    }

    # 注意力类型列表（与训练时一致）
    ATT_TYPES = ["se", "cbam", "eca", "triplet", "cot", "psa"]

    data_root = r"D:\PythonProject3\ctsnet\dataset\data_x_1_!"
    weights_root = r"D:\PythonProject3\ctsnet\work\compnew_weights_allattention"
    output_dir = r"D:\PythonProject3\ctsnet\work\result_attention"
    os.makedirs(output_dir, exist_ok=True)

    # CSV输出路径
    csv_out_path = os.path.join(output_dir, "cross_rank1_results_all_attentions.csv")

    # 测试配置：源数据集 -> 目标数据集列表
    test_configs = {
        "Tongji": ["CASIA", "COEP", "Tongji", "IITD"],
    }

    print("=" * 70)
    print("🔬 Cross-Dataset Evaluation with Different Attention Types")
    print("=" * 70)

    for src_ds, target_list in test_configs.items():
        for tgt_ds in target_list:
            for model_name, model_cls in model_map.items():
                num_cls = source_num_classes[src_ds]

                for att_type in ATT_TYPES:
                    print(f"\n{'=' * 70}")
                    print(f"Testing: {src_ds}->{tgt_ds} | {model_name} | att={att_type}")
                    print(f"{'=' * 70}")

                    try:
                        res = cross_dataset_eval(
                            source_dataset=src_ds,
                            target_dataset=tgt_ds,
                            model_cls=model_cls,
                            model_name=model_name,
                            num_classes=num_cls,
                            weights_root=weights_root,
                            data_root=data_root,
                            gallery_name="val.txt",
                            probe_name="test.txt",
                            att_type=att_type
                        )
                        # 立即追加写入CSV
                        write_result_to_csv(res, csv_out_path)
                        print(f"  💾 Result appended to CSV")
                    except FileNotFoundError as e:
                        print(f"  ⚠️  Skipping: {e}")
                        # 也记录失败结果
                        fail_res = {
                            "source": src_ds,
                            "target": tgt_ds,
                            "model": model_name,
                            "att_type": att_type,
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
                            "att_type": att_type,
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

    # 重新读取CSV统计
    all_rows = []
    if os.path.exists(csv_out_path):
        with open(csv_out_path, "r", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            all_rows = list(reader)

    # 按注意力类型统计平均Rank-1
    att_stats = {}
    for row in all_rows:
        if row["rank1"] != "None" and row["rank1"] is not None:
            rank1 = float(row["rank1"])
            att = row["att_type"]
            if att not in att_stats:
                att_stats[att] = {"sum": 0, "count": 0}
            att_stats[att]["sum"] += rank1
            att_stats[att]["count"] += 1

    if att_stats:
        print("\nAverage Rank-1 by Attention Type:")
        for att, stats in sorted(att_stats.items(), key=lambda x: x[1]["sum"] / x[1]["count"], reverse=True):
            avg = stats["sum"] / stats["count"]
            print(f"  {att.upper():<10}: {avg:.4f} ({avg * 100:.2f}%)")

        # 打印最佳结果
        best_rows = [r for r in all_rows if r["rank1"] != "None" and r["rank1"] is not None]
        if best_rows:
            best = max(best_rows, key=lambda x: float(x["rank1"]))
            print(f"\n🏆 Best Result:")
            print(f"  {best['source']}->{best['target']} | {best['model']} | att={best['att_type']}")
            print(f"  Rank-1: {float(best['rank1']):.4f} ({float(best['rank1']) * 100:.2f}%)")


if __name__ == "__main__":
    main()