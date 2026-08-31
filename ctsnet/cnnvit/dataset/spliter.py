"""
@FileName   dataset_splitter
@Author  24
@Date    2026/08/02
@Version 1.6.0
freedom is the oxygen of the soul.
Function: Generic dataset splitter.
Mixed mode: per class fixed val=1, remaining split train:test=9:1, test minimal 1.
Export train.txt / val.txt / test.txt per‑dataset.
Global summary info saved in script root: split_summary_info.txt
"""
import os

IMAGE_SUFFIX = (".png", ".jpg", ".jpeg", ".bmp", ".tiff")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
GLOBAL_SUMMARY_PATH = os.path.join(SCRIPT_DIR, "split_summary_info.txt")

# ===================== 批量数据集配置 =====================
DATASET_LIST = [
    {
        "name": "Tongji",
        "src": r"D:\palmprintrecognition\dataset\Tongji",
        "dst_root": os.path.join(SCRIPT_DIR, "Tongji")
    },
    {
        "name": "REST",
        "src": r"D:\palmprintrecognition\dataset\REST_dataset_pklnet_extracted_roi",
        "dst_root": os.path.join(SCRIPT_DIR, "REST")
    },
    {
        "name": "IITD",
        "src": r"D:\palmprintrecognition\dataset\IITD_dataset_official_renamed",
        "dst_root": os.path.join(SCRIPT_DIR, "IITD")
    },
    {
        "name": "COEP",
        "src": r"D:\palmprintrecognition\dataset\COEP_dataset_pklnet_extracted_roi",
        "dst_root": os.path.join(SCRIPT_DIR, "COEP")
    },
    {
        "name": "CASIA",
        "src": r"D:\palmprintrecognition\dataset\CASIA_dataset_pklnet_extracted_roi",
        "dst_root": os.path.join(SCRIPT_DIR, "CASIA")
    }
]

PER_CLASS_VAL = 1
TRAIN_TEST_RATIO = (20, 1)
MIN_TEST_PER_CLASS = 1
# ==========================================================


class DatasetSplitter:
    def __init__(self, data_path, root_path):
        self.data_path = data_path
        self.root_path = root_path
        os.makedirs(self.root_path, exist_ok=True)

        self.save_train = os.path.join(self.root_path, 'train.txt')
        self.save_val = os.path.join(self.root_path, 'val.txt')
        self.save_test = os.path.join(self.root_path, 'test.txt')

    def split_by_class(self):
        data_train = []
        data_val = []
        data_test = []
        class_info = []
        folder2label = {}

        def scan_dir(root_dir):
            sub_names = sorted(os.listdir(root_dir))
            for sub_name in sub_names:
                sub_path = os.path.join(root_dir, sub_name)
                if not os.path.isdir(sub_path) or sub_name == ".DS_Store":
                    continue
                if sub_name not in folder2label:
                    folder2label[sub_name] = len(folder2label)
                cls_id = folder2label[sub_name]

                img_names = sorted(os.listdir(sub_path))
                img_list = []
                for img_name in img_names:
                    if img_name == ".DS_Store":
                        continue
                    img_full = os.path.join(sub_path, img_name)
                    if os.path.isdir(img_full):
                        continue
                    if not img_name.lower().endswith(IMAGE_SUFFIX):
                        continue
                    img_list.append(img_full)
                n_total = len(img_list)
                if n_total == 0:
                    continue

                ptr = 0
                # step1: take val fixed 1
                take_val = min(PER_CLASS_VAL, n_total)
                val_part = img_list[ptr:ptr + take_val]
                ptr += take_val
                remain_samples = img_list[ptr:]
                n_remain = len(remain_samples)

                # step2: remain split train:test =9:1, test >=1
                if n_remain <= 0:
                    train_part = []
                    test_part = []
                else:
                    sum_rt = sum(TRAIN_TEST_RATIO)
                    test_calc = int(n_remain * TRAIN_TEST_RATIO[1] / sum_rt)
                    take_test = max(MIN_TEST_PER_CLASS, test_calc)
                    take_test = min(take_test, n_remain)
                    test_part = remain_samples[-take_test:]
                    train_part = remain_samples[:-take_test]

                for p in train_part:
                    data_train.append((p, cls_id))
                for p in val_part:
                    data_val.append((p, cls_id))
                for p in test_part:
                    data_test.append((p, cls_id))
                class_info.append((cls_id, len(train_part), len(val_part), len(test_part)))

        scan_dir(self.data_path)

        with open(self.save_train, "w", encoding="utf-8") as f:
            for path, lbl in data_train:
                f.write(f"{path} {lbl}\n")
        with open(self.save_val, "w", encoding="utf-8") as f:
            for path, lbl in data_val:
                f.write(f"{path} {lbl}\n")
        with open(self.save_test, "w", encoding="utf-8") as f:
            for path, lbl in data_test:
                f.write(f"{path} {lbl}\n")

        return len(data_train), len(data_val), len(data_test), class_info

    def run(self):
        return self.split_by_class()


if __name__ == '__main__':
    global_summary_lines = []

    for ds_cfg in DATASET_LIST:
        print(f"\n==== Process dataset: {ds_cfg['name']} ====")
        splitter = DatasetSplitter(
            data_path=ds_cfg["src"],
            root_path=ds_cfg["dst_root"]
        )
        tr_cnt, va_cnt, te_cnt, cls_info = splitter.run()
        print(f"Done | train:{tr_cnt}, val:{va_cnt}, test:{te_cnt}")
        print(f"Output dir: {ds_cfg['dst_root']}")

        global_summary_lines.append(f"==== Dataset: {ds_cfg['name']} ====")
        global_summary_lines.append(f"total_train={tr_cnt}, total_val={va_cnt}, total_test={te_cnt}")
        global_summary_lines.append("class_id train val test")
        for cid, tr, va, te in cls_info:
            global_summary_lines.append(f"{cid} {tr} {va} {te}")
        global_summary_lines.append("")

    # 全部处理完成，写入当前脚本目录汇总文件
    with open(GLOBAL_SUMMARY_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(global_summary_lines))

    print(f"\n✅ All datasets split finished. Global summary -> {GLOBAL_SUMMARY_PATH}")