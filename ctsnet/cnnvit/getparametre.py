import os
import csv
import torch
from thop import profile
from ctsnet.model.CompNet import GaborConv2d

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# ========== 自定义钩子：统计GaborConv2d内部MAC ==========
def count_learnable_gabor(module, inputs, outputs):
    """
    custom_ops hook for GaborConv2d
    inputs: tuple, inputs[0] 输入特征 (B,Cin,H,W)
    outputs: 输出特征 (B, Cout, Hout, Wout)
    """
    x = inputs[0]
    y = outputs
    B, Cin, H_in, W_in = x.shape
    B, Cout, H_out, W_out = y.shape
    Kh, Kw = module.kernel_size, module.kernel_size
    groups = 1
    macs = B * Cout * H_out * W_out * (Cin // groups) * Kh * Kw
    module.total_ops += macs


def count_parameters(model):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_m = total_params / 1e6
    trainable_m = trainable_params / 1e6
    return total_m, trainable_m


def count_macs_params(model, input_size, custom_ops):
    dummy_input = torch.randn(*input_size).to(DEVICE)
    macs, params = profile(model, inputs=(dummy_input,), verbose=False, custom_ops=custom_ops)
    macs_g = macs / 1e9
    params_m = params / 1e6
    return macs_g, params_m


if __name__ == "__main__":
    from ctsnet.model import *
    from MobileNetV3 import mobilenetv3
    from convnextv2 import ConvNeXtV2
    from ctsnet.cnnvit.efficientnet import EfficientNet
    from inceptionv3 import InceptionV3
    from resnet import ResNet18
    from ShuffleTransformer import ShuffleTransformer
    from swin_transformer_v2 import SwinTransformerV2

    custom_ops_dict = {
        GaborConv2d: count_learnable_gabor
    }

    model_map = {
        "resnet18": {"cls": ResNet18, "input_shape": (1, 3, 224, 224)},
        "efficientnet": {"cls": EfficientNet, "input_shape": (1, 3, 224, 224)},
        "convnextv2": {"cls": ConvNeXtV2, "input_shape": (1, 3, 224, 224)},
        "inceptionv3": {"cls": InceptionV3, "input_shape": (1, 3, 299, 299)},
        "mobilenetv3": {"cls": mobilenetv3, "input_shape": (1, 3, 224, 224)},
        "shuffletransformer": {"cls": ShuffleTransformer, "input_shape": (1, 3, 224, 224)},
        "swinv2": {"cls": SwinTransformerV2, "input_shape": (1, 1, 128, 128)},
    }

    output_dir = r"D:\PythonProject3\ctsnet\cnnvit"
    os.makedirs(output_dir, exist_ok=True)
    param_csv_path = os.path.join(output_dir, "parameter_num.csv")
    param_records = []

    # 论文显示别名映射
    pretty_name = {
        "resnet18": "ResNet‑18",
        "efficientnet": "EfficientNet",
        "convnextv2": "ConvNeXt‑V2",
        "inceptionv3": "Inception‑V3",
        "mobilenetv3": "MobileNet‑V3",
        "shuffletransformer": "Shuffle‑Transformer",
        "swinv2": "Swin‑V2"
    }

    for model_name, cfg in model_map.items():
        model_cls = cfg["cls"]
        inp_shape = cfg["input_shape"]
        # 实例化，掌纹识别类别数100
        dummy_model = model_cls(num_classes=100).to(DEVICE)
        dummy_model.eval()

        total_m, train_m = count_parameters(dummy_model)
        macs_g, _ = count_macs_params(dummy_model, input_size=inp_shape, custom_ops=custom_ops_dict)

        param_records.append({
            "model_name": model_name,
            "pretty_name": pretty_name[model_name],
            "total_params_M": round(total_m, 4),
            "trainable_params_M": round(train_m, 4),
            "MAC_G": round(macs_g, 4)
        })
        print(f"{model_name:18s} | Total: {total_m:.2f} M | Trainable: {train_m:.2f} M | MAC: {macs_g:.3f} GMac")
        del dummy_model
        torch.cuda.empty_cache()

    with open(param_csv_path, "w", newline="", encoding="utf-8-sig") as f:
        fieldnames = ["model_name", "pretty_name", "total_params_M", "trainable_params_M", "MAC_G"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(param_records)

    print(f"\n参数量 & MAC结果已保存至: {param_csv_path}")

    print("\n===== LaTeX booktabs Table =====")
    print(r"\begin{table}[htbp]")
    print(r"\centering")
    print(r"\caption{Model parameters and computational complexity.}")
    print(r"\begin{tabular}{lccc}")
    print(r"\toprule")
    print(r"Model & Params(M) & Trainable(M) & MAC(GMac) \\")
    print(r"\midrule")
    for rec in param_records:
        print(f"{rec['pretty_name']} & {rec['total_params_M']:.2f} & {rec['trainable_params_M']:.2f} & {rec['MAC_G']:.3f} \\\\")
    print(r"\bottomrule")
    print(r"\end{tabular}")
    print(r"\label{tab:model_complexity}")
    print(r"\end{table}")