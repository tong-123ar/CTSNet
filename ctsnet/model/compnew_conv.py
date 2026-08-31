import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Parameter
import numpy as np
import math
import warnings
from functools import partial

# ===================== 导入6种卷积模块 =====================
from model.conv.CondConv import CondConv
from model.conv.DepthwiseSeparableConvolution import DepthwiseSeparableConvolution
from model.conv.DynamicConv import DynamicConv
from model.conv.HorNet import gnconv, Block, HorNet
from model.conv.Involution import Involution
from model.conv.MBConv import MBConvBlock
from model.attention.ECAAttention import ECAAttention


# ===================== GaborConv2d 不变 =====================
class GaborConv2d(nn.Module):
    def __init__(self, channel_in, channel_out, kernel_size, stride=1, padding=0, init_ratio=1):
        super(GaborConv2d, self).__init__()
        self.channel_in = channel_in
        self.channel_out = channel_out
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.init_ratio = init_ratio
        self.kernel = 0

        if init_ratio <= 0:
            init_ratio = 1.0

        self._SIGMA = 9.2 * self.init_ratio
        self._FREQ = 0.057 / self.init_ratio
        self._GAMMA = 2.0

        self.gamma = nn.Parameter(torch.FloatTensor([self._GAMMA]), requires_grad=True)
        self.sigma = nn.Parameter(torch.FloatTensor([self._SIGMA]), requires_grad=True)
        self.theta = nn.Parameter(
            torch.arange(0, channel_out).float() * math.pi / channel_out,
            requires_grad=False
        )
        self.f = nn.Parameter(torch.FloatTensor([self._FREQ]), requires_grad=True)
        self.psi = nn.Parameter(torch.FloatTensor([0]), requires_grad=False)

    def genGaborBank(self, kernel_size, channel_in, channel_out, sigma, gamma, theta, f, psi):
        xmax = kernel_size // 2
        ymax = kernel_size // 2
        xmin = -xmax
        ymin = -ymax
        ksize = xmax - xmin + 1
        y_0 = torch.arange(ymin, ymax + 1).float()
        x_0 = torch.arange(xmin, xmax + 1).float()

        y = y_0.view(1, -1).repeat(channel_out, channel_in, ksize, 1)
        x = x_0.view(-1, 1).repeat(channel_out, channel_in, 1, ksize)
        x = x.float().to(sigma.device)
        y = y.float().to(sigma.device)

        x_theta = x * torch.cos(theta.view(-1, 1, 1, 1)) + y * torch.sin(theta.view(-1, 1, 1, 1))
        y_theta = -x * torch.sin(theta.view(-1, 1, 1, 1)) + y * torch.cos(theta.view(-1, 1, 1, 1))

        gb = -torch.exp(
            -0.5 * ((gamma * x_theta) ** 2 + y_theta ** 2) / (8 * sigma.view(-1, 1, 1, 1) ** 2)) \
             * torch.cos(2 * math.pi * f.view(-1, 1, 1, 1) * x_theta + psi.view(-1, 1, 1, 1))

        gb = gb - gb.mean(dim=[2, 3], keepdim=True)
        return gb

    def forward(self, x):
        kernel = self.genGaborBank(self.kernel_size, self.channel_in, self.channel_out,
                                   self.sigma, self.gamma, self.theta, self.f, self.psi)
        self.kernel = kernel
        out = F.conv2d(x, kernel, stride=self.stride, padding=self.padding)
        return out


# ===================== 卷积工厂函数 =====================
def get_conv_layer(conv_type: str, in_channels: int, out_channels: int,
                   kernel_size: int = 3, stride: int = 1, padding: int = 0,
                   **kwargs):
    """
    获取卷积模块
    支持: 'condconv', 'dsconv', 'dynamicconv', 'hornet', 'involution', 'mbconv', 'conv2d'
    """
    conv_type = conv_type.lower()

    if conv_type == "conv2d":
        return nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding,
                         bias=kwargs.get('bias', False))

    elif conv_type == "condconv":
        return CondConv(in_planes=in_channels, out_planes=out_channels,
                        kernel_size=kernel_size, stride=stride, padding=padding,
                        bias=kwargs.get('bias', False))

    elif conv_type == "dsconv":
        return DepthwiseSeparableConvolution(in_channels, out_channels,
                                             kernel_size=kernel_size, stride=stride)

    elif conv_type == "dynamicconv":
        return DynamicConv(in_planes=in_channels, out_planes=out_channels,
                           kernel_size=kernel_size, stride=stride, padding=padding,
                           bias=kwargs.get('bias', False))

    elif conv_type == "hornet":
        from model.conv.HorNet import gnconv as gnconv_module
        return gnconv_module(dim=in_channels, order=kwargs.get('order', 1),
                             s=kwargs.get('s', 1.0 / 3.0))

    elif conv_type == "involution":
        return Involution(kernel_size=kernel_size, in_channel=in_channels,
                          stride=stride)

    elif conv_type == "mbconv":
        image_size = kwargs.get('image_size', 128)
        return MBConvBlock(ksize=kernel_size, input_filters=in_channels,
                           output_filters=out_channels, image_size=image_size)

    else:
        raise NotImplementedError(
            f"Support: 'conv2d','condconv','dsconv','dynamicconv','hornet','involution','mbconv', got {conv_type}")


# ===================== 竞争块（支持指定第一个分支的卷积类型） =====================
class CompetitiveBlock_Mul_Ord_Comp(nn.Module):
    def __init__(self, channel_in, n_competitor, ksize, stride, padding, weight,
                 init_ratio=1, o1=32, o2=12,
                 conv_type_first="conv2d", conv_type_second="conv2d"):
        """
        Args:
            conv_type_first: 第一个分支使用的卷积类型
            conv_type_second: 第二个分支使用的卷积类型
            支持: 'conv2d', 'condconv', 'dsconv', 'dynamicconv', 'hornet', 'involution', 'mbconv'
        """
        super().__init__()

        self.channel_in = channel_in
        self.n_competitor = n_competitor
        self.init_ratio = init_ratio
        self.conv_type_first = conv_type_first
        self.conv_type_second = conv_type_second

        # 一阶Gabor分支
        self.gabor_conv2d = GaborConv2d(
            channel_in=channel_in,
            channel_out=n_competitor,
            kernel_size=ksize,
            stride=2,
            padding=ksize // 2,
            init_ratio=init_ratio
        )

        # 第一个分支的卷积层（可变）
        if conv_type_first.lower() == "hornet":
            self.conv_branch1 = get_conv_layer(
                conv_type_first,
                in_channels=n_competitor,
                out_channels=n_competitor,
                kernel_size=3,
                order=2,
                s=1.0 / 3.0
            )
        elif conv_type_first.lower() == "involution":
            self.conv_branch1 = get_conv_layer(
                conv_type_first,
                in_channels=n_competitor,
                out_channels=n_competitor,
                kernel_size=ksize,
                stride=1,
                padding=padding
            )
        else:
            self.conv_branch1 = get_conv_layer(
                conv_type_first,
                in_channels=n_competitor,
                out_channels=n_competitor,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False
            )

        # 二阶Gabor分支
        self.gabor_conv2d2 = GaborConv2d(
            channel_in=n_competitor,
            channel_out=n_competitor,
            kernel_size=ksize,
            stride=2,
            padding=ksize // 2,
            init_ratio=init_ratio
        )

        # 第二个分支的卷积层（固定为conv2d，因为cb3的第二个分支保持不变）
        if conv_type_second.lower() == "hornet":
            self.conv_branch2 = get_conv_layer(
                conv_type_second,
                in_channels=n_competitor,
                out_channels=n_competitor,
                kernel_size=3,
                order=3,
                s=1.0 / 3.0
            )
        elif conv_type_second.lower() == "involution":
            self.conv_branch2 = get_conv_layer(
                conv_type_second,
                in_channels=n_competitor,
                out_channels=n_competitor,
                kernel_size=ksize,
                stride=1,
                padding=padding
            )
        else:
            self.conv_branch2 = get_conv_layer(
                conv_type_second,
                in_channels=n_competitor,
                out_channels=n_competitor,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False
            )

        # Softmax 用于竞争
        self.argmax = nn.Softmax(dim=1)
        self.argmax_x = nn.Softmax(dim=2)
        self.argmax_y = nn.Softmax(dim=3)

        # 后续卷积层
        self.conv1_1 = nn.Conv2d(n_competitor, o1 // 2, 5, 2, 0)
        self.conv2_1 = nn.Conv2d(n_competitor, o1 // 2, 5, 2, 0)
        self.maxpool = nn.MaxPool2d(2, 2)

        # ECA注意力
        self.att1 = ECAAttention(kernel_size=3)
        self.att2 = ECAAttention(kernel_size=3)

        self.weight_chan = weight
        self.weight_spa = (1 - weight) / 2

    def forward(self, x):
        # 一阶Gabor分支（使用可变卷积）
        x = self.gabor_conv2d(x)
        x1_1 = self.argmax(x)
        x1_2 = self.argmax_x(x)
        x1_3 = self.argmax_y(x)
        x_1 = self.weight_chan * x1_1 + self.weight_spa * (x1_2 + x1_3)

        if self.conv_type_first.lower() == "hornet":
            x_1 = self.conv_branch1(x_1)
        else:
            x_1 = self.conv_branch1(x_1)
        x_1 = self.att1(x_1)
        x_1 = self.conv1_1(x_1)
        x_1 = self.maxpool(x_1)

        # 二阶Gabor分支（使用conv2d）
        x = self.gabor_conv2d2(x)
        x2_1 = self.argmax(x)
        x2_2 = self.argmax_x(x)
        x2_3 = self.argmax_y(x)
        x_2 = self.weight_chan * x2_1 + self.weight_spa * (x2_2 + x2_3)

        if self.conv_type_second.lower() == "hornet":
            x_2 = self.conv_branch2(x_2)
        else:
            x_2 = self.conv_branch2(x_2)
        x_2 = self.att2(x_2)
        x_2 = self.conv2_1(x_2)
        x_2 = self.maxpool(x_2)

        xx = torch.cat((x_1.view(x_1.shape[0], -1), x_2.view(x_2.shape[0], -1)), dim=1)
        return xx


# ===================== ArcMarginProduct 不变 =====================
class ArcMarginProduct(nn.Module):
    def __init__(self, in_features, out_features, s=30.0, m=0.50, easy_margin=False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.s = s
        self.m = m
        self.weight = Parameter(torch.FloatTensor(out_features, in_features))
        nn.init.xavier_uniform_(self.weight)
        self.easy_margin = easy_margin
        self.cos_m = math.cos(m)
        self.sin_m = math.sin(m)
        self.th = math.cos(math.pi - m)
        self.mm = math.sin(math.pi - m) * m

    def forward(self, input, label=None):
        if self.training:
            assert label is not None
            cosine = F.linear(F.normalize(input), F.normalize(self.weight))
            sine = torch.sqrt((1.0 - torch.pow(cosine, 2)).clamp(0, 1))
            phi = cosine * self.cos_m - sine * self.sin_m
            if self.easy_margin:
                phi = torch.where(cosine > 0, phi, cosine)
            else:
                phi = torch.where(cosine > self.th, phi, cosine - self.mm)
            one_hot = torch.zeros(cosine.size(), device=cosine.device)
            one_hot.scatter_(1, label.view(-1, 1).long(), 1)
            output = (one_hot * phi) + ((1.0 - one_hot) * cosine)
            output *= self.s
        else:
            cosine = F.linear(F.normalize(input), F.normalize(self.weight))
            output = self.s * cosine
        return output


# ===================== compnew 主网络 =====================
class compnew(torch.nn.Module):
    def __init__(self, num_classes, weight=0.5, conv_type="conv2d"):
        """
        Args:
            cb3_conv_type: 只替换cb3第一个分支的卷积类型
            支持: 'conv2d', 'condconv', 'dsconv', 'dynamicconv', 'hornet', 'involution', 'mbconv'
        """
        super().__init__()
        self.num_classes = num_classes
        self.cb3_conv_type = conv_type

        # ===== 大尺度 (cb1): 两个分支都是 conv2d =====
        self.cb1 = CompetitiveBlock_Mul_Ord_Comp(
            channel_in=1, n_competitor=9, ksize=35, stride=3, padding=17,
            init_ratio=1, weight=weight,
            conv_type_first="conv2d",
            conv_type_second="conv2d"
        )

        # ===== 中尺度 (cb2): 两个分支都是 conv2d =====
        self.cb2 = CompetitiveBlock_Mul_Ord_Comp(
            channel_in=1, n_competitor=36, ksize=17, stride=3, padding=8,
            init_ratio=0.5, o2=24, weight=weight,
            conv_type_first="conv2d",
            conv_type_second="conv2d"
        )

        # ===== 小尺度 (cb3): 只替换第一个分支 =====
        self.cb3 = CompetitiveBlock_Mul_Ord_Comp(
            channel_in=1, n_competitor=9, ksize=7, stride=3, padding=3,
            init_ratio=0.25, weight=weight,
            conv_type_first=conv_type,  # 可变
            conv_type_second="conv2d"       # 固定为 conv2d
        )

        self.fc = torch.nn.Linear(13152, 4096)
        self.fc1 = torch.nn.Linear(4096, 1024)
        self.drop = torch.nn.Dropout(p=0.5)
        self.arclayer_ = ArcMarginProduct(1024, num_classes, s=30, m=0.5, easy_margin=False)

    def forward(self, x, y=None):
        x1 = self.cb1(x)
        x2 = self.cb2(x)
        x3 = self.cb3(x)
        x = torch.cat((x1, x2, x3), dim=1)

        x_fc = self.fc(x)
        x = self.fc1(x_fc)
        fe = torch.cat((x_fc, x), dim=1)
        x = self.drop(x)
        out = self.arclayer_(x, y)
        return out, F.normalize(fe, dim=-1)

    def get_embedding(self, x):
        x1 = self.cb1(x)
        x2 = self.cb2(x)
        x3 = self.cb3(x)
        x1 = x1.view(x1.shape[0], -1)
        x2 = x2.view(x2.shape[0], -1)
        x3 = x3.view(x3.shape[0], -1)
        x = torch.cat((x1, x2, x3), dim=1)
        x = self.fc(x)
        x = self.fc1(x)
        x = x / torch.norm(x, p=2, dim=1, keepdim=True)
        return x


# ===================== 遍历测试6种卷积（只替换cb3的第一个分支） =====================
if __name__ == "__main__":
    conv_list = ["conv2d", "condconv", "dsconv", "dynamicconv", "hornet", "involution", "mbconv"]

    print("=" * 70)
    print("实验: 只替换 cb3 的第一个卷积层，其他层保持不变")
    print("=" * 70)

    results = []
    for conv_type in conv_list:
        print(f"\n[实验] cb3 第一个分支使用: {conv_type}")
        try:
            net = compnew(num_classes=600, weight=0.8, conv_type=conv_type)
            inp = torch.randn(1, 1, 128, 128)
            net.eval()
            with torch.no_grad():
                pred, feat = net(inp)
            print(f"✅  成功! Output: {pred.shape}, Feature: {feat.shape}")
            results.append((conv_type, "✅ 成功"))

            print(f"    cb1 第一个分支: {net.cb1.conv_type_first}, 第二个分支: {net.cb1.conv_type_second}")
            print(f"    cb2 第一个分支: {net.cb2.conv_type_first}, 第二个分支: {net.cb2.conv_type_second}")
            print(f"    cb3 第一个分支: {net.cb3.conv_type_first}, 第二个分支: {net.cb3.conv_type_second}")
        except Exception as err:
            print(f"❌  失败: {str(err)}")
            results.append((conv_type, f"❌ 失败: {str(err)}"))

    print("\n" + "=" * 70)
    print("实验结果汇总:")
    for conv_type, status in results:
        print(f"  {conv_type}: {status}")
    print("=" * 70)