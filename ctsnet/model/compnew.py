import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Parameter
import numpy as np
import math
import warnings

# ===================== 仅导入最优6种注意力模块 =====================
from model.attention.CBAM import CBAMBlock
from model.attention.CoTAttention import CoTAttention
from model.attention.ECAAttention import ECAAttention
from model.attention.PSA import PSA
from model.attention.SEAttention import SEAttention
from model.attention.TripletAttention import TripletAttention

# ===================== 精简注意力工厂函数 =====================
def get_attention_layer(att_name: str, channel: int, reduction: int = 1):
    name = att_name.lower()

    if name == "se":
        return SEAttention(channel=channel, reduction=reduction)
    elif name == "cbam":
        return CBAMBlock(channel=channel, reduction=reduction)
    elif name == "eca":
        return ECAAttention(kernel_size=3)
    elif name == "cot":
        return CoTAttention(dim=channel, kernel_size=3)
    elif name == "triplet":
        return TripletAttention()
    elif name == "psa":
        return PSA(channel=channel, reduction=reduction)
    else:
        raise NotImplementedError(f"Only support ['se','cbam','eca','cot','triplet','psa'], got {att_name}")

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

# ===================== 精简竞争块 =====================
class CompetitiveBlock_Mul_Ord_Comp(nn.Module):
    def __init__(self, channel_in, n_competitor, ksize, stride, padding, weight,
                 init_ratio=1, o1=32, o2=12, att_type="cot"):
        super().__init__()

        self.channel_in = channel_in
        self.n_competitor = n_competitor
        self.init_ratio = init_ratio

        self.gabor_conv2d = GaborConv2d(channel_in=channel_in, channel_out=n_competitor,
                                        kernel_size=ksize, stride=2,
                                        padding=ksize // 2, init_ratio=init_ratio)
        self.gabor_conv2d2 = GaborConv2d(channel_in=n_competitor, channel_out=n_competitor,
                                         kernel_size=ksize, stride=2,
                                         padding=ksize // 2, init_ratio=init_ratio)

        self.argmax = nn.Softmax(dim=1)
        self.argmax_x = nn.Softmax(dim=2)
        self.argmax_y = nn.Softmax(dim=3)

        self.conv1_1 = nn.Conv2d(n_competitor, o1 // 2, 5, 2, 0)
        self.conv2_1 = nn.Conv2d(n_competitor, o1 // 2, 5, 2, 0)
        self.maxpool = nn.MaxPool2d(2, 2)

        # 只传通道数，简化调用
        att_module = get_attention_layer(att_type, channel=n_competitor, reduction=1)
        self.att1 = att_module
        self.att2 = att_module

        self.weight_chan = weight
        self.weight_spa = (1 - weight) / 2

    def forward(self, x):
        # 一阶Gabor分支
        x = self.gabor_conv2d(x)
        x1_1 = self.argmax(x)
        x1_2 = self.argmax_x(x)
        x1_3 = self.argmax_y(x)
        x_1 = self.weight_chan * x1_1 + self.weight_spa * (x1_2 + x1_3)

        x_1 = self.att1(x_1)
        x_1 = self.conv1_1(x_1)
        x_1 = self.maxpool(x_1)

        # 二阶Gabor分支
        x = self.gabor_conv2d2(x)
        x2_1 = self.argmax(x)
        x2_2 = self.argmax_x(x)
        x2_3 = self.argmax_y(x)
        x_2 = self.weight_chan * x2_1 + self.weight_spa * (x2_2 + x2_3)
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
    def __init__(self, num_classes, weight=0.5, att_type="cbam"):
        super().__init__()
        self.num_classes = num_classes
        self.att_type = att_type

        self.cb1 = CompetitiveBlock_Mul_Ord_Comp(
            channel_in=1, n_competitor=9, ksize=35, stride=3, padding=17,
            init_ratio=1, weight=weight, att_type=att_type
        )
        self.cb2 = CompetitiveBlock_Mul_Ord_Comp(
            channel_in=1, n_competitor=36, ksize=17, stride=3, padding=8,
            init_ratio=0.5, o2=24, weight=weight, att_type=att_type
        )
        self.cb3 = CompetitiveBlock_Mul_Ord_Comp(
            channel_in=1, n_competitor=9, ksize=7, stride=3, padding=3,
            init_ratio=0.25, weight=weight, att_type=att_type
        )

        self.fc = torch.nn.Linear(13152, 4096)
        self.fc1 = torch.nn.Linear(4096, 2048)
        self.drop = torch.nn.Dropout(p=0.5)
        self.arclayer_ = ArcMarginProduct(2048, num_classes, s=30, m=0.5, easy_margin=False)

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

# ===================== 一键测试6种最优注意力 =====================
if __name__ == "__main__":
    best_att_list = [ "cbam", "eca", "cot", "triplet", "psa"]
    print("="*70)
    print("Test 6 Optimal Attention for Palmprint Recognition")
    print("="*70)

    for att in best_att_list:
        print(f"\n[Test] Attention = {att}")
        try:
            net = compnew(num_classes=600, weight=0.8, att_type=att)
            inp = torch.randn(1, 1, 128, 128)
            net.eval()
            with torch.no_grad():
                pred, feat = net(inp)
            print(f"✅  Output: {pred.shape}, Feature: {feat.shape}")
        except Exception as err:
            print(f"❌  Failed: {str(err)}")

    print("\n" + "="*70)
    print("All optimal attention test finished.")