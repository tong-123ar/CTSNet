import math
import torch.nn.functional as F
from torch.nn import Parameter
from torch import nn
from einops import rearrange, repeat
from einops.layers.torch import Rearrange
import torch


class GaborConv2d(nn.Module):
    """
    Learnable Gabor Convolution (LGC) layer.
    Restriction: input channel must be 1.
    """
    def __init__(self, channel_in, channel_out, kernel_size, stride=1, padding=0, init_ratio=1):
        super(GaborConv2d, self).__init__()
        self.channel_in = channel_in
        self.channel_out = channel_out
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.init_ratio = init_ratio if init_ratio > 0 else 1.0

        self._SIGMA = 9.2 * self.init_ratio
        self._FREQ = 0.057 / self.init_ratio
        self._GAMMA = 2.0

        self.gamma = nn.Parameter(torch.FloatTensor([self._GAMMA]), requires_grad=True)
        self.sigma = nn.Parameter(torch.FloatTensor([self._SIGMA]), requires_grad=True)
        self.theta = nn.Parameter(
            torch.FloatTensor(torch.arange(0, channel_out).float()) * math.pi / channel_out,
            requires_grad=False
        )
        self.f = nn.Parameter(torch.FloatTensor([self._FREQ]), requires_grad=True)
        self.psi = nn.Parameter(torch.FloatTensor([0]), requires_grad=False)
        self.kernel = 0

    def genGaborBank(self, kernel_size, channel_in, channel_out, sigma, gamma, theta, f, psi):
        """Generate learnable Gabor filter bank."""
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
        # 修复：补齐全部7个参数，最后加上 self.psi
        kernel = self.genGaborBank(
            self.kernel_size,
            self.channel_in,
            self.channel_out,
            self.sigma,
            self.gamma,
            self.theta,
            self.f,
            self.psi
        )
        self.kernel = kernel
        out = F.conv2d(x, kernel, stride=self.stride, padding=self.padding)
        return out


class SELayer(nn.Module):
    def __init__(self, channel, reduction=1):
        super(SELayer, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


class CompetitiveBlock(nn.Module):
    """
    Competitive Block (CB) = LGC + soft-argmax + PPU downstream conv head.
    If if_second=True, apply two-branch Gabor and concatenate competitive maps.
    """
    def __init__(self, channel_in, n_competitor, ksize, stride, padding,
                 init_ratio=1, o1=32, o2=24, if_second=False):
        super(CompetitiveBlock, self).__init__()
        assert channel_in == 1
        self.if_second = if_second
        self.channel_in = 1
        self.n_competitor = n_competitor
        self.init_ratio = init_ratio
        self.weight_chan = 0.5
        self.weight_spa = (1-self.weight_chan)/2

        self.gabor_conv2d_1 = GaborConv2d(
            channel_in=1, channel_out=n_competitor,
            kernel_size=ksize, stride=stride, padding=padding, init_ratio=init_ratio
        )
        self.gabor_conv2d_2 = GaborConv2d(
            channel_in=n_competitor, channel_out=n_competitor,
            kernel_size=ksize, stride=1, padding=ksize//2, init_ratio=init_ratio
        )
        self.argmax = nn.Softmax(dim=1)
        self.argmax_x = nn.Softmax(dim=2)
        self.argmax_y = nn.Softmax(dim=3)

        self.se1 = SELayer(n_competitor)
        self.se2 = SELayer(n_competitor)

        self.conv1 = nn.Conv2d(n_competitor, o2, 5, 2, 0)
        self.maxpool = nn.MaxPool2d(2, 2)
        self.conv1_2 = nn.Conv2d(n_competitor, o1, 5, 1, 0)
        self.conv2_2 = nn.Conv2d(o1, o2, 1, 1, 0)

    def forward(self, x):
        x = self.gabor_conv2d_1(x)
        x1_1 = self.argmax(x)
        x1_2 = self.argmax_x(x)
        x1_3 = self.argmax_y(x)
        x_1 = self.weight_chan * x1_1 + self.weight_spa * (x1_2 + x1_3)
        x_1 = self.se1(x_1)
        if self.if_second:
            x = self.gabor_conv2d_2(x)
            x2_1 = self.argmax(x)
            x2_2 = self.argmax_x(x)
            x2_3 = self.argmax_y(x)
            x_2 = self.weight_chan * x2_1 + self.weight_spa * (x2_2 + x2_3)
            x_2 = self.se2(x_2)
            x = self.conv1_2(x_2)
            x = self.maxpool(x)
            x = self.conv2_2(x)
            return x
        x_1 = self.conv1(x_1)
        x_1 = self.maxpool(x_1)
        return x_1


# helpers
def pair(t):
    return t if isinstance(t, tuple) else (t, t)


# MLP
class FeedForward(nn.Module):
    def __init__(self, dim, dim_for_mlp, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim_for_mlp),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_for_mlp, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)


# Attention
class Attention(nn.Module):
    def __init__(self, dim, heads, dim_for_head, dropout=0.1):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.dim_for_head = dim_for_head
        self.scale = dim_for_head ** -0.5
        self.norm = nn.LayerNorm(dim)
        self.to_qkv = nn.Linear(dim, dim_for_head * heads * 3, bias=False)
        self.project_out = not (heads == 1 and dim_for_head == dim)
        self.to_out = nn.Sequential(
            nn.Linear(dim_for_head * heads, dim),
            nn.Dropout(dropout)
        ) if self.project_out else nn.Identity()
        self.dropout = nn.Dropout(dropout)
        self.attend = nn.Softmax(dim=-1)

    def forward(self, x):
        x = self.norm(x)
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.heads), qkv)
        dots = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = self.attend(dots)
        attn = self.dropout(attn)
        out = torch.matmul(attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')
        return self.to_out(out)


# Transformer
class Transformer(nn.Module):
    def __init__(self, dim, depth, heads, dim_for_head, dim_for_mlp, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList([])
        self.norm = nn.LayerNorm(dim)
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                Attention(dim, heads, dim_for_head, dropout),
                FeedForward(dim, dim_for_mlp, dropout)
            ]))

    def forward(self, x):
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x
        return self.norm(x)


# ViT 类保留但本次模型未使用
class ViT(nn.Module):
    def __init__(self, *, image_size, patch_size, channels, num_classes, depth, heads,
                 dim, dim_for_head, dim_for_mlp, pool='cls', dropout=0.1, emb_dropout=0.1):
        super().__init__()
        image_height, image_width = pair(image_size)
        patch_height, patch_width = pair(patch_size)
        assert image_height % patch_height == 0 and image_width % patch_width == 0
        num_patches = (image_height // patch_height) * (image_width // patch_width)
        patch_dim = channels * patch_height * patch_width
        self.to_patch_embedding = nn.Sequential(
            Rearrange('b c (h p1) (w p2) -> b (h w) (p1 p2 c)', p1=patch_height, p2=patch_width),
            nn.LayerNorm(patch_dim),
            nn.Linear(patch_dim, dim),
            nn.LayerNorm(dim),
        )
        self.pos_embedding = nn.Parameter(torch.randn(1, num_patches, dim))
        self.dropout = nn.Dropout(emb_dropout)
        self.transformer = Transformer(dim, depth, heads, dim_for_head, dim_for_mlp, dropout)

    def forward(self, feature_tensor):
        x = self.to_patch_embedding(feature_tensor)
        x += self.pos_embedding
        x = self.dropout(x)
        x = self.transformer(x)
        return x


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
            if not self.easy_margin:
                phi = torch.where(cosine > self.th, phi, cosine - self.mm)
            else:
                phi = torch.where(cosine > 0, phi, cosine)
            one_hot = torch.zeros_like(cosine)
            one_hot.scatter_(1, label.view(-1, 1).long(), 1)
            output = (one_hot * phi) + ((1.0 - one_hot) * cosine)
            output *= self.s
        else:
            assert label is None
            cosine = F.linear(F.normalize(input), F.normalize(self.weight))
            output = self.s * cosine
        return output


class CTSNet(nn.Module):
    """
    Simplified CTSNet: Only retain CB3 small kernel Gabor competitive branch
    """
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

        # 仅保留 cb3
        self.cb3 = CompetitiveBlock(
            channel_in=1,
            n_competitor=18,
            ksize=7,
            stride=3,
            padding=0,
            init_ratio=0.25,
            if_second=True
        )

        # 仅保留对应cb3的全连接层
        self.fc3 = nn.Linear(7776, 1024)

        self.drop = nn.Dropout(p=0.25)
        self.arclayer = ArcMarginProduct(1024, num_classes, s=30, m=0.5, easy_margin=False)

    def _forward_shared(self, x):
        # Single branch only
        x3 = self.cb3(x)
        x3 = x3.view(x3.shape[0], -1)
        feat = self.fc3(x3)
        return feat

    def forward(self, x, labels=None):
        feat = self._forward_shared(x)
        feat = self.drop(feat)
        logits = self.arclayer(feat, labels)
        return logits, feat

    def get_embedding(self, x):
        with torch.no_grad():
            feat = self._forward_shared(x)
            feat = F.normalize(feat, p=2, dim=1)
        return feat


if __name__ == "__main__":
    DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {DEVICE}")

    model = CTSNet(num_classes=600).to(DEVICE)
    model.train()

    batch_size = 4
    dummy_img = torch.randn(batch_size, 1, 128, 128).to(DEVICE)
    dummy_labels = torch.randint(0, 600, (batch_size,)).to(DEVICE)

    with torch.no_grad():
        logits, feat_raw = model(dummy_img, dummy_labels)
    print("="*60)
    print(f"Train logits shape: {logits.shape}")
    print(f"Raw feature shape: {feat_raw.shape}")

    emb_norm = model.get_embedding(dummy_img)
    print(f"Eval normalized embedding shape: {emb_norm.shape}")
    print(f"L2 norm check: {torch.norm(emb_norm[0], p=2).item():.4f}")

    single_img = torch.randn(1, 1, 128, 128).to(DEVICE)
    single_emb = model.get_embedding(single_img)
    print("-"*60)
    print(f"Single image embedding shape: {single_emb.shape}")

    model.train()
    logits_train, feat_train = model(dummy_img, dummy_labels)
    print("-"*60)
    print(f"Train mode logits shape: {logits_train.shape}")

    print("\n✅ Simplified CB3-only CTSNet test passed.")