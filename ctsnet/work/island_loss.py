import torch
import torch.nn as nn
import itertools

class LCCenterLoss(nn.Module):
    def __init__(self, num_classes, feat_dim, alpha=0.4, alpha1=0.5):
        super(LCCenterLoss, self).__init__()
        self.num_classes = num_classes
        self.feat_dim = feat_dim
        self.alpha = alpha
        self.alpha1 = alpha1

        # 注册类中心为buffer（不自动训练，手动更新）
        self.register_buffer("centers", torch.randn(num_classes, feat_dim))
        nn.init.xavier_uniform_(self.centers)

    def pairwise_distance(self, fea, com):
        """
        计算一对中心的余弦相似度正则项
        com: (k,j) 类别索引对
        """
        fea_k = fea[com[0]:com[0]+1, :]
        fea_j = fea[com[1]:com[1]+1, :]
        k_l2norm = torch.nn.functional.normalize(fea_k, p=2, dim=1)
        j_l2norm = torch.nn.functional.normalize(fea_j, p=2, dim=1)
        loss_term = torch.sum(torch.mul(k_l2norm, j_l2norm)) + 1.0
        return loss_term

    def pairwise_grad(self, fea, com):
        """
        计算两两中心距离对中心的梯度项（用于中心更新偏移）
        """
        fea_k = fea[com[0]:com[0]+1, :]
        fea_j = fea[com[1]:com[1]+1, :]
        k_l2norm = torch.nn.functional.normalize(fea_k, p=2, dim=1)
        j_l2norm = torch.nn.functional.normalize(fea_j, p=2, dim=1)

        norm_j = torch.norm(fea_j, p=2, dim=1, keepdim=True)
        grad_term = k_l2norm / norm_j - k_l2norm * torch.square(j_l2norm) / norm_j
        return grad_term

    def forward(self, features, labels):
        """
        Args:
            features: [B, feat_dim]
            labels:   [B] 一维类别标签
        Returns:
            total_loss: 总损失
            centers: 当前类中心
            loss_part1: 原始Center Loss L2项
            pair_distance_sum: 两两中心距离正则和
        """
        B, feat_dim = features.shape
        labels = labels.view(-1)

        # ========== 1. 原始Center Loss 主体 ==========
        centers_batch = self.centers[labels]  # [B, feat_dim]
        loss_part1 = 0.5 * torch.sum(torch.square(features - centers_batch))

        # ========== 2. 计算所有类别两两排列组合 permutation ==========
        class_pairs = list(itertools.permutations(range(self.num_classes), 2))
        pair_distance_loss_list = []
        pairwise_grad_val = {i: 0.0 for i in range(self.num_classes)}

        for idx, pair in enumerate(class_pairs):
            pd_loss = self.pairwise_distance(self.centers, pair)
            pair_distance_loss_list.append(pd_loss)

            pg_grad = self.pairwise_grad(self.centers, pair)
            group_idx = idx // (self.num_classes - 1)
            pairwise_grad_val[group_idx] = pairwise_grad_val[group_idx] + pg_grad

        # 所有两两距离损失求和
        pair_distance_sum = torch.stack(pair_distance_loss_list).sum()
        total_loss = loss_part1 + self.alpha1 * pair_distance_sum

        # ========== 3. 组装梯度偏移，更新 centers（核心更新逻辑） ==========
        # 组装每个类对应的累积grad
        grad_pairwise = []
        for cls_idx in range(self.num_classes):
            grad_pairwise.append(pairwise_grad_val[cls_idx])
        grad_pairwise = torch.cat(grad_pairwise, dim=0)  # [num_classes, feat_dim]

        # 取出batch内样本对应类的梯度
        grad_pairwise_batch = grad_pairwise[labels]  # [B, feat_dim]

        # 计算差值 diff
        diff = centers_batch - features  # [B, feat_dim]

        # 统计每个类别出现次数
        unique_label, unique_idx, unique_count = torch.unique(labels, return_inverse=True, return_counts=True)
        appear_times = unique_count[unique_idx].unsqueeze(1).float()  # [B,1]

        diff = diff / (1.0 + appear_times)
        diff = diff + self.alpha1 * grad_pairwise_batch / (self.num_classes - 1)
        diff = self.alpha * diff

        # ========== 4. PyTorch 执行 centers 更新（等价 tf.scatter_sub） ==========
        # scatter_sub: 对labels对应行减去diff均值
        self.centers.scatter_reduce_(
            dim=0,
            index=labels.unsqueeze(1).expand(-1, feat_dim),
            src=diff,
            reduce="sum"
        )

        return total_loss, self.centers.detach(), loss_part1, pair_distance_sum


# ===================== 测试 Demo =====================
if __name__ == "__main__":
    # 模拟输入
    batch_size = 32
    feat_dim = 256
    num_classes = 7

    feature = torch.arange(batch_size * feat_dim).reshape(batch_size, feat_dim).float()
    label = torch.repeat_interleave(torch.tensor([0,1,2,3,3,4,5,6]), repeats=4)

    # 初始化损失函数
    lc_criterion = LCCenterLoss(num_classes=num_classes, feat_dim=feat_dim, alpha=0.4, alpha1=0.5)

    # 前向计算
    total_loss, centers_out, l1, l2 = lc_criterion(feature, label)

    print(f"Total Loss: {total_loss.item():.4f}")
    print(f"Original Center Loss Part1: {l1.item():.4f}")
    print(f"Pairwise Distance Regular Loss: {l2.item():.4f}")
    print("Centers shape:", centers_out.shape)