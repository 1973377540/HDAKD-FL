import torch
import torch.nn as nn


class FIRM(nn.Module):
    def __init__(self, feature_dim: int, num_fuzzy_rules: int = 10):
        super(FIRM, self).__init__()
        self.feature_dim = feature_dim  # D
        self.num_fuzzy_rules = num_fuzzy_rules  # N_r

        # 1. 模糊规则库
        self.fuzzy_rule_base = nn.Parameter(
            torch.randn(num_fuzzy_rules, feature_dim),
            requires_grad=True
        )

        # 2. 规则重要性权重
        self.rule_importance_weight = nn.Parameter(
            torch.ones(num_fuzzy_rules),
            requires_grad=True
        )

        nn.init.xavier_uniform_(self.fuzzy_rule_base)
        nn.init.normal_(self.rule_importance_weight, mean=1.0, std=0.1)

        # ✨✨✨ 新增：用于存储中间隶属度 M 的缓存字典
        self.cache = {}

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        matching_degree = torch.matmul(X, self.fuzzy_rule_base.T)
        M = torch.sigmoid(matching_degree)

        M_adj = M * self.rule_importance_weight.unsqueeze(0).unsqueeze(0)
        M_exp = M_adj.unsqueeze(dim=-1)
        X_exp = X.unsqueeze(dim=2)

        F_t = X_exp * M_exp
        X_t = F_t.mean(dim=2)

        # ✨✨✨ 新增：在非训练模式下，自动把 M 缓存下来
        # 通过长度判断是图像(577)还是文本(32)
        if not self.training:
            seq_len = X.shape[1]
            if seq_len > 100:  # 图像特征长度是 577
                self.cache['M_image'] = M.detach().cpu()
            else:  # 文本特征长度是 32
                self.cache['M_text'] = M.detach().cpu()

        return X_t

    def clear_cache(self):
        """✨✨✨ 新增：画完图后清空缓存，防止内存泄漏"""
        self.cache = {}