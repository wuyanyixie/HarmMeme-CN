"""Multimodal FixMatch model, VFDR training loss, and HGLA logit adjustment."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BertModel, ViTModel


class FeatureExtractor(nn.Module):
    """
    多模态特征提取器 - 简化版 MKE
    保留 MKE 的多知识文本融合 + 图像特征
    """

    def __init__(self, config):
        super().__init__()
        self.device = config.device

        # 文本编码器
        self.nlp_model = BertModel.from_pretrained(config.roberta_path)

        # 图像编码器
        self.cv_model = ViTModel.from_pretrained(config.vit_path)

        # 文本融合权重
        self.text_weight = getattr(config, 'weight', 0.5)

        # 投影层
        self.text_proj = nn.Linear(config.hidden_dim, config.fc_hidden_dim)
        self.image_proj = nn.Linear(config.hidden_dim, config.fc_hidden_dim)

        # 丢弃层
        self.dropout = nn.Dropout(config.dropout)

    def forward_text(self, input_ids, attention_mask,
                     text_desc_input_ids, text_desc_attention_mask,
                     meme_desc_input_ids, meme_desc_attention_mask):
        """提取融合文本特征"""
        text_out = self.nlp_model(
            input_ids=input_ids, attention_mask=attention_mask)
        text_feat = text_out['pooler_output']

        text_desc_out = self.nlp_model(
            input_ids=text_desc_input_ids, attention_mask=text_desc_attention_mask)
        text_desc_feat = text_desc_out['pooler_output']

        meme_desc_out = self.nlp_model(
            input_ids=meme_desc_input_ids, attention_mask=meme_desc_attention_mask)
        meme_desc_feat = meme_desc_out['pooler_output']

        # MKE风格融合
        fused_text = text_feat + self.text_weight * meme_desc_feat + text_desc_feat

        return self.dropout(self.text_proj(fused_text))

    def forward_image(self, pixel_values, *, use_cls=False):
        img_out = self.cv_model(pixel_values=pixel_values, return_dict=True)
        image_feature = img_out.last_hidden_state[:, 0] if use_cls else img_out.pooler_output
        return self.dropout(self.image_proj(image_feature))


class FixMatchMHKE(nn.Module):
    """
    FixMatch 多模态分类器 + DAR 分歧感知

    [Step 3] DAR 改造：
    - 保留原始融合分类头（主要）
    - 新增图像侧分类头（用于检测图文分歧）
    - 图像侧分类头与融合分类头共享特征提取器，独立分类头
    - 图文分歧样本用 GCE Loss 处理（更抗噪声）
    """

    def __init__(self, config):
        super().__init__()
        self.feature_extractor = FeatureExtractor(config)

        # 多模态融合层
        self.fusion = nn.Linear(config.fc_hidden_dim * 2, config.fc_hidden_dim)
        self.fusion_norm = nn.LayerNorm(config.fc_hidden_dim)

        # [Step 3] DAR：图像侧独立分类头（用于检测图文分歧）
        # 图像侧头与融合头共享图像特征提取器，但有独立分类层
        self.image_head = nn.Sequential(
            nn.Linear(config.fc_hidden_dim, config.fc_hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.fc_hidden_dim // 2, config.num_classes)
        )

        # [Step 4] SCAD：super-class 头（K-way，K 由 config.super_class_K 决定）
        # 仅当 config.scad_enabled=True 时使用（推理时与 δ_kc 矩阵配合）
        self.scad_enabled = getattr(config, 'scad_enabled', False)
        if self.scad_enabled:
            self.super_class_K = getattr(config, 'super_class_K', 2)
            self.super_class_head = nn.Sequential(
                nn.Linear(config.fc_hidden_dim, config.fc_hidden_dim // 2),
                nn.ReLU(),
                nn.Dropout(config.dropout),
                nn.Linear(config.fc_hidden_dim // 2, self.super_class_K)
            )
        else:
            self.super_class_head = None

        # 主分类头
        self.classifier = nn.Linear(config.fc_hidden_dim, config.num_classes)

    def forward(self, input_ids, attention_mask,
                text_desc_input_ids, text_desc_attention_mask,
                meme_desc_input_ids, meme_desc_attention_mask,
                pixel_values, return_modal=False, return_super_class=False):
        device = next(self.parameters()).device

        text_feat = self.feature_extractor.forward_text(
            input_ids.to(device), attention_mask.to(device),
            text_desc_input_ids.to(device), text_desc_attention_mask.to(device),
            meme_desc_input_ids.to(device), meme_desc_attention_mask.to(device)
        )

        image_feat = self.feature_extractor.forward_image(pixel_values.to(device))

        return self._classify_features(
            torch.cat([text_feat, image_feat], dim=-1), image_feat,
            return_modal, return_super_class,
        )

    def _classify_features(self, fused_features, image_feat, return_modal,
                           return_super_class, *, stop_visual_gradient=False):
        fused = F.relu(self.fusion_norm(self.fusion(fused_features)))
        fused_logits = self.classifier(fused)

        if return_modal:
            visual_input = image_feat.detach() if stop_visual_gradient else image_feat
            image_logits = self.image_head(visual_input)

        if return_super_class and self.super_class_head is not None:
            super_class_logits = self.super_class_head(image_feat)
            if return_modal:
                return fused_logits, image_logits, super_class_logits
            return fused_logits, super_class_logits

        if return_modal:
            return fused_logits, image_logits
        return fused_logits


class GeneralizedCrossEntropyLoss(nn.Module):
    """Generalized cross-entropy, (1 - p_target**q) / q."""

    def __init__(self, q=0.3, reduction='mean'):
        super().__init__()
        if not 0 < q <= 1:
            raise ValueError('GCE requires 0 < q <= 1.')
        if reduction not in ('none', 'mean'):
            raise ValueError("GCE reduction must be 'none' or 'mean'.")
        self.q = q
        self.reduction = reduction

    def forward(self, pred, target):
        dtype = torch.promote_types(pred.dtype, torch.float32)
        log_probs = F.log_softmax(pred, dim=-1, dtype=dtype)
        log_target_probs = log_probs.gather(1, target.unsqueeze(1)).squeeze(1)
        # Evaluate (1 - p**q) from log(p) for small or near-one probabilities.
        losses = -torch.expm1(self.q * log_target_probs) / self.q
        return losses if self.reduction == 'none' else losses.mean()


class DARLoss(nn.Module):
    """Supervised losses and the paper's VFDR objective.

    The class name and the arguments lambda_gce and image_logits_u_s are
    retained for existing callers. Both losses on unlabeled samples use
    strong-view fusion logits, weighted together by lambda_u.
    """

    def __init__(self, threshold=0.85, num_classes=5, lambda_u=1.0,
                 class_weights=None, gce_q=0.3, lambda_gce=None, *,
                 lambda_img=0.5, lambda_sc=0.01, warmup_epochs=3):
        super().__init__()
        if warmup_epochs < 0:
            raise ValueError('warmup_epochs must be nonnegative.')
        self.threshold = threshold
        self.num_classes = num_classes
        self.lambda_u = lambda_u
        self.lambda_img = lambda_img
        self.lambda_sc = lambda_sc
        self.warmup_epochs = warmup_epochs
        self.register_buffer('class_weights', class_weights, persistent=False)
        self.gce_loss = GeneralizedCrossEntropyLoss(q=gce_q, reduction='none')

    def _weighted_ce_loss(self, logits, targets):
        # Average over samples, including each sample's class weight.
        losses = F.cross_entropy(logits, targets, reduction='none')
        if self.class_weights is not None:
            losses = losses * self.class_weights.to(losses)[targets]
        return losses.mean()

    def uses_unlabeled(self, epoch):
        """Use epoch numbers starting from 1."""
        if epoch is None and self.warmup_epochs == 0:
            return True
        if epoch is None or epoch < 1:
            raise ValueError('Pass the one-based training epoch to VFDR.')
        return epoch > self.warmup_epochs

    def _vfdr_loss(self, fused_logits_u_w, image_logits_u_w, fused_logits_u_s):
        with torch.no_grad():
            dtype = torch.promote_types(fused_logits_u_w.dtype, torch.float32)
            confidence, pseudo_labels = fused_logits_u_w.softmax(dim=-1, dtype=dtype).max(dim=-1)
            high_confidence = confidence >= self.threshold
            agrees = pseudo_labels == image_logits_u_w.argmax(dim=-1)
            agreement = high_confidence & agrees
            uncertain = ~agreement

        epsilon = 1e-8
        agreement_count = agreement.sum()
        uncertain_count = uncertain.sum()
        loss_agree = F.cross_entropy(
            fused_logits_u_s[agreement], pseudo_labels[agreement], reduction='sum'
        ) / (agreement_count + epsilon)

        gce_sum = self.gce_loss(
            fused_logits_u_s[uncertain], pseudo_labels[uncertain]
        ).sum()
        loss_robust = (
            uncertain_count / pseudo_labels.numel()
            * gce_sum / (uncertain_count + epsilon)
        )

        high_count = high_confidence.sum()
        consistent = fused_logits_u_s.detach().argmax(dim=-1) == pseudo_labels
        stats = {
            'pseudo_acc': ((consistent & high_confidence).sum() / (high_count + epsilon)).item(),
            'mask_rate': high_confidence.float().mean().item(),
            'agree_rate': (agreement_count / (high_count + epsilon)).item(),
            'disagree_count': (high_count - agreement_count).item(),
            'low_conf_count': (~high_confidence).sum().item(),
        }
        return loss_agree, loss_robust, pseudo_labels, high_confidence.float(), stats

    def forward(self, fused_logits_l, image_logits_l, targets_l,
                fused_logits_u_w=None, image_logits_u_w=None,
                fused_logits_u_s=None, image_logits_u_s=None, *,
                super_class_logits_l=None, epoch=None):
        use_vfdr = self.uses_unlabeled(epoch)
        targets_l = targets_l.to(device=fused_logits_l.device, dtype=torch.long)
        if targets_l.numel() == 0:
            raise ValueError('The supervised batch must contain labeled samples.')
        loss_sup = self._weighted_ce_loss(fused_logits_l, targets_l)
        zero = loss_sup.new_zeros(())

        loss_img = zero
        if self.lambda_img:
            if image_logits_l is None:
                raise ValueError('Visual supervision requires labeled visual logits.')
            loss_img = F.cross_entropy(image_logits_l, targets_l)

        loss_sc = zero
        if self.lambda_sc:
            if super_class_logits_l is None or super_class_logits_l.shape[-1] != 2:
                raise ValueError('Superclass supervision requires two logits per labeled sample.')
            loss_sc = F.cross_entropy(super_class_logits_l, (targets_l != 0).long())

        loss_agree = loss_robust = zero
        pseudo_labels = targets_l.new_empty((0,))
        conf_mask = loss_sup.new_empty((0,))
        stats = dict.fromkeys(
            ('pseudo_acc', 'mask_rate', 'agree_rate', 'disagree_count', 'low_conf_count'), 0.0
        )
        if use_vfdr:
            unlabeled_logits = (fused_logits_u_w, image_logits_u_w, fused_logits_u_s)
            if any(logits is None for logits in unlabeled_logits):
                raise ValueError(
                    'VFDR requires weak-view fusion and visual logits and strong-view fusion logits.'
                )
            if any(logits.shape != fused_logits_u_w.shape for logits in unlabeled_logits[1:]):
                raise ValueError('Unlabeled logits must have matching batch and class dimensions.')
            if fused_logits_u_s.shape[0] > 0:
                loss_agree, loss_robust, pseudo_labels, conf_mask, stats = self._vfdr_loss(
                    fused_logits_u_w, image_logits_u_w, fused_logits_u_s
                )

        loss_unsup = loss_agree + loss_robust
        total_loss = (
            loss_sup + self.lambda_img * loss_img + self.lambda_sc * loss_sc + self.lambda_u * loss_unsup
        )
        stats.update({
            'loss_sup': loss_sup.item(),
            'loss_img': loss_img.item(),
            'loss_sc': loss_sc.item(),
            'loss_agree': loss_agree.item(),
            'loss_robust': loss_robust.item(),
            'loss_unsup': loss_unsup.item(),
            'total_loss': total_loss.item(),
        })
        return total_loss, stats, pseudo_labels, conf_mask


class FixMatchLoss(nn.Module):
    """
    FixMatch 损失函数（无 DAR 的纯版本，保留作为备份）
    """

    def __init__(self, threshold=0.95, num_classes=5, lambda_u=1.0,
                 class_weights=None):
        super().__init__()
        self.threshold = threshold
        self.num_classes = num_classes
        self.lambda_u = lambda_u
        self.class_weights = class_weights

    def _weighted_ce_loss(self, logits, targets):
        log_probs = F.log_softmax(logits, dim=-1)
        nll_loss = -log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        weight = self.class_weights.gather(0, targets).float()
        return (nll_loss * weight).mean()

    def forward(self, logits_l, targets_l,
               logits_u_w, logits_u_s,
               label_smoothing=0.0):
        loss_sup = self._weighted_ce_loss(logits_l, targets_l)

        pseudo_labels = torch.softmax(logits_u_w, dim=-1)
        max_probs, targets_u = torch.max(pseudo_labels, dim=-1)
        mask = (max_probs >= self.threshold).float()
        loss_unsup = (F.cross_entropy(logits_u_s, targets_u, reduction='none') * mask).sum() / (mask.sum() + 1e-8)

        total_loss = loss_sup + self.lambda_u * loss_unsup

        with torch.no_grad():
            mask_rate = mask.mean().item()
            preds_w = torch.argmax(logits_u_w, dim=-1)
            preds_s = torch.argmax(logits_u_s, dim=-1)
            consistency = ((preds_w == preds_s) * mask).sum() / (mask.sum() + 1e-8)
            pseudo_acc = consistency.item()

        loss_dict = {
            'loss_sup': loss_sup.item(),
            'loss_unsup': loss_unsup.item(),
            'total_loss': total_loss.item(),
            'pseudo_acc': pseudo_acc,
            'mask_rate': mask_rate
        }

        return total_loss, loss_dict, targets_u, mask


class FocalLoss(nn.Module):
    """Focal Loss - 聚焦困难样本"""

    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, weight=self.alpha, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


# ===================== [Step 4] SCAD: Intra-Super-Class Logit Adjustment =====================
# 来自 SCAD (ICLR 2026) Section 3.3 + Eq. 9
# 论文: "Super-Class-Aware Debiasing for Long-Tailed Semi-Supervised Learning"
# 核心思想: 在推理时, 用 δ_kc 矩阵 (K x C) 对 logits 加后处理偏置
#   adjusted_logits = logits - log(py_con) - penalty_intra
#   penalty_intra   = softmax(super_class_logits) @ δ_kc
#   δ_kc[k, c] = n_kc[k, c] / max(n_kc[k])        if c ∈ super-class k
#               = 1                                if c ∉ super-class k


def build_intra_delta_matrix(cls_num_list, super_class_indices_list):
    """
    构建 SCAD 的 Intra-Super-Class δ_kc 矩阵 (K x C)

    Args:
        cls_num_list: 每类的训练样本数 [n_0, n_1, ..., n_{C-1}]
        super_class_indices_list: [[c0, c1, ...], [c2, ...], ...] 每个 super-class 包含的细类

    Returns:
        delta_kc: torch.Tensor shape (K, C)
    """
    import numpy as np
    cls_num_list = np.array(cls_num_list, dtype=np.float32)
    K = len(super_class_indices_list)
    C = len(cls_num_list)

    # Step 1: n_kc[k, c] = 属于 super-class k 的类 c 的样本数
    n_kc = np.zeros((K, C), dtype=np.float32)
    for k in range(K):
        for c in super_class_indices_list[k]:
            n_kc[k, c] = cls_num_list[c]

    # Step 2: beta_kc[k, c] = 类 c 在其 super-class k 内的相对频率
    beta_kc = np.zeros((K, C), dtype=np.float32)
    for k in range(K):
        members = super_class_indices_list[k]
        if len(members) == 0:
            continue
        max_n = max(n_kc[k, c] for c in members)
        if max_n < 1e-9:
            max_n = 1e-9
        for c in members:
            beta_kc[k, c] = n_kc[k, c] / max_n

    # Step 3: δ_kc
    delta_kc = np.ones((K, C), dtype=np.float32)
    for k, members in enumerate(super_class_indices_list):
        for c in members:
            delta_kc[k, c] = beta_kc[k, c]
    return torch.tensor(delta_kc, dtype=torch.float32)


def scad_adjust_logits(fused_logits, super_class_logits, py_con, delta_kc):
    """
    SCAD 后处理: 对融合 logits 加 Intra-Super-Class penalty

    Args:
        fused_logits: (B, C) 融合分类头的原始 logits
        super_class_logits: (B, K) super-class 头的原始 logits
        py_con: (C,) 训练集类别先验 (归一化到 [0,1])
        delta_kc: (K, C) SCAD 矩阵

    Returns:
        adjusted_logits: (B, C) 后处理后的 logits
    """
    dtype = torch.promote_types(fused_logits.dtype, torch.float32)
    fused_logits = fused_logits.to(dtype=dtype)
    superclass_probs = super_class_logits.detach().to(fused_logits).softmax(dim=-1)
    penalty_intra = superclass_probs @ delta_kc.to(fused_logits)
    return fused_logits - torch.log(py_con.to(fused_logits) + 1e-12) - penalty_intra
