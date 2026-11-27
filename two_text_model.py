"""Two-text model and batch-level training and inference following the manuscript."""
from types import MethodType

import torch

from reference.model.vfdr_hgla import (
    VFDRLoss,
    VFDRHGLAModel,
    build_intra_delta_matrix,
    hgla_adjust_logits,
)


def two_text_features(self, input_ids, attention_mask, text_desc_input_ids,
                      text_desc_attention_mask, meme_desc_input_ids, meme_desc_attention_mask):
    ocr = self.nlp_model(
        input_ids=input_ids, attention_mask=attention_mask, return_dict=True
    ).last_hidden_state[:, 0]
    description = self.nlp_model(
        input_ids=meme_desc_input_ids, attention_mask=meme_desc_attention_mask,
        return_dict=True,
    ).last_hidden_state[:, 0]
    return self.dropout(self.text_proj(ocr + self.text_weight * description))


def two_text_forward(self, input_ids, attention_mask, meme_desc_input_ids,
                     meme_desc_attention_mask, pixel_values, return_modal=False,
                     return_super_class=False):
    """Fuse image, OCR, and semantic features and optionally return both auxiliary heads."""
    device = next(self.parameters()).device
    text_feat = self.feature_extractor.forward_text(
        input_ids.to(device), attention_mask.to(device), None, None,
        meme_desc_input_ids.to(device), meme_desc_attention_mask.to(device),
    )
    image_feat = self.feature_extractor.forward_image(pixel_values.to(device), use_cls=True)
    return self._classify_features(
        torch.cat([image_feat, text_feat], dim=-1), image_feat,
        return_modal, return_super_class, stop_visual_gradient=True,
    )


def build_model(config):
    vfdr_enabled = getattr(config, 'vfdr_enabled', getattr(config, 'dar_enabled', False))
    hgla_enabled = getattr(config, 'hgla_enabled', getattr(config, 'scad_enabled', False))
    if not vfdr_enabled or not hgla_enabled:
        raise ValueError('The full model requires both VFDR and HGLA to be enabled.')
    if config.num_classes != 5 or getattr(config, 'super_class_K', 2) != 2:
        raise ValueError('The full model requires five fine-grained classes and two superclasses.')
    model = VFDRHGLAModel(config)
    model.feature_extractor.forward_text = MethodType(two_text_features, model.feature_extractor)
    model.forward = MethodType(two_text_forward, model)
    return model.to(config.device)


def inputs(batch, device, strong=False, return_modal=False, return_super_class=False):
    suffix = '_s1' if strong else ''
    return {
        'input_ids': batch['ocr_input_ids' + suffix].to(device),
        'attention_mask': batch['ocr_attention_mask' + suffix].to(device),
        'meme_desc_input_ids': batch['description_input_ids' + suffix].to(device),
        'meme_desc_attention_mask': batch['description_attention_mask' + suffix].to(device),
        'pixel_values': batch['image_tensor' + suffix].to(device),
        'return_modal': return_modal,
        'return_super_class': return_super_class,
    }


def _labeled_counts(labeled_class_counts):
    counts = torch.as_tensor(labeled_class_counts, dtype=torch.float32).detach()
    if counts.shape != (5,) or not torch.isfinite(counts).all() or (counts < 0).any():
        raise ValueError('Provide five finite, nonnegative labeled training class counts.')
    if counts.sum() == 0:
        raise ValueError('Labeled training counts must have a positive total.')
    return counts


def build_loss(config, labeled_class_counts=None):
    """Build the training objective using counts or existing inverse-square-root weights."""
    if labeled_class_counts is not None:
        counts = _labeled_counts(labeled_class_counts)
        class_weights = counts.clamp_min(1).rsqrt().masked_fill(counts == 0, 0)
    else:
        class_weights = getattr(config, 'class_weights', None)
        if class_weights is None:
            raise ValueError('Provide labeled class counts or config.class_weights.')
        class_weights = torch.as_tensor(class_weights, dtype=torch.float32).detach()

    return VFDRLoss(
        threshold=getattr(config, 'pseudo_threshold', 0.85),
        num_classes=5,
        lambda_u=getattr(config, 'ulb_loss_ratio', 1.0),
        class_weights=class_weights,
        gce_q=getattr(config, 'gce_q', 0.3),
        lambda_img=getattr(config, 'lambda_img', 0.5),
        lambda_sc=getattr(config, 'lambda_sc', 0.01),
        warmup_epochs=getattr(config, 'warmup_epochs', 3),
    ).to(config.device)


def train_batch_loss(model, criterion, labeled_batch, targets_l, *, epoch, unlabeled_batch=None):
    """Compute the paper's objective from labeled and pre-augmented unlabeled batches."""
    use_vfdr = criterion.uses_unlabeled(epoch)
    if use_vfdr and unlabeled_batch is None:
        raise ValueError('Provide an unlabeled batch after supervised warm-up.')

    device = next(model.parameters()).device
    fused_l, visual_l, superclass_l = model(**inputs(
        labeled_batch, device, return_modal=True, return_super_class=True
    ))
    fused_w = visual_w = fused_s = None
    if use_vfdr:
        with torch.no_grad():
            fused_w, visual_w = model(**inputs(unlabeled_batch, device, return_modal=True))
        fused_s = model(**inputs(unlabeled_batch, device, strong=True))

    return criterion(
        fused_l, visual_l, targets_l, fused_w, visual_w, fused_s,
        super_class_logits_l=superclass_l, epoch=epoch,
    )


def build_hgla_statistics(labeled_class_counts):
    """Use counts from the labeled subset used in supervised training."""
    counts = _labeled_counts(labeled_class_counts)
    priors = counts / counts.sum()
    delta = build_intra_delta_matrix(counts.tolist(), ((0,), (1, 2, 3, 4)))
    return priors, delta


@torch.no_grad()
def predict_tasks(fused_logits, super_class_logits, class_priors, delta):
    """Predict binary harmfulness from raw logits and harmful type after HGLA."""
    dtype = torch.promote_types(fused_logits.dtype, torch.float32)
    harmfulness_score = 1 - fused_logits.softmax(dim=-1, dtype=dtype)[..., 0]
    adjusted_logits = hgla_adjust_logits(fused_logits, super_class_logits, class_priors, delta)
    return {
        'harmfulness_score': harmfulness_score,
        'binary_predictions': (harmfulness_score >= 0.5).long(),
        'five_class_predictions': adjusted_logits.argmax(dim=-1),
    }
