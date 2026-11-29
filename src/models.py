"""Requirement 2 - the pre-trained CNN backbones shared by both approaches."""
import io

import torch
import torch.nn as nn
from torchvision import models as tvm

_FACTORY = {
    "resnet50": (tvm.resnet50, tvm.ResNet50_Weights.IMAGENET1K_V2, "fc", 2048),
    "mobilenet_v2": (tvm.mobilenet_v2, tvm.MobileNet_V2_Weights.IMAGENET1K_V2, "classifier", 1280),
    "efficientnet_b0": (tvm.efficientnet_b0, tvm.EfficientNet_B0_Weights.IMAGENET1K_V1, "classifier", 1280),
    "densenet121": (tvm.densenet121, tvm.DenseNet121_Weights.IMAGENET1K_V1, "classifier", 1024),
}


def _base(name, pretrained=True):
    fn, weights, head_attr, dim = _FACTORY[name]
    model = fn(weights=weights if pretrained else None)
    return model, head_attr, dim


def build_feature_extractor(name, pretrained=True):
    """Approach-1: ImageNet backbone with its classification head removed.

    Output = the Global-Average-Pooled vector of the last conv block (2048-d for ResNet50).
    All weights are frozen (requires_grad=False, eval mode -> BatchNorm uses running stats).
    """
    model, head_attr, dim = _base(name, pretrained)
    setattr(model, head_attr, nn.Identity())
    for p in model.parameters():
        p.requires_grad = False
    return model.eval(), dim


def build_end_to_end(name, num_classes, dropout=0.3, pretrained=True):
    """Approach-2: the SAME backbone + a new Dropout->Linear(num_classes) head, all layers trainable."""
    model, head_attr, dim = _base(name, pretrained)
    setattr(model, head_attr, nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, num_classes)))
    return model


def model_stats(model):
    n_params = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    buf = io.BytesIO(); torch.save(model.state_dict(), buf)
    return dict(params=n_params, trainable_params=n_train, size_mb=round(buf.tell() / 2**20, 2))
