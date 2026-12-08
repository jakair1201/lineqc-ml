#!/usr/bin/env bash
# ImageNet-pretrained EfficientNet-B0 (21 MB) from the efficientnet_pytorch release.
set -e
mkdir -p weights
curl -L -o weights/efficientnet-b0-355c32eb.pth \
  https://github.com/lukemelas/EfficientNet-PyTorch/releases/download/1.0/efficientnet-b0-355c32eb.pth
