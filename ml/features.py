"""Three feature sets for each crop, from cheap to expensive.

1. geometry  - the outline measurements the OpenCV pipeline already makes (events.csv).
2. handcrafted - colour histogram (HSV) + HOG edge pattern of the crop.
3. cnn       - 1280-d embedding from an ImageNet-pretrained EfficientNet-B0 (frozen;
               transfer learning by feature extraction).
"""
import os

import cv2
import numpy as np

from .dataset import GEOM_COLS, read_crop


def geometry(df):
    return df[GEOM_COLS].to_numpy(dtype=float)


_HOG = cv2.HOGDescriptor((64, 64), (16, 16), (8, 8), (8, 8), 9)


def handcrafted(df):
    out = []
    for p in df["crop_path"]:
        im = read_crop(p, 64)
        hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
        # 2-D hue/saturation histogram, normalised: picks up wrapper colours vs. blue belt
        hs = cv2.calcHist([hsv], [0, 1], None, [12, 4], [0, 180, 0, 256]).ravel()
        hs /= hs.sum() + 1e-9
        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        hog = _HOG.compute(gray).ravel()
        out.append(np.concatenate([hs, hog]))
    return np.asarray(out)


def cnn(df, weights_path, cache_path=None, batch=32):
    """Mean-pooled EfficientNet-B0 features. Cached to .npy since it's the slow step."""
    if cache_path and os.path.exists(cache_path):
        X = np.load(cache_path)
        if len(X) == len(df):
            return X
    import torch
    from efficientnet_pytorch import EfficientNet

    model = EfficientNet.from_name("efficientnet-b0")
    model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
    model.eval()
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    feats = []
    paths = list(df["crop_path"])
    with torch.no_grad():
        for i in range(0, len(paths), batch):
            ims = []
            for p in paths[i:i + batch]:
                rgb = cv2.cvtColor(read_crop(p, 224), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
                ims.append(((rgb - mean) / std).transpose(2, 0, 1))
            x = torch.from_numpy(np.stack(ims))
            f = model.extract_features(x).mean(dim=(2, 3))
            feats.append(f.numpy())
    X = np.concatenate(feats)
    if cache_path:
        np.save(cache_path, X)
    return X
