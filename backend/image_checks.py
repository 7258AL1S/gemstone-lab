"""Optional advisory checks. Neither check can veto a ResNeXt result."""
from pathlib import Path
import hashlib
import json
import math

import numpy as np
import paddle
from paddle.vision import transforms as T
from paddle.vision.models import mobilenet_v3_small

from .settings import ROOT, MODEL_DIR

ASSET_DIR = ROOT / 'warning_assets'
ENCODER_NAME = 'mobilenet_v3_small_x1.0.pdparams'
FEATURE_COUNT = 576
SCOPE_FEATURE_COUNT = 2048
SCOPE_K = 10


def file_sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def normalized(features):
    x = np.asarray(features, dtype=np.float32)
    if not np.isfinite(x).all():
        raise ValueError('Image features are not finite')
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    if (norm <= 1e-8).any():
        raise ValueError('Image features have zero norm')
    return x / norm


class FrozenEncoder:
    def __init__(self, weights_path: Path):
        self.model = mobilenet_v3_small(pretrained=False)
        missing, unexpected = self.model.set_state_dict(paddle.load(str(weights_path)))
        if missing or unexpected:
            raise ValueError('Image-check encoder weights do not match MobileNetV3-small')
        self.model.eval()
        self.transform = T.Compose([
            T.Resize(256, interpolation='bilinear'), T.CenterCrop(224), T.ToTensor(),
            T.Normalize(mean=(.485,.456,.406), std=(.229,.224,.225)),
        ])

    @paddle.no_grad()
    def embed(self, images):
        x = paddle.stack([self.transform(im.convert('RGB')) for im in images])
        m = self.model
        x = m.avgpool(m.lastconv(m.blocks(m.conv(x)))).flatten(1).numpy()
        if x.shape != (len(images), FEATURE_COUNT):
            raise ValueError('Unexpected image-check feature dimensions')
        return normalized(x)


def scope_scores(query, bank):
    sim = query @ bank.T
    return np.partition(sim, -SCOPE_K, axis=1)[:, -SCOPE_K:].mean(axis=1)


class ImageChecks:
    def __init__(self, classifier, assets: Path = ASSET_DIR):
        manifest = json.loads((assets / 'manifest.json').read_text(encoding='utf-8'))
        if manifest['version'] != 1:
            raise ValueError('Unsupported image-check schema')
        encoder_path, head_path = assets / ENCODER_NAME, assets / 'logistic.npz'
        for path in (encoder_path, head_path):
            if file_sha256(path) != manifest['sha256'][path.name]:
                raise ValueError(f'Image-check fingerprint mismatch: {path.name}')
        with np.load(head_path, allow_pickle=False) as head:
            self.weights = head['weights'].astype(np.float32)
            self.bias = float(head['bias'].item())
        if self.weights.shape != (FEATURE_COUNT,) or not np.isfinite(self.weights).all() or not math.isfinite(self.bias):
            raise ValueError('Invalid image-check logistic head')
        self.non_gem_cutoff = float(manifest['non_gem_cutoff'])
        self.clear_cutoff = float(manifest['clear_cutoff'])
        if not math.isfinite(self.non_gem_cutoff) or not math.isfinite(self.clear_cutoff) or not self.non_gem_cutoff <= self.clear_cutoff:
            raise ValueError('Invalid image-check thresholds')
        self.strong_warning = manifest.get('strong_warning', False)
        self.scope_warning = manifest.get('scope_warning', False)
        self.encoder = FrozenEncoder(encoder_path)
        self._feature = None
        self._need_feature = False
        self.bank = None
        if manifest.get('scope_enabled'):
            path = assets / 'scope_bank.npy'
            if file_sha256(path) != manifest['sha256'][path.name] or file_sha256(MODEL_DIR / 'best_model.pdparams') != manifest['resnext_sha256']:
                raise ValueError('Known-scope bank does not match the expected models')
            bank = np.load(path, allow_pickle=False)
            if bank.ndim != 2 or bank.shape[1] != SCOPE_FEATURE_COUNT or not SCOPE_K <= len(bank) <= 730:
                raise ValueError('Invalid known-scope bank dimensions')
            self.bank = normalized(bank)
            self.scope_cutoff = float(manifest['scope_cutoff'])
            if not -1 <= self.scope_cutoff <= 1:
                raise ValueError('Invalid known-scope threshold')
            self._hook = classifier.avgpool.register_forward_post_hook(self._capture)

    def _capture(self, _layer, _inputs, output):
        if self._need_feature:
            self._feature = output
            self._need_feature = False

    def inspect(self, image):
        self._feature = None
        self._need_feature = False
        score = float(self.encoder.embed([image])[0] @ self.weights + self.bias)
        if not math.isfinite(score):
            raise ValueError('Non-finite image-check score')
        if score < self.non_gem_cutoff:
            return 'non_gem' if self.strong_warning else 'uncertain'
        if score < self.clear_cutoff:
            # Ambiguous evidence neither warrants a non-gem warning nor enables the scope check.
            return None
        self._need_feature = self.bank is not None
        return 'clear'

    def scope(self):
        if self.bank is None:
            return 'uncertain'
        feature, self._feature = self._feature, None
        if feature is None:
            raise ValueError('No feature captured for the current image')
        score = scope_scores(normalized(feature.reshape([1, SCOPE_FEATURE_COUNT]).numpy()), self.bank)[0]
        if score < self.scope_cutoff:
            return 'out_of_scope' if self.scope_warning else 'uncertain'
        return None
