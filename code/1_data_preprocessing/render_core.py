"""The pixel path from one DICOM frame to one corpus PNG.

The corpus images are not CT slices. Each is one frame of a VRT (volume rendering)
radial series — a turntable that the syngo.via workstation rendered and
stored as 8-bit RGB Secondary Capture. There are no Hounsfield units, no
RescaleSlope/Intercept and no window, so there is nothing to window and no MIP to
compute: conversion decodes an image that is already rendered.

**The corpus was rendered with `render(ds, stretch=True, clahe=True, max_size=1024)`:**

  1. per-channel 2nd-98th percentile stretch to uint8;
  2. CLAHE (clip limit 2.0, 8x8 tiles) on the L channel of LAB;
  3. longest side capped at 1024 px, aspect ratio preserved, no padding.

`stretch=False, clahe=False` decodes the rendered frame without contrast
processing (`passthrough_uint8`); that path is provided for comparison and was
not used for the corpus.
"""

import numpy as np
from pydicom.pixel_data_handlers.util import apply_voi_lut

try:
    import cv2
    HAS_CV2 = True
except Exception:
    HAS_CV2 = False


def load_pixels(ds, voi_before_rescale=False):
    """Decoded pixel array, with rescale and VOI LUT applied if present.

    The corpus path applies the rescale first and the VOI LUT second. The DICOM
    order is the reverse (`voi_before_rescale=True`). Both are inert for VRT
    frames, which carry neither, but only the second is right for real CT.
    """
    arr = ds.pixel_array
    slope = float(getattr(ds, 'RescaleSlope', 1.0) or 1.0)
    intercept = float(getattr(ds, 'RescaleIntercept', 0.0) or 0.0)
    if voi_before_rescale:
        try:
            arr = apply_voi_lut(arr, ds)
        except Exception:
            pass
        if slope != 1.0 or intercept != 0.0:
            arr = arr.astype(np.float32) * slope + intercept
    else:
        if slope != 1.0 or intercept != 0.0:
            arr = arr.astype(np.float32) * slope + intercept
        try:
            arr = apply_voi_lut(arr, ds)
        except Exception:
            pass
    if str(getattr(ds, 'PhotometricInterpretation', '')).upper() == 'MONOCHROME1':
        arr = arr.max() - arr
    return arr


def to_uint8(img):
    """Fixed 2nd-98th percentile stretch to uint8, per channel (corpus path)."""
    def scale(x):
        lo, hi = np.percentile(x, 2), np.percentile(x, 98)
        if hi <= lo:
            lo, hi = float(np.min(x)), float(np.max(x))
        if hi <= lo:
            hi = lo + 1.0
        y = np.clip((x - lo) / (hi - lo), 0, 1)
        return (y * 255.0 + 0.5).astype(np.uint8)
    if img.ndim == 2:
        return scale(img)
    if img.ndim == 3:
        return np.stack([scale(img[..., c]) for c in range(img.shape[2])], axis=2)
    raise ValueError('unsupported number of dimensions')


def passthrough_uint8(img):
    """The source is already rendered 8-bit RGB: nothing to normalise."""
    if img.dtype == np.uint8:
        return img
    lo, hi = float(np.min(img)), float(np.max(img))
    if hi <= lo:
        hi = lo + 1.0
    return (np.clip((img - lo) / (hi - lo), 0, 1) * 255.0 + 0.5).astype(np.uint8)


def ensure_rgb(u8, force_rgb=True):
    if u8.ndim == 2 and force_rgb:
        return np.stack([u8, u8, u8], axis=2)
    return u8


def apply_clahe(u8, use=True):
    """CLAHE, clip limit 2.0, 8x8 tiles, on the L channel of LAB (corpus path)."""
    if not use or not HAS_CV2:
        return u8
    if u8.ndim == 2:
        return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(u8)
    lab = cv2.cvtColor(u8, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    l2 = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge([l2, a, b]), cv2.COLOR_LAB2RGB)


def resize_if_needed(u8, maxsz):
    """Cap the longest side, preserving the aspect ratio, without padding."""
    if not maxsz or max(u8.shape[:2]) <= maxsz:
        return u8
    scale = maxsz / float(max(u8.shape[:2]))
    nw = max(1, int(round(u8.shape[1] * scale)))
    nh = max(1, int(round(u8.shape[0] * scale)))
    if HAS_CV2:
        return cv2.resize(u8, (nw, nh),
                          interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    from PIL import Image
    return np.asarray(Image.fromarray(u8).resize((nw, nh), Image.Resampling.LANCZOS))


# ---- quality gates, applied on the corpus path ----
def _gray(u8):
    return u8 if u8.ndim == 2 else (0.299 * u8[..., 0] + 0.587 * u8[..., 1]
                                    + 0.114 * u8[..., 2]).astype(np.uint8)


def entropy(u8):
    h = np.bincount(_gray(u8).ravel(), minlength=256).astype(float)
    s = h.sum()
    if s <= 0:
        return 0.0
    p = h / s
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def nonblack(u8, th=5):
    return float(np.mean(_gray(u8) > th))


def contrast(u8):
    g = _gray(u8)
    return int(g.max() - g.min())


def quality_metrics(u8):
    return {'nonblack': nonblack(u8), 'entropy': entropy(u8),
            'p2p': contrast(u8), 'var': float(np.var(u8.astype(np.float32)))}


def passes(u8, min_nonblack=0.05, min_entropy=1.5, min_p2p=10, min_var=50):
    m = quality_metrics(u8)
    return (m['nonblack'] >= min_nonblack and m['entropy'] >= min_entropy
            and m['p2p'] >= min_p2p and m['var'] >= min_var)


def render(ds, stretch=True, clahe=True, max_size=1024, voi_before_rescale=False):
    """One DICOM frame -> uint8 RGB array. The defaults are the corpus path."""
    arr = load_pixels(ds, voi_before_rescale=voi_before_rescale)
    u8 = to_uint8(arr) if stretch else passthrough_uint8(arr)
    u8 = ensure_rgb(u8, True)
    u8 = apply_clahe(u8, clahe)
    return resize_if_needed(u8, max_size)
