#!/usr/bin/env python3
"""
Grad-CAM figures for the delivered classifier (Figures 6-9).

**The default output looks like the manuscript's Figures 6-9** (`--style paper`):
Grad-CAM on the last feature layer before the classifier head (`model[-2]`),
coloured with OpenCV's JET map and blended 50/50 over the image by
`pytorch_grad_cam.utils.image.show_cam_on_image` — red and yellow where attention
peaks, through green, to dark blue where it is minimal — one image per file, at
the image's native resolution, with nothing drawn on it.

Two choices change *which structures the maps appear to attend to*, not how they
look, and each is made deliberately here:

  1. TARGET SIGNAL.  Ultralytics' `Classify` head returns `(softmax, logits)` in eval
     mode, and `pytorch_grad_cam` zips its target list against that tuple, so without
     intervention it differentiates the **softmax probability**. Grad-CAM (Selvaraju
     et al.) is defined on the pre-softmax score, and once a class saturates the
     softmax gradient collapses toward zero. `LogitModel` below unwraps the tuple.

  2. THE TRAINING-TIME TRANSFORM.  Inference in Ultralytics is
     `classify_transforms(imgsz)` = Resize(shortest edge -> imgsz, bilinear) +
     CenterCrop(imgsz) + ToTensor + Normalize(mean=0, std=1). That exact transform is
     used, with `imgsz` read from the checkpoint rather than assumed; feeding raw
     pixels at native size would show the model inputs it never saw in training.

Because the model sees the centre square of each image (the crop above), the
figure shows that same square, so every pixel of the map lies over the pixel of
anatomy it was computed from.

`--style ramp` is an alternative rendering: CAM fused across layers 6 and 9 with
flip/scale averaging, a single-hue ramp whose opacity follows the activation,
vector iso-contours and a colorbar, written as vector PDF plus a 600-DPI raster
beside the unmodified image.

Grad-CAM's intrinsic ceiling is the feature grid, not the file: rendering larger
interpolates; it does not invent detail. The manifest records the grid so captions
can state it.

Usage
-----
    source ./env.sh
    python code/8_grad_cam/gradcam.py --input <dir-of-class-folders or image>

The model defaults to the delivered final model (stage 7, seed 42) and the output to
results/8_grad_cam/figures/.
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

# Journals reject Type 3 fonts; 42 embeds TrueType outlines that stay selectable.
matplotlib.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.bbox": "tight",
    "font.size": 8,
})

from protocol import paths, runner, units

DEFAULT_MODEL = (paths.results(units.STAGE_DIRS[7]) / units.seed_unit(units.DELIVERED_SEED)
                 / "final_model" / "final.pt")
DEFAULT_OUT = paths.results(units.STAGE_DIRS[8]) / "figures"

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}

# Single-hue sequential ramp, light -> dark, per the sequential-encoding rule.
# Rainbow maps (OpenCV JET, matplotlib 'jet') are deliberately not offered.
HEAT_RAMP = ["#fde3c2", "#fbc078", "#f59a3c", "#e3701a", "#c24a12", "#96300f", "#6b1d0c"]
COOL_RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
NAMED_RAMPS = {"heat": HEAT_RAMP, "cool": COOL_RAMP}
PERCEPTUAL = {"inferno", "magma", "viridis", "cividis", "plasma"}


class LogitModel(torch.nn.Module):
    """Expose the pre-softmax class scores Grad-CAM is defined on.

    Ultralytics' Classify head returns `(softmax, logits)` when not training; without
    this wrapper pytorch_grad_cam silently differentiates element 0, the softmax.
    """

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        out = self.net(x)
        if isinstance(out, (tuple, list)):
            return out[-1]
        return out


def build_cmap(name):
    """Return (colormap, is_named) for the overlay ramp."""
    if name in NAMED_RAMPS:
        return LinearSegmentedColormap.from_list(name, NAMED_RAMPS[name], N=256)
    if name not in PERCEPTUAL and name not in matplotlib.colormaps:
        raise SystemExit(f"unknown --cmap {name!r}; try: heat, cool, {', '.join(sorted(PERCEPTUAL))}")
    return matplotlib.colormaps[name]


def resize_centercrop(img, size, resample):
    """Ultralytics' classify geometry: shortest edge -> size, then central size x size.

    Applied at `size = imgsz` this reproduces the model input exactly; applied at a
    larger `size` it reproduces the same field of view at render resolution, so the CAM
    and the display base stay registered.
    """
    w, h = img.size
    scale = size / min(w, h)
    img = img.resize((max(1, round(w * scale)), max(1, round(h * scale))), resample=resample)
    w, h = img.size
    left, top = (w - size) // 2, (h - size) // 2
    return img.crop((left, top, left + size, top + size))


def index_native(root):
    """Map stem -> highest-resolution source file, so the display base is not an upscale."""
    index = {}
    if root is None or not Path(root).exists():
        return index
    for path in Path(root).rglob("*"):
        if path.suffix.lower() not in IMAGE_EXTS:
            continue
        try:
            with Image.open(path) as im:
                area = im.size[0] * im.size[1]
        except Exception:
            continue
        prev = index.get(path.stem)
        if prev is None or area > prev[1]:
            index[path.stem] = (path, area)
    return {k: v[0] for k, v in index.items()}


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def render_paper(base_rgb, cam, out_stem):
    """The manuscript's rendering: JET heatmap blended 50/50 over the image."""
    from pytorch_grad_cam.utils.image import show_cam_on_image

    overlay = show_cam_on_image(base_rgb, cam, use_rgb=True, image_weight=0.5)
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(overlay).save(out_stem.with_suffix(".png"))


def render(base_rgb, cam, out_stem, meta, args, cmap):
    """Write one figure as vector PDF plus a high-DPI raster."""
    n_panels = 2 if args.layout == "pair" else 1
    # Panel is square; width is driven by the journal column the caller asked for.
    fig_w = args.width_mm / 25.4
    panel_w = fig_w / n_panels
    fig, axes = plt.subplots(1, n_panels, figsize=(fig_w, panel_w * 1.02), squeeze=False)
    axes = axes[0]

    if args.layout == "pair":
        axes[0].imshow(base_rgb, interpolation="lanczos")
        axes[0].set_axis_off()
        if args.annotate:
            axes[0].text(0.02, 0.98, "A", transform=axes[0].transAxes, va="top", ha="left",
                         fontsize=9, fontweight="bold", color="white",
                         bbox=dict(fc="black", ec="none", alpha=0.55, pad=1.5))

    ax = axes[-1]
    ax.imshow(base_rgb, interpolation="lanczos")

    # Magnitude carried by hue AND opacity, so the anatomy stays visible underneath
    # and low activation recedes to nothing instead of tinting the whole field.
    rgba = cmap(cam)
    rgba[..., 3] = args.alpha_max * smoothstep((cam - args.alpha_floor) / max(1e-6, 1 - args.alpha_floor))
    ax.imshow(rgba, interpolation="bicubic")

    # Vector iso-contours: a print- and CVD-safe secondary encoding of the same values.
    if args.contours:
        levels = [float(x) for x in args.contours.split(",")]
        ax.contour(cam, levels=levels, colors="#1b1b1b", linewidths=0.6, alpha=0.85,
                   antialiased=True)
    ax.set_axis_off()

    if args.annotate:
        label = "B" if args.layout == "pair" else "A"
        ax.text(0.02, 0.98, label, transform=ax.transAxes, va="top", ha="left",
                fontsize=9, fontweight="bold", color="white",
                bbox=dict(fc="black", ec="none", alpha=0.55, pad=1.5))
        ax.text(0.98, 0.02, f"{meta['pred_label']}  p={meta['confidence']:.3f}",
                transform=ax.transAxes, va="bottom", ha="right", fontsize=7, color="white",
                bbox=dict(fc="black", ec="none", alpha=0.55, pad=2))

    if args.colorbar:
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=matplotlib.colors.Normalize(0, 1))
        cb = fig.colorbar(sm, ax=ax, fraction=0.040, pad=0.015)
        cb.set_label("Grad-CAM relative activation", fontsize=7)
        cb.ax.tick_params(labelsize=6, length=2, width=0.5)
        cb.outline.set_linewidth(0.4)

    fig.subplots_adjust(wspace=0.02)
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_stem.with_suffix(".pdf"))
    fig.savefig(out_stem.with_suffix(".png"), dpi=args.dpi)
    if args.tiff:
        fig.savefig(out_stem.with_suffix(".tiff"), dpi=args.dpi, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--input", type=Path, required=True,
                   help="directory of class subfolders, or a single image")
    p.add_argument("--native-root", type=Path, default=None,
                   help="searched by filename stem for a higher-resolution display source")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--method", default="gradcam",
                   choices=["gradcam", "hirescam", "gradcam++", "layercam", "xgradcam", "eigencam"])
    p.add_argument("--style", default="paper", choices=["paper", "ramp"],
                   help="paper: the manuscript's JET overlay (default); ramp: see the module docstring")
    p.add_argument("--layers", default=None,
                   help="indices into model.model to fuse (default: -2 for paper, 6,9 for ramp)")
    p.add_argument("--imgsz", type=int, default=None, help="default: read from the checkpoint")
    p.add_argument("--render-px", type=int, default=1600, help="display-base edge in pixels")
    p.add_argument("--dpi", type=int, default=600)
    p.add_argument("--width-mm", type=float, default=180.0, help="figure width; 85 = single column")
    p.add_argument("--cmap", default="heat")
    p.add_argument("--alpha-floor", type=float, default=0.35)
    p.add_argument("--alpha-max", type=float, default=0.75)
    p.add_argument("--contours", default="0.5,0.7,0.9", help="iso-levels; '' to disable")
    p.add_argument("--layout", default="pair", choices=["pair", "overlay"])
    p.add_argument("--no-colorbar", dest="colorbar", action="store_false")
    p.add_argument("--no-annotate", dest="annotate", action="store_false")
    p.add_argument("--tiff", action="store_true")
    p.add_argument("--aug-smooth", dest="aug_smooth", action="store_true", default=None,
                   help="flip/scale TTA averaging (default: off for paper, on for ramp)")
    p.add_argument("--no-aug-smooth", dest="aug_smooth", action="store_false")
    p.add_argument("--device", default=None)
    p.add_argument("--limit", type=int, default=0, help="process at most N images (0 = all)")
    args = p.parse_args()

    paper = args.style == "paper"
    if args.layers is None:
        args.layers = "-2" if paper else "6,9"
    if args.aug_smooth is None:
        args.aug_smooth = not paper

    try:
        from ultralytics import YOLO
        from ultralytics.data.augment import classify_transforms
        import pytorch_grad_cam as pgc
        from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
    except ImportError as exc:
        raise SystemExit(f"missing dependency: {exc}. Install ultralytics==8.4.32 and grad-cam.")

    methods = {"gradcam": pgc.GradCAM, "hirescam": pgc.HiResCAM, "gradcam++": pgc.GradCAMPlusPlus,
               "layercam": pgc.LayerCAM, "xgradcam": pgc.XGradCAM, "eigencam": pgc.EigenCAM}

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    runner.configure_ultralytics()
    yolo = YOLO(str(args.model))
    if yolo.task != "classify":
        raise SystemExit(f"expected a classification checkpoint, got task={yolo.task!r}")
    net = yolo.model.eval().to(device)
    # Ultralytics freezes every parameter on load, which leaves no graph to differentiate.
    for prm in net.parameters():
        prm.requires_grad_(True)

    ckpt_args = torch.load(str(args.model), map_location="cpu", weights_only=False).get("train_args", {})
    imgsz = args.imgsz or int(ckpt_args.get("imgsz", 640))
    names = yolo.names

    layer_idx = [int(i) for i in args.layers.split(",")]
    target_layers = [net.model[i] for i in layer_idx]

    # The intrinsic ceiling: what grid the CAM is actually computed on.
    grids = {}
    hooks = [net.model[i].register_forward_hook(
        lambda m, inp, out, i=i: grids.__setitem__(i, tuple(out.shape[-2:]))) for i in layer_idx]
    with torch.no_grad():
        net(torch.zeros(1, 3, imgsz, imgsz, device=device))
    for h in hooks:
        h.remove()

    transform = classify_transforms(size=imgsz)
    cam_engine = methods[args.method](model=LogitModel(net), target_layers=target_layers)

    native = index_native(args.native_root)

    src = Path(args.input)
    files = [src] if src.is_file() else sorted(
        f for f in src.rglob("*") if f.suffix.lower() in IMAGE_EXTS)
    if args.limit:
        files = files[: args.limit]
    if not files:
        raise SystemExit(f"no images found under {src}")

    cmap = build_cmap(args.cmap)
    finest = max(max(g) for g in grids.values()) if grids else None
    print(f"model={args.model.name}  imgsz={imgsz}  style={args.style}  method={args.method}  "
          f"layers={layer_idx}  aug_smooth={args.aug_smooth}")
    print(f"CAM grid per layer: { {i: '{}x{}'.format(*g) for i, g in sorted(grids.items())} }"
          f"  -> finest {finest}x{finest}, rendered at "
          f"{'native resolution' if paper else f'{args.render_px}px'}")
    print(f"images={len(files)}  device={device}  out={args.out}")

    records = []
    for n, path in enumerate(files, 1):
        pil = Image.open(path).convert("RGB")
        tensor = transform(pil).unsqueeze(0).to(device).requires_grad_(True)

        with torch.no_grad():
            probs = net(tensor)[0][0]
        cls = int(probs.argmax())

        cam = cam_engine(input_tensor=tensor, targets=[ClassifierOutputTarget(cls)],
                         aug_smooth=args.aug_smooth)[0]

        # Display base: the field of view the model saw, from the largest source
        # available — at its own resolution for the paper style, at --render-px otherwise.
        base_src = native.get(path.stem, path)
        source = Image.open(base_src).convert("RGB")
        side = min(source.size) if paper else args.render_px
        base = resize_centercrop(source, side, Image.Resampling.LANCZOS)
        base_rgb = np.asarray(base, dtype=np.float32) / 255.0

        cam_hi = np.asarray(
            Image.fromarray((np.clip(cam, 0, 1) * 65535).astype(np.uint16)).resize(
                (side, side), Image.Resampling.BICUBIC),
            dtype=np.float32) / 65535.0
        lo, hi = float(cam_hi.min()), float(cam_hi.max())
        cam_hi = (cam_hi - lo) / (hi - lo) if hi > lo else np.zeros_like(cam_hi)

        rel = path.relative_to(src) if src.is_dir() else Path(path.name)
        meta = {
            "image": str(rel),
            "source_for_display": paths.portable(str(base_src)),
            "source_px": list(Image.open(base_src).size),
            "pred_index": cls,
            "pred_label": names[cls],
            "confidence": float(probs[cls]),
        }
        if paper:
            render_paper(base_rgb, cam_hi, args.out / rel.with_suffix(""))
        else:
            render(base_rgb, cam_hi, args.out / rel.with_suffix(""), meta, args, cmap)
        records.append(meta)
        print(f"[{n}/{len(files)}] {rel}  ->  {names[cls]} ({probs[cls]:.3f})")

    manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "script": str(Path(__file__).name),
        "argv": [paths.portable(a) for a in sys.argv[1:]],
        "model": paths.portable(str(args.model)),
        "imgsz": imgsz,
        "preprocess": f"classify_transforms(size={imgsz}) = Resize(shortest->{imgsz}, BILINEAR)"
                      f" + CenterCrop({imgsz}) + ToTensor + Normalize(mean=0, std=1)",
        "target_signal": "pre-softmax logits (Classify head tuple element -1)",
        "style": args.style,
        "rendering": ("show_cam_on_image: COLORMAP_JET blended 50/50 over the image"
                      if paper else "single-hue ramp, opacity by activation, iso-contours"),
        "method": args.method,
        "layers": layer_idx,
        "cam_grid": {str(i): "{}x{}".format(*g) for i, g in sorted(grids.items())},
        "aug_smooth": args.aug_smooth,
        "render_px": "native" if paper else args.render_px,
        "dpi": None if paper else args.dpi,
        "cmap": "jet" if paper else args.cmap,
        "class_names": {int(k): v for k, v in names.items()},
        "images": records,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "manifest.json").write_text(paths.portable(json.dumps(manifest, indent=2)),
                                            encoding="utf-8")
    kind = ".png" if paper else ".pdf + .png"
    print(f"\nwrote {len(records)} figures ({kind}) and manifest.json to {paths.portable(str(args.out))}")


if __name__ == "__main__":
    main()
