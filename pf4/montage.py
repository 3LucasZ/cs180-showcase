"""Turn one upper-body portrait into a match-cut montage."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image, ImageFilter, ImageOps

# Change this to the path of your one input image.
PORTRAIT = Path("jonah  .jpg")

# Where to save the finished video.
OUTPUT = Path("montage-10-scenes.mp4")

# Use "raw" for the baseline or "expanded" to give garments more room.
MASK_MODE = "expanded"

# Set to Path("debug") to save intermediate masks and stills.
DEBUG_DIR = None

# Controls the reproducibility of the generated looks.
SEED = 180

# Number of diffusion steps per look.
STEPS = 25

# Maximum number of generation attempts per look.
ATTEMPTS = 3

# Pretrained checkpoints for portrait parsing and clothing edits.
PARSER_MODEL = "mattmdjaga/segformer_b2_clothes"
EDIT_MODEL = "stable-diffusion-v1-5/stable-diffusion-inpainting"
# Edit these prompts to change the look of each preset garment.
LOOKS = {
    "beanie": "A portrait of the same person wearing a dark green knitted beanie, realistic ribbed knit, matching the original lighting",
    "jacket": "A portrait of the same person wearing a blue denim jacket, visible denim seams and collar, matching the original lighting",
}
# Seconds per cut. Ten cuts at half a second each make a five-second montage.
SECONDS_PER_SCENE = 0.5

# Set to False to preview only the three wardrobe looks on the original background.
USE_BACKDROPS = True

# Each entry pairs a wardrobe look with its bundled photo, in playback order.
SCENES = (
    ("original", None),
    ("beanie", "01-blue-mountains.jpg"),
    ("jacket", "02-autumn-forest.jpg"),
    ("beanie", "03-neon-street.jpg"),
    ("original", "04-cafe.jpg"),
    ("beanie", "05-snowy-pines.jpg"),
    ("original", "06-coastal-dunes.jpg"),
    ("jacket", "07-cherry-blossoms.jpg"),
    ("original", "08-sandstone-canyon.jpg"),
    ("jacket", "09-waterfall.jpg"),
)


def load_parser():
    from transformers import AutoImageProcessor, AutoModelForSemanticSegmentation

    processor = AutoImageProcessor.from_pretrained(PARSER_MODEL)
    model = AutoModelForSemanticSegmentation.from_pretrained(
        PARSER_MODEL).eval()
    return processor, model


def parse_portrait(image, processor, model):
    import torch

    with torch.inference_mode():
        logits = model(**processor(images=image, return_tensors="pt")).logits
        logits = torch.nn.functional.interpolate(
            logits, size=(image.height, image.width), mode="bilinear", align_corners=False
        )
    return logits.argmax(dim=1)[0].numpy()


def mask_image(pixels):
    return Image.fromarray(pixels.astype(np.uint8) * 255)


def build_masks(labels, mode):
    # ATR labels from the segmentation checkpoint.
    face = np.isin(labels, [3, 11])
    if not face.any():
        raise ValueError(
            "No face detected. Use a portrait with one clearly visible face.")
    ys, xs = np.nonzero(face)
    face_height = int(ys.max() - ys.min() + 1)
    rows = np.arange(labels.shape[0])[:, None]
    upper_head = np.isin(labels, [1, 2]) & (
        rows <= ys.min() + 0.35 * face_height)
    clothing = np.isin(labels, [4, 7])
    protected = np.asarray(
        mask_image(face).filter(ImageFilter.MaxFilter(
            2 * max(2, face_height // 25) + 1))
    ) > 0
    masks = {}
    for name, region, expansion in (
        ("beanie", upper_head, 0.22),
        ("jacket", clothing, 0.10),
    ):
        if not region.any():
            raise ValueError(
                f"No editable {name} region detected. Try a portrait with visible hair and shirt.")
        radius = max(2, round(face_height * expansion))
        if mode == "expanded":
            dilated = np.asarray(mask_image(region).filter(
                ImageFilter.MaxFilter(2 * radius + 1))) > 0
            allowed = [0, 1, 2] if name == "beanie" else [0, 4, 7, 14, 15]
            region = dilated & np.isin(labels, allowed)
        editable = region & ~protected
        if not editable.any():
            raise ValueError(f"The protected face covers the {name} mask.")
        masks[name] = mask_image(editable)
    anchor = (float(xs.mean() + 0.5), float(ys.mean() + 0.5))
    return masks, anchor


def composite(original, generated, mask):
    # Feather inward so original pixels outside the mask stay exact.
    interior = mask.filter(ImageFilter.MinFilter(
        5)).filter(ImageFilter.GaussianBlur(2))
    alpha = np.minimum(np.asarray(interior), np.asarray(mask))
    return Image.composite(generated, original, Image.fromarray(alpha))


def edit_portrait(image, masks, seed, steps):
    import torch
    from diffusers import StableDiffusionInpaintPipeline

    device = "cuda" if torch.cuda.is_available(
    ) else "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    print(f"Loading inpainting model on {device}", flush=True)
    pipeline = StableDiffusionInpaintPipeline.from_pretrained(
        EDIT_MODEL, variant="fp16", use_safetensors=True, torch_dtype=dtype
    ).to(device)
    if device == "mps":
        pipeline.enable_attention_slicing()
    edits = {"original": image}
    for index, (name, prompt) in enumerate(LOOKS.items()):
        print(f"Generating {name}", flush=True)
        for attempt in range(ATTEMPTS):
            result = pipeline(
                prompt=prompt,
                image=image,
                mask_image=masks[name],
                width=image.width,
                height=image.height,
                num_inference_steps=steps,
                strength=0.99,
                generator=torch.Generator(device="cpu").manual_seed(
                    seed + index + attempt * len(LOOKS)),
            )
            if not (result.nsfw_content_detected and result.nsfw_content_detected[0]):
                edits[name] = composite(
                    image, result.images[0].convert("RGB"), masks[name])
                break
            print(
                f"The model rejected the {name} result. Trying a new seed.", flush=True)
        else:
            raise RuntimeError(
                f"The model rejected every {name} result. Try a different portrait.")
    return edits


def replace_background(image, backdrop, labels, protected_face):
    # Soften the cutout edge while keeping the original face pixels opaque.
    foreground = mask_image(labels != 0).filter(ImageFilter.GaussianBlur(1))
    alpha = np.maximum(np.asarray(foreground), np.asarray(protected_face))
    return Image.composite(image, backdrop, Image.fromarray(alpha))


def render(edits, anchor, output):
    fps = 24
    frames_per_scene = round(SECONDS_PER_SCENE * fps)
    frame_count = len(edits) * frames_per_scene
    width, height = edits[0].size
    cx, cy = anchor
    with tempfile.TemporaryDirectory(dir=output.parent) as directory:
        temporary = Path(directory) / "montage.mp4"
        command = [
            "ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{width}x{height}", "-r", str(fps), "-i", "-", "-an",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(temporary),
        ]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            for frame in range(frame_count):
                time = frame / (frame_count - 1)
                scale = 0.63 + 0.37 * (time * time * (3 - 2 * time))
                inset = 1 - scale
                # Hold the face at the same relative screen position across the pullback.
                box = (cx * inset, cy * inset, width * scale +
                       cx * inset, height * scale + cy * inset)
                look = edits[frame // frames_per_scene]
                crop = look.transform(
                    (width, height), Image.Transform.EXTENT, box, Image.Resampling.BICUBIC)
                encoder.stdin.write(crop.tobytes())
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError("FFmpeg could not encode the montage.")
        os.replace(temporary, output)


def main():
    if STEPS < 2 or ATTEMPTS < 1 or OUTPUT.suffix.lower() != ".mp4":
        raise ValueError(
            "Use at least two steps, one attempt, and an .mp4 output path.")
    if not np.isfinite(SECONDS_PER_SCENE) or SECONDS_PER_SCENE < 1 / 24:
        raise ValueError(
            "Set SECONDS_PER_SCENE to at least one video frame (1/24 second).")
    if MASK_MODE not in {"raw", "expanded"}:
        raise ValueError('MASK_MODE must be "raw" or "expanded".')
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("FFmpeg is required on PATH.")
    if OUTPUT.exists():
        raise ValueError(f"Output already exists: {OUTPUT}")
    with Image.open(PORTRAIT) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    scale = 640 / max(image.size)
    size = tuple(round(length * scale / 8) * 8 for length in image.size)
    if min(size) < 192:
        raise ValueError(
            "Use a portrait with an aspect ratio between approximately 1:3 and 3:1.")
    image = image.resize(size, Image.Resampling.LANCZOS)
    timeline = SCENES if USE_BACKDROPS else tuple(
        (name, None) for name in ("original", *LOOKS))
    backdrops = []
    for _, filename in timeline:
        backdrop = None
        if filename is not None:
            path = Path(__file__).resolve().parent / "assets" / filename
            with Image.open(path) as source:
                backdrop = ImageOps.fit(
                    ImageOps.exif_transpose(source).convert("RGB"),
                    image.size,
                    Image.Resampling.LANCZOS,
                )
        backdrops.append(backdrop)
    print("Detecting face, hair, and clothing", flush=True)
    processor, model = load_parser()
    labels = parse_portrait(image, processor, model)
    masks, anchor = build_masks(labels, MASK_MODE)
    if DEBUG_DIR:
        DEBUG_DIR.mkdir(parents=True, exist_ok=True)
        for name, mask in masks.items():
            mask.save(DEBUG_DIR / f"{name}-mask.png")
    edits = edit_portrait(image, masks, SEED, STEPS)
    face = mask_image(np.isin(labels, [3, 11]))
    foreground_labels = {"original": labels}
    scenes = []
    for (name, _), backdrop in zip(timeline, backdrops):
        subject = edits[name]
        if backdrop is not None:
            if name not in foreground_labels:
                foreground_labels[name] = parse_portrait(
                    subject, processor, model)
            subject = replace_background(
                subject, backdrop, foreground_labels[name], face)
        scenes.append(subject)
    if DEBUG_DIR:
        for index, ((name, _), scene) in enumerate(zip(timeline, scenes), start=1):
            scene.save(DEBUG_DIR / f"{index:02d}-{name}.png")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    render(scenes, anchor, OUTPUT)
    print(f"Saved {OUTPUT.resolve()}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, ImportError) as error:
        sys.exit(f"Montage failed: {error}")
