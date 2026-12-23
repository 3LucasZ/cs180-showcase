"""
Complexity: O(M*C*W^2)
M = number of pixels to fill
C = number of valid source neighborhoods
W = neighborhood window width
"""

"""Grow a texture from an example using Efros and Leung's spatial sampling.

Edit the constants below, then run this file with Python. Requires NumPy and
Pillow. Relative filenames are resolved from the directory containing this file.
Pixels with alpha below 255 are treated as holes when the input has transparency.
"""


from PIL import Image, ImageOps
from pathlib import Path
import numpy as np

DIR = Path(__file__).resolve().parent / "textures"
# INPUT_FILENAME = DIR / "brick_wall_texture.jpg"
INPUT_FILENAME = DIR / "brick_wall_hole_small.png"
OUTPUT_FILENAME = DIR / "brick_wall_filled.jpg"

# For opaque inputs, generate a new texture at this size. Hole filling uses the input size.
OUTPUT_WIDTH = 128
OUTPUT_HEIGHT = 128

# An odd width in pixels. Use a wider window for larger motifs.
WINDOW_SIZE = 15

MATCH_TOLERANCE = 0.10  # Include matches up to 10% worse than the best one.
RANDOM_SEED = 42  # Set to None to get a fresh random result on each run.

# Downscale opaque samples for speed. None keeps full resolution.
SAMPLE_MAX_SIDE = 64


def synthesize(sample, width, height, window, tolerance, rng, known_mask=None):
    """Grow from a seed patch, or fill holes in a partially known sample."""
    if width < 1 or height < 1:
        raise ValueError("OUTPUT_WIDTH and OUTPUT_HEIGHT must be positive.")
    if window < 3 or window % 2 == 0:
        raise ValueError("WINDOW_SIZE must be an odd integer of at least 3.")
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("MATCH_TOLERANCE must be finite and nonnegative.")

    sample_height, sample_width = sample.shape[:2]
    if min(sample_height, sample_width) < window:
        raise ValueError(
            f"The working sample is {sample_width} × {sample_height} pixels. "
            f"Both sides must fit the {window}-pixel window. "
            "Decrease WINDOW_SIZE or increase SAMPLE_MAX_SIDE."
        )

    radius = window // 2
    canvas = (slice(radius, radius + height), slice(radius, radius + width))
    result = np.zeros((height + 2 * radius, width +
                      2 * radius, 3), dtype=np.uint8)
    filled = np.zeros(result.shape[:2], dtype=bool)

    # Start with the known input pixels in hole-filling mode or a 3 × 3 seed otherwise.
    if known_mask is not None:
        result[canvas] = sample
        filled[canvas] = known_mask
    else:
        seed_height, seed_width = min(3, height), min(3, width)
        source_y = rng.integers(sample_height - seed_height + 1)
        source_x = rng.integers(sample_width - seed_width + 1)
        seed_y = radius + (height - seed_height) // 2
        seed_x = radius + (width - seed_width) // 2
        seed = (slice(seed_y, seed_y + seed_height),
                slice(seed_x, seed_x + seed_width))
        result[seed] = sample[source_y:source_y +
                              seed_height, source_x:source_x + seed_width]
        filled[seed] = True

    patches = np.lib.stride_tricks.sliding_window_view(
        sample.astype(np.float32), (window, window), axis=(0, 1)
    )
    source_centers = sample[radius:-radius, radius:-radius]
    if known_mask is not None:
        # Search only windows that were fully opaque in the original image.
        source_windows = np.lib.stride_tricks.sliding_window_view(
            known_mask, (window, window))
        valid = source_windows.all(axis=(-2, -1))
        if not valid.any():
            raise ValueError(
                "The input needs at least one fully opaque WINDOW_SIZE neighborhood.")
        patches = patches[valid]
        source_centers = source_centers[valid]

    # Store RGBs by window position, then source patch.
    source_colors = np.ascontiguousarray(
        np.moveaxis(patches, (-2, -1, -3), (0, 1, -1)))
    source_colors = source_colors.reshape(window * window, -1, 3)
    source_centers = source_centers.reshape(-1, 3)

    offsets = np.arange(-radius, radius + 1)
    sigma = window / 6.4
    gaussian = np.exp(-(offsets[:, None] ** 2 +
                      offsets ** 2) / (2 * sigma ** 2))
    gaussian = gaussian.ravel().astype(np.float32)

    known_windows = np.lib.stride_tricks.sliding_window_view(
        filled, (window, window))
    adjacent = known_windows[..., radius - 1:radius + 2, radius - 1:radius + 2]

    while True:
        # Grow in layers, preferring frontier pixels with the most known neighbors.
        frontier = np.argwhere(adjacent.any(axis=(-2, -1)) & ~filled[canvas])
        if len(frontier) == 0:
            break
        rng.shuffle(frontier)
        known_counts = known_windows[frontier[:, 0],
                                     frontier[:, 1]].sum(axis=(1, 2))
        frontier = frontier[np.argsort(-known_counts, kind="stable")]

        for y, x in frontier:
            known = known_windows[y, x].ravel()
            context = result[y:y + window, x:x + window].reshape(-1, 3)[known]
            weights = gaussian[known]
            weights /= weights.sum()
            differences = source_colors[known] - context[:, None, :]
            errors = np.einsum("kpc,kpc,k->p", differences,
                               differences, weights)
            matches = np.flatnonzero(errors <= errors.min() * (1 + tolerance))

            center = (y + radius, x + radius)
            result[center] = source_centers[rng.choice(matches)]
            filled[center] = True

    return result[canvas]


def main():

    input_path = DIR / INPUT_FILENAME
    output_path = DIR / OUTPUT_FILENAME
    if input_path.resolve() == output_path.resolve():
        raise ValueError(
            "INPUT_FILENAME and OUTPUT_FILENAME must point to different files.")

    with Image.open(input_path) as image:
        image = ImageOps.exif_transpose(image).convert("RGBA")

    rgba = np.asarray(image)
    known_mask = rgba[:, :, 3] == 255
    if known_mask.all():
        known_mask = None
        image = image.convert("RGB")
        if SAMPLE_MAX_SIDE is not None:
            if SAMPLE_MAX_SIDE < WINDOW_SIZE:
                raise ValueError(
                    "SAMPLE_MAX_SIDE must fit WINDOW_SIZE or be None.")
            image.thumbnail((SAMPLE_MAX_SIDE, SAMPLE_MAX_SIDE),
                            Image.Resampling.LANCZOS)
        sample = np.asarray(image)
        width, height = OUTPUT_WIDTH, OUTPUT_HEIGHT
        print(
            f"Synthesizing {width} × {height} from {image.width} × {image.height} pixels…",
            flush=True,
        )
    else:
        sample = rgba[:, :, :3]
        width, height = image.size
        hole_pixels = known_mask.size - np.count_nonzero(known_mask)
        print(
            f"Filling {hole_pixels:,} missing pixels in {width} × {height}…", flush=True)

    result = synthesize(
        sample, width, height, WINDOW_SIZE, MATCH_TOLERANCE,
        np.random.default_rng(RANDOM_SEED), known_mask,
    )
    Image.fromarray(result).save(output_path)
    print(f"Saved {output_path}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from error
