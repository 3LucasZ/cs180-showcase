"""Transfer the example transformation A → A′ to a new guide B.

Set the constants below and run this file. Requires NumPy, Pillow, and SciPy.
The matching and coherence steps are based on Hertzmann et al. (2001).
"""

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from scipy.spatial import cKDTree

A_FILENAME = "analogies/A.png"
A_PRIME_FILENAME = "analogies/Ap.png"
B_FILENAME = "analogies/B2.png"
B_PRIME_FILENAME = "analogies/B2p.png"

WINDOW_SIZE = 5  # Odd guide-neighborhood width, in pixels.
GUIDE_CANDIDATES = 6  # Number of similar guide neighborhoods to consider.
OUTPUT_CONTEXT_WEIGHT = 0.35  # Higher values favor continuity in B′.
MAX_IMAGE_SIDE = 512  # Set to None to work at the original image sizes.


def load_rgb(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def guide_features(image, window):
    """Describe each pixel with a Gaussian-weighted RGB patch centered there."""
    height, width = image.shape[:2]
    radius = window // 2
    offsets = np.arange(-radius, radius + 1)
    sigma = window / 4
    weights = np.exp(-(offsets[:, None] ** 2 + offsets ** 2) / (2 * sigma**2))
    # Emphasize the center so, for example, river pixels stay in the river.
    weights[radius, radius] += weights.sum()
    weights = np.sqrt(weights / weights.sum()).astype(np.float32)

    padded = np.pad(
        image, ((radius, radius), (radius, radius), (0, 0)), mode="edge")
    patches = np.lib.stride_tricks.sliding_window_view(
        padded, (window, window), axis=(0, 1))
    return np.ascontiguousarray(patches * weights).reshape(height * width, -1)


def synthesize(a, a_prime, b, window, guide_candidates, output_context_weight):
    """Return B′ by matching B to A and copying corresponding pixels from A′."""
    if a.shape != a_prime.shape:
        raise ValueError(
            "A and A′ must have the same dimensions and be spatially aligned.")
    if window < 3 or window % 2 == 0:
        raise ValueError("WINDOW_SIZE must be an odd integer of at least 3.")
    if guide_candidates < 1:
        raise ValueError("GUIDE_CANDIDATES must be positive.")
    if not np.isfinite(output_context_weight) or output_context_weight < 0:
        raise ValueError(
            "OUTPUT_CONTEXT_WEIGHT must be finite and nonnegative.")

    source_height, source_width = a.shape[:2]
    height, width = b.shape[:2]
    a_features = guide_features(a.astype(np.float32) / 255, window)
    b_features = guide_features(b.astype(np.float32) / 255, window)

    # Flat color regions often contain thousands of identical guide patches.
    unique_features, representatives = np.unique(
        a_features, axis=0, return_index=True)
    tree = cKDTree(unique_features)
    count = min(guide_candidates, len(representatives))
    _, neighbors = tree.query(b_features, k=count, eps=0.1, workers=-1)
    guide_matches = representatives[neighbors].reshape(height, width, count)
    b_features = b_features.reshape(height, width, -1)

    # These neighbors of p are available when synthesizing in row-major order.
    dy = np.array([-1, -1, -1, 0])
    dx = np.array([-1, 0, 1, -1])
    source = a_prime.astype(np.float32) / 255
    padded = np.pad(source, ((1, 1), (1, 1), (0, 0)), mode="edge")
    source_context = np.stack(
        [padded[1 + sy:1 + sy + source_height, 1 + sx:1 + sx + source_width]
         for sy, sx in zip(dy, dx)],
        axis=2,
    ).reshape(-1, len(dy), 3)
    source = source.reshape(-1, 3)

    output = np.empty((height, width, 3), dtype=np.float32)
    selected = np.empty((height, width), dtype=np.intp)
    for y in range(height):
        for x in range(width):
            known = np.flatnonzero(
                (y + dy >= 0) & (x + dx >= 0) & (x + dx < width))
            past_y, past_x = y + dy[known], x + dx[known]

            # If a neighbor matched a point in A, try extending that same source patch.
            qy, qx = np.divmod(selected[past_y, past_x], source_width)
            qy, qx = qy - dy[known], qx - dx[known]
            valid = (qy >= 0) & (qy < source_height) & (
                qx >= 0) & (qx < source_width)
            coherent = qy[valid] * source_width + qx[valid]
            candidates = np.concatenate((coherent, guide_matches[y, x]))

            differences = a_features[candidates] - b_features[y, x]
            scores = np.square(differences).sum(axis=1) / 3
            if len(known):
                differences = source_context[candidates[:,
                                                        None], known] - output[past_y, past_x]
                scores += output_context_weight * \
                    np.square(differences).mean(axis=(1, 2))

            best = candidates[np.argmin(scores)]
            selected[y, x] = best
            output[y, x] = source[best]

    return np.rint(output * 255).astype(np.uint8)


def main():
    folder = Path(__file__).resolve().parent
    a_path = folder / A_FILENAME
    a_prime_path = folder / A_PRIME_FILENAME
    b_path = folder / B_FILENAME
    output_path = folder / B_PRIME_FILENAME
    if output_path.resolve() in {path.resolve() for path in (a_path, a_prime_path, b_path)}:
        raise ValueError(
            "B_PRIME_FILENAME must differ from the input filenames.")

    a, a_prime, b = (load_rgb(path) for path in (a_path, a_prime_path, b_path))
    if a.size != a_prime.size:
        raise ValueError(
            f"A and A′ must have the same dimensions. Got {a.size} and {a_prime.size}.")

    if MAX_IMAGE_SIDE is not None:
        if MAX_IMAGE_SIDE < 1:
            raise ValueError("MAX_IMAGE_SIDE must be positive or None.")
        # Use a common scale so the patches in A and B cover comparable areas.
        scale = min(1, MAX_IMAGE_SIDE / max(*a.size, *b.size))
        a, a_prime, b = (
            image.resize(
                (max(1, round(image.width * scale)),
                 max(1, round(image.height * scale))),
                Image.Resampling.LANCZOS,
            )
            for image in (a, a_prime, b)
        )

    print(
        f"Applying the {a.width} × {a.height} example to B ({b.width} × {b.height})…", flush=True)
    result = synthesize(
        np.asarray(a), np.asarray(a_prime), np.asarray(b),
        WINDOW_SIZE, GUIDE_CANDIDATES, OUTPUT_CONTEXT_WEIGHT,
    )
    Image.fromarray(result).save(output_path)
    print(f"Saved {output_path}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from error
