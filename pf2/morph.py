from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision
from PIL import Image, ImageDraw, ImageFilter, ImageOps
from scipy.ndimage import affine_transform, label, map_coordinates, maximum_filter
from scipy.spatial import Delaunay


# Edit these settings. Paths are relative to the folder you run Python from.
FIRST_IMAGE = Path("kevin.jpg")
SECOND_IMAGE = Path("jonah.png")
MODEL_PATH = Path("face_landmarker.task")
SEGMENTER_PATH = Path(__file__).resolve().with_name("selfie_segmenter.tflite")
MIDWAY_OUTPUT = Path("midway.png")
VIDEO_OUTPUT = Path("morph.mp4")
FRAME_COUNT = 100
FRAME_MS = 100
# Fraction of the first image's width and height. 1.0 is full size.
OUTPUT_SCALE = 0.2

# Eye-to-eye distance as a fraction of the output width.
FACE_SCALE = 0.23
# Give the second photo more weight mid-transition to soften doubled details.
DISSOLVE_POWER = 3.0
FACE_ONLY = False  # Set to True for a feathered face cutout.
REMOVE_BACKGROUND = True
BACKGROUND_COLOR = (42, 39, 40)

# Ordered MediaPipe face oval, starting at the forehead.
FACE_OVAL = (
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
    397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
)

# MediaPipe indices for the face outline, eyebrows, eyes, nose, and lips.
LANDMARK_IDS = (
    10, 152, 234, 454, 172, 397, 127, 356,
    70, 105, 107, 336, 334, 300,
    33, 133, 362, 263,
    1, 98, 327,
    61, 291, 0, 17,
    338, 297, 332, 284, 251, 389, 361, 323, 288, 365, 379, 378, 400, 377,
    148, 176, 149, 150, 136, 58, 132, 93, 162, 21, 54, 103, 67, 109,
    159, 145, 386, 374, 160, 144, 385, 380,
    13, 14, 37, 267, 84, 314, 78, 308,
)


def load_image(path):
    with Image.open(path) as image:
        return np.asarray(ImageOps.exif_transpose(image).convert("RGB"))


def face_points(detector, image, path):
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image)
    faces = detector.detect(mp_image).face_landmarks
    if len(faces) != 1:
        raise ValueError(
            f"{path}: detected {len(faces)} faces. Use a photo with one face.")

    height, width = image.shape[:2]
    return np.array([
        (point.x * width, point.y * height) for point in faces[0]
    ])


def align_portrait(image, points, output_size):
    """Place the eyes at a common position, angle, and separation."""
    width, height = output_size
    left_eye = points[[33, 133]].mean(axis=0)
    right_eye = points[[362, 263]].mean(axis=0)
    eye_midpoint = (left_eye + right_eye) / 2
    dx, dy = right_eye - left_eye
    if np.hypot(dx, dy) < 1:
        raise ValueError(
            "Could not align the portrait. Both eyes must be visible.")

    target_center = np.array([(width - 1) / 2, (height - 1) * 0.47])
    # Map output coordinates back to the source, including the eye-line rotation.
    inverse = np.array([[dx, -dy], [dy, dx]]) / (width * FACE_SCALE)
    offset = eye_midpoint - inverse @ target_center
    aligned = np.empty((height, width, 3), dtype=np.uint8)
    for channel in range(3):
        aligned[..., channel] = affine_transform(
            image[..., channel], inverse[::-1, ::-1], offset[::-1],
            output_shape=(height, width), order=1, mode="reflect",
        )
    aligned_points = (
        points - eye_midpoint) @ np.linalg.inv(inverse).T + target_center
    return aligned, aligned_points


def extract_person(segmenter, image, face_point):
    """Composite the person mask onto the fixed output color."""
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image)
    result = segmenter.segment(mp_image)
    confidence = result.confidence_masks[0].numpy_view().reshape(
        image.shape[:2])
    # Keep the component connected to the detected face, with room to feather.
    components, _ = label(confidence >= 0.65)
    height, width = confidence.shape
    x, y = np.clip(np.rint(face_point).astype(int), 0, [width - 1, height - 1])
    subject = components[y, x]
    if subject == 0:
        raise ValueError("The person mask did not cover the detected face.")
    margin = max(1, round(min(height, width) * 0.006))
    support = maximum_filter(components == subject, size=2 * margin + 1)
    alpha = np.clip((confidence - 0.4) / 0.45, 0, 1) * support
    mask = Image.fromarray(np.rint(alpha * 255).astype(np.uint8))
    portrait = Image.fromarray(image)
    background = Image.new("RGB", portrait.size, BACKGROUND_COLOR)
    return np.asarray(Image.composite(portrait, background, mask))


def extract_face(image, points):
    """Feather the face oval onto a shared background before warping."""
    portrait = Image.fromarray(image)
    oval = points[list(FACE_OVAL)]
    # Inset slightly to avoid carrying in pixels just outside the face.
    center = oval.mean(axis=0)
    outline = center + 0.96 * (oval - center)
    mask = Image.new("L", portrait.size)
    ImageDraw.Draw(mask).polygon([tuple(point) for point in outline], fill=255)
    eye_distance = float(np.linalg.norm(points[33] - points[263]))
    mask = mask.filter(ImageFilter.GaussianBlur(max(1, eye_distance * 0.035)))
    background = Image.new("RGB", portrait.size, BACKGROUND_COLOR)
    return np.asarray(Image.composite(portrait, background, mask))


def stable_mesh(points_a, points_b, width, height):
    """Add landmark pairs only while the shared mesh stays oriented for all frames."""
    corners = [[0, 0], [width - 1, 0],
               [width - 1, height - 1], [0, height - 1]]
    mesh_a = np.array(corners, dtype=float)
    mesh_b = mesh_a.copy()
    triangles = Delaunay(mesh_a).simplices
    for a, b in zip(points_a, points_b):
        candidate_a = np.vstack((mesh_a, a))
        candidate_b = np.vstack((mesh_b, b))
        mean = (candidate_a + candidate_b) / 2
        if np.min(np.linalg.norm(mean[:-1] - mean[-1], axis=1)) < 0.5:
            continue
        candidate_triangles = Delaunay(mean).simplices
        # Signed double area is quadratic in the warp fraction. Check both
        # endpoints and the minimum inside the interval, when one exists.
        vertices_a = candidate_a[candidate_triangles]
        vertices_b = candidate_b[candidate_triangles]
        area_a = np.linalg.det(vertices_a[:, 1:] - vertices_a[:, :1])
        area_b = np.linalg.det(vertices_b[:, 1:] - vertices_b[:, :1])
        middle = (vertices_a + vertices_b) / 2
        area_mid = np.linalg.det(middle[:, 1:] - middle[:, :1])
        quadratic = 2 * (area_a + area_b - 2 * area_mid)
        linear = area_b - area_a - quadratic
        convex = quadratic > 0
        t = np.clip(-linear[convex] / (2 * quadratic[convex]), 0, 1)
        minimum = area_a[convex] + t * (linear[convex] + t * quadratic[convex])
        if min(area_a.min(), area_b.min(), minimum.min(initial=np.inf)) > 1e-8:
            mesh_a, mesh_b, triangles = candidate_a, candidate_b, candidate_triangles
    if len(mesh_a) < 7:
        raise ValueError(
            "Too few stable landmark pairs. Use photos with both faces visible.")
    return mesh_a, mesh_b, triangles


def morph(first, second, points_a, points_b, triangles, warp_frac, dissolve_frac):
    """Render one RGB frame. Landmark coordinates are (x, y)."""
    height, width = first.shape[:2]
    shape = (1 - warp_frac) * points_a + warp_frac * points_b
    frame = np.empty(first.shape, dtype=float)
    covered = np.zeros((height, width), dtype=bool)

    for indices in triangles:
        vertices = shape[indices]
        origin = vertices[0]
        edges = (vertices[1:] - origin).T
        if np.linalg.det(edges) <= 1e-10:
            raise ValueError(
                "A triangle folded or collapsed. Try photos with more similar head angles."
            )

        left, top = np.maximum(np.floor(vertices.min(axis=0)).astype(int), 0)
        right, bottom = np.minimum(
            np.ceil(vertices.max(axis=0)).astype(int), [width - 1, height - 1]
        )
        y, x = np.mgrid[top:bottom + 1, left:right + 1]
        pixels = np.column_stack((x.ravel(), y.ravel()))

        # Find barycentric coordinates in the intermediate triangle.
        uv = (pixels - origin) @ np.linalg.inv(edges).T
        weights = np.column_stack((1 - uv.sum(axis=1), uv))
        inside = (weights >= -1e-9).all(axis=1)
        weights = weights[inside]
        x, y = pixels[inside].T

        # Use the same coordinates to sample both source triangles.
        xy_a = weights @ points_a[indices]
        xy_b = weights @ points_b[indices]
        for channel in range(3):
            a = map_coordinates(
                first[..., channel], xy_a[:, ::-1].T,
                order=1, mode="nearest", output=float,
            )
            b = map_coordinates(
                second[..., channel], xy_b[:, ::-1].T,
                order=1, mode="nearest", output=float,
            )
            frame[y, x, channel] = (1 - dissolve_frac) * a + dissolve_frac * b
        covered[y, x] = True

    if not covered.all():
        raise ValueError("The mesh left uncovered pixels.")
    return np.rint(frame).clip(0, 255).astype(np.uint8)


def main():
    if FRAME_COUNT < 2 or FRAME_MS <= 0:
        raise ValueError(
            "Use at least 2 frames and a positive frame duration.")
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError(
            "Install FFmpeg and make sure ffmpeg is on your PATH.")

    first = load_image(FIRST_IMAGE)
    second = load_image(SECOND_IMAGE)
    if min(*first.shape[:2], *second.shape[:2]) < 3:
        raise ValueError("Use images of at least 3 × 3 pixels.")

    if not 0 < OUTPUT_SCALE <= 1:
        raise ValueError(
            "Set OUTPUT_SCALE to a number greater than 0 and at most 1.")

    if not np.isfinite(DISSOLVE_POWER) or DISSOLVE_POWER <= 0:
        raise ValueError("Set DISSOLVE_POWER to a positive finite number.")

    if not 0 < FACE_SCALE < 1:
        raise ValueError("Set FACE_SCALE to a number between 0 and 1.")

    height, width = first.shape[:2]
    output_size = (round(width * OUTPUT_SCALE), round(height * OUTPUT_SCALE))
    if min(output_size) < 3:
        raise ValueError(
            "Increase OUTPUT_SCALE so the output is at least 3 × 3 pixels.")

    options = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
        num_faces=2,
    )
    with vision.FaceLandmarker.create_from_options(options) as detector:
        points_a = face_points(detector, first, FIRST_IMAGE)
        points_b = face_points(detector, second, SECOND_IMAGE)

    if REMOVE_BACKGROUND and not FACE_ONLY:
        if not SEGMENTER_PATH.is_file():
            raise FileNotFoundError(
                f"Save the MediaPipe Selfie Segmenter model at {SEGMENTER_PATH}, "
                "or set REMOVE_BACKGROUND = False."
            )
        segmentation_options = vision.ImageSegmenterOptions(
            base_options=BaseOptions(model_asset_path=str(SEGMENTER_PATH)),
            output_confidence_masks=True,
        )
        # With a constant background, compositing before a linear warp and
        # dissolve is equivalent to warping premultiplied color and alpha.
        with vision.ImageSegmenter.create_from_options(segmentation_options) as segmenter:
            first = extract_person(segmenter, first, points_a[1])
            second = extract_person(segmenter, second, points_b[1])

    first, points_a = align_portrait(first, points_a, output_size)
    second, points_b = align_portrait(second, points_b, output_size)
    if FACE_ONLY:
        first = extract_face(first, points_a)
        second = extract_face(second, points_b)
    points_a = points_a[list(LANDMARK_IDS)]
    points_b = points_b[list(LANDMARK_IDS)]

    width, height = output_size
    limit = np.array([width - 1, height - 1])
    inside = (
        (points_a > 0) & (points_a < limit)
        & (points_b > 0) & (points_b < limit)
    ).all(axis=1)
    points_a, points_b, triangles = stable_mesh(
        points_a[inside], points_b[inside], width, height,
    )

    # The shape still progresses linearly. A faster dissolve gives features
    # unique to the first photo, such as glasses, less overlap at the midpoint.
    def frame_at(t):
        dissolve = 1 - (1 - t) ** DISSOLVE_POWER
        return morph(first, second, points_a, points_b, triangles, t, dissolve)

    midway = frame_at(0.5)
    # Stream RGB frames to FFmpeg so the whole animation need not fit in memory.
    with TemporaryDirectory(dir=VIDEO_OUTPUT.parent) as temp_dir:
        temp_video = Path(temp_dir) / VIDEO_OUTPUT.name
        command = [
            ffmpeg, "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-pixel_format", "rgb24",
            "-video_size", f"{width}x{height}", "-framerate", f"1000/{FRAME_MS}",
            "-i", "pipe:0", "-an",
            # YUV 4:2:0 requires even dimensions. Pad by at most one pixel per axis.
            "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(temp_video),
        ]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            try:
                for t in np.linspace(0, 1, FRAME_COUNT):
                    encoder.stdin.write(frame_at(t).tobytes())
                encoder.stdin.close()
            except BrokenPipeError as error:
                raise RuntimeError(
                    "FFmpeg stopped while encoding the video.") from error
            if encoder.wait() != 0:
                raise RuntimeError("FFmpeg could not encode the video.")
        temp_video.replace(VIDEO_OUTPUT)

    Image.fromarray(midway).save(MIDWAY_OUTPUT)
    print(f"Saved {MIDWAY_OUTPUT} and {VIDEO_OUTPUT}")


if __name__ == "__main__":
    main()
