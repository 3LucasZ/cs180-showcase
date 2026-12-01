"""Render a planar window opening over another video or a color-matched crop."""

import math
from contextlib import ExitStack
from pathlib import Path

import cv2 as cv
import numpy as np


# Edit these settings, then run this file with Python.
SOURCE_VIDEO = "fg.mov"
OUTPUT_VIDEO = "out.mp4"

# Set any of these to None to remove that limit.
MAX_SECONDS = 6.0
MAX_FPS = 12.0
MAX_LONG_EDGE = 960

# Set one of these to a path and the other to None.
REVEAL_VIDEO = "bg.mov"
STYLE_REFERENCE = None  # Example: "reference.jpg"

# Leave as None to click the corners, or enter four (x, y) pairs
# in original source pixels: top-left, top-right, bottom-right, bottom-left.
WINDOW_CORNERS = None
TRACK_WINDOW = False
HINGE = "left"
OPEN_START_SECONDS = 1.0
OPEN_DURATION_SECONDS = 4.0
OPEN_ANGLE_DEGREES = 60


def video(stack, path):
    capture = cv.VideoCapture(path)
    stack.callback(capture.release)
    ok, frame = capture.read()
    fps = capture.get(cv.CAP_PROP_FPS)
    if not ok or not math.isfinite(fps) or fps <= 0:
        raise ValueError(
            f"Cannot read video or determine its frame rate: {path}")
    return capture, frame, fps


def select(frame):
    points = []
    name = "Click TL, TR, BR, BL | Enter to accept | R to reset"
    scale = min(1, 1200 / frame.shape[1], 750 / frame.shape[0])
    preview = cv.resize(frame, None, fx=scale, fy=scale)

    def record_click(event, x, y, flags, data):
        if event == cv.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append((x, y))

    cv.namedWindow(name)
    cv.setMouseCallback(name, record_click)
    try:
        while True:
            display = preview.copy()
            for i, point in enumerate(points):
                cv.circle(display, point, 5, (0, 240, 255), -1)
                if i:
                    cv.line(display, points[i - 1], point, (0, 240, 255), 2)
            if len(points) == 4:
                cv.line(display, points[-1], points[0], (0, 240, 255), 2)
            cv.imshow(name, display)
            key = cv.waitKey(20) & 255
            if key == 27 or cv.getWindowProperty(name, cv.WND_PROP_VISIBLE) < 1:
                raise ValueError("Corner selection cancelled.")
            if key == ord("r"):
                points.clear()
            if key in (10, 13) and len(points) == 4:
                return np.float32(points) / scale
    finally:
        cv.destroyAllWindows()


def track(previous, current, quad, index):
    mask = np.zeros_like(previous)
    cv.fillConvexPoly(mask, np.rint(quad).astype(np.int32), 255)
    start = cv.goodFeaturesToTrack(previous, 200, 0.01, 5, mask=mask)
    if start is not None and len(start) >= 8:
        end, status, _ = cv.calcOpticalFlowPyrLK(
            previous, current, start, None)
        if end is not None:
            valid = status.ravel() == 1
            if valid.sum() >= 8:
                motion, inliers = cv.findHomography(
                    start[valid], end[valid], cv.RANSAC, 2.5
                )
                if motion is not None and int(inliers.sum()) >= max(8, valid.sum() / 2):
                    updated = cv.perspectiveTransform(quad[None], motion)[0]
                    if np.isfinite(updated).all() and cv.isContourConvex(updated):
                        return updated
    raise ValueError(
        f"Tracking lost at source frame {index}. "
        "Try increasing MAX_FPS or MAX_LONG_EDGE, "
        "or set TRACK_WINDOW = False for a locked camera."
    )


def opening(corners, angle, hinge):
    """Project the rotated plane into a virtual camera facing the closed window."""
    width = corners[1, 0]
    pivot = 0 if hinge == "left" else width
    offset = corners[:, 0] - pivot
    distance = 2 * width
    depth = distance - np.abs(offset) * np.sin(angle)
    center = corners[2] / 2
    rotated = np.column_stack((pivot + offset * np.cos(angle), corners[:, 1]))
    return np.float32(center + (rotated - center) * (distance / depth[:, None]))


def composite(canvas, tile, homography):
    # Warp premultiplied color and alpha together to avoid dark edge halos.
    layer = np.empty((*tile.shape[:2], 4), np.float32)
    layer[..., :3] = tile
    layer[..., 3] = 1
    warped = cv.warpPerspective(layer, homography, canvas.shape[1::-1])
    blended = warped[..., :3] + canvas * (1 - warped[..., 3:])
    return np.clip(blended, 0, 255).astype(np.uint8)


def lab(image):
    return cv.cvtColor(image.astype(np.float32) / 255, cv.COLOR_BGR2LAB)


def stats(image):
    pixels = lab(image).reshape(-1, 3)
    return pixels.mean(0), pixels.std(0)


def cover(image, width, height):
    """Center-crop the reveal to fit the window without stretching it."""
    h, w = image.shape[:2]
    if w * height > h * width:
        crop = max(1, round(h * width / height))
        left = (w - crop) // 2
        image = image[:, left:left + crop]
    else:
        crop = max(1, round(w * height / width))
        top = (h - crop) // 2
        image = image[top:top + crop, :]
    return cv.resize(image, (width, height))


def render():
    with ExitStack() as stack:
        source, frame, source_fps = video(stack, SOURCE_VIDEO)
        fps = source_fps if MAX_FPS is None else min(source_fps, MAX_FPS)
        frame_limit = (
            None if MAX_SECONDS is None else max(
                1, math.floor(MAX_SECONDS * fps))
        )

        size = frame.shape[1::-1]
        quad = select(frame) if WINDOW_CORNERS is None else np.float32(
            WINDOW_CORNERS)
        if quad.shape != (4, 2):
            raise ValueError("WINDOW_CORNERS must be four (x, y) pairs.")
        if (
            not np.isfinite(quad).all()
            or (quad < 0).any()
            or (quad >= size).any()
            or not cv.isContourConvex(quad)
            or cv.contourArea(quad, oriented=True) < 16
        ):
            raise ValueError(
                "Provide four in-frame corners in TL, TR, BR, BL order.")

        # Use even dimensions for MP4 encoding and map the source corners to match.
        scale = 1 if MAX_LONG_EDGE is None else min(
            1, MAX_LONG_EDGE / max(size))
        render_size = tuple(max(2, int(side * scale) // 2 * 2)
                            for side in size)
        quad *= np.float32(render_size) / size

        edges = np.linalg.norm(quad - np.roll(quad, -1, axis=0), axis=1)
        width = max(2, round((edges[0] + edges[2]) / 2))
        height = max(2, round((edges[1] + edges[3]) / 2))
        rect = np.float32(
            [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]]
        )

        if REVEAL_VIDEO:
            reveal, alternate, reveal_fps = video(stack, REVEAL_VIDEO)
        else:
            reference = cv.imread(STYLE_REFERENCE)
            if reference is None:
                raise ValueError(
                    f"Cannot read style reference: {STYLE_REFERENCE}")
            if render_size != size:
                frame = cv.resize(frame, render_size,
                                  interpolation=cv.INTER_AREA)
            initial = cv.warpPerspective(
                frame, cv.getPerspectiveTransform(quad, rect), (width, height)
            )
            source_mean, source_std = stats(initial)
            target_mean, target_std = stats(reference)
            gain = target_std / np.maximum(source_std, 1)

        writer = cv.VideoWriter(
            OUTPUT_VIDEO, cv.VideoWriter_fourcc(*"mp4v"), fps, render_size
        )
        stack.callback(writer.release)
        if not writer.isOpened():
            raise ValueError(f"Cannot write MP4: {OUTPUT_VIDEO}")

        previous = None
        index = 0
        source_index = 0
        reveal_index = 0
        reveal_ended = False

        while True:
            if frame.shape[1::-1] != render_size:
                frame = cv.resize(frame, render_size,
                                  interpolation=cv.INTER_AREA)

            if TRACK_WINDOW:
                gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
                if previous is not None:
                    quad = track(previous, gray, quad, source_index)
                previous = gray

            elapsed = index / fps - OPEN_START_SECONDS
            if elapsed > 0:
                u = min(1, elapsed / OPEN_DURATION_SECONDS)
                angle = math.radians(OPEN_ANGLE_DEGREES) * u * u * (3 - 2 * u)
                scene = cv.getPerspectiveTransform(rect, quad)
                tile = cv.warpPerspective(
                    frame, cv.getPerspectiveTransform(
                        quad, rect), (width, height)
                )

                if REVEAL_VIDEO:
                    target = math.floor(elapsed * reveal_fps + 1e-8)
                    while reveal_index < target and not reveal_ended:
                        ok, next_frame = reveal.read()
                        reveal_ended = not ok
                        if ok:
                            alternate = next_frame
                            reveal_index += 1
                    background = cover(alternate, width, height)
                else:
                    shifted = (lab(tile) - source_mean) * gain + target_mean
                    shifted[..., 0] = np.clip(shifted[..., 0], 0, 100)
                    styled = cv.cvtColor(shifted, cv.COLOR_LAB2BGR)
                    background = np.uint8(styled.clip(0, 1) * 255)

                door = cv.getPerspectiveTransform(
                    rect, opening(rect, angle, HINGE))
                frame = composite(
                    composite(frame, background, scene), tile, scene @ door)

            writer.write(frame)
            index += 1
            if frame_limit is not None and index >= frame_limit:
                break

            # Skip retrieving frames that won't be warped or written.
            target_index = math.floor(index * source_fps / fps + 1e-8)
            while source_index < target_index and source.grab():
                source_index += 1
            if source_index < target_index:
                break
            ok, frame = source.retrieve()
            if not ok:
                break

        last_time = (index - 1) / fps
        if last_time <= OPEN_START_SECONDS:
            print("Opening starts after the final frame. Set OPEN_START_SECONDS earlier.")
        elif last_time < OPEN_START_SECONDS + OPEN_DURATION_SECONDS:
            print("The clip ends before the window fully opens.")

        print(
            f"Wrote {index} frames at {fps:g} fps, "
            f"{render_size[0]}x{render_size[1]}, to {OUTPUT_VIDEO}"
        )


def main():
    for name, value in (("MAX_SECONDS", MAX_SECONDS), ("MAX_FPS", MAX_FPS)):
        if value is not None and (not math.isfinite(value) or value <= 0):
            raise ValueError(f"{name} must be positive or None.")

    if MAX_LONG_EDGE is not None and (
        not isinstance(MAX_LONG_EDGE, int) or MAX_LONG_EDGE < 2
    ):
        raise ValueError("MAX_LONG_EDGE must be an integer >= 2 or None.")

    if bool(REVEAL_VIDEO) == bool(STYLE_REFERENCE):
        raise ValueError(
            "Set exactly one of REVEAL_VIDEO and STYLE_REFERENCE.")
    if HINGE not in ("left", "right"):
        raise ValueError("Set HINGE to 'left' or 'right'.")
    if not all(map(math.isfinite, (
        OPEN_START_SECONDS, OPEN_DURATION_SECONDS, OPEN_ANGLE_DEGREES
    ))):
        raise ValueError("Animation settings must be finite.")
    if (
        OPEN_START_SECONDS < 0
        or OPEN_DURATION_SECONDS <= 0
        or not 0 < OPEN_ANGLE_DEGREES <= 75
    ):
        raise ValueError("Use start >= 0, duration > 0, and 0 < angle <= 75.")

    output = Path(OUTPUT_VIDEO).resolve()
    inputs = {
        Path(path).resolve()
        for path in (SOURCE_VIDEO, REVEAL_VIDEO, STYLE_REFERENCE)
        if path
    }
    if output.suffix.lower() != ".mp4" or output in inputs:
        raise ValueError("OUTPUT_VIDEO must be a separate .mp4 file.")

    render()


if __name__ == "__main__":
    try:
        main()
    except (ValueError, cv.error) as error:
        raise SystemExit(f"Error: {error}") from None
