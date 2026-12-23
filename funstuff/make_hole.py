"""Cut a centered transparent rectangle from an image. Requires Pillow."""

from pathlib import Path

from PIL import Image, ImageOps

folder = Path(__file__).resolve().parent / "textures"
INPUT_FILENAME = "brick_wall_texture.jpg"
OUTPUT_FILENAME = "brick_wall_hole.png"
HOLE_WIDTH_FRACTION = 0.5
HOLE_HEIGHT_FRACTION = 0.5


def main():

    input_path = folder / INPUT_FILENAME
    output_path = folder / OUTPUT_FILENAME

    if output_path.suffix.lower() != ".png":
        raise ValueError(
            "Use a .png output filename to keep the transparency.")
    if input_path.resolve() == output_path.resolve():
        raise ValueError(
            "Use a different output filename to protect the input.")
    if not (0 < HOLE_WIDTH_FRACTION < 1 and 0 < HOLE_HEIGHT_FRACTION < 1):
        raise ValueError("Set each hole fraction between 0 and 1, exclusive.")

    with Image.open(input_path) as source:
        image = ImageOps.exif_transpose(source).convert("RGBA")

    width, height = image.size
    if min(width, height) < 3:
        raise ValueError(
            "The image must be at least 3 × 3 to leave a border around the hole.")

    hole_width = min(width - 2, max(1, round(width * HOLE_WIDTH_FRACTION)))
    hole_height = min(height - 2, max(1, round(height * HOLE_HEIGHT_FRACTION)))
    left = (width - hole_width) // 2
    top = (height - hole_height) // 2
    image.paste((0, 0, 0, 0), (left, top, left +
                hole_width, top + hole_height))
    image.save(output_path)
    print(
        f"Saved {output_path} with a centered {hole_width} × {hole_height} hole.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from error
