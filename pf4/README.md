# One Image, Many Looks

Give the script one photo of a person with their full head and upper torso visible. Leave some space above the head for the hat. It produces a five-second MP4 with ten scenes with different backdrops separated by hard cuts during a smooth digital pullback.

## Run

Install Python 3.10 or newer and FFmpeg. Set `PORTRAIT` near the top of `montage.py` to your image path. From this folder, run:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python montage.py
```

The first run downloads several gigabytes of pretrained model weights from Hugging Face. Once downloaded, inference runs on your machine with CUDA, Apple Metal, or CPU. CPU inference can be slow. The default output is `montage-10-scenes.mp4`. The portrait is the only image you supply. The script generates two wardrobe edits, then reuses those and the original look with nine bundled photos. Each shot lasts half a second by default. To change the pacing or order, edit `SECONDS_PER_SCENE` or `SCENES` at the top of the script.

## Scene order and photo credits

1. Original portrait and background
2. Beanie · [Blue mountains](https://unsplash.com/photos/misty-blue-mountains-rise-above-calm-water-BiLh-YznD0I)
3. Denim jacket · [Autumn forest](https://unsplash.com/photos/a-path-through-an-autumn-forest-with-golden-leaves--ZhqyFURr7s/)
4. Beanie · [Neon street](https://unsplash.com/photos/a-city-street-at-night-with-neon-lights-GZIk-Sq9PGg)
5. Original outfit · [Café](https://unsplash.com/photos/interior-of-a-cafe-with-graffiti-and-bookshelves--oOkWRitZb0)
6. Beanie · [Snowy pines](https://unsplash.com/photos/snow-covered-pine-trees-in-a-serene-winter-forest-mqEKg5D6lnE)
7. Original outfit · [Coastal dunes](https://unsplash.com/photos/sand-dunes-meet-the-ocean-under-a-clear-blue-sky-hJKRf9_KbhU)
8. Denim jacket · [Cherry blossoms](https://unsplash.com/photos/a-path-lined-with-blooming-cherry-blossom-trees-lzgHW5MDX-k)
9. Original outfit · [Sandstone canyon](https://unsplash.com/photos/sunlight-streams-into-a-narrow-sandstone-canyon-U8F6BD3hhCc)
10. Denim jacket · [Waterfall](https://unsplash.com/photos/a-waterfall-in-the-middle-of-a-jungle-fRU7oYBisqc)

The nine bundled photos are available under the [Unsplash License](https://unsplash.com/license).

## CS180 experiment

The script segments the input using SegFormer trained on clothing labels. It builds editable masks for a knit beanie and denim jacket. Stable Diffusion Inpainting edits the garments. The script segments each edited still to include the new silhouette, then composites it onto an existing backdrop with a feathered edge. The initial look uses the original portrait. The compositor feathers inward from the mask edge so pixels outside the edit region stay unchanged in the stills.

Set `USE_BACKDROPS = False` for both runs so the comparison isolates garment mask expansion. Use these settings at the top of `montage.py`.

| Setting | Baseline | Expanded |
| --- | --- | --- |
| `MASK_MODE` | `"raw"` | `"expanded"` |
| `OUTPUT` | `Path("raw.mp4")` | `Path("expanded.mp4")` |
| `DEBUG_DIR` | `Path("raw")` | `Path("expanded")` |

Both runs use the same prompts and seeds. Compare whether each intended garment appears, how well it fits the silhouette, and whether seams are visible. A face pixel comparison is a check on preservation. It does not measure whether a garment looks realistic.
