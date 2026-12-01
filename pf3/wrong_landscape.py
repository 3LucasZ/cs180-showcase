"""Rearrange a photograph into three seam-matched mosaics.

Install Pillow and NumPy, then run python3 wrong_landscape.py.
Edit the settings below to change the input, output, or search parameters.
The generated HTML gallery opens locally and contains its own images.
"""

import base64
from functools import lru_cache
from io import BytesIO
from itertools import product
import math
from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageOps


HERE = Path(__file__).resolve().parent  # Folder containing this script.
IMAGE_PATH = HERE / 'nature.png'  # Source photograph.
OUTPUT_PATH = HERE / 'wrong_landscape.html'  # Where to save the gallery.
# Output width in pixels. Height follows the source aspect ratio.
IMAGE_WIDTH = 720

# Larger grids give greedy fill more candidates to check. Each tile needs
# at least 8 pixels per side at the chosen IMAGE_WIDTH.
GRID_SIZE = 60  # Number of tile rows and columns.
# Keep the outer ring in its original positions and orientations.
FIX_BORDER = True
# 'greedy' runs just the fill; 'refined' also anneals it.
ARRANGEMENT_MODE = 'refined'
REFINEMENT_STEPS = 85_000  # Number of moves attempted in the refinement pass.
RANDOM_SEED = 0  # Seed for the refinement moves.

EDGE_SAMPLES = 8  # Color samples per edge for on-demand seam scoring.
SEAM_CACHE_SIZE = 65_536  # Maximum number of cached seam scores.
# Match the original patch's coarse colors at each position.
APPEARANCE_WEIGHT = 2.0
# Positive favors short moves, zero is neutral, negative favors long moves.
TRAVEL_WEIGHT = 0.1
# Cost of keeping a pair that touched in the original.
ORIGINAL_NEIGHBOR_PENALTY = 0.45
SEAM_THRESHOLD = 0.16  # Mismatches above this level get an extra penalty.
# Strength of the quadratic penalty for conspicuous seams.
SEAM_OUTLIER_WEIGHT = 5.0
# Start cool to preserve the greedy layout.
REFINEMENT_START_TEMPERATURE = 0.05

# The list gives relative probabilities for 0°, 90°, 180°, and 270°
# counterclockwise, then those same rotations after a horizontal flip.
# Zero disables an orientation. Seams and color still influence the final mix.
ORIENTATION_PROBABILITIES = [0.65, 0, 0, 0, 0.35, 0, 0, 0]
# Strength of the probability preference in scoring.
ORIENTATION_BIAS_WEIGHT = 0.025
ORIENTATIONS = 8  # Four rotations, each with and without a reflection.


def variants(tile):
    """Four rotations of the tile and four rotations of its reflection."""
    height, width = tile.shape[:2]
    result = []
    for source, turns in product((tile, np.fliplr(tile)), range(4)):
        oriented = np.rot90(source, turns)
        if oriented.shape[:2] != (height, width):
            # A quarter-turn swaps the dimensions of a rectangular tile.
            oriented = np.asarray(Image.fromarray(oriented).resize(
                (width, height), Image.Resampling.BICUBIC
            ))
        result.append(oriented)
    return result


def edge_profiles(tiles, samples):
    """Extract color profiles for right and down joins."""
    height, width = tiles[0].shape[:2]
    rows = np.linspace(0, height - 1, samples).astype(int)
    cols = np.linspace(0, width - 1, samples).astype(int)
    sides = (
        (lambda tile: tile[rows, -3:].mean(axis=1),
         lambda tile: tile[rows, :3].mean(axis=1)),
        (lambda tile: tile[-3:, cols].mean(axis=0),
         lambda tile: tile[:3, cols].mean(axis=0)),
    )
    for outgoing_side, incoming_side in sides:
        outgoing = np.asarray([outgoing_side(tile)
                              for tile in tiles], dtype=np.float32) / 255
        incoming = np.asarray([incoming_side(tile)
                              for tile in tiles], dtype=np.float32) / 255
        yield outgoing, incoming


def on_demand_seam_cost(tiles):
    """Score visited joins using compact edge profiles and a bounded cache."""
    profiles = [
        (outgoing.reshape(len(tiles), -1), incoming.reshape(len(tiles), -1),
         np.diff(outgoing, axis=1).reshape(len(tiles), -1),
         np.diff(incoming, axis=1).reshape(len(tiles), -1))
        for outgoing, incoming in edge_profiles(tiles, EDGE_SAMPLES)
    ]
    scalar_profiles = [tuple(profile.tolist()
                             for profile in axis) for axis in profiles]
    color_scale = math.sqrt(3 * EDGE_SAMPLES)
    gradient_scale = math.sqrt(3 * (EDGE_SAMPLES - 1))

    @lru_cache(maxsize=SEAM_CACHE_SIZE)
    def cost(axis, left, right):
        outgoing, incoming, outgoing_gradient, incoming_gradient = scalar_profiles[axis]
        color = math.dist(outgoing[left], incoming[right]) / color_scale
        gradient = math.dist(
            outgoing_gradient[left], incoming_gradient[right]) / gradient_scale
        return color + 0.7 * gradient

    def batch_cost(axis, left, right):
        outgoing, incoming, outgoing_gradient, incoming_gradient = profiles[axis]
        color = np.linalg.norm(
            outgoing[left] - incoming[right], axis=-1) / color_scale
        gradient = np.linalg.norm(
            outgoing_gradient[left] - incoming_gradient[right], axis=-1
        ) / gradient_scale
        return color + 0.7 * gradient

    return cost, batch_cost


def grid_edges(grid):
    edges = []
    for row, col in product(range(grid), repeat=2):
        position = row * grid + col
        if col + 1 < grid:
            edges.append((0, position, position + 1))
        if row + 1 < grid:
            edges.append((1, position, position + grid))
    return edges


def appearance_profiles(tiles):
    """Keep a 2 by 2 thumbnail of each oriented patch for composition scoring."""
    return np.asarray([
        np.asarray(Image.fromarray(tile).resize(
            (2, 2), Image.Resampling.BOX)).ravel()
        for tile in tiles
    ], dtype=np.float32) / 255


def strengthen_seam(scores):
    excess = np.maximum(scores - SEAM_THRESHOLD, 0)
    return scores + SEAM_OUTLIER_WEIGHT * np.square(excess)


def greedy_fill(grid, edges, movable, batch_seam, profiles, travel, neighbors,
                options, orientation_costs):
    """Place one unused patch at a time in row-major order."""
    count = grid * grid
    board = np.arange(count) * ORIENTATIONS
    board[movable] = -1
    incident = [[] for _ in range(count)]
    for axis, left, right in edges:
        incident[left].append((axis, right, True))
        incident[right].append((axis, left, False))

    coordinates = np.arange(count)
    rows, cols = coordinates // grid, coordinates % grid
    candidates = (np.asarray(movable)[:, None]
                  * ORIENTATIONS + options).ravel()
    for pos in movable:
        identities = candidates // ORIENTATIONS
        distances = abs(rows[pos] - rows[identities]) + \
            abs(cols[pos] - cols[identities])
        scores = travel * distances / (2 * (grid - 1))
        scores += APPEARANCE_WEIGHT * np.linalg.norm(
            profiles[candidates] - profiles[pos * ORIENTATIONS], axis=1
        ) / math.sqrt(profiles.shape[1])
        scores += orientation_costs[candidates % ORIENTATIONS]
        for axis, neighbor, outgoing in incident[pos]:
            state = board[neighbor]
            if state < 0:
                continue
            left, right = (candidates, state) if outgoing else (
                state, candidates)
            scores += strengthen_seam(batch_seam(axis, left, right))
            tile = state // ORIENTATIONS
            adjacent = abs(rows[tile] - rows[identities]) + \
                abs(cols[tile] - cols[identities])
            scores += neighbors * (adjacent == 1)
        state = int(candidates[np.argmin(scores)])
        board[pos] = state
        candidates = candidates[identities != state // ORIENTATIONS]
    return board.tolist()


def refine(grid, edges, seam_cost, rng, travel_weight, neighbor_weight, movable,
           start, appearance, options, probabilities, orientation_costs):
    """Anneal the greedy layout using only the seams touched by each move."""
    count = grid * grid
    original_pairs = {frozenset((a, b)) for _, a, b in edges}
    incident = [set() for _ in range(count)]
    for edge in edges:
        _, a, b = edge
        incident[a].add(edge)
        incident[b].add(edge)
    identities = [
        state // ORIENTATIONS for state in range(count * ORIENTATIONS)]
    coordinates = [divmod(position, grid) for position in range(count)]
    travel_scale = travel_weight / (2 * (grid - 1))

    def placement(pos, state):
        row, col = coordinates[pos]
        old_row, old_col = coordinates[identities[state]]
        distance = abs(row - old_row) + abs(col - old_col)
        return travel_scale * distance + appearance(pos, state) + orientation_costs[state % ORIENTATIONS]

    def join(axis, left, right):
        score = seam_cost(axis, left, right)
        score += SEAM_OUTLIER_WEIGHT * max(score - SEAM_THRESHOLD, 0) ** 2
        if frozenset((identities[left], identities[right])) in original_pairs:
            score += neighbor_weight
        return score

    def local_cost(affected, a, b, board):
        total = placement(a, board[a])
        if a != b:
            total += placement(b, board[b])
        return total + sum(join(axis, board[left], board[right])
                           for axis, left, right in affected)

    board = start.copy()

    total = sum(join(axis, board[a], board[b]) for axis, a, b in edges)
    total += sum(local_cost((), pos, pos, board) for pos in range(count))
    best, best_cost = board.copy(), total
    for step in range(REFINEMENT_STEPS):
        temperature = REFINEMENT_START_TEMPERATURE * (
            0.002 / REFINEMENT_START_TEMPERATURE
        ) ** (step / max(REFINEMENT_STEPS - 1, 1))
        a = rng.choice(movable)
        b = rng.choice(movable) if rng.random() < 0.55 else a
        old_a, old_b = board[a], board[b]
        affected = incident[a] | incident[b]
        previous = local_cost(affected, a, b, board)
        if a == b:
            orientation = rng.choices(options, weights=probabilities)[0]
            board[a] = identities[old_a] * ORIENTATIONS + orientation
        else:
            board[a], board[b] = old_b, old_a
        delta = local_cost(affected, a, b, board) - previous
        if delta <= 0 or rng.random() < math.exp(-delta / temperature):
            total += delta
            if total < best_cost:
                best, best_cost = board.copy(), total
        else:
            board[a], board[b] = old_a, old_b
    return best, best_cost


def measure(board, edges, seam_cost, grid):
    identities = [state // ORIENTATIONS for state in board]
    original_pairs = {frozenset((a, b)) for _, a, b in edges}
    retained = sum(frozenset((identities[a], identities[b])) in original_pairs
                   for _, a, b in edges)
    seam = np.mean([seam_cost(axis, board[a], board[b])
                   for axis, a, b in edges])
    travel = np.mean([abs(pos // grid - tile // grid) + abs(pos % grid - tile % grid)
                      for pos, tile in enumerate(identities)])
    return (f'{retained} of {len(edges)} original joins · '
            f'{travel:.1f} tile widths of average displacement · seam cost {seam:.3f}')


def render(board, tiles, grid):
    rows = [np.concatenate([tiles[state] for state in board[i:i + grid]], axis=1)
            for i in range(0, len(board), grid)]
    return Image.fromarray(np.concatenate(rows, axis=0))


def write_gallery(path, images, grid, fix_border, mode):
    border_note = ' The original border stays fixed.' if fix_border else ''
    mode_note = (
        'The rearranged image starts with a greedy fill and is refined by simulated annealing.'
        if mode == 'refined' else
        'The rearranged image is filled greedily, from top left to bottom right.'
    )
    cards = []
    for name, image, stats in images:
        with BytesIO() as buffer:
            image.save(buffer, 'JPEG', quality=95, subsampling=0)
            data = base64.b64encode(buffer.getvalue()).decode('ascii')
        cards.append(f"""
        <figure>
          <div class="image"><img src="data:image/jpeg;base64,{data}" alt="{name}"></div>
          <figcaption><h2>{name}</h2><p>{stats}</p></figcaption>
        </figure>""")
    path.write_text(f"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>The Wrong Landscape</title>
<style>
  * {{ box-sizing: border-box }}
  body {{ margin: 0 auto; max-width: 1120px; padding: 48px 24px; background: #101714;
          color: #eff4e9; font: 16px/1.5 system-ui, sans-serif }}
  h1 {{ font: 500 clamp(3rem, 9vw, 6.5rem)/.95 Georgia, serif; margin: 0 0 20px }}
  header {{ margin-bottom: 28px }}
  p {{ color: #b9c7bc; margin: 0 0 12px }}
  main {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 28px }}
  figure {{ margin: 0 }}
  .image {{ position: relative }}
  img {{ width: 100%; display: block }}
  figcaption {{ padding-top: 8px }}
  h2 {{ font: 500 1.6rem Georgia, serif; margin: 0 0 4px }}
  label {{ cursor: pointer }}
  body:has(#grid:checked) .image::after {{
    content: ""; position: absolute; inset: 0; pointer-events: none;
    background: linear-gradient(to right, transparent calc(100% - 1px), #fff9 0),
                linear-gradient(to bottom, transparent calc(100% - 1px), #fff9 0);
    background-size: {100 / grid}% {100 / grid}%;
  }}
  @media (max-width: 620px) {{ main {{ grid-template-columns: 1fr }} }}
</style>
<header>
  <h1>The Wrong Landscape</h1>
  <p>One photograph, {grid * grid} tiles. The solver moves, rotates, or flips the
  pieces while matching seams and preserving the original color layout.{border_note}</p>
  <p>{mode_note}</p>
  <label><input type="checkbox" id="grid"> Show tile boundaries</label>
</header>
<main>{''.join(cards)}
</main>
</html>
""", encoding='utf-8')


def main():
    if ARRANGEMENT_MODE not in ('greedy', 'refined'):
        raise ValueError("ARRANGEMENT_MODE must be 'greedy' or 'refined'")
    if GRID_SIZE < 3:
        raise ValueError('GRID_SIZE must be at least 3')
    if ARRANGEMENT_MODE == 'refined' and REFINEMENT_STEPS < 1:
        raise ValueError('REFINEMENT_STEPS must be positive')

    with Image.open(IMAGE_PATH) as source:
        source = ImageOps.exif_transpose(source).convert('RGB')
    if IMAGE_WIDTH < 1:
        raise ValueError('IMAGE_WIDTH must be positive')
    output_size = (IMAGE_WIDTH, round(
        IMAGE_WIDTH * source.height / source.width))
    tile_width, tile_height = (round(length / GRID_SIZE)
                               for length in output_size)
    if min(tile_width, tile_height) < 8:
        raise ValueError(
            'IMAGE_WIDTH must allow at least eight pixels along each tile edge')
    source = source.resize(output_size, Image.Resampling.LANCZOS)
    working_size = (tile_width * GRID_SIZE, tile_height * GRID_SIZE)
    pixels = np.asarray(source.resize(working_size, Image.Resampling.LANCZOS))
    tiles = [variant
             for row, col in product(range(GRID_SIZE), repeat=2)
             for variant in variants(pixels[row * tile_height:(row + 1) * tile_height,
                                            col * tile_width:(col + 1) * tile_width])]
    edges = grid_edges(GRID_SIZE)
    seam_cost, batch_seam = on_demand_seam_cost(tiles)
    movable = [
        row * GRID_SIZE + col
        for row, col in product(range(GRID_SIZE), repeat=2)
        if not FIX_BORDER or (0 < row < GRID_SIZE - 1 and 0 < col < GRID_SIZE - 1)
    ]
    profiles = appearance_profiles(tiles)
    profile_values = profiles.tolist()
    appearance_scale = APPEARANCE_WEIGHT / math.sqrt(profiles.shape[1])

    def appearance(pos, state):
        return appearance_scale * math.dist(
            profile_values[pos * ORIENTATIONS], profile_values[state]
        )

    original = list(range(0, len(tiles), ORIENTATIONS))
    images = [('Original', source, measure(
        original, edges, seam_cost, GRID_SIZE))]
    probabilities = np.asarray(ORIENTATION_PROBABILITIES, dtype=float)
    if (probabilities.shape != (ORIENTATIONS,) or not np.isfinite(probabilities).all()
            or (probabilities < 0).any() or not probabilities.any()):
        raise ValueError(
            'ORIENTATION_PROBABILITIES requires eight nonnegative weights, with at least one positive')
    options = np.flatnonzero(probabilities).tolist()
    weights = probabilities[options].tolist()
    orientation_costs = np.zeros(ORIENTATIONS)
    orientation_costs[options] = ORIENTATION_BIAS_WEIGHT * (
        math.log(max(weights)) - np.log(weights)
    )

    board = greedy_fill(GRID_SIZE, edges, movable, batch_seam, profiles,
                        TRAVEL_WEIGHT, ORIGINAL_NEIGHBOR_PENALTY, options, orientation_costs)
    if ARRANGEMENT_MODE == 'refined':
        rng = random.Random(RANDOM_SEED)
        board, _ = refine(GRID_SIZE, edges, seam_cost, rng, TRAVEL_WEIGHT,
                          ORIGINAL_NEIGHBOR_PENALTY, movable, board, appearance,
                          options, weights, orientation_costs.tolist())
    stats = measure(board, edges, seam_cost, GRID_SIZE)
    print(f'Rearranged ({ARRANGEMENT_MODE}) — {stats}')
    mosaic = render(board, tiles, GRID_SIZE).resize(
        output_size, Image.Resampling.LANCZOS)
    images.append(('Rearranged', mosaic, stats))
    write_gallery(OUTPUT_PATH, images, GRID_SIZE, FIX_BORDER, ARRANGEMENT_MODE)
    print(OUTPUT_PATH)


if __name__ == '__main__':
    main()
