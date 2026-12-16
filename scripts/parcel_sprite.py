"""Animate the shared parcel artwork. Run this file to refresh the mascot and tree GIFs.

The PNG was created with ImageGen from the supplied visual reference and this prompt:
Create one transparent animation sprite based closely on the reference: a sealed orange cardboard cube
in three-quarter view, with a light apricot top, honey-orange left face, darker ochre right face,
cream packing tape crossing the lid and folding onto the right side, and bold, slightly wobbly
charcoal outlines. Add two tiny ink eyes and a small friendly smile on the broad left face.
Flat solid fills, generous silhouette, easy to read at 32 pixels. Center the entire box.
No wheels, limbs, hat, lettering, shadow, border, or background.
"""

from functools import lru_cache
from hashlib import sha256
from math import pi, sin
from pathlib import Path

from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "src/mfg_forecast/assets/parcel.png"


@lru_cache(maxsize=1)
def artwork():
    with Image.open(ART) as source:
        return source.convert("RGBA")


def scene_palette(sample, colors):
    """Reserve warm inks for the small guide even when a cool chart fills the frame."""
    ink_count = 18
    scene = sample.quantize(colors=colors - ink_count)
    inks = artwork().convert("RGB").quantize(colors=ink_count)
    entries = scene.getpalette()[:3 * (colors - ink_count)] + inks.getpalette()[:3 * ink_count]
    scene.putpalette(entries)
    return scene


def parcel(canvas, center, width, phase, *, energy=1.0):
    """A hop starts and ends at rest. Anchor squash and stretch at the bottom edge."""
    source = artwork()
    beat = sin(pi * phase) ** 2
    rock = sin(2 * pi * phase)
    squash = energy * (.075 * beat - .045 * sin(2 * pi * phase) ** 2)
    height = width * source.height / source.width
    size = (round(width * (1 - squash)), round(height * (1 + squash)))
    pose = source.resize(size, Image.Resampling.LANCZOS).rotate(
        -7 * rock * energy, Image.Resampling.BICUBIC, expand=True)
    x, y = center
    xy = (round(x - pose.width / 2), round(y + height / 2 - pose.height - width * .13 * beat * energy))
    if canvas.mode == "RGBA":
        canvas.alpha_composite(pose, dest=xy)
    else:
        canvas.paste(pose, xy, pose)


def mascot_loop():
    # Reserve one palette entry for the transparent background across every frame.
    palette = artwork().convert("RGB").quantize(colors=255)
    frames = []
    for step in range(36):
        phase = step / 36
        canvas = Image.new("RGBA", (222, 204))
        parcel(canvas, (111 + 7 * sin(2 * pi * phase), 119), 152, phase)
        indexed = canvas.convert("RGB").quantize(palette=palette, dither=Image.Dither.NONE)
        indexed.paste(255, mask=canvas.getchannel("A").point(lambda a: 255 if a < 128 else 0))
        frames.append(indexed)
    frames[0].save(ROOT / "docs/parcel-hop.gif", save_all=True, append_images=frames[1:],
                   transparency=255, background=255, disposal=2, loop=0, optimize=False,
                   duration=[460] + [50] * (len(frames) - 1))


def tree_tour():
    # This original tour is a finished animation. Its right header has a uniform,
    # reserved area, which can be repainted on every run without covering the tree.
    path = ROOT / "docs/decision-tree-tour.gif"
    version = ("parcel-header-v1:" + sha256(ART.read_bytes()).hexdigest()).encode("ascii")
    frames, durations = [], []
    with Image.open(path) as tour:
        if tour.info.get("comment") == version:
            return
        for i in range(tour.n_frames):
            tour.seek(i)
            frame = tour.convert("RGB")
            progress = i / (tour.n_frames - 1)
            ImageDraw.Draw(frame).rectangle((798, 34, 989, 92), fill=frame.getpixel((993, 65)))
            parcel(frame, (821 + 139 * progress, 67), 46, 4 * progress)
            frames.append(frame)
            durations.append(tour.info["duration"])
    # Include all original scenes in the shared palette to preserve text and highlights.
    sample = Image.new("RGB", (250, 155 * len(frames)))
    for i, frame in enumerate(frames):
        sample.paste(frame.resize((250, 155)), (0, i * 155))
    palette = sample.quantize(colors=256)
    indexed = [frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames]
    indexed[0].save(path, save_all=True, append_images=indexed[1:], loop=0, disposal=1,
                    duration=durations, optimize=True, comment=version)


if __name__ == "__main__":
    mascot_loop()
    tree_tour()
