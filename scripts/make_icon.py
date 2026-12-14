"""The Crabbots logo as the app uses it.

    python scripts/make_icon.py                  use app/assets/logo.png (the real logo) if it is there,
                                                 otherwise draw the crab mark
    python scripts/make_icon.py path/to/logo.png use that file

From the logo file it writes, in app/assets: brand.png (the whole logo on a transparent ground, for the sidebar) and
mark.png (just the crab, square, for the favicon and the narrow sidebar), and app/icon.ico (window, shortcuts,
installer). Without a logo file it draws a stand-in crab (mark.svg, mark.png, icon.ico) and brand.png is removed, so
the sidebar falls back to the drawn mark with the name in text.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

ORANGE = (255, 95, 0)
ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "app" / "assets"
SIZES = [16, 20, 24, 32, 40, 48, 64, 96, 128, 256]

# ---- the stand-in crab: (x, y, width, height, corner radius) of the head, arms, two legs, then the two eyes (white)
W, H = 147, 105
BODY = [(32, 0, 83, 52, 10), (0, 36, 147, 34, 9), (17, 62, 30, 43, 7), (100, 62, 30, 43, 7)]
EYES = [(50, 13, 17, 17, 2), (80, 13, 17, 17, 2)]


def drawn_svg() -> str:
    rects = "".join(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}"/>' for x, y, w, h, r in BODY)
    eyes = "".join(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="#fff"/>' for x, y, w, h, r in EYES)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" fill="#FF5F00">'
            f'<title>Crabbots</title>{rects}{eyes}</svg>\n')


def drawn_picture(size: int = 256) -> Image.Image:
    scale = 8                                            # drawn big, shrunk smooth
    big = size * scale
    k = big * 0.86 / W
    ox, oy = (big - W * k) / 2, (big - H * k) / 2
    img = Image.new("RGBA", (big, big), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    for rects, fill in ((BODY, ORANGE), (EYES, (255, 255, 255))):
        for x, y, w, h, r in rects:
            d.rounded_rectangle([ox + x * k, oy + y * k, ox + (x + w) * k, oy + (y + h) * k], radius=r * k, fill=fill)
    return img.resize((size, size), Image.LANCZOS)


# ---- the real logo
def cut_out(logo: Image.Image) -> Image.Image:
    """The logo on a transparent ground. A logo that has none is cut out from its white: white that touches the picture's
    edge is ground (soft edges become partly transparent), white inside the letters or the eyes stays."""
    rgba = np.asarray(logo.convert("RGBA")).astype(float)
    if rgba[..., 3].min() < 250:                         # it already has a transparent ground
        return Image.fromarray(rgba.astype(np.uint8), "RGBA")
    rgb = rgba[..., :3]
    light = rgb.min(axis=2) > 235
    labels, _ = ndimage.label(light)
    edge = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    ground = np.isin(labels, edge[edge > 0])
    zone = ndimage.binary_dilation(ground, iterations=3)               # the ground and the soft edge next to it
    alpha = np.where(zone, np.clip(1.0 - rgb.min(axis=2) / 255.0, 0, 1), 1.0)
    alpha = np.where(ground, 0.0, alpha)
    colour = np.where(zone[..., None], np.array(ORANGE, float), rgb)   # edge pixels are the logo's orange, thinned out
    out = np.dstack([colour, alpha * 255]).astype(np.uint8)
    return Image.fromarray(out, "RGBA")


def crab_of(logo: Image.Image) -> Image.Image:
    """The leftmost shape of the logo (the crab), square, with a little room around it."""
    a = np.asarray(logo)[..., 3] > 128
    labels, n = ndimage.label(ndimage.binary_closing(a, iterations=2))
    if n == 0:
        raise ValueError("the logo has nothing in it")
    boxes = ndimage.find_objects(labels)
    big = [(b[1].start, b) for i, b in enumerate(boxes) if (labels[b] == i + 1).sum() > 0.02 * a.sum()]
    _, (ys, xs) = min(big, key=lambda t: t[0])
    crab = logo.crop((xs.start, ys.start, xs.stop, ys.stop))
    side = int(max(crab.size) * 1.12)
    square = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    square.paste(crab, ((side - crab.width) // 2, (side - crab.height) // 2))
    return square


def trim(img: Image.Image) -> Image.Image:
    return img.crop(img.getbbox())


def from_logo(path: Path, assets: Path = ASSETS, icon: Path | None = None) -> None:
    assets.mkdir(parents=True, exist_ok=True)
    brand = trim(cut_out(Image.open(path)))
    mark = crab_of(brand).resize((256, 256), Image.LANCZOS)
    brand.save(assets / "brand.png")
    mark.save(assets / "mark.png")
    mark.save(icon or ROOT / "app" / "icon.ico", sizes=[(s, s) for s in SIZES])


def from_drawing(assets: Path = ASSETS, icon: Path | None = None) -> None:
    assets.mkdir(parents=True, exist_ok=True)
    (assets / "mark.svg").write_text(drawn_svg(), encoding="utf-8")
    (assets / "brand.png").unlink(missing_ok=True)
    drawn_picture().save(assets / "mark.png")
    drawn_picture().save(icon or ROOT / "app" / "icon.ico", sizes=[(s, s) for s in SIZES])


def main() -> None:
    logo = Path(sys.argv[1]) if len(sys.argv) > 1 else ASSETS / "logo.png"
    if logo.is_file():
        from_logo(logo)
        print(f"made brand.png, mark.png and app/icon.ico from {logo}")
    else:
        from_drawing()
        print("no logo.png in app/assets: drew the stand-in crab (mark.svg, mark.png, icon.ico)")


if __name__ == "__main__":
    main()
