"""Draws app.ico: a glowing halo ring with four speaker dots around a listener, on a dark rounded tile."""
import math
from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter

S = 1024
TEAL = (94, 234, 190)


def tile() -> Image.Image:
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((40, 40, S - 40, S - 40), radius=220, fill=(14, 15, 20, 255))
    glow = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    g = ImageDraw.Draw(glow)
    c, r, w = S / 2, 290, 70
    g.ellipse((c - r, c - r, c + r, c + r), outline=TEAL + (200,), width=w)
    img.alpha_composite(glow.filter(ImageFilter.GaussianBlur(40)))
    d = ImageDraw.Draw(img)
    d.ellipse((c - r, c - r, c + r, c + r), outline=TEAL + (255,), width=w)
    for k in range(4):                                  # speakers on the ring
        a = math.radians(45 + 90 * k)
        x, y, q = c + r * math.cos(a), c + r * math.sin(a), 62
        d.ellipse((x - q, y - q, x + q, y + q), fill=(14, 15, 20, 255), outline=TEAL + (255,), width=26)
    q = 70                                              # listener in the middle
    d.ellipse((c - q, c - q, c + q, c + q), fill=(255, 196, 92, 255))
    return img


out = Path(__file__).with_name("app.ico")
img = tile()
img.save(out, sizes=[(s, s) for s in (16, 20, 24, 32, 40, 48, 64, 128, 256)])
img.resize((256, 256), Image.LANCZOS).save(out.with_name("app.png"))
print(out)
