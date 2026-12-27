#!/usr/bin/env python3
"""Procedural renderer for bilingual UAE traffic signs (MIT, repo-owned).

Draws the 32 Heliora UAE sign classes with Vienna/UAE colours, Western and
Eastern Arabic numerals, and Arabic/English legends. Signs are returned as
RGBA images so they can be composited onto road backgrounds.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from openpilot.selfdrive.heliora.uae_signs import UAESignClass

ASSET_DIR = Path(__file__).resolve().parent / "assets" / "uae_svg_png"

# Official UAE diagram templates (Wikimedia Commons, PD-ineligible / public domain).
# Type I = Western digits; Type II = Eastern Arabic + Western digits.
_OFFICIAL_TEMPLATES: dict[UAESignClass, tuple[str, ...]] = {
  UAESignClass.SPEED_30: ("AE road sign 344-30 (Type I).png", "AE road sign 344-30 (Type II).png"),
  UAESignClass.SPEED_40: ("AE road sign 344-40 (Type I).png", "AE road sign 344-40 (Type II).png"),
  UAESignClass.SPEED_60: ("AE road sign 344-60 (Type I).png", "AE road sign 344-60 (Type II).png"),
  UAESignClass.SPEED_80: ("AE road sign 344-80 (Type I).png", "AE road sign 344-80 (Type II).png"),
  UAESignClass.SPEED_100: ("AE road sign 344-100 (Type I).png", "AE road sign 344-100 (Type II).png"),
  UAESignClass.SPEED_120: ("AE road sign 344-120 (Type I).png", "AE road sign 344-120 (Type II).png"),
  UAESignClass.MIN_SPEED_60: ("AE road sign 330-60 (Type I).png", "AE road sign 330-60 (Type II).png"),
  UAESignClass.STOP: ("AE road sign 301.png", "UAE Old Stop Sign.png"),
  UAESignClass.GIVE_WAY: ("Give way sign (United Arab Emirates).png", "AE road sign 302.png"),
  UAESignClass.NO_OVERTAKING: ("AE road sign 349.1.png",),
  UAESignClass.NO_OVERTAKING_TRUCKS: ("AE road sign 351.2.png",),
  UAESignClass.ROUNDABOUT_AHEAD: ("AE road sign 329.png",),
  UAESignClass.TUNNEL_AHEAD: ("AE road sign 436.png",),
}


@lru_cache(maxsize=128)
def _load_official(name: str) -> Image.Image | None:
  path = ASSET_DIR / name
  if not path.exists():
    return None
  return Image.open(path).convert("RGBA")


def _official_sign(sign: UAESignClass, size: int, rng: np.random.Generator) -> Image.Image | None:
  names = _OFFICIAL_TEMPLATES.get(sign)
  if not names:
    return None
  available = [n for n in names if (ASSET_DIR / n).exists()]
  if not available:
    return None
  img = _load_official(available[int(rng.integers(0, len(available)))])
  if img is None:
    return None
  return img.resize((size, size), Image.Resampling.LANCZOS)

ARABIC_DIGITS = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")

FONT_LATIN_BOLD = "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf"
FONT_ARABIC_BOLD = "/usr/share/fonts/truetype/noto/NotoKufiArabic-Bold.ttf"
FONT_ARABIC_SANS = "/usr/share/fonts/truetype/noto/NotoSansArabic-Bold.ttf"

# UAE / Vienna Convention colours (sRGB)
RED = (200, 16, 46, 255)
WHITE = (248, 248, 248, 255)
BLACK = (18, 18, 20, 255)
BLUE = (0, 84, 166, 255)
YELLOW = (252, 209, 22, 255)
FLUO_YELLOW = (214, 232, 36, 255)
AMBER = (255, 176, 32, 255)
LED_RED = (255, 48, 36, 255)
GANTRY = (22, 24, 28, 255)
SALIK_ORANGE = (232, 92, 28, 255)
DARB_TEAL = (0, 122, 140, 255)
GIVE_WAY_RED = (196, 18, 48, 255)


def to_arabic_digits(text: str) -> str:
  return text.translate(ARABIC_DIGITS)


@lru_cache(maxsize=64)
def _font(path: str, size: int) -> ImageFont.FreeTypeFont:
  return ImageFont.truetype(path, size=max(8, int(size)))


def _text_size(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont) -> tuple[int, int]:
  box = draw.textbbox((0, 0), text, font=font)
  return int(box[2] - box[0]), int(box[3] - box[1])


def _draw_centered(draw: ImageDraw.ImageDraw, xy: tuple[float, float], text: str,
                   font: ImageFont.FreeTypeFont, fill: tuple[int, int, int, int]) -> None:
  w, h = _text_size(draw, text, font)
  draw.text((xy[0] - w / 2.0, xy[1] - h / 2.0), text, font=font, fill=fill)


def _new(size: int) -> tuple[Image.Image, ImageDraw.ImageDraw]:
  img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
  return img, ImageDraw.Draw(img)


def _circle_sign(size: int, ring: tuple[int, int, int, int], fill: tuple[int, int, int, int],
                 ring_frac: float = 0.12) -> tuple[Image.Image, ImageDraw.ImageDraw, int, int, int]:
  img, draw = _new(size)
  m = max(2, size // 32)
  draw.ellipse((m, m, size - 1 - m, size - 1 - m), fill=ring)
  inner = m + max(3, int(size * ring_frac))
  draw.ellipse((inner, inner, size - 1 - inner, size - 1 - inner), fill=fill)
  return img, draw, size // 2, size // 2, (size // 2) - inner


def render_speed_limit(speed: int, size: int = 256, bilingual: bool = True,
                       arabic_only: bool = False) -> Image.Image:
  img, draw, cx, cy, _ = _circle_sign(size, RED, WHITE)
  western = str(speed)
  arabic = to_arabic_digits(western)
  if arabic_only:
    font = _font(FONT_ARABIC_SANS, int(size * (0.38 if speed < 100 else 0.30)))
    _draw_centered(draw, (cx, cy + size * 0.02), arabic, font, BLACK)
  elif bilingual:
    font_ar = _font(FONT_ARABIC_SANS, int(size * (0.28 if speed < 100 else 0.22)))
    font_en = _font(FONT_LATIN_BOLD, int(size * (0.26 if speed < 100 else 0.20)))
    _draw_centered(draw, (cx, cy - size * 0.13), arabic, font_ar, BLACK)
    _draw_centered(draw, (cx, cy + size * 0.15), western, font_en, BLACK)
  else:
    font = _font(FONT_LATIN_BOLD, int(size * (0.40 if speed < 100 else 0.32)))
    _draw_centered(draw, (cx, cy + size * 0.02), western, font, BLACK)
  return img


def render_min_speed(speed: int, size: int = 256) -> Image.Image:
  img, draw, cx, cy, _ = _circle_sign(size, WHITE, BLUE, ring_frac=0.08)
  font_ar = _font(FONT_ARABIC_SANS, int(size * 0.18))
  font_en = _font(FONT_LATIN_BOLD, int(size * 0.26))
  _draw_centered(draw, (cx, cy - size * 0.12), to_arabic_digits(str(speed)), font_ar, WHITE)
  _draw_centered(draw, (cx, cy + size * 0.12), str(speed), font_en, WHITE)
  return img


def render_stop(size: int = 256) -> Image.Image:
  img, draw = _new(size)
  cx = cy = size / 2.0
  r = size * 0.46
  pts = []
  for i in range(8):
    ang = np.deg2rad(-90 + 22.5 + i * 45)
    pts.append((cx + r * np.cos(ang), cy + r * np.sin(ang)))
  draw.polygon(pts, fill=RED)
  inner = []
  r2 = r * 0.86
  for i in range(8):
    ang = np.deg2rad(-90 + 22.5 + i * 45)
    inner.append((cx + r2 * np.cos(ang), cy + r2 * np.sin(ang)))
  draw.polygon(inner, fill=RED)
  font_en = _font(FONT_LATIN_BOLD, int(size * 0.20))
  font_ar = _font(FONT_ARABIC_BOLD, int(size * 0.16))
  _draw_centered(draw, (cx, cy - size * 0.08), "STOP", font_en, WHITE)
  _draw_centered(draw, (cx, cy + size * 0.14), "قف", font_ar, WHITE)
  return img


def render_give_way(size: int = 256) -> Image.Image:
  img, draw = _new(size)
  m = size * 0.06
  outer = [(size / 2, size - m), (m, m), (size - m, m)]
  draw.polygon(outer, fill=GIVE_WAY_RED)
  inset = size * 0.12
  inner = [(size / 2, size - m - inset * 1.3), (m + inset, m + inset * 0.7), (size - m - inset, m + inset * 0.7)]
  draw.polygon(inner, fill=WHITE)
  font_en = _font(FONT_LATIN_BOLD, int(size * 0.09))
  font_ar = _font(FONT_ARABIC_BOLD, int(size * 0.08))
  _draw_centered(draw, (size / 2, size * 0.36), "GIVE WAY", font_en, BLACK)
  _draw_centered(draw, (size / 2, size * 0.50), "افسح الطريق", font_ar, BLACK)
  return img


def _draw_car(draw: ImageDraw.ImageDraw, x: float, y: float, w: float, h: float, fill) -> None:
  # Rear view: cabin + body + wheels, matching UAE no-overtaking pictograms.
  draw.rounded_rectangle((x + w * 0.18, y, x + w * 0.82, y + h * 0.42), radius=max(2, int(w * 0.12)), fill=fill)
  draw.rounded_rectangle((x, y + h * 0.34, x + w, y + h * 0.82), radius=max(2, int(w * 0.10)), fill=fill)
  wheel = max(2, int(w * 0.16))
  draw.ellipse((x + w * 0.08, y + h * 0.74, x + w * 0.08 + wheel, y + h * 0.74 + wheel), fill=fill)
  draw.ellipse((x + w * 0.92 - wheel, y + h * 0.74, x + w * 0.92, y + h * 0.74 + wheel), fill=fill)


def render_no_overtaking(size: int = 256, trucks: bool = False) -> Image.Image:
  img, draw, cx, cy, rad = _circle_sign(size, RED, WHITE)
  w = size * 0.20
  h = size * 0.34
  y = cy - h * 0.42
  if trucks:
    draw.rounded_rectangle((cx - w - 10, y + h * 0.18, cx - 8, y + h * 0.78), radius=3, fill=BLACK)
    draw.rectangle((cx - w - 6, y + h * 0.22, cx - 12, y + h * 0.42), fill=WHITE)
    draw.rounded_rectangle((cx + 8, y + h * 0.10, cx + w + 10, y + h * 0.78), radius=3, fill=RED)
    draw.rectangle((cx + 12, y + h * 0.16, cx + w + 6, y + h * 0.38), fill=WHITE)
  else:
    _draw_car(draw, cx - w - 8, y, w, h, BLACK)
    _draw_car(draw, cx + 8, y, w, h, RED)
  return img


def render_roundabout(size: int = 256) -> Image.Image:
  # UAE mandatory roundabout: blue disc, three white circulating arrows (sign 329).
  img, draw, cx, cy, rad = _circle_sign(size, WHITE, BLUE, ring_frac=0.06)
  r = int(size * 0.22)
  draw.arc((cx - r, cy - r, cx + r, cy + r), start=20, end=340, fill=WHITE, width=max(4, size // 22))
  for ang in (30, 150, 270):
    a = np.deg2rad(ang)
    tip = (cx + (r + size * 0.04) * np.cos(a), cy + (r + size * 0.04) * np.sin(a))
    left = (cx + (r - size * 0.06) * np.cos(a + 0.42), cy + (r - size * 0.06) * np.sin(a + 0.42))
    right = (cx + (r + size * 0.07) * np.cos(a + 0.16), cy + (r + size * 0.07) * np.sin(a + 0.16))
    draw.polygon([tip, left, right], fill=WHITE)
  return img


def render_school_zone(size: int = 256, with_30: bool = False) -> Image.Image:
  img, draw = _new(size)
  m = max(2, size // 28)
  draw.rounded_rectangle((m, m, size - 1 - m, size - 1 - m), radius=size // 12, fill=FLUO_YELLOW, outline=BLACK, width=max(3, size // 40))
  # children pictogram
  hx, hy = size * 0.38, size * 0.30
  draw.ellipse((hx - 10, hy - 10, hx + 10, hy + 10), fill=BLACK)
  draw.line((hx, hy + 10, hx, hy + 42), fill=BLACK, width=5)
  draw.line((hx, hy + 22, hx - 16, hy + 34), fill=BLACK, width=4)
  draw.line((hx, hy + 22, hx + 18, hy + 18), fill=BLACK, width=4)
  draw.line((hx, hy + 42, hx - 12, hy + 62), fill=BLACK, width=4)
  draw.line((hx, hy + 42, hx + 12, hy + 62), fill=BLACK, width=4)
  hx2 = size * 0.60
  draw.ellipse((hx2 - 8, hy - 4, hx2 + 8, hy + 12), fill=BLACK)
  draw.line((hx2, hy + 12, hx2, hy + 40), fill=BLACK, width=4)
  draw.line((hx2, hy + 40, hx2 - 10, hy + 58), fill=BLACK, width=4)
  draw.line((hx2, hy + 40, hx2 + 10, hy + 58), fill=BLACK, width=4)
  font_en = _font(FONT_LATIN_BOLD, int(size * 0.09))
  font_ar = _font(FONT_ARABIC_BOLD, int(size * 0.09))
  _draw_centered(draw, (size / 2, size * 0.74), "SCHOOL", font_en, BLACK)
  _draw_centered(draw, (size / 2, size * 0.86), "مدرسة", font_ar, BLACK)
  if with_30:
    badge, bdraw, cx, cy, _ = _circle_sign(int(size * 0.34), RED, WHITE, ring_frac=0.14)
    font = _font(FONT_LATIN_BOLD, int(size * 0.12))
    _draw_centered(bdraw, (badge.size[0] / 2, badge.size[1] / 2), "30", font, BLACK)
    img.alpha_composite(badge, (int(size * 0.62), int(size * 0.08)))
  return img


def render_no_lane_change(size: int = 256) -> Image.Image:
  img, draw, cx, cy, _ = _circle_sign(size, RED, WHITE)
  # two lane arrows with a red slash
  draw.polygon([(cx - 28, cy + 30), (cx - 28, cy - 10), (cx - 42, cy - 10), (cx - 18, cy - 40),
                (cx + 6, cy - 10), (cx - 8, cy - 10), (cx - 8, cy + 30)], fill=BLACK)
  draw.polygon([(cx + 28, cy + 30), (cx + 28, cy - 10), (cx + 14, cy - 10), (cx + 38, cy - 40),
                (cx + 62, cy - 10), (cx + 48, cy - 10), (cx + 48, cy + 30)], fill=BLACK)
  draw.line((cx - 50, cy + 40, cx + 50, cy - 40), fill=RED, width=max(8, size // 18))
  return img


def render_toll(size: int = 256, darb: bool = False) -> Image.Image:
  img, draw = _new(size)
  m = max(2, size // 28)
  fill = DARB_TEAL if darb else SALIK_ORANGE
  draw.rounded_rectangle((m, size * 0.22, size - 1 - m, size * 0.78), radius=size // 16, fill=fill)
  title = "DARB" if darb else "SALIK"
  title_ar = "درب" if darb else "سالك"
  font_en = _font(FONT_LATIN_BOLD, int(size * 0.16))
  font_ar = _font(FONT_ARABIC_BOLD, int(size * 0.14))
  _draw_centered(draw, (size / 2, size * 0.42), title, font_en, WHITE)
  _draw_centered(draw, (size / 2, size * 0.60), title_ar, font_ar, WHITE)
  return img


def render_tunnel(size: int = 256) -> Image.Image:
  img, draw = _new(size)
  m = size * 0.06
  outer = [(size / 2, m), (size - m, size - m), (m, size - m)]
  draw.polygon(outer, fill=RED)
  inset = size * 0.11
  inner = [(size / 2, m + inset * 1.4), (size - m - inset, size - m - inset * 0.6), (m + inset, size - m - inset * 0.6)]
  draw.polygon(inner, fill=WHITE)
  # tunnel mouth
  x1, y1, x2, y2 = size * 0.34, size * 0.48, size * 0.66, size * 0.78
  draw.pieslice((x1, y1 - (x2 - x1) * 0.35, x2, y1 + (x2 - x1) * 0.35), 180, 0, fill=BLACK)
  draw.rectangle((x1, y1, x2, y2), fill=BLACK)
  draw.rectangle((x1 + 8, y1 + 6, x2 - 8, y2), fill=(40, 40, 44, 255))
  return img


def render_vms(speed: int, size: int = 256, fog: bool = False) -> Image.Image:
  img, draw = _new(size)
  m = max(2, size // 40)
  draw.rounded_rectangle((m, size * 0.12, size - 1 - m, size * 0.88), radius=8, fill=GANTRY)
  ring = AMBER if fog else LED_RED
  cx, cy = size // 2, int(size * 0.50)
  r_outer = int(size * 0.28)
  r_inner = int(size * 0.20)
  draw.ellipse((cx - r_outer, cy - r_outer, cx + r_outer, cy + r_outer), outline=ring, width=max(4, size // 28))
  font = _font(FONT_LATIN_BOLD, int(size * 0.20))
  _draw_centered(draw, (cx, cy), str(speed), font, AMBER if fog else WHITE)
  font_s = _font(FONT_LATIN_BOLD, int(size * 0.08))
  font_ar = _font(FONT_ARABIC_BOLD, int(size * 0.08))
  if fog:
    _draw_centered(draw, (cx, size * 0.22), "FOG  ضباب", font_s, AMBER)
    _draw_centered(draw, (cx, size * 0.80), "80 km/h", font_s, AMBER)
  else:
    _draw_centered(draw, (cx, size * 0.22), "SPEED", font_s, (180, 180, 180, 255))
    _draw_centered(draw, (cx, size * 0.80), to_arabic_digits(str(speed)), font_ar, ring)
  # LED pixelation
  arr = np.array(img)
  step = max(2, size // 64)
  arr[::step, :, :3] = (arr[::step, :, :3] * 0.55).astype(np.uint8)
  return Image.fromarray(arr, mode="RGBA")


_SPEED_CLASS = {
  UAESignClass.SPEED_30: 30, UAESignClass.SPEED_40: 40, UAESignClass.SPEED_50: 50,
  UAESignClass.SPEED_60: 60, UAESignClass.SPEED_70: 70, UAESignClass.SPEED_80: 80,
  UAESignClass.SPEED_90: 90, UAESignClass.SPEED_100: 100, UAESignClass.SPEED_110: 110,
  UAESignClass.SPEED_120: 120, UAESignClass.SPEED_130: 130, UAESignClass.SPEED_140: 140,
  UAESignClass.SPEED_160: 160,
}
_VMS_CLASS = {
  UAESignClass.VMS_SPEED_60: 60, UAESignClass.VMS_SPEED_80: 80,
  UAESignClass.VMS_SPEED_100: 100, UAESignClass.VMS_SPEED_120: 120,
}
_MIN_CLASS = {
  UAESignClass.MIN_SPEED_60: 60, UAESignClass.MIN_SPEED_80: 80, UAESignClass.MIN_SPEED_100: 100,
}


def render_sign(sign: UAESignClass, size: int = 256, rng: np.random.Generator | None = None) -> Image.Image:
  rng = rng or np.random.default_rng()
  official = _official_sign(sign, size, rng)
  if official is not None and rng.random() < 0.88:
    return official
  if sign in _SPEED_CLASS:
    mode = rng.choice(["bilingual", "western", "arabic"], p=[0.62, 0.28, 0.10])
    return render_speed_limit(_SPEED_CLASS[sign], size=size, bilingual=(mode == "bilingual"), arabic_only=(mode == "arabic"))
  if sign in _VMS_CLASS:
    return render_vms(_VMS_CLASS[sign], size=size, fog=False)
  if sign == UAESignClass.VMS_FOG_80:
    return render_vms(80, size=size, fog=True)
  if sign == UAESignClass.SCHOOL_ZONE:
    return render_school_zone(size=size, with_30=False)
  if sign == UAESignClass.SCHOOL_ZONE_30:
    return render_school_zone(size=size, with_30=True)
  if sign == UAESignClass.NO_OVERTAKING:
    return render_no_overtaking(size=size, trucks=False)
  if sign == UAESignClass.NO_OVERTAKING_TRUCKS:
    return render_no_overtaking(size=size, trucks=True)
  if sign == UAESignClass.ROUNDABOUT_AHEAD:
    return render_roundabout(size=size)
  if sign == UAESignClass.GIVE_WAY:
    return render_give_way(size=size)
  if sign == UAESignClass.STOP:
    return render_stop(size=size)
  if sign == UAESignClass.NO_LANE_CHANGE:
    return render_no_lane_change(size=size)
  if sign == UAESignClass.TOLL_GATE_SALIK:
    return render_toll(size=size, darb=False)
  if sign == UAESignClass.TOLL_GATE_DARB:
    return render_toll(size=size, darb=True)
  if sign == UAESignClass.TUNNEL_AHEAD:
    return render_tunnel(size=size)
  if sign in _MIN_CLASS:
    return render_min_speed(_MIN_CLASS[sign], size=size)
  raise ValueError(f"Unhandled sign class: {sign}")


def render_non_uae_distractor(kind: str, size: int = 256, rng: np.random.Generator | None = None) -> Image.Image:
  """European / US signs used as hard negatives (not UAE bilingual designs)."""
  rng = rng or np.random.default_rng()
  if kind == "eu_speed":
    speed = int(rng.choice([30, 50, 70, 80, 100, 120]))
    return render_speed_limit(speed, size=size, bilingual=False, arabic_only=False)
  if kind == "us_speed":
    img, draw = _new(size)
    m = size // 16
    draw.rounded_rectangle((m, m, size - m, size - m), radius=8, fill=WHITE, outline=BLACK, width=max(3, size // 32))
    font_s = _font(FONT_LATIN_BOLD, int(size * 0.10))
    font = _font(FONT_LATIN_BOLD, int(size * 0.28))
    _draw_centered(draw, (size / 2, size * 0.28), "SPEED", font_s, BLACK)
    _draw_centered(draw, (size / 2, size * 0.46), "LIMIT", font_s, BLACK)
    _draw_centered(draw, (size / 2, size * 0.70), str(int(rng.choice([25, 35, 45, 55, 65]))), font, BLACK)
    return img
  if kind == "eu_stop":
    img = render_stop(size=size)
    # overwrite Arabic with English-only STOP
    draw = ImageDraw.Draw(img)
    draw.rectangle((size * 0.22, size * 0.52, size * 0.78, size * 0.78), fill=RED)
    return img
  if kind == "red_circle":
    img, draw = _new(size)
    draw.ellipse((8, 8, size - 9, size - 9), fill=RED)
    return img
  if kind == "uae_unmapped":
    # Official UAE signs that are not in the 32-class head (hard negatives).
    candidates = [
      "AE road sign 304.png", "AE road sign 346.png", "AE road sign 347.png",
      "AE road sign 348.png", "AE road sign 370.png", "AE road sign 321.png",
      "AE road sign 336.png", "AE road sign 303.png",
    ]
    available = [n for n in candidates if (ASSET_DIR / n).exists()]
    if available:
      img = _load_official(available[int(rng.integers(0, len(available)))])
      if img is not None:
        return img.resize((size, size), Image.Resampling.LANCZOS)
    return render_non_uae_distractor("eu_speed", size=size, rng=rng)
  raise ValueError(kind)


def save_preview_sheet(out_path: Path, size: int = 128) -> None:
  from openpilot.selfdrive.heliora.uae_signs import UAE_SIGN_CLASSES
  cols = 8
  rows = int(np.ceil(len(UAE_SIGN_CLASSES) / cols))
  sheet = Image.new("RGB", (cols * size, rows * size), (40, 40, 40))
  rng = np.random.default_rng(0)
  for i, sign in enumerate(UAE_SIGN_CLASSES):
    tile = render_sign(sign, size=size, rng=rng).convert("RGBA")
    bg = Image.new("RGBA", (size, size), (70, 78, 72, 255))
    bg.alpha_composite(tile)
    sheet.paste(bg.convert("RGB"), ((i % cols) * size, (i // cols) * size))
  out_path.parent.mkdir(parents=True, exist_ok=True)
  sheet.save(out_path)


if __name__ == "__main__":
  save_preview_sheet(Path("/tmp/uae_sign_preview.png"))
  print("wrote /tmp/uae_sign_preview.png")
