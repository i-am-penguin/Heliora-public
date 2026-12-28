"""
Read the text of UAE road signs in Arabic and English.

A number on a sign is only a speed limit for this car if the sign says so. Minimum speeds, truck
limits and distances use the same digits, and Arabic signs put the digits in either script.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from enum import StrEnum

_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
# Letter forms that signs and OCR use interchangeably
_LETTERS = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي", "ة": "ه", "ـ": None})

POSTED_LIMITS_KPH = frozenset({20, 25, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 160})


class SignKind(StrEnum):
  UNKNOWN = "unknown"
  MAX_SPEED = "max_speed"
  FOG = "fog"
  SCHOOL = "school"
  STOP = "stop"
  GIVE_WAY = "give_way"
  NO_OVERTAKING = "no_overtaking"
  ROUNDABOUT = "roundabout"
  ROADWORKS = "roadworks"
  SPEED_CAMERA = "speed_camera"
  TOLL = "toll"
  TUNNEL = "tunnel"
  EXIT = "exit"


@dataclass(frozen=True)
class SignText:
  kind: SignKind = SignKind.UNKNOWN
  limit_kph: float = 0.0       # limit for passenger cars, 0 if the sign sets none
  min_kph: float = 0.0
  truck_limit_kph: float = 0.0
  distance_m: float = 0.0
  exit_number: str = ""


def fold(text: str | None) -> str:
  """Lower-case, Western digits, and one spelling per Arabic letter."""
  text = unicodedata.normalize("NFKC", text or "").translate(_DIGITS)
  text = "".join(c for c in unicodedata.normalize("NFD", text) if not unicodedata.combining(c))
  return " ".join(text.translate(_LETTERS).lower().split())


def _words(*words: str) -> re.Pattern[str]:
  # Arabic glues the article and prepositions to the word, so allow a short prefix.
  latin = [w for w in words if w.isascii()]
  arabic = [fold(w) for w in words if not w.isascii()]
  parts = [rf"\b(?:{'|'.join(latin)})\b"] if latin else []
  if arabic:
    parts.append(rf"(?<!\w)(?:و|ب|ل)?(?:ال|ل)?(?:{'|'.join(arabic)})(?!\w)")
  return re.compile("|".join(parts))


_FOG = _words("fog", "low visibility", "ضباب")
_SCHOOL = _words("schools?", "مدرسة", "مدارس")
_STOP = _words("stop", "قف")
_GIVE_WAY = _words("give way", "yield", "أفسح الطريق", "افسح الطريق", "أعط الأولوية")
_NO_OVERTAKING = _words("no overtaking", "no passing", "ممنوع التجاوز")
_ROUNDABOUT = _words("roundabout", "دوار")
_ROADWORKS = _words("road ?works?", "men at work", "أعمال طرق", "أعمال الطرق")
_CAMERA = _words("radar", "speed cameras?", "رادار")
_TOLL = _words("salik", "darb", "toll", "سالك", "درب", "تعرفة")
_TUNNEL = _words("tunnel", "نفق")
_EXIT = _words("exit", "مخرج")

_KINDS = (
  (SignKind.STOP, _STOP), (SignKind.GIVE_WAY, _GIVE_WAY), (SignKind.NO_OVERTAKING, _NO_OVERTAKING),
  (SignKind.FOG, _FOG), (SignKind.SCHOOL, _SCHOOL), (SignKind.ROADWORKS, _ROADWORKS), (SignKind.ROUNDABOUT, _ROUNDABOUT),
  (SignKind.SPEED_CAMERA, _CAMERA), (SignKind.TOLL, _TOLL), (SignKind.TUNNEL, _TUNNEL), (SignKind.EXIT, _EXIT),
)

_MIN = _words("min", "minimum", "الأدنى", "أدنى")
_MAX = _words("max", "maximum", "speed limit", "الأقصى", "القصوى", "أقصى")
_TRUCK = _words("trucks?", "lorry", "lorries", "heavy vehicles", "شاحنات", "شاحنة")
_CAR = _words("cars?", "light vehicles", "سيارات", "مركبات خفيفة")

_SPEED_UNIT = r"(?:km ?/ ?h|kmh|kph|كم ?/ ?س(?:اعه)?)"
_METERS = r"(?:meters?|meters?|m|متر|م)"
_KILOMETERS = r"(?:kilometers?|kilometers?|km|كيلومتر|كم)"
_SPEED = re.compile(rf"(\d+) ?{_SPEED_UNIT}")
_DISTANCE = re.compile(rf"(\d+(?:[.,٫]\d+)?) ?(?:({_KILOMETERS})(?! ?/)|({_METERS}))(?!\w)")
_EXIT_NUMBER = re.compile(r"(?:exit|مخرج) ?(?:no\.? ?)?(\d+[a-z]?)\b|\b(\d+[a-z]?) ?(?:exit|مخرج)(?!\w)")
_NOT_A_VALUE = re.compile(r"\b\d{1,2}:\d{2}\b|\b[ed][ -]?\d{1,3}\b")  # school hours, and route numbers such as E30 or D80
_NUMBER = re.compile(r"(?<![\d.])(\d{2,3})(?![\d.])")


def read_sign_text(text: str | None) -> SignText:
  """Interpret one sign. When a sign states several car limits, the lowest one counts."""
  t = fold(text)
  if not t:
    return SignText()

  m = _EXIT_NUMBER.search(t)
  exit_number = (m.group(1) or m.group(2)).upper() if m else ""
  t_numbers = _NOT_A_VALUE.sub(" ", _EXIT_NUMBER.sub(" ", t))

  distance = 0.0
  if (d := _DISTANCE.search(_SPEED.sub(" ", t_numbers))) is not None:
    distance = float(d.group(1).replace(",", ".").replace("٫", ".")) * (1000.0 if d.group(2) else 1.0)
  # The # keeps a speed whose unit was removed from being read as a distance
  numbers_only = _DISTANCE.sub(" ", _SPEED.sub(lambda s: f" {s.group(1)}# ", t_numbers)).replace("#", " ")

  # Each number belongs to the closest qualifier before it. "80 TRUCKS" puts it after, but in
  # "120 TRUCKS 80" the qualifier already has a number of its own.
  marks = sorted([(q.start(), role) for role, pattern in (("min", _MIN), ("max", _MAX), ("truck", _TRUCK), ("car", _CAR))
                  for q in pattern.finditer(numbers_only)])
  found: dict[str, list[int]] = {"min": [], "max": [], "truck": [], "car": []}
  for n in _NUMBER.finditer(numbers_only):
    value = int(n.group(1))
    if value not in POSTED_LIMITS_KPH:
      continue
    before = [role for pos, role in marks if pos < n.start()]
    if before:
      role = before[-1]
    else:
      role = marks[0][1] if marks and not _NUMBER.search(numbers_only, marks[0][0]) else "max"
    if role == "max" and "truck" in before[-2:-1]:
      role = "truck"  # "trucks max 80"
    found[role].append(value)
  # A bilingual sign repeats itself. The same number again without its own qualifier is not a second limit.
  car = found["car"] + [v for v in found["max"] if v not in found["min"] and v not in found["truck"]]

  kind = next((k for k, pattern in _KINDS if pattern.search(t)), SignKind.UNKNOWN)
  if kind == SignKind.UNKNOWN and car:
    kind = SignKind.MAX_SPEED
  return SignText(
    kind=kind,
    limit_kph=float(min(car, default=0)),
    min_kph=float(max(found["min"], default=0)),
    truck_limit_kph=float(min(found["truck"], default=0)),
    distance_m=distance,
    exit_number=exit_number,
  )
