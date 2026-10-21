"""Deterministic Vietnamese written-to-spoken normalization, before SEA G2P.

Locale policy: comma is decimal; a dot followed by exactly three digits is a
thousands separator (1.234), otherwise decimal (3.14). Mixed separators use the
last separator as decimal. Dates are day/month/year, or ISO year-month-day.
Roman numerals expand only after a chapter/section label. Emotion cues and
paragraphs remain intact. This is not a general parser for URLs or code.
"""
from __future__ import annotations

import datetime
import re
import unicodedata

_DIGITS = "không một hai ba bốn năm sáu bảy tám chín".split()
_NUMBER = r"[+-]?\d+(?:[.,]\d+)*"
_CUES = re.compile(r"(<\|emotion_\d+\|>|\[[^\]\n]+\])")
_ROMAN = re.compile(r"M{0,3}(CM|CD|D?C{0,3})(XC|XL|L?X{0,3})(IX|IV|V?I{0,3})")


def _triplet(n: int, full: bool = False) -> str:
    h, rest = divmod(n, 100)
    t, u = divmod(rest, 10)
    words = [_DIGITS[h], "trăm"] if h or full else []
    if t > 1:
        words += [_DIGITS[t], "mươi"]
    elif t == 1:
        words.append("mười")
    elif words and u:
        words.append("linh")
    if u:
        words.append("mốt" if u == 1 and t > 1 else "lăm" if u == 5 and t else _DIGITS[u])
    return " ".join(words)


def integer_words(n: int) -> str:
    if n < 0:
        return "âm " + integer_words(-n)
    if not n:
        return _DIGITS[0]
    groups = []
    while n:
        n, rest = divmod(n, 1000)
        groups.append(rest)
    parts = []
    for i in range(len(groups) - 1, -1, -1):
        if not groups[i]:
            continue
        scale = ("", "nghìn", "triệu")[i % 3]
        scale = " ".join([scale] + ["tỷ"] * (i // 3)).strip()
        parts.append(" ".join(filter(None, [_triplet(groups[i], bool(parts)), scale])))
    return " ".join(parts)


def number_words(value: str) -> str:
    sign = "âm " if value.startswith("-") else "dương " if value.startswith("+") else ""
    value = value.lstrip("+-")
    if "." in value and "," in value:
        decimal = "." if value.rfind(".") > value.rfind(",") else ","
        value = value.replace("," if decimal == "." else ".", "").replace(decimal, ",")
    elif re.fullmatch(r"\d{1,3}(?:\.\d{3})+", value):
        value = value.replace(".", "")
    else:
        value = value.replace(".", ",")
    if value.count(",") > 1:
        # Malformed grouping is read as individual digit groups, not guessed.
        return sign + " phẩy ".join(number_words(p) for p in value.split(","))
    whole, sep, fraction = value.partition(",")
    # Bound arbitrary integer strings before int conversion (untrusted API text).
    # A leading zero marks a code/phone number ("0912"): read it digit by digit.
    if len(whole) > 18 or (len(whole) > 1 and whole.startswith("0") and not sep):
        result = " ".join(_DIGITS[int(c)] for c in whole)
    else:
        result = integer_words(int(whole))
    if sep:
        leading = len(fraction) - len(fraction.lstrip("0"))
        tail = fraction[leading:]
        spoken = ["không"] * leading
        if tail:
            spoken.append(number_words(tail))
        result += " phẩy " + " ".join(spoken)
    return sign + result


_UNITS = {
    "km/h": "ki lô mét một giờ", "m/s": "mét một giây",
    "km²": "ki lô mét vuông", "km2": "ki lô mét vuông",
    "cm²": "xen ti mét vuông", "cm2": "xen ti mét vuông",
    "m²": "mét vuông", "m2": "mét vuông", "m³": "mét khối", "m3": "mét khối",
    "kg": "ki lô gam", "mg": "mi li gam", "g": "gam",
    "km": "ki lô mét", "cm": "xen ti mét", "mm": "mi li mét", "m": "mét",
    "ml": "mi li lít", "l": "lít", "°c": "độ xê", "°f": "độ ép",
    "hz": "héc", "khz": "ki lô héc", "mhz": "mê ga héc",
    "kw": "ki lô oát", "w": "oát", "v": "vôn",
    "vnđ": "đồng", "vnd": "đồng", "đ": "đồng", "₫": "đồng",
    "usd": "đô la mỹ", "$": "đô la mỹ", "eur": "ơ rô", "€": "ơ rô",
    "%": "phần trăm",
}
_UNIT_RE = re.compile(
    rf"(?<!\w)({_NUMBER})[ \t]*(" + "|".join(re.escape(u) for u in sorted(_UNITS, key=len, reverse=True))
    + r")(?!\w)", re.IGNORECASE)
_ABBREVIATIONS = {
    r"TP\.?[ \t]*HCM": "thành phố Hồ Chí Minh",
    r"PGS\.?[ \t]*TS\.?": "phó giáo sư tiến sĩ",
    r"PGS\.": "phó giáo sư", r"GS\.": "giáo sư", r"TS\.": "tiến sĩ",
    r"ThS\.": "thạc sĩ", r"BS\.": "bác sĩ", r"TP\.": "thành phố",
    r"UBND": "ủy ban nhân dân", r"THPT": "trung học phổ thông",
    r"THCS": "trung học cơ sở", r"ĐH": "đại học", r"VNĐ": "đồng",
}


def _date(match: re.Match) -> str:
    a, b, c = match.group("a", "b", "c")
    year, month, day = (int(a), int(b), int(c)) if len(a) == 4 else (int(c), int(b), int(a))
    try:
        datetime.date(year, month, day)
    except ValueError:
        return match.group()
    before = match.string[:match.start()]
    prefix = "" if re.search(r"ngày[ \t]*$", before, re.I) else "ngày "
    return f"{prefix}{integer_words(day)} tháng {integer_words(month)} năm {integer_words(year)}"


def _time(match: re.Match) -> str:
    h, m, s = match.group("h", "m", "s")
    if int(h) > 23 or int(m) > 59 or (s is not None and int(s) > 59):
        return match.group()
    result = f"{integer_words(int(h))} giờ {integer_words(int(m))} phút"
    return result + (f" {integer_words(int(s))} giây" if s is not None else "")


def _roman(match: re.Match) -> str:
    roman = match[2].upper()
    if not _ROMAN.fullmatch(roman):
        return match.group()
    values = dict(I=1, V=5, X=10, L=50, C=100, D=500, M=1000)
    nums = [values[c] for c in roman]
    n = sum(-v if i + 1 < len(nums) and v < nums[i + 1] else v for i, v in enumerate(nums))
    return match[1] + " " + integer_words(n)


def _normalize_fragment(text: str) -> str:
    for pattern, replacement in _ABBREVIATIONS.items():
        text = re.sub(r"(?<!\w)(?:" + pattern + r")(?!\w)", replacement, text)
    text = re.sub(r"(?<!\w)(?P<a>\d{1,4})(?P<sep>[/\-])(?P<b>\d{1,2})(?P=sep)(?P<c>\d{4}|\d{1,2})(?!\w)",
                  _date, text)
    text = re.sub(r"\b(ngày)[ \t]+(\d{1,2})/(\d{1,2})(?![/\d])",
                  lambda m: f"{m[1]} {integer_words(int(m[2]))} tháng {integer_words(int(m[3]))}"
                  if 1 <= int(m[2]) <= 31 and 1 <= int(m[3]) <= 12 else m[0], text, flags=re.I)
    text = re.sub(r"(?<!\w)(?P<h>\d{1,2})[:h](?P<m>\d{2})(?::(?P<s>\d{2}))?(?!\w)", _time, text)
    # Only the label is case-insensitive: lowercase words such as "vi", "di" are not numerals.
    text = re.sub(r"\b((?i:chương|phần|tập|mục|quyển|thế kỷ))[ \t]+([IVXLCDM]+)\b", _roman, text)
    text = re.sub(r"(?<!\w)(\d+(?:[.,]\d+)*)[ \t]*[-–][ \t]*(\d+(?:[.,]\d+)*)(?!\w)",
                  lambda m: number_words(m[1]) + " đến " + m[2], text)
    text = re.sub(r"([$€₫])[ \t]*(" + _NUMBER + r")(?!\w)",
                  lambda m: number_words(m[2]) + " " + _UNITS[m[1]], text)
    text = _UNIT_RE.sub(lambda m: number_words(m[1]) + " " + _UNITS[m[2].lower()], text)
    text = re.sub(r"(?<!\w)" + _NUMBER + r"(?!\w)", lambda m: number_words(m[0]), text)
    text = re.sub(r"\bđộ[ \t]+C\b", "độ xê", text, flags=re.I)
    text = re.sub(r"\btháng[ \t]+bốn\b", "tháng tư", text, flags=re.I)
    # Written-out unit spellings also appear in ASR and should share one form.
    for pattern, replacement in ((r"ki[ -]?lô[ -]?gam", "ki lô gam"), (r"ki[ -]?lô[ -]?mét", "ki lô mét")):
        text = re.sub(r"\b" + pattern + r"\b", replacement, text, flags=re.I)
    for symbol, spoken in (("%", "phần trăm"), ("&", "và"), ("+", "cộng"),
                            ("=", "bằng"), ("×", "nhân"), ("÷", "chia"), ("≤", "nhỏ hơn hoặc bằng"),
                            ("≥", "lớn hơn hoặc bằng"), ("°", "độ")):
        text = text.replace(symbol, " " + spoken + " ")
    return re.sub(r"[ \t]+", " ", text)


def normalize_vietnamese(text: str) -> str:
    """Expand written expressions without stripping punctuation or emotion cues."""
    text = unicodedata.normalize("NFC", text)
    return "".join(part if i % 2 else _normalize_fragment(part)
                   for i, part in enumerate(_CUES.split(text))).strip()
