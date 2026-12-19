"""Extract comparable measurements and pack sizes from titles and reviews."""

import re
import unicodedata
from collections import defaultdict

import numpy as np

from main import words


FRACTIONS = str.maketrans({"¼": " 1/4", "½": " 1/2", "¾": " 3/4", "⅓": " 1/3", "⅔": " 2/3",
    "⅛": " 1/8", "⅜": " 3/8", "⅝": " 5/8", "⅞": " 7/8", "″": '"', "×": "x"})
NUMBER = r"(?:\d+\s+\d+/\d+|\d+/\d+|\d+(?:\.\d+)?|\.\d+)"
LENGTH = r'inches|inch|in\.?|centimeters?|cm|millimeters?|mm|feet|foot|ft\.?|"'
UNITS = {
    "inch": ("length", 25.4), "inches": ("length", 25.4), "in": ("length", 25.4), '"': ("length", 25.4),
    "cm": ("length", 10), "centimeter": ("length", 10), "centimeters": ("length", 10),
    "mm": ("length", 1), "millimeter": ("length", 1), "millimeters": ("length", 1),
    "feet": ("length", 304.8), "foot": ("length", 304.8), "ft": ("length", 304.8),
    "ml": ("capacity", 1), "l": ("capacity", 1000), "liter": ("capacity", 1000), "liters": ("capacity", 1000),
    "litre": ("capacity", 1000), "litres": ("capacity", 1000), "fluid ounce": ("capacity", 29.5735),
    "fluid ounces": ("capacity", 29.5735), "fl oz": ("capacity", 29.5735), "floz": ("capacity", 29.5735),
    "qt": ("capacity", 946.353), "quart": ("capacity", 946.353), "quarts": ("capacity", 946.353),
    "pt": ("capacity", 473.176), "pint": ("capacity", 473.176), "pints": ("capacity", 473.176),
    "cup": ("capacity", 236.588), "cups": ("capacity", 236.588),
    "gal": ("capacity", 3785.412), "gallon": ("capacity", 3785.412), "gallons": ("capacity", 3785.412),
    "oz": ("ounce", 1), "ounce": ("ounce", 1), "ounces": ("ounce", 1),
    "lb": ("ounce", 16), "lbs": ("ounce", 16), "pound": ("ounce", 16), "pounds": ("ounce", 16),
}
UNIT_NAMES = "|".join(re.escape(unit).replace(r"\ ", r"\.?\s*") for unit in sorted(UNITS, key=len, reverse=True))
NORMALIZED_UNITS = {unit.replace(" ", ""): value for unit, value in UNITS.items()}
MEASUREMENT = re.compile(rf"(?<![\w./])({NUMBER})\s*-?\s*({UNIT_NAMES})(?![a-z])")
COMPONENT = rf"({NUMBER})\s*({LENGTH})?"
DIMENSIONS = re.compile(rf"(?<![\w./]){COMPONENT}\s*x\s*{COMPONENT}(?:\s*x\s*{COMPONENT})?(?![\w./])")
PACK_PREFIX = re.compile(r"\b(?:pack|set|bundle|box|case)\s+of\s+(\d+)\b")
PACK_SUFFIX = re.compile(r"\b(\d+)\s*[- ]?\s*(?:packs?|pieces?|pcs|counts?)\b")
WEIGHT = {"dimensions": 1.6, "length": .7, "capacity": 1., "ounce": .55, "count": 1.}


def read_number(value):
    parts = value.split()
    if "/" not in parts[-1]:
        return float(parts[-1])
    numerator, denominator = map(int, parts[-1].split("/"))
    if denominator == 0:
        return 0.
    whole = float(parts[0]) if len(parts) > 1 else 0.
    return whole + numerator / denominator


def unit_name(unit):
    return "".join(unit.replace(".", "").split())


def specifications(raw):
    text = unicodedata.normalize("NFKC", raw.translate(FRACTIONS)).casefold()
    text = re.sub(r"(?<=\d)-(?=\d+/\d+)", " ", text)
    found = defaultdict(set)
    for pattern in (PACK_PREFIX, PACK_SUFFIX):
        found["count"].update((float(value),) for value in pattern.findall(text) if 1 <= int(value) <= 500)
    for value, unit in MEASUREMENT.findall(text):
        kind, factor = NORMALIZED_UNITS[unit_name(unit)]
        amount = read_number(value) * factor
        if amount > 0:
            found[kind].add((amount,))
    for m in DIMENSIONS.finditer(text):
        pairs = [(value, unit) for value, unit in zip(m.groups()[::2], m.groups()[1::2]) if value]
        explicit = [unit for _, unit in pairs if unit]
        if explicit:
            values = [read_number(value) * NORMALIZED_UNITS[unit_name(unit or explicit[-1])][1] for value, unit in pairs]
            if min(values) > 0:
                found["dimensions"].add(tuple(sorted(values)))
    return dict(found)


def matches(left, right, kind):
    tolerance = 0. if kind == "count" else .04
    return len(left) == len(right) and all(abs(a - b) <= tolerance * max(a, b) for a, b in zip(left, right))


def candidate_evidence(review_specs, candidates):
    result = np.zeros(len(candidates), dtype=np.float32)
    for kind, weight in WEIGHT.items():
        observations = [review[kind] for review in review_specs if kind in review]
        options = [candidate.get(kind, ()) for candidate in candidates]
        comparable = sum(bool(option) for option in options)
        if not observations or comparable < 2:
            continue
        support = np.array([sum(any(matches(left, right, kind) for left in option for right in observation)
            for observation in observations) for option in options], dtype=np.float32)
        supported = support > 0
        if not supported.any() or supported.sum() == comparable:
            continue
        specificity = 1. - supported.sum() / comparable
        result += weight * specificity * np.sqrt(support)
    return result


def score_specifications(catalog, queries, items):
    title_specs = [specifications(words(item["title"])) for item in catalog]
    result = np.zeros(items.shape, dtype=np.float32)
    for i, (query, candidates) in enumerate(zip(queries, items, strict=True)):
        observed = [specifications(words(review)) for review in query["reviews"]]
        if any(observed):
            result[i] = candidate_evidence(observed, [title_specs[item] for item in candidates])
        if (i + 1) % 8192 == 0:
            print(f"Compared specifications for {i + 1:,}/{len(items):,} queries", flush=True)
    return result
