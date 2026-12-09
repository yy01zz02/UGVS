import math
import re


GROUNDING_START = "<grounding>"
GROUNDING_END = "</grounding>"
GROUNDING_START_TOKEN = "<grounding>"
GROUNDING_END_TOKEN = "</grounding>"
NUMBER = r"(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
GROUNDING_PATTERN = (
    re.escape(GROUNDING_START)
    + r"\s*\[\s*("
    + NUMBER
    + r")\s*,\s*("
    + NUMBER
    + r")\s*,\s*("
    + NUMBER
    + r")\s*,\s*("
    + NUMBER
    + r")\s*\]\s*"
    + re.escape(GROUNDING_END)
)


def parse_grounding_coordinates(text):
    boxes = []
    for match in re.finditer(GROUNDING_PATTERN, text):
        box = tuple(float(match.group(index)) for index in range(1, 5))
        if all(math.isfinite(value) for value in box):
            boxes.append(box)
    return boxes


def find_grounding_start_position(token_ids, grounding_start_token_id):
    return [
        index
        for index, token_id in enumerate(token_ids)
        if token_id == grounding_start_token_id
    ]


def find_grounding_end_position(token_ids, grounding_end_token_id):
    return [
        index
        for index, token_id in enumerate(token_ids)
        if token_id == grounding_end_token_id
    ]


def _format_coordinate(value):
    value = round(float(value), 2)
    if value == 0.0:
        return "0"
    if value.is_integer():
        return str(int(value))
    return str(value)


def rescale_grounding_coordinates(text, scale_x, scale_y, width=None, height=None):
    """Rewrite every grounding box by a scale factor in the text."""
    def replace(match):
        values = [float(match.group(index)) * scale for index, scale in
                  zip(range(1, 5), (scale_x, scale_y, scale_x, scale_y))]
        x1, y1, x2, y2 = [round(value, 2) for value in values]
        if width is not None:
            x1 = min(max(x1, 0.0), float(width))
            x2 = min(max(x2, 0.0), float(width))
        if height is not None:
            y1 = min(max(y1, 0.0), float(height))
            y2 = min(max(y2, 0.0), float(height))
        if x2 <= x1 or y2 <= y1:
            return match.group(0)
        coordinates = ", ".join(
            _format_coordinate(value) for value in (x1, y1, x2, y2)
        )
        return f"{GROUNDING_START}[{coordinates}]{GROUNDING_END}"

    return re.sub(GROUNDING_PATTERN, replace, text)


def extract_last_grounding_box(text):
    boxes = parse_grounding_coordinates(text)
    return boxes[-1] if boxes else None


def has_incomplete_grounding(text):
    return text.count(GROUNDING_START) > text.count(GROUNDING_END)


def build_grounding_string(box, coordinate_type="absolute"):
    coord_str = build_coordinate_string(box, coordinate_type)
    return f"{GROUNDING_START}[{coord_str}]{GROUNDING_END}"


def build_coordinate_string(box, coordinate_type="absolute"):
    if coordinate_type not in {"relative", "absolute"}:
        raise ValueError("coordinate_type must be relative or absolute")
    if len(box) != 4:
        raise ValueError("A bounding box must contain four coordinates")
    values = tuple(float(value) for value in box)
    if not all(math.isfinite(value) and value >= 0.0 for value in values):
        raise ValueError("Coordinates must be finite and non-negative")
    if coordinate_type == "relative" and not all(value <= 1.0 for value in values):
        raise ValueError("Relative coordinates must lie in [0, 1]")
    x1, y1, x2, y2 = values
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"Degenerate bounding box: {box}")

    def format_value(value):
        if value == 0.0:
            return "0"
        if value.is_integer():
            return str(int(value))
        return str(value)

    return ", ".join(format_value(value) for value in values)
