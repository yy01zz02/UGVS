import math


def rasterize_box(box, width, height):
    if len(box) != 4:
        raise ValueError("A bounding box must contain four coordinates")
    if width <= 0 or height <= 0:
        raise ValueError("Image dimensions must be positive")
    values = tuple(float(value) for value in box)
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Bounding-box coordinates must be finite")
    x1, y1, x2, y2 = values
    if not (0.0 <= x1 < x2 <= width and 0.0 <= y1 < y2 <= height):
        raise ValueError(f"Invalid bounding box for a {width}x{height} image: {box}")
    return (
        math.floor(x1),
        math.floor(y1),
        math.ceil(x2),
        math.ceil(y2),
    )


def crop_image(image, box, min_area=100):
    if min_area < 0:
        raise ValueError("min_area must be non-negative")
    width, height = image.size
    pixel_box = rasterize_box(box, width, height)
    x1, y1, x2, y2 = pixel_box
    if (x2 - x1) * (y2 - y1) < min_area:
        raise ValueError(
            f"Crop area is below min_area={min_area}: {pixel_box}"
        )
    return image.crop(pixel_box)


def normalize_box_relative(box, width, height):
    if len(box) != 4:
        raise ValueError("A bounding box must contain four coordinates")
    if width <= 0 or height <= 0:
        raise ValueError("Image dimensions must be positive")
    values = tuple(float(value) for value in box)
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Bounding-box coordinates must be finite")
    x1, y1, x2, y2 = values
    if not (0.0 <= x1 < x2 <= width and 0.0 <= y1 < y2 <= height):
        raise ValueError(f"Invalid bounding box for a {width}x{height} image: {box}")
    return (x1 / width, y1 / height, x2 / width, y2 / height)


def normalize_box_absolute(box, width, height):
    if len(box) != 4:
        raise ValueError("A bounding box must contain four coordinates")
    values = tuple(float(value) for value in box)
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Bounding-box coordinates must be finite")
    if not all(0.0 <= value <= 1.0 for value in values):
        raise ValueError("Relative coordinates must lie in [0, 1]")
    x1, y1, x2, y2 = values
    return rasterize_box(
        (x1 * width, y1 * height, x2 * width, y2 * height),
        width,
        height,
    )
