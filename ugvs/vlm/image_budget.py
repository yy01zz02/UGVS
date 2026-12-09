import math

from PIL import Image


MAX_IMAGE_TOKENS = 1024

RESAMPLE_FILTER = Image.LANCZOS


def resolve_patch_factor(processor, default=28):
    """Read patch_size * merge_size from a processor, falling back to default."""
    image_processor = getattr(processor, "image_processor", None)
    patch_size = getattr(image_processor, "patch_size", None)
    merge_size = getattr(image_processor, "merge_size", None)
    if isinstance(patch_size, int) and isinstance(merge_size, int):
        if patch_size > 0 and merge_size > 0:
            return patch_size * merge_size
    return default


def grid_tokens(width, height, factor):
    if width <= 0 or height <= 0:
        raise ValueError("Image dimensions must be positive")
    if factor <= 0:
        raise ValueError("The grid factor must be positive")
    aligned_width = max(factor, round(width / factor) * factor)
    aligned_height = max(factor, round(height / factor) * factor)
    return (aligned_width // factor) * (aligned_height // factor)


def _scale_to_budget(width, height, factor, max_tokens):
    ratio = math.sqrt(max_tokens / grid_tokens(width, height, factor))
    new_width = max(factor, int(width * ratio) // factor * factor)
    new_height = max(factor, int(height * ratio) // factor * factor)
    while (new_width // factor) * (new_height // factor) > max_tokens:
        if new_width >= new_height and new_width > factor:
            new_width -= factor
        elif new_height > factor:
            new_height -= factor
        else:
            break
    return new_width, new_height


def fit_image_to_token_budget(image, max_tokens=MAX_IMAGE_TOKENS, factor=28):
    """Resize an image so that its visual token count stays within max_tokens.

    Images above the budget are downsampled with a LANCZOS filter while keeping
    the aspect ratio and aligning both sides to the patch grid, so the image
    processor does not have to shrink them again. Images smaller than a single
    patch are enlarged so that the processor accepts them.
    """
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    if factor <= 0:
        raise ValueError("factor must be positive")
    width, height = image.size
    if width <= 0 or height <= 0:
        raise ValueError("Image dimensions must be positive")
    if min(width, height) < factor:
        ratio = factor / min(width, height)
        width = max(factor, int(round(width * ratio)))
        height = max(factor, int(round(height * ratio)))
        image = image.resize((width, height), RESAMPLE_FILTER)
    if grid_tokens(width, height, factor) <= max_tokens:
        return image
    new_width, new_height = _scale_to_budget(width, height, factor, max_tokens)
    if (new_width, new_height) == (width, height):
        return image
    return image.resize((new_width, new_height), RESAMPLE_FILTER)
