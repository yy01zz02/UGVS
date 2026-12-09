
from ugvs.interface.grounding import GROUNDING_END


VISION_PLACEHOLDER = "<|vision_start|><|image_pad|><|vision_end|>"


def interleave_crop_placeholders(text, num_crops):
    if num_crops < 0:
        raise ValueError("num_crops must be non-negative")

    pieces = text.split(GROUNDING_END)
    completed_groundings = len(pieces) - 1
    if completed_groundings != num_crops:
        raise ValueError(
            "Completed grounding calls and returned crops must have equal counts"
        )
    if num_crops == 0:
        return text

    output = [pieces[0]]
    for index, piece in enumerate(pieces[1:], start=1):
        output.append(GROUNDING_END)
        if index <= num_crops:
            output.append(VISION_PLACEHOLDER)
        output.append(piece)
    return "".join(output)
