
import base64
import io
import math
import re
import os
from dataclasses import dataclass
from dataclasses import field
from ugvs.interface.grounding import GROUNDING_PATTERN
from ugvs.interface.grounding import NUMBER
from ugvs.interface.grounding import parse_grounding_coordinates







GROUNDING_PROMPT_TEMPLATE = """You are a meticulous data annotator creating supervised fine-tuning traces for coordinate-triggered visual re-perception.

You receive one real image, a human referring expression, and an ordered list of fixed image regions. Each region image is shown after the original image in the same order. Candidate regions may be irrelevant; the final region is the human-annotated target.

Generate LANGUAGE ONLY. You must never generate, copy, estimate, mention, or format coordinates. Do not emit <grounding> tags. The caller owns all boxes and will deterministically insert each fixed grounding action between your language fields.

=== INPUT ===
Referring expression: {expression}
Image size: {image_width} x {image_height}
Number of regions: {num_regions}
Region roles (in examination order):
{region_list}
===

=== TASK ===
Generate a multi-step visual reasoning trace in which a model examines some regions before arriving at the target. The trace must:

1. Start with a natural question that asks which object or person matches the referring expression. Phrase the question as a visual reasoning task and vary the phrasing across instances. Do not reveal the answer in the question more than the source expression already does.

2. Write a concise initial rationale stating what discriminating evidence is needed.

3. Return exactly one language step per provided region, preserving order.

4. For each candidate region (all except the last), write a short rationale for checking it and an honest observation. Reject it when it does not satisfy the full expression. Never fabricate a visible attribute.

5. For the final target region (the last in the list), explain briefly why it matches the expression.

6. Conclude with a short final rationale and answer supported by the expression and inspected regions.

7. Use concrete, fluent English. Avoid meta-commentary about annotations, prompts, datasets, coordinates, candidate sampling, or ground truth.

8. Keep each rationale to one or two sentences and the answer to a compact noun phrase.

9. Return exactly the requested JSON object and no Markdown.

=== OUTPUT FORMAT (JSON) ===
{{
  "question": "<natural visual reasoning question>",
  "initial_rationale": "<evidence needed to resolve the reference>",
  "steps": [
    {{
      "rationale": "<why this fixed region should be inspected>",
      "observation": "<what the returned crop supports or rules out>"
    }}
  ],
  "final_rationale": "<brief synthesis over the inspected regions>",
  "answer": "<short supported noun phrase>"
}}

=== RULES ===
- The "steps" array must contain exactly {num_regions} elements.
- The caller will insert <grounding>[x1, y1, x2, y2]</grounding> between each step's rationale and observation — you must NOT emit these tags.
- Write concise, natural English. The trace should read like a careful model thinking step by step.
- The observation for candidate regions should honestly describe what would be visible and explain why it falls short.
- The answer should be a compact noun phrase, not a full sentence.
"""

GROUNDING_PROMPT_SIMPLE = """You are annotating visual reasoning traces for training a VLM.

Given an image ({image_width}x{image_height}), a referring expression, and an ordered sequence of image regions where the last region is the target:

Referring expression: {expression}

Number of regions: {num_regions}
Region roles (in examination order):
{region_list}

Generate a JSON-only reasoning trace that:
- Opens with a natural question about locating the referring expression.
- Writes an initial rationale for what evidence is needed.
- For each region, provides a "rationale" (why inspect it) and an "observation" (what the crop shows).
- Ends with a final rationale and a compact answer.

Rules:
- Return exactly {num_regions} steps — one per region.
- NEVER emit coordinates or <grounding> tags. The pipeline inserts them.
- Keep rationales specific and visual. Avoid generic phrases.
- Vary wording across traces.

Output format (JSON only):
{{
  "question": "...",
  "initial_rationale": "...",
  "steps": [
    {{"rationale": "...", "observation": "..."}}
  ],
  "final_rationale": "...",
  "answer": "..."
}}
"""


def build_teacher_prompt(
    expression,
    image_width,
    image_height,
    regions,
    coordinate_type="relative",
    template="standard",
):
    _ = coordinate_type

    region_lines = []
    for i in range(len(regions)):
        role = "[TARGET]" if i == len(regions) - 1 else "[candidate]"
        region_lines.append(f"  Region {i + 1}: {role}")

    region_list_str = "\n".join(region_lines)
    num_regions = len(regions)

    if template == "standard":
        return GROUNDING_PROMPT_TEMPLATE.format(
            expression=expression,
            image_width=image_width,
            image_height=image_height,
            num_regions=num_regions,
            region_list=region_list_str,
        )
    else:
        return GROUNDING_PROMPT_SIMPLE.format(
            expression=expression,
            image_width=image_width,
            image_height=image_height,
            num_regions=num_regions,
            region_list=region_list_str,
        )







@dataclass
class TeacherLLMConfig:
    api_endpoint: str = field(
        default_factory=lambda: os.getenv("OPENAI_BASE_URL", "")
    )
    api_key: str = field(
        default_factory=lambda: os.getenv("OPENAI_API_KEY", "")
    )
    model_name: str = field(
        default_factory=lambda: os.getenv("UGVS_TEACHER_MODEL", "gpt-5.2")
    )
    temperature: float = 0.7
    max_tokens: int = 2048
    top_p: float = 0.95
    prompt_template: str = "standard"
    reasoning_effort: str = "high"


def call_teacher_llm(prompt, config, image=None, images=None):
    try:
        import openai

        client = openai.OpenAI(
            api_key=config.api_key,
            base_url=config.api_endpoint or None,
        )
        if images is None:
            images = [image] if image is not None else []
        content = [{"type": "text", "text": prompt}]
        for attachment in images:
            buf = io.BytesIO()
            attachment.save(buf, format="PNG")
            img_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
            content.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/png;base64,{img_b64}",
                        "detail": "high",
                    },
                }
            )
        messages = [{"role": "user", "content": content}]
        num_regions = len(images) - 1 if images else 0
        step_schema = {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "rationale": {"type": "string"},
                "observation": {"type": "string"},
            },
            "required": ["rationale", "observation"],
        }
        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": "ugvs_language_trace",
                "strict": True,
                "schema": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "question": {"type": "string"},
                        "initial_rationale": {"type": "string"},
                        "steps": {
                            "type": "array",
                            "items": step_schema,
                            "minItems": num_regions,
                            "maxItems": num_regions,
                        },
                        "final_rationale": {"type": "string"},
                        "answer": {"type": "string"},
                    },
                    "required": [
                        "question",
                        "initial_rationale",
                        "steps",
                        "final_rationale",
                        "answer",
                    ],
                },
            },
        }
        response = client.chat.completions.create(
            model=config.model_name,
            messages=messages,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
            top_p=config.top_p,
            reasoning_effort=config.reasoning_effort,
            response_format=response_format,
        )
        return response.choices[0].message.content
    except ImportError as exc:
        raise RuntimeError(
            "The openai package is required for teacher labeling"
        ) from exc







def validate_trace(
    trace_text,
    expected_boxes,
    image_width=None,
    image_height=None,
    coordinate_type=None,
):
    if coordinate_type not in {None, "relative", "absolute"}:
        return False, f"Unsupported coordinate_type: {coordinate_type}"
    if not isinstance(trace_text, str) or not isinstance(expected_boxes, (list, tuple)):
        return False, "Invalid trace or expected-box container"
    if not 1 <= len(expected_boxes) <= 5:
        return False, "A trace must contain between one and five grounding steps"
    try:
        expected = [
            tuple(float(value) for value in box)
            for box in expected_boxes
        ]
    except (TypeError, ValueError):
        return False, "Expected boxes must contain numeric coordinates"
    if any(
        len(box) != 4 or not all(math.isfinite(value) for value in box)
        for box in expected
    ):
        return False, "Expected boxes must contain four finite coordinates"

    found_boxes = parse_grounding_coordinates(trace_text)
    if not found_boxes:
        return False, "No grounding boxes found in trace"
    if len(found_boxes) != len(expected):
        return False, (
            f"Grounding count mismatch: found {len(found_boxes)}, "
            f"expected {len(expected)}"
        )
    coord_names = ["x1", "y1", "x2", "y2"]
    for index, (found, wanted) in enumerate(zip(found_boxes, expected)):
        for coordinate, (found_value, wanted_value) in enumerate(zip(found, wanted)):
            if found_value != wanted_value:
                return False, (
                    f"Box {index + 1} mismatch at {coord_names[coordinate]}: "
                    f"found {found_value}, expected {wanted_value}"
                )
    if found_boxes[-1] != expected[-1]:
        return False, "The final box must equal the human-annotated target"

    if not re.match(r"Question:[ \t]*\S[^\n]*", trace_text, re.IGNORECASE):
        return False, "The trace must start with a non-empty Question line"
    answer_match = re.search(
        r"^Answer:[ \t]*\S[^\n]*$",
        trace_text,
        re.IGNORECASE | re.MULTILINE,
    )
    if not answer_match or trace_text[answer_match.end():].strip():
        return False, "The trace must end with one non-empty Answer line"
    if trace_text.count("<think>") != 1 or trace_text.count("</think>") != 1:
        return False, "The trace must contain exactly one think block"
    think_start = trace_text.index("<think>")
    think_end = trace_text.index("</think>")
    if not think_start < think_end < answer_match.start():
        return False, "Think and answer fields are out of order"

    if (image_width is None) != (image_height is None):
        return False, "Both image dimensions are required for bounds validation"
    if image_width is not None:
        if image_width <= 0 or image_height <= 0:
            return False, "Image dimensions must be positive"
        for index, box in enumerate(found_boxes):
            x1, y1, x2, y2 = box
            if x2 <= x1 or y2 <= y1:
                return False, f"Box {index + 1} is degenerate: {box}"
            is_relative = coordinate_type == "relative"
            if coordinate_type is None:
                is_relative = all(0.0 <= value <= 1.0 for value in box)
            if is_relative:
                if not all(0.0 <= value <= 1.0 for value in box):
                    return False, f"Box {index + 1} is outside [0, 1]: {box}"
            elif not (
                0.0 <= x1 < x2 <= image_width
                and 0.0 <= y1 < y2 <= image_height
            ):
                return False, (
                    f"Box {index + 1} is outside the "
                    f"{image_width}x{image_height} image: {box}"
                )

    stripped = re.sub(GROUNDING_PATTERN, "", trace_text)
    if re.search(r"</?grounding\b", stripped, re.IGNORECASE):
        return False, "Language fields contain grounding markup"
    coordinate_list = (
        r"\[\s*" + NUMBER + r"\s*,\s*" + NUMBER
        + r"\s*,\s*" + NUMBER + r"\s*,\s*" + NUMBER + r"\s*\]"
    )
    if re.search(coordinate_list, stripped):
        return False, "Language fields contain coordinate lists"
    meta_language = re.compile(
        r"\b(?:annotat(?:e|ed|ing|ion|or)|dataset|prompt|"
        r"ground[ -]?truth|candidate sampling|teacher model|language model)\b",
        re.IGNORECASE,
    )
    if meta_language.search(stripped):
        return False, "Language fields contain annotation-process meta-language"
    return True, "OK"
