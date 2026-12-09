
import json
import re
import warnings

import numpy as np
from ugvs.interface.grounding import build_grounding_string
from ugvs.interface.cropping import crop_image
from ugvs.data.labeling_prompt import build_teacher_prompt
from ugvs.data.labeling_prompt import call_teacher_llm
from ugvs.data.labeling_prompt import validate_trace
from ugvs.data.labeling_prompt import TeacherLLMConfig


class TraceGenerator:

    def __init__(
        self,
        max_grounding_steps=5,
        max_candidate_regions=4,
        coordinate_type="absolute",
        teacher_config=None,
        seed=42,
    ):
        if not 1 <= max_grounding_steps <= 5:
            raise ValueError("max_grounding_steps must be in [1, 5]")
        if not 0 <= max_candidate_regions <= 4:
            raise ValueError("max_candidate_regions must be in [0, 4]")
        if coordinate_type not in {"relative", "absolute"}:
            raise ValueError("coordinate_type must be relative or absolute")
        self._max_grounding_steps = max_grounding_steps
        self._max_candidate_regions = min(
            max_candidate_regions, max_grounding_steps - 1
        )
        self._coordinate_type = coordinate_type
        self._teacher_config = teacher_config or TeacherLLMConfig()
        self._rng = np.random.RandomState(seed)
        self._last_region_boxes = []





    def _sample_num_candidates(self):
        for m in range(self._max_candidate_regions):
            if self._rng.random() < 0.5:
                return m
        return self._max_candidate_regions

    def _sample_candidate_box(self, width, height, target_box, existing_boxes):
        max_attempts = 50
        if width < 2 or height < 2:
            return None
        min_width = max(2, width // 10)
        max_width = max(min_width, min(width, width // 3))
        min_height = max(2, height // 10)
        max_height = max(min_height, min(height, height // 3))
        for _ in range(max_attempts):

            crop_width = self._rng.randint(min_width, max_width + 1)
            crop_height = self._rng.randint(min_height, max_height + 1)
            x1 = self._rng.randint(0, width - crop_width + 1)
            y1 = self._rng.randint(0, height - crop_height + 1)
            x2 = x1 + crop_width
            y2 = y1 + crop_height


            if (x2 - x1) * (y2 - y1) < 64:
                continue

            box = (x1, y1, x2, y2)


            if any(self._compute_iou(box, eb) > 0.85 for eb in existing_boxes):
                continue


            if self._compute_iou(box, target_box) > 0.5:
                continue

            return box

        return None

    @staticmethod
    def _compute_iou(box_a, box_b):
        x1 = max(box_a[0], box_b[0])
        y1 = max(box_a[1], box_b[1])
        x2 = min(box_a[2], box_b[2])
        y2 = min(box_a[3], box_b[3])
        inter_w = max(0.0, x2 - x1)
        inter_h = max(0.0, y2 - y1)
        inter_area = inter_w * inter_h
        area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
        area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
        union_area = area_a + area_b - inter_area
        if union_area <= 0:
            return 0.0
        return inter_area / union_area





    def generate_trace(self, instance):
        image = instance["image"]
        expression = instance["expression"]
        target_box = tuple(float(value) for value in instance["target_box"])
        width, height = image.size
        if not expression.strip():
            raise ValueError("Referring expression must be non-empty")
        x1, y1, x2, y2 = target_box
        if not (
            0 <= x1 < x2 <= width
            and 0 <= y1 < y2 <= height
        ):
            raise ValueError(
                f"Target box is outside the {width}x{height} image: {target_box}"
            )


        num_candidates = self._sample_num_candidates()
        candidate_boxes = []
        for _ in range(num_candidates):
            box = self._sample_candidate_box(
                width, height, target_box, candidate_boxes
            )
            if box is not None:
                candidate_boxes.append(box)

        all_boxes = candidate_boxes + [target_box]
        self._last_region_boxes = [tuple(box) for box in all_boxes]


        if self._coordinate_type == "relative":
            all_boxes_normalized = [
                (x1 / width, y1 / height, x2 / width, y2 / height)
                for x1, y1, x2, y2 in all_boxes
            ]
        else:
            all_boxes_normalized = all_boxes



        if not self._teacher_config.api_key:
            raise RuntimeError(
                "Teacher API credentials are required to generate traces"
            )
        trace = self._call_teacher(
            image,
            expression,
            width,
            height,
            all_boxes_normalized,
            all_boxes,
        )
        if trace is None:
            raise RuntimeError("Teacher generation did not produce a valid trace")
        return trace

    def _call_teacher(
        self,
        image,
        expression,
        width,
        height,
        boxes,
        absolute_boxes,
    ):
        prompt = build_teacher_prompt(
            expression=expression,
            image_width=width,
            image_height=height,
            regions=boxes,
            coordinate_type=self._coordinate_type,
            template=self._teacher_config.prompt_template,
        )
        try:
            region_crops = [crop_image(image, box) for box in absolute_boxes]
            response = call_teacher_llm(
                prompt,
                self._teacher_config,
                images=[image] + region_crops,
            )
            if response:

                trace = self._interleave_trace(response, boxes)
                if trace is not None:

                    is_valid, msg = validate_trace(
                        trace,
                        boxes,
                        image_width=width,
                        image_height=height,
                        coordinate_type=self._coordinate_type,
                    )
                    if is_valid:
                        return trace
                    warnings.warn(f"Rejected teacher trace: {msg}", RuntimeWarning)
        except Exception as exc:
            warnings.warn(f"Teacher generation failed: {exc}", RuntimeWarning)
        return None

    def _interleave_trace(self, teacher_response, boxes):
        try:
            data = json.loads(teacher_response)
        except (json.JSONDecodeError, TypeError):
            return None
        required = {
            "question",
            "initial_rationale",
            "steps",
            "final_rationale",
            "answer",
        }
        if not isinstance(data, dict) or set(data) != required:
            return None
        text_keys = required - {"steps"}
        if any(
            not isinstance(data[key], str) or not data[key].strip()
            for key in text_keys
        ):
            return None
        steps = data["steps"]
        if not isinstance(steps, list) or len(steps) != len(boxes):
            return None
        for step in steps:
            if not isinstance(step, dict) or set(step) != {"rationale", "observation"}:
                return None
            if any(
                not isinstance(step[key], str) or not step[key].strip()
                for key in ("rationale", "observation")
            ):
                return None
        language_fields = [data[key] for key in text_keys]
        for step in steps:
            language_fields.extend([step["rationale"], step["observation"]])
        if any(
            re.search(r"</?grounding\b", value, re.IGNORECASE)
            for value in language_fields
        ):
            return None

        lines = [f"Question: {data['question'].strip()}", "<think>"]
        lines.append(data["initial_rationale"].strip())
        for step, box in zip(steps, boxes):
            lines.append(step["rationale"].strip())
            lines.append(build_grounding_string(box, self._coordinate_type))
            lines.append(step["observation"].strip())
        lines.append(data["final_rationale"].strip())
        lines.append("</think>")
        lines.append(f"Answer: {data['answer'].strip()}")
        return "\n".join(lines)





    def generate_dataset(self, loader, output_path, max_instances=None):
        traces = []
        for i, instance in enumerate(loader):
            if max_instances is not None and i >= max_instances:
                break
            try:
                trace = self.generate_trace(instance)
                region_sequence = [
                    {
                        "step": step,
                        "role": (
                            "target"
                            if step == len(self._last_region_boxes)
                            else "candidate"
                        ),
                        "bbox": [float(value) for value in box],
                    }
                    for step, box in enumerate(self._last_region_boxes, start=1)
                ]
                traces.append(
                    {
                        "image_id": instance.get("image_id", i),
                        "instance_id": instance.get("instance_id", i),
                        "expression": instance["expression"],
                        "target_box": [
                            float(x) for x in instance["target_box"]
                        ],
                        "source": {
                            "image_path": instance.get("image_path", ""),
                            "split": "train",
                        },
                        "question": trace.splitlines()[0].split(":", 1)[-1].strip(),
                        "region_sequence": region_sequence,
                        "training_text": trace,
                        "trace": trace,
                    }
                )
            except Exception as exc:
                warnings.warn(
                    f"Skipping instance {i}: {exc}",
                    RuntimeWarning,
                )
                continue
        if not traces:
            raise RuntimeError("No valid training traces were generated")
        if output_path is not None:
            with open(output_path, "w", encoding="utf-8") as f:
                for record in traces:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
        return traces
