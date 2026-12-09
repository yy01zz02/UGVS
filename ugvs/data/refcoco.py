
import json
import math
import os
from PIL import Image


class RefCOCOLoader:

    def __init__(self, data_dir, split="train"):
        self._data_dir = data_dir
        self._split = split
        self._instances = self._load_instances()

    def _load_instances(self):

        annot_path = os.path.join(
            self._data_dir, f"refcoco_{self._split}.json"
        )
        if os.path.exists(annot_path):
            with open(annot_path, "r") as f:
                return json.load(f)


        alt_path = os.path.join(self._data_dir, f"instances_{self._split}.json")
        if os.path.exists(alt_path):
            with open(alt_path, "r") as f:
                return json.load(f)

        return []

    def __len__(self):
        return len(self._instances)

    def __getitem__(self, idx):
        inst = self._instances[idx]


        image_rel_path = inst.get("image", "")
        image_path = os.path.join(self._data_dir, image_rel_path)
        if not os.path.exists(image_path):

            image_path = image_rel_path
        image = Image.open(image_path).convert("RGB")


        referring_expression = inst.get("expression") or inst.get("sentence", "")


        if inst.get("bbox") is not None:
            raw_box = inst["bbox"]
            bbox_format = inst.get("bbox_format", "xywh")
        else:
            raw_box = inst.get("target_box", [])
            bbox_format = inst.get("bbox_format", "xyxy")
        target_box = self._normalize_box(raw_box, bbox_format)

        return {
            "image": image,
            "image_path": image_rel_path,
            "expression": referring_expression,
            "target_box": target_box,
            "image_id": inst.get("image_id", idx),
            "instance_id": inst.get("instance_id", idx),
        }

    @staticmethod
    def _normalize_box(raw_box, bbox_format="xywh"):
        if raw_box is None or len(raw_box) != 4:
            raise ValueError("A target box must contain four coordinates")

        x1, y1, third, fourth = (float(value) for value in raw_box)
        if not all(math.isfinite(value) for value in (x1, y1, third, fourth)):
            raise ValueError(f"Non-finite target box: {raw_box}")
        if bbox_format == "xywh":
            if third <= 0 or fourth <= 0:
                raise ValueError(f"Invalid xywh box: {raw_box}")
            return (x1, y1, x1 + third, y1 + fourth)
        if bbox_format == "xyxy":
            if third <= x1 or fourth <= y1:
                raise ValueError(f"Invalid xyxy box: {raw_box}")
            return (x1, y1, third, fourth)
        raise ValueError(f"Unsupported bbox_format: {bbox_format}")

    def get_image(self, image_id):
        for inst in self._instances:
            if inst.get("image_id") == image_id:
                image_rel_path = inst.get("image", "")
                image_path = os.path.join(self._data_dir, image_rel_path)
                if not os.path.exists(image_path):
                    image_path = image_rel_path
                return Image.open(image_path).convert("RGB")
        return None


class RefCOCOPlusLoader(RefCOCOLoader):

    def _load_instances(self):

        annot_path = os.path.join(
            self._data_dir, f"refcoco+_{self._split}.json"
        )
        if os.path.exists(annot_path):
            with open(annot_path, "r") as f:
                return json.load(f)


        alt_path = os.path.join(
            self._data_dir, f"refcocoplus_{self._split}.json"
        )
        if os.path.exists(alt_path):
            with open(alt_path, "r") as f:
                return json.load(f)

        return super()._load_instances()


class RefCOCOgLoader(RefCOCOLoader):

    def _load_instances(self):
        annot_path = os.path.join(
            self._data_dir, f"refcocog_{self._split}.json"
        )
        if os.path.exists(annot_path):
            with open(annot_path, "r") as f:
                return json.load(f)



        alt_path = os.path.join(
            self._data_dir, f"refcocog_{self._split}.json"
        )
        if os.path.exists(alt_path):
            with open(alt_path, "r") as f:
                return json.load(f)

        return super()._load_instances()
