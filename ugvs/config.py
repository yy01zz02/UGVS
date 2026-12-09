
from dataclasses import dataclass


@dataclass
class UGVSConfig:
    branch_budget: int = 6
    max_grounding_steps: int = 5
    max_new_tokens_per_segment: int = 1024
    max_new_tokens_total: int = 4096
    max_box_completion_tokens: int = 20
    max_coordinate_prefix_tokens: int = 4
    coordinate_type: str = "absolute"
    selection_method: str = "marginalized"
    branching_enabled: bool = True
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 0
    min_crop_area: int = 100
    max_image_tokens: int = 1024
    seed: int = 42

    def __post_init__(self):
        non_negative = {
            "branch_budget": self.branch_budget,
            "top_k": self.top_k,
        }
        for name, value in non_negative.items():
            if value < 0:
                raise ValueError(f"{name} must be non-negative")
        if not 1 <= self.max_grounding_steps <= 5:
            raise ValueError("max_grounding_steps must be in [1, 5]")

        positive = {
            "max_new_tokens_per_segment": self.max_new_tokens_per_segment,
            "max_new_tokens_total": self.max_new_tokens_total,
            "max_box_completion_tokens": self.max_box_completion_tokens,
            "max_coordinate_prefix_tokens": self.max_coordinate_prefix_tokens,
            "min_crop_area": self.min_crop_area,
            "max_image_tokens": self.max_image_tokens,
        }
        for name, value in positive.items():
            if value <= 0:
                raise ValueError(f"{name} must be positive")

        if self.coordinate_type not in {"relative", "absolute"}:
            raise ValueError("coordinate_type must be 'relative' or 'absolute'")
        if self.selection_method not in {
            "marginalized",
            "majority",
            "best_logprob",
        }:
            raise ValueError(
                "selection_method must be marginalized, majority, or best_logprob"
            )
        if self.temperature < 0:
            raise ValueError("temperature must be non-negative")
        if not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")

    def to_dict(self):
        return {
            "branch_budget": self.branch_budget,
            "max_grounding_steps": self.max_grounding_steps,
            "max_new_tokens_per_segment": self.max_new_tokens_per_segment,
            "max_new_tokens_total": self.max_new_tokens_total,
            "max_box_completion_tokens": self.max_box_completion_tokens,
            "max_coordinate_prefix_tokens": self.max_coordinate_prefix_tokens,
            "coordinate_type": self.coordinate_type,
            "selection_method": self.selection_method,
            "branching_enabled": self.branching_enabled,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "min_crop_area": self.min_crop_area,
            "max_image_tokens": self.max_image_tokens,
            "seed": self.seed,
        }

    @classmethod
    def from_dict(cls, d):
        unknown = set(d) - set(cls.__dataclass_fields__)
        if unknown:
            names = ", ".join(sorted(unknown))
            raise ValueError(f"Unknown UGVS configuration keys: {names}")
        return cls(**d)

    def merge_overrides(self, overrides: dict):
        unknown = set(overrides) - set(self.__dataclass_fields__)
        if unknown:
            names = ", ".join(sorted(unknown))
            raise ValueError(f"Unknown UGVS override keys: {names}")
        for key, value in overrides.items():
            if value is not None:
                setattr(self, key, value)
        self.__post_init__()
        return self
