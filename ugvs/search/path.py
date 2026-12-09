
from dataclasses import dataclass
from dataclasses import field
from typing import Optional
from PIL import Image


Box = tuple


@dataclass
class SearchPath:
    path_id: int
    image: Image.Image
    question: str
    parent: Optional["SearchPath"]
    grounding_step: int
    crops: list
    token_ids: list
    logprobs: list
    forced_positions: set
    answer: Optional[str]
    length_norm_logprob: float
    active: bool
    completed: bool
    box_history: list = field(default_factory=list)
    model_image: Optional[Image.Image] = None

    def fork(self, child_id: int):
        child = SearchPath(
            path_id=child_id,
            image=self.image,
            question=self.question,
            parent=self,
            grounding_step=self.grounding_step,
            crops=list(self.crops),
            token_ids=list(self.token_ids),
            logprobs=list(self.logprobs),
            forced_positions=set(self.forced_positions),
            answer=None,
            length_norm_logprob=0.0,
            active=True,
            completed=False,
            box_history=list(self.box_history),
            model_image=self.model_image,
        )
        return child

    def append_tokens(self, ids: list, probs: list):
        self.token_ids.extend(ids)
        self.logprobs.extend(probs)

    def add_crop(self, box: Box, crop: Image.Image):
        self.crops.append((box, crop))
        self.box_history.append(box)
        self.grounding_step += 1

    def finalize(self, answer: str):
        self.answer = answer
        self.active = False
        self.completed = True
        if len(self.logprobs) > 0:
            self.length_norm_logprob = sum(self.logprobs) / len(self.logprobs)
        else:
            self.length_norm_logprob = 0.0

    @property
    def num_tokens(self):
        return len(self.token_ids)

    @property
    def num_crops(self):
        return len(self.crops)

    def clone_state(self):
        return {
            "token_ids": list(self.token_ids),
            "logprobs": list(self.logprobs),
            "crops": list(self.crops),
            "box_history": list(self.box_history),
            "grounding_step": self.grounding_step,
            "forced_positions": set(self.forced_positions),
        }

    def restore_state(self, state: dict):
        self.token_ids = list(state["token_ids"])
        self.logprobs = list(state["logprobs"])
        self.crops = list(state["crops"])
        self.box_history = list(state["box_history"])
        self.grounding_step = state["grounding_step"]
        self.forced_positions = set(state["forced_positions"])
