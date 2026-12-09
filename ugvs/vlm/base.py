
from abc import ABC
from abc import abstractmethod
from typing import NamedTuple

from ugvs.vlm.image_budget import MAX_IMAGE_TOKENS
from ugvs.vlm.image_budget import fit_image_to_token_budget


class ModelInputs(NamedTuple):
    input_ids: list
    attention_mask: list = None
    pixel_values: object = None
    image_grid_thw: object = None
    pixel_values_videos: object = None
    video_grid_thw: object = None
    second_per_grid_ts: object = None


class VLMBackend(ABC):

    image_patch_factor = 28
    max_image_tokens = MAX_IMAGE_TOKENS

    def prepare_image(self, image, max_tokens=None):
        budget = self.max_image_tokens if max_tokens is None else max_tokens
        return fit_image_to_token_budget(
            image, max_tokens=budget, factor=self.image_patch_factor
        )

    def configure_generation(
        self,
        temperature=1.0,
        top_p=1.0,
        top_k=0,
        seed=42,
    ):
        self._generation_temperature = temperature
        self._generation_top_p = top_p
        self._generation_top_k = top_k
        self._generation_seed = seed

    @abstractmethod
    def encode_images(self, images):
        pass

    @abstractmethod
    def build_input_sequence(self, question, image, crops, text_prefix):
        pass

    @abstractmethod
    def get_logits(self, inputs):
        pass

    @abstractmethod
    def generate_until(self, inputs, stop_token_ids, max_new_tokens):
        pass

    @abstractmethod
    def decode(self, token_ids):
        pass

    @abstractmethod
    def tokenize(self, text):
        pass



    @property
    @abstractmethod
    def grounding_start_token_id(self):
        pass

    @property
    @abstractmethod
    def grounding_end_token_id(self):
        pass

    @property
    @abstractmethod
    def eos_token_id(self):
        pass

    @property
    @abstractmethod
    def pad_token_id(self):
        pass

    @abstractmethod
    def get_coordinate_token_ids(self):
        pass
