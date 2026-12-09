
import re

import torch
from ugvs.vlm.base import VLMBackend
from ugvs.vlm.prompting import interleave_crop_placeholders


class Qwen25VLBackend(VLMBackend):

    image_patch_factor = 28

    def __init__(self, model_path, device="cuda", torch_dtype=torch.bfloat16):
        from transformers import Qwen2_5_VLForConditionalGeneration
        from transformers import Qwen2_5_VLProcessor

        self._device = device
        self._torch_dtype = torch_dtype
        self._model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype=torch_dtype,
            trust_remote_code=True,
        ).to(device)
        self._model.eval()
        self._processor = Qwen2_5_VLProcessor.from_pretrained(
            model_path, trust_remote_code=True
        )
        self._add_grounding_tokens()
        self.configure_generation()

    def _add_grounding_tokens(self):
        grounding_tokens = ["<grounding>", "</grounding>"]
        num_added = self._processor.tokenizer.add_special_tokens(
            {"additional_special_tokens": grounding_tokens},
            replace_additional_special_tokens=False,
        )
        if num_added > 0:
            self._model.resize_token_embeddings(len(self._processor.tokenizer))



    @property
    def grounding_start_token_id(self):
        return self._processor.tokenizer.convert_tokens_to_ids("<grounding>")

    @property
    def grounding_end_token_id(self):
        return self._processor.tokenizer.convert_tokens_to_ids("</grounding>")

    @property
    def eos_token_id(self):
        return self._processor.tokenizer.eos_token_id

    @property
    def pad_token_id(self):
        return self._processor.tokenizer.pad_token_id

    def get_coordinate_token_ids(self):
        coord_ids = set()
        numeric_token = re.compile(r"\d+(?:\.\d*)?,?")
        for i in range(len(self._processor.tokenizer)):
            token = self._processor.tokenizer.decode([i]).strip()
            if numeric_token.fullmatch(token):
                coord_ids.add(i)
        return coord_ids



    def encode_images(self, images):
        if not images:
            return None
        processed = self._processor.image_processor(images=images, return_tensors="pt")
        return {
            "pixel_values": processed["pixel_values"].to(
                device=self._device, dtype=self._torch_dtype
            ),
            "image_grid_thw": processed["image_grid_thw"].to(device=self._device),
        }



    def build_input_sequence(self, question, image, crops, text_prefix):
        messages = []
        content = []


        image = self.prepare_image(image)
        all_images = [image] + [crop for _, crop in crops]
        content.append({"type": "image", "image": image})
        content.append({"type": "text", "text": question})
        messages.append({"role": "user", "content": content})

        base_prompt = self._processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        generated_prefix = self.decode(text_prefix) if text_prefix else ""
        generated_prefix = interleave_crop_placeholders(
            generated_prefix, len(crops)
        )
        text = base_prompt + generated_prefix

        inputs = self._processor(
            text=[text],
            images=all_images,
            return_tensors="pt",
        )
        inputs = {k: v.to(self._device) for k, v in inputs.items()}
        return inputs



    def get_logits(self, inputs):
        with torch.no_grad():
            outputs = self._model(**inputs)
            logits = outputs.logits[0, -1, :]
            return logits

    def generate_until(self, inputs, stop_token_ids, max_new_tokens):
        stop_ids = set(stop_token_ids)
        stop_ids.add(self.eos_token_id)
        configured_eos = self._model.generation_config.eos_token_id
        if isinstance(configured_eos, int):
            stop_ids.add(configured_eos)
        elif configured_eos is not None:
            stop_ids.update(configured_eos)
        generation_kwargs = {
            "max_new_tokens": max_new_tokens,
            "eos_token_id": sorted(stop_ids),
            "pad_token_id": self.pad_token_id,
            "return_dict_in_generate": True,
            "output_scores": False,
            "output_logits": True,
            "use_cache": True,
            "do_sample": self._generation_temperature > 0,
        }
        if self._generation_temperature > 0:
            generation_kwargs.update(
                temperature=self._generation_temperature,
                top_p=self._generation_top_p,
                top_k=self._generation_top_k,
            )
        with torch.no_grad():
            outputs = self._model.generate(**inputs, **generation_kwargs)

        input_length = inputs["input_ids"].shape[1]
        generated_ids = outputs.sequences[0, input_length:].tolist()
        if not generated_ids:
            return [], []
        raw_logits = getattr(outputs, "logits", None)
        if raw_logits is None or len(raw_logits) != len(generated_ids):
            raise RuntimeError("Raw next-token logits are unavailable for path scoring")
        generated_logprobs = [
            torch.log_softmax(logits[0].float(), dim=-1)[token_id].item()
            for logits, token_id in zip(raw_logits, generated_ids)
        ]
        return generated_ids, generated_logprobs

    def configure_generation(
        self,
        temperature=1.0,
        top_p=1.0,
        top_k=0,
        seed=42,
    ):
        super().configure_generation(temperature, top_p, top_k, seed)
        torch.manual_seed(seed)

    def decode(self, token_ids):
        return self._processor.tokenizer.decode(token_ids, skip_special_tokens=False)

    def tokenize(self, text):
        return self._processor.tokenizer.encode(text, add_special_tokens=False)

    def get_model(self):
        return self._model

    def get_processor(self):
        return self._processor
