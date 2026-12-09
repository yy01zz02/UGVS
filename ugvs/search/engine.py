import math

from ugvs.config import UGVSConfig
from ugvs.search.path import SearchPath
from ugvs.search.branching import shannon_entropy
from ugvs.search.branching import compute_branch_width
from ugvs.search.branching import top_k_tokens
from ugvs.search.selection import extract_answer
from ugvs.search.selection import marginalized_selection
from ugvs.search.selection import majority_vote
from ugvs.search.selection import best_logprob_path
from ugvs.interface.cropping import crop_image
from ugvs.interface.cropping import normalize_box_absolute
from ugvs.interface.cropping import rasterize_box
from ugvs.interface.grounding import parse_grounding_coordinates


class UGVSEngine:

    def __init__(self, vlm, config=None):
        self._vlm = vlm
        self._config = config or UGVSConfig()
        self._path_counter = 0
        self._active_paths = []
        self._completed_paths = []
        self._remaining_budget = self._config.branch_budget
        self._statistics = {}
        self._coordinate_token_ids = self._vlm.get_coordinate_token_ids()
        coordinate_prefix_ids = self._vlm.tokenize("[")
        if len(coordinate_prefix_ids) != 1:
            raise ValueError("The canonical '[' coordinate prefix must be one token")
        self._coordinate_prefix_token_id = coordinate_prefix_ids[0]
        self._vlm.configure_generation(
            temperature=self._config.temperature,
            top_p=self._config.top_p,
            top_k=self._config.top_k,
            seed=self._config.seed,
        )
        self._stop_ids = {
            self._vlm.grounding_start_token_id,
            self._vlm.eos_token_id,
        }

    def search(self, image, question):
        self._reset()
        model_image = self._vlm.prepare_image(image, self._config.max_image_tokens)
        root_path = self._create_root_path(image, question, model_image)
        self._active_paths.append(root_path)
        while self._active_paths:
            path = self._active_paths.pop(0)
            self._process_path(path)
        answer, score = self._select_answer()
        self._statistics["num_paths"] = len(self._completed_paths)
        self._statistics["num_answered_paths"] = sum(
            bool(path.answer) for path in self._completed_paths
        )
        self._statistics["budget_used"] = (
            self._config.branch_budget - self._remaining_budget
        )
        self._statistics["selected_score"] = score
        return answer, self._completed_paths, self._statistics

    def _reset(self):
        self._path_counter = 0
        self._active_paths = []
        self._completed_paths = []
        self._remaining_budget = self._config.branch_budget
        self._statistics = {}

    def _create_root_path(self, image, question, model_image):
        self._path_counter += 1
        return SearchPath(
            path_id=self._path_counter,
            image=image,
            model_image=model_image,
            question=question,
            parent=None,
            grounding_step=0,
            crops=[],
            token_ids=[],
            logprobs=[],
            forced_positions=set(),
            answer=None,
            length_norm_logprob=0.0,
            active=True,
            completed=False,
        )

    def _process_path(self, path):
        generation_limit = self._remaining_token_limit(
            path, self._config.max_new_tokens_per_segment
        )
        if generation_limit <= 0:
            self._finalize_path(path)
            return
        inputs = self._vlm.build_input_sequence(
            path.question, path.model_image, path.crops, path.token_ids
        )
        generated_ids, generated_logprobs = self._vlm.generate_until(
            inputs, self._stop_ids, generation_limit
        )
        path.append_tokens(generated_ids, generated_logprobs)
        last_token = generated_ids[-1] if generated_ids else None
        if last_token == self._vlm.eos_token_id:
            self._finalize_path(path)
            return
        if last_token == self._vlm.grounding_start_token_id:
            self._handle_grounding(path)
            return
        self._finalize_path(path)

    def _handle_grounding(self, path):
        if path.grounding_step >= self._config.max_grounding_steps:
            self._finalize_path(path, valid=False)
            return
        if not self._advance_to_first_coordinate(path):
            self._finalize_path(path, valid=False)
            return
        if (
            self._config.branching_enabled
            and self._remaining_budget > 0
        ):
            self._branch_at_grounding(path)
        else:
            self._force_top_grounding(path)

    def _advance_to_first_coordinate(self, path):
        generation_limit = self._remaining_token_limit(
            path, self._config.max_coordinate_prefix_tokens
        )
        if generation_limit <= 0:
            return False
        inputs = self._vlm.build_input_sequence(
            path.question, path.model_image, path.crops, path.token_ids
        )
        generated_ids, generated_logprobs = self._vlm.generate_until(
            inputs,
            {self._coordinate_prefix_token_id, self._vlm.eos_token_id},
            generation_limit,
        )
        path.append_tokens(generated_ids, generated_logprobs)
        if not generated_ids or generated_ids[-1] != self._coordinate_prefix_token_id:
            return False
        return self._vlm.decode(generated_ids).strip() == "["

    def _branch_at_grounding(self, path):
        inputs = self._vlm.build_input_sequence(
            path.question, path.model_image, path.crops, path.token_ids
        )
        logits = self._vlm.get_logits(inputs)
        entropy = shannon_entropy(logits, self._coordinate_token_ids)
        k, _ = compute_branch_width(entropy, self._remaining_budget)
        k = min(k, len(self._coordinate_token_ids))
        if k <= 1:
            self._force_top_grounding(path)
            return
        cost = k - 1
        self._remaining_budget -= cost
        top_indices, top_logprobs = top_k_tokens(
            logits, k, self._coordinate_token_ids
        )



        children = [path]
        for _ in range(1, k):
            self._path_counter += 1
            children.append(path.fork(self._path_counter))

        for child, first_coord_token, token_logprob in zip(
            children, top_indices, top_logprobs
        ):
            child.forced_positions.add(len(child.token_ids))
            child.append_tokens([first_coord_token], [token_logprob])
            self._complete_crop_and_queue(child)

    def _force_top_grounding(self, path):
        inputs = self._vlm.build_input_sequence(
            path.question, path.model_image, path.crops, path.token_ids
        )
        logits = self._vlm.get_logits(inputs)
        top_indices, top_logprobs = top_k_tokens(
            logits, 1, self._coordinate_token_ids
        )
        path.forced_positions.add(len(path.token_ids))
        path.append_tokens([top_indices[0]], [top_logprobs[0]])
        self._complete_crop_and_queue(path)

    def _complete_crop_and_queue(self, path):
        if not self._complete_box(path) or not self._apply_crop(path):
            self._finalize_path(path, valid=False)
            return
        self._active_paths.append(path)

    def _complete_box(self, path):
        generation_limit = self._remaining_token_limit(
            path, self._config.max_box_completion_tokens
        )
        if generation_limit <= 0:
            return False
        inputs = self._vlm.build_input_sequence(
            path.question, path.model_image, path.crops, path.token_ids
        )
        box_stop_ids = {
            self._vlm.grounding_end_token_id,
            self._vlm.eos_token_id,
        }
        generated_ids, generated_logprobs = self._vlm.generate_until(
            inputs, box_stop_ids, generation_limit
        )
        path.append_tokens(generated_ids, generated_logprobs)
        return bool(
            generated_ids
            and generated_ids[-1] == self._vlm.grounding_end_token_id
        )

    def _apply_crop(self, path):
        text = self._vlm.decode(path.token_ids)
        boxes = parse_grounding_coordinates(text)
        if not boxes:
            return False
        box = boxes[-1]
        if not all(math.isfinite(value) for value in box):
            return False
        width, height = path.image.size
        model_width, model_height = path.model_image.size
        if box[2] <= box[0] or box[3] <= box[1]:
            return False
        if self._config.coordinate_type == "relative":
            if not all(0.0 <= value <= 1.0 for value in box):
                return False
            box_absolute = normalize_box_absolute(box, width, height)
        else:
            scale_x = width / model_width
            scale_y = height / model_height
            scaled = (
                min(max(box[0] * scale_x, 0.0), float(width)),
                min(max(box[1] * scale_y, 0.0), float(height)),
                min(max(box[2] * scale_x, 0.0), float(width)),
                min(max(box[3] * scale_y, 0.0), float(height)),
            )
            if scaled[2] <= scaled[0] or scaled[3] <= scaled[1]:
                return False
            box_absolute = rasterize_box(scaled, width, height)
        x1, y1, x2, y2 = box_absolute
        if (x2 - x1) * (y2 - y1) < self._config.min_crop_area:
            return False
        crop = crop_image(path.image, box_absolute, self._config.min_crop_area)
        path.add_crop(box_absolute, crop)
        return True

    def _finalize_path(self, path, valid=True):
        text = self._vlm.decode(path.token_ids)
        answer = extract_answer(text) if valid else ""
        path.finalize(answer)
        self._completed_paths.append(path)

    def _remaining_token_limit(self, path, local_limit):
        remaining = self._config.max_new_tokens_total - path.num_tokens
        return max(0, min(local_limit, remaining))

    def _select_answer(self):
        if not self._completed_paths:
            return "", 0.0
        if self._config.selection_method == "marginalized":
            return marginalized_selection(self._completed_paths)
        elif self._config.selection_method == "majority":
            answer = majority_vote(self._completed_paths)
            return answer, 0.0
        elif self._config.selection_method == "best_logprob":
            answer = best_logprob_path(self._completed_paths)
            return answer, 0.0
        else:
            return marginalized_selection(self._completed_paths)

    @property
    def statistics(self):
        return self._statistics
