# Uncertainty-Guided Visual Search for Vision-Language Reasoning (AAAI-2027)

Large vision-language models must compress every image into a finite visual-token budget, and grounded
reasoning systems typically follow a single realized visual trajectory: once an uncertain grounding
decision selects the wrong region, all later reasoning is conditioned on misleading evidence. UGVS turns
that failure mode into a computation policy. On top of an SFT-trained re-perception interface, it treats
ambiguous grounding as a signal to hesitate, derives the branch width from the entropy of the model's
coordinate distribution, caps the search with a global branch budget, and marginalizes completed paths by
answer using their autoregressive probabilities — no external detector, reward model, or verifier is
needed.

Validated on Qwen2.5-VL-7B, Qwen3-VL-8B, and the MoE-based Qwen3-VL-30B-A3B across eight image and video
benchmarks (MMMU, MMMU-Pro, MMStar, V* Bench, MathVerse, MathVista, Video-MME, MVBench), UGVS improves
consistently over matched baselines, transfers across domains and model scales, and gains most on tasks
that require precise region selection. At a matched maximum path count it is about 2× faster than repeated
single-path visual re-perception, so extra computation is spent on the samples that are genuinely ambiguous.

This directory implements UGVS end to end: training-data formatting, multimodal SFT, entropy-adaptive
branching, region re-perception, and answer-level probability marginalization.
