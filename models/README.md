# Models

Public models (Qwen3 baselines, InternLM3, ChatBode, DrBode-7B and DrBode-V2) are loaded directly from Hugging Face; see [`../models.yaml`](../models.yaml).

The other fine-tuned models reported in the paper will be shared after institutional approval for release. To evaluate a local checkpoint, add an entry to `models.yaml` whose `path` points to this folder (use `base-model` for LoRA adapters).
