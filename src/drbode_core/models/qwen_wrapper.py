import logging
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    PreTrainedModel,
    PreTrainedTokenizer,
)

from drbode_core.models.base_model import BaseModel

logger = logging.getLogger(__name__)


class QwenWrapper(BaseModel):
    def __init__(
        self,
        model_id: str,
        model_inventory: dict[str, Any],
        device: str | None = None,
        thinking_mode: bool = True,
    ):
        """
        Initializes the model wrapper.

        Args:
            model_id: Unique ID of the model from the model inventory.
            model_inventory: Full model inventory dictionary.
            device: Device to run on. If ``None``, auto-detects CUDA or CPU.
            thinking_mode: Enables thinking in response.
        """
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.model_id = model_id
        self.model_inventory = model_inventory
        self.thinking_mode = thinking_mode

        self.model: PreTrainedModel
        self.tokenizer: PreTrainedTokenizer
        self._device_managed = False
        self.quantization: dict[str, Any] = {"backend": "none", "bits": None}

        self._load_model()

    def _load_model(self) -> None:
        "Loads the model and tokenizer based on the configuration and model inventory."
        if self.model_id not in self.model_inventory:
            raise ValueError(f"Model ID '{self.model_id}' not found inventory.")

        model_config = self.model_inventory[self.model_id]

        if "base-model" in model_config:
            self._load_and_merge_adapter(model_config)
        else:
            self._load_base_model(model_config)

        # ``device_map="auto"`` already places weights for all current local
        # loading paths; keep the guard for loaders that do not dispatch.
        if not self._device_managed:
            self.model.to(self.device)
        self.model.eval()

    @staticmethod
    def _quantization_settings(model_config: dict[str, Any]) -> dict[str, Any]:
        """Normalize legacy strings and structured quantization inventory entries."""
        raw = model_config.get("quantization", "None")
        if isinstance(raw, dict):
            backend = str(raw.get("backend", "bitsandbytes")).strip().lower()
            if backend not in ("bitsandbytes", "bnb"):
                raise ValueError(
                    f"Unsupported quantization backend '{backend}' "
                    "(expected 'bitsandbytes')."
                )
            bits = int(raw.get("bits", 4))
            if bits == 4:
                quant_type = str(raw.get("quant_type", "nf4")).strip().lower()
                if quant_type not in ("nf4", "fp4"):
                    raise ValueError("4-bit quant_type must be 'nf4' or 'fp4'.")
                compute_dtype = str(raw.get("compute_dtype", "bfloat16"))
                if compute_dtype not in ("bfloat16", "float16", "float32"):
                    raise ValueError(
                        "4-bit compute_dtype must be bfloat16, float16, or float32."
                    )
                return {
                    "backend": "bitsandbytes",
                    "bits": 4,
                    "quant_type": quant_type,
                    "double_quant": bool(raw.get("double_quant", True)),
                    "compute_dtype": compute_dtype,
                }
            if bits == 8:
                return {
                    "backend": "bitsandbytes",
                    "bits": 8,
                    "llm_int8_threshold": float(raw.get("llm_int8_threshold", 6.0)),
                }
            raise ValueError("BitsAndBytes quantization bits must be 4 or 8.")

        quant = str(raw or "None").strip().lower()
        if quant in ("none", "", "bf16", "bfloat16"):
            return {"backend": "none", "bits": None}
        if quant in ("4bit", "nf4", "int4", "bnb_4bit", "bnb-nf4"):
            return {
                "backend": "bitsandbytes",
                "bits": 4,
                "quant_type": "nf4",
                "double_quant": True,
                "compute_dtype": "bfloat16",
            }
        if quant in ("fp4", "bnb-fp4"):
            return {
                "backend": "bitsandbytes",
                "bits": 4,
                "quant_type": "fp4",
                "double_quant": True,
                "compute_dtype": "bfloat16",
            }
        if quant in ("8bit", "int8", "bnb_8bit", "bnb-int8", "llm.int8"):
            return {
                "backend": "bitsandbytes",
                "bits": 8,
                "llm_int8_threshold": 6.0,
            }
        raise ValueError(
            f"Unsupported quantization '{quant}' in model inventory "
            "(expected none, 8bit/int8, 4bit/NF4, FP4, or a mapping)."
        )

    @staticmethod
    def _quantization_config(
        settings: dict[str, Any],
    ) -> BitsAndBytesConfig | None:
        """Build a BitsAndBytes configuration from normalized settings."""
        if settings["backend"] == "none":
            return None
        if settings["bits"] == 4:
            return BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type=settings["quant_type"],
                bnb_4bit_compute_dtype=getattr(torch, settings["compute_dtype"]),
                bnb_4bit_use_double_quant=settings["double_quant"],
            )
        return BitsAndBytesConfig(
            load_in_8bit=True,
            llm_int8_threshold=settings["llm_int8_threshold"],
        )

    def _load_and_merge_adapter(self, model_config: dict[str, Any]) -> None:
        """Load a PEFT adapter over a BF16 or quantized base model.

        BitsAndBytes weights must remain wrapped by PEFT for inference: merging
        an adapter into 4/8-bit linear layers is not a faithful equivalent of
        loading the merged checkpoint and quantizing it.  The BF16 path keeps
        the historical merge-and-unload behaviour.
        """
        base_model_id = model_config["base-model"]
        if base_model_id not in self.model_inventory:
            raise ValueError(f"Base model ID '{base_model_id} not found.'")

        base_model_config = self.model_inventory[base_model_id]
        base_model_path = base_model_config["path"]
        adapter_path = model_config["path"]
        self.quantization = self._quantization_settings(model_config)
        quantization_config = self._quantization_config(self.quantization)

        logger.info(
            f"PEFT adapter detected. Loading base model '{base_model_path}' "
            f"(quantized={quantization_config is not None})"
        )
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_path,
            torch_dtype=torch.bfloat16,
            quantization_config=quantization_config,
            trust_remote_code=True,
            device_map="auto",
        )
        self._device_managed = True

        logger.info(f"Applying adapter from '{adapter_path}'")
        peft_model = PeftModel.from_pretrained(base_model, adapter_path)
        if quantization_config is None:
            self.model = peft_model.merge_and_unload()
            logger.info("Adapter merged successfully.")
        else:
            self.model = peft_model
            logger.info("Adapter kept attached to quantized base model.")
        self.tokenizer = AutoTokenizer.from_pretrained(
            adapter_path,
            trust_remote_code=True,
        )

    def _load_base_model(self, model_config: dict[str, Any]) -> None:
        """Loads a full, standalone model from a path.

        Always loads in bfloat16 with ``device_map="auto"`` (accelerate places
        weights directly on the target device(s), rather than materializing the
        full model in default float32 on CPU first and moving it afterward) so
        that models up to ~70B fit on a single 80GB GPU. Quantization can be a
        backward-compatible string or a structured BitsAndBytes mapping selecting
        8-bit, NF4, or FP4 loading.
        """
        model_path = model_config["path"]
        self.quantization = self._quantization_settings(model_config)
        quantization_config = self._quantization_config(self.quantization)
        logger.info(
            f"Loading base model from '{model_path}' "
            f"(quantized={quantization_config is not None})"
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            quantization_config=quantization_config,
            trust_remote_code=True,
            device_map="auto",
        )
        self._device_managed = True
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True,
        )

    def runtime_metadata(self) -> dict[str, Any]:
        """Return model-loading details needed by efficiency experiments."""
        footprint = None
        get_footprint = getattr(self.model, "get_memory_footprint", None)
        if callable(get_footprint):
            footprint = int(get_footprint())
        return {
            "model_id": self.model_id,
            "device": self.device,
            "quantization": self.quantization,
            "model_memory_footprint_bytes": footprint,
        }

    def predict_probs(self, texts: list[str]):
        """
        This method returns the full probability distribution for the next token.
        """
        inputs = self.tokenizer(
            texts, return_tensors="pt", padding=True, truncation=True
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)
            # Get logits for the last token in each sequence
            logits = outputs.logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)

        return probs.cpu().numpy()

    def generate_text(
        self,
        prompt: str,
        max_new_tokens: int = 32768,
        do_sample: bool = False,
        temperature: float | None = None,
        top_p: float | None = None,
    ) -> str:
        """
        Generates a text completion for a given prompt string.
        """

        messages = [{"role": "user", "content": prompt}]

        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=self.thinking_mode,
        )

        inputs = self.tokenizer([text], return_tensors="pt").to(self.device)

        generation_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
        }
        if do_sample:
            if temperature is not None:
                generation_kwargs["temperature"] = temperature
            if top_p is not None:
                generation_kwargs["top_p"] = top_p

        outputs = self.model.generate(**inputs, **generation_kwargs)
        output_ids = outputs[0][len(inputs.input_ids[0]) :].tolist()

        try:
            # rindex finding 151668 (</think>)
            index = len(output_ids) - output_ids[::-1].index(151668)
        except ValueError:
            index = 0

        content = self.tokenizer.decode(
            output_ids[index:], skip_special_tokens=True
        ).strip("\n")

        return content

    def generate_with_details(
        self,
        prompt: str,
        max_new_tokens: int = 32768,
        do_sample: bool = False,
        temperature: float | None = None,
        top_p: float | None = None,
    ) -> dict[str, Any]:
        """
        Generates text and returns detailed information including
        log-likelihoods and the final embedding.
        """

        messages = [{"role": "user", "content": prompt}]

        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=self.thinking_mode,
        )

        inputs = self.tokenizer([text], return_tensors="pt").to(self.device)

        generation_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "return_dict_in_generate": True,
            "output_scores": True,
            "output_hidden_states": True,
        }
        if do_sample:
            if temperature is not None:
                generation_kwargs["temperature"] = temperature
            if top_p is not None:
                generation_kwargs["top_p"] = top_p

        outputs = self.model.generate(**inputs, **generation_kwargs)
        output_ids = outputs.sequences[0][len(inputs.input_ids[0]) :].tolist()

        # Parsing thinking content
        try:
            # rindex finding 151668 (</think>)
            index = len(output_ids) - output_ids[::-1].index(151668)
        except ValueError:
            index = 0

        content = self.tokenizer.decode(
            output_ids[index:], skip_special_tokens=True
        ).strip("\n")

        # Calculate token log-likelihoods for the generated sequence
        transition_scores = self.model.compute_transition_scores(
            outputs.sequences, outputs.scores, normalize_logits=True
        )
        log_likelihoods = [score.item() for score in transition_scores[0]]

        # Extract the final hidden state (embedding) of the last generated
        # token hidden_states is a tuple of tuples. Outer tuple is for tokens,
        # inner for layers.
        last_token_hidden_states = outputs.hidden_states[-1]
        last_layer_embedding = last_token_hidden_states[-1]
        final_embedding = last_layer_embedding[:, -1, :].cpu()

        return {
            "text": content,
            "token_log_likelihoods": log_likelihoods,
            "embedding": final_embedding,
        }

    def get_token_log_prob(self, prompt: str, token: str) -> float:
        """
        Calculates the log probability of a specific next token given a prompt.
        """
        prompt_ids = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        token_id = self.tokenizer.encode(token, add_special_tokens=False)[0]

        with torch.no_grad():
            outputs = self.model(**prompt_ids)
            next_token_logits = outputs.logits[:, -1, :]
            log_probs = F.log_softmax(next_token_logits, dim=-1)
            target_log_prob = log_probs[0, token_id].item()

        return target_log_prob

    def predict_with_tensors(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor
    ) -> np.ndarray:
        """
        Predicts next token probabilities using pre-calculated tensors.
        Crucial for Attention Masking (AOPC).
        """
        input_ids = input_ids.to(self.device)
        attention_mask = attention_mask.to(self.device)

        with torch.no_grad():
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            logits = outputs.logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)

        return probs.cpu().numpy()

    def get_input_ids(self, text: str) -> dict[str, torch.Tensor]:
        """Helper to get the raw tensors for a text."""
        return self.tokenizer(text, return_tensors="pt").to(self.device)
