# ============================================================
# UNIFIED PIPELINE – OPEN-ENDED (DISCURSIVE) EXAMS
# ============================================================

import gc
import os
import json
import torch
import argparse
from tqdm import tqdm
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig
)
from peft import PeftModel, PeftConfig

# ============================================================
# CLI ARGUMENTS
# ============================================================

parser = argparse.ArgumentParser()
parser.add_argument(
    "--no_quant",
    action="store_true",
    help="Disable BitsAndBytes quantization (both modes run in bfloat16)"
)
parser.add_argument("--dataset", default="data/drbodebench-discursivo.json",
                    help="DrBodeBench-Disc JSON (https://huggingface.co/datasets/recogna-nlp/drbodebench-disc)")
parser.add_argument("--models_dir", default="models",
                    help="Local folder with LoRA adapters")
parser.add_argument("--models", nargs="*", default=None,
                    help="Subset of model keys from MODELS to run (default: all)")
args = parser.parse_args()

USE_QUANT = not args.no_quant

# ============================================================
# GENERAL SETTINGS
# ============================================================

DATASET_DISCURSIVA = args.dataset
FINETUNED_BASE     = args.models_dir

OUTPUT_DIR = os.path.join(
    "_results_discursivo",
    "quant" if USE_QUANT else "no_quant"
)
os.makedirs(OUTPUT_DIR, exist_ok=True)

MAX_NEW_TOKENS = 1000
DO_SAMPLE      = False
HF_TOKEN       = os.environ.get("HF_TOKEN")

# ============================================================
# QUANTIZATION
# ============================================================

bnb_config = BitsAndBytesConfig(
    load_in_8bit=True,
    bnb_8bit_quant_type="nf4",
    bnb_8bit_compute_dtype=torch.bfloat16,
    bnb_8bit_use_double_quant=False
)

def get_quant_kwargs():
    """Both modes use bfloat16; quantized mode also adds quantization_config."""
    #base = {"dtype": torch.bfloat16}
    base = {"torch_dtype": torch.bfloat16}
    if USE_QUANT:
        base["quantization_config"] = bnb_config
    return base

def clear_gpu():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        gc.collect()

# ============================================================
# DATASET
# ============================================================

def load_dataset(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    print(f"📘 Dataset loaded: {path} ({len(data)} items)")
    return data

# ============================================================
# FORMATTER
# ============================================================

def format_discursive_question(q):
    return (
        f"Questão:\n{q['enunciado']}\n\n"
        "Responda de forma discursiva e completa.\n\nResposta:"
    )

# ============================================================
# BASE RUNNER
# ============================================================

class BaseRunner:
    def generate(self, prompt: str) -> str:
        raise NotImplementedError

# ============================================================
# MODELS – BASELINES AND DRBODE
# ============================================================

class DrBodeBase(BaseRunner):
    def __init__(self, model_dir):
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_dir, trust_remote_code=True, token=HF_TOKEN
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_dir, device_map="auto", trust_remote_code=True, token=HF_TOKEN,
            **get_quant_kwargs()
        ).eval()

    def generate(self, question):
        messages = [{"role": "user", "content": question}]
        inputs = self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
        ).to(self.model.device)
        #output = self.model.generate(inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=DO_SAMPLE)
        output = self.model.generate( inputs, attention_mask=torch.ones_like(inputs), max_new_tokens=MAX_NEW_TOKENS, do_sample=DO_SAMPLE )
        output = output[:, inputs.shape[-1]:]
        return self.tokenizer.decode(output[0], skip_special_tokens=True)


class InternLM3(BaseRunner):
    def __init__(self):
        model_dir = "internlm/internlm3-8b-instruct"
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_dir, device_map="auto", trust_remote_code=True, **get_quant_kwargs()
        ).eval()

    def generate(self, question):
        messages = [{"role": "user", "content": question}]
        inputs = self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
        ).to(self.model.device)
        #output = self.model.generate(inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=DO_SAMPLE)
        output = self.model.generate(inputs, attention_mask=torch.ones_like(inputs), max_new_tokens=MAX_NEW_TOKENS, do_sample=DO_SAMPLE )
        output = output[:, inputs.shape[-1]:]
        return self.tokenizer.decode(output[0], skip_special_tokens=True)


class Qwen25(BaseRunner):
    def __init__(self):
        model_name = "Qwen/Qwen2.5-7B-Instruct"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, device_map="auto", **get_quant_kwargs()
        ).eval()

    def generate(self, question):
        messages = [{"role": "user", "content": question}]
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        model_inputs = self.tokenizer([text], return_tensors="pt").to(self.model.device)
        generated_ids = self.model.generate(**model_inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=DO_SAMPLE)
        output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist()
        return self.tokenizer.decode(output_ids, skip_special_tokens=True).strip()


class DrBode7B(BaseRunner):
    def __init__(self, adapter_name):
        base_model = "recogna-nlp/internlm-chatbode-7b"
        self.tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
        base = AutoModelForCausalLM.from_pretrained(base_model, device_map="auto", trust_remote_code=True)
        self.model = PeftModel.from_pretrained(base, adapter_name).eval()

    def generate(self, question):
        messages = [{"role": "user", "content": question}]
        response, _ = self.model.chat(self.tokenizer, messages, do_sample=DO_SAMPLE, history=[])
        return response


class InternLMChatBode(BaseRunner):
    def __init__(self):
        model_name = "recogna-nlp/internlm-chatbode-7b"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, device_map="auto", trust_remote_code=True, **get_quant_kwargs()
        ).eval()

    def generate(self, question):
        response, _ = self.model.chat(self.tokenizer, question, do_sample=DO_SAMPLE, history=[])
        return response


class DrBodeReasoning(BaseRunner):
    def __init__(self):
        adapter_name = "recogna-nlp/bode-reasoning-8B"
        config = PeftConfig.from_pretrained(adapter_name)
        base_model = AutoModelForCausalLM.from_pretrained(
            config.base_model_name_or_path, trust_remote_code=True, device_map="auto", **get_quant_kwargs()
        )
        self.tokenizer = AutoTokenizer.from_pretrained(config.base_model_name_or_path, trust_remote_code=True)
        self.model = PeftModel.from_pretrained(base_model, adapter_name).eval()

    def generate(self, question: str) -> str:
        messages = [{"role": "user", "content": question}]
        chat = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        model_inputs = self.tokenizer([chat], return_tensors="pt").to(self.model.device)
        generated_ids = self.model.generate(**model_inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=DO_SAMPLE)
        output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist()
        return self.tokenizer.decode(output_ids, skip_special_tokens=True).strip()


class Qwen3(BaseRunner):
    """Qwen3-4B without adapter (original pipeline)."""
    def __init__(self):
        model_name = "Qwen/Qwen3-4B"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, device_map="auto", **get_quant_kwargs()
        ).eval()

    def generate(self, question: str) -> str:
        messages = [{"role": "user", "content": question}]
        chat = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        model_inputs = self.tokenizer([chat], return_tensors="pt").to(self.model.device)
        generated_ids = self.model.generate(**model_inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=DO_SAMPLE)
        output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist()
        return self.tokenizer.decode(output_ids, skip_special_tokens=True).strip()


class Qwen35(BaseRunner):
    def __init__(self):
        model_name = "Qwen/Qwen3.5-4B"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, device_map="auto", trust_remote_code=True, **get_quant_kwargs()
        ).eval()

    def generate(self, question: str) -> str:
        messages = [{"role": "user", "content": question}]
        chat = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=True
        )
        model_inputs = self.tokenizer([chat], return_tensors="pt").to(self.model.device)
        generated_ids = self.model.generate(**model_inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=DO_SAMPLE)
        output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist()
        return self.tokenizer.decode(output_ids, skip_special_tokens=True).strip()

# ============================================================
# MODELS – QWEN3 BASE AND LORA ADAPTERS
# ============================================================

class Qwen3Base(BaseRunner):
    """Qwen3 base model without adapter (1.7B, 4B or 8B)."""
    def __init__(self, model_name: str):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, device_map="auto", **get_quant_kwargs()
        ).eval()

    def generate(self, question: str) -> str:
        messages = [{"role": "user", "content": question}]
        chat = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        model_inputs = self.tokenizer([chat], return_tensors="pt").to(self.model.device)
        generated_ids = self.model.generate(**model_inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=DO_SAMPLE)
        output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist()
        return self.tokenizer.decode(output_ids, skip_special_tokens=True).strip()


class Qwen3LoRA(BaseRunner):
    """LoRA adapter on top of a Qwen3 base model."""
    def __init__(self, base_model_name: str, adapter_path: str):
        self.tokenizer = AutoTokenizer.from_pretrained(base_model_name)
        base = AutoModelForCausalLM.from_pretrained(
            base_model_name, device_map="auto", **get_quant_kwargs()
        )
        self.model = PeftModel.from_pretrained(base, adapter_path).eval()

    def generate(self, question: str) -> str:
        messages = [{"role": "user", "content": question}]
        chat = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        model_inputs = self.tokenizer([chat], return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            generated_ids = self.model.generate(**model_inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=DO_SAMPLE)
        output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist()
        return self.tokenizer.decode(output_ids, skip_special_tokens=True).strip()

# ============================================================
# MODEL REGISTRY
# Values are lambdas: each model is only instantiated when the loop
# reaches it, so models are not all loaded into memory at once.
# ============================================================

MODELS = {
    # ── baselines and DrBode ──────────────────────────────────────────
    "doutor_bode_v2_2":       lambda: DrBodeBase("recogna-nlp/doutor-bode-v2-2"),
    "doutor_bode_v2":         lambda: DrBodeBase("recogna-nlp/doutor-bode-v2"),
    "internlm3_8b":           lambda: InternLM3(),
    "doutor_bode_7b_360k":    lambda: DrBode7B("recogna-nlp/doutor-bode-7b-360k"),
    "doutor_bode_7b_240k":    lambda: DrBode7B("recogna-nlp/doutor-bode-7b-240k"),
    "qwen2_5_7b":             lambda: Qwen25(),
    "internlm_chatbode_7b":   lambda: InternLMChatBode(),
    "qwen3_4b":               lambda: Qwen3(),
    "qwen35_4b":              lambda: Qwen35(),

    # ── Qwen3 base models ────────────────────────────────────
    "qwen3_1b7_base": lambda: Qwen3Base("Qwen/Qwen3-1.7B"),
    "qwen3_4b_base":  lambda: Qwen3Base("Qwen/Qwen3-4B"),
    "qwen3_8b_base":  lambda: Qwen3Base("Qwen/Qwen3-8B"),

    "drbode_reasoning":       lambda: DrBodeReasoning(),

}

# ============================================================
# EVALUATION
# ============================================================

def evaluate_discursive(model_name, runner, dataset):
    results = []

    for q in tqdm(dataset, desc=f"{model_name}"):
        prompt = format_discursive_question(q)
        resp = runner.generate(prompt)

        results.append({
            "origem":           q.get("origem"),
            "prova":            q.get("prova"),
            "numero":           q.get("numero"),
            "pergunta":         q.get("enunciado"),
            "resposta_modelo":  resp,
            "resposta_correta": q.get("resposta")
        })

    out_path = os.path.join(OUTPUT_DIR, f"discursiva_{model_name}_full.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"💾 Saved: {out_path}")

# ============================================================
# MAIN
# ============================================================

def main():
    quant_label = "8-bit BitsAndBytes (bf16 compute)" if USE_QUANT else "no quantization (pure bf16)"
    print(f"⚙️  Mode: {quant_label}")
    print(f"📁 Output: {OUTPUT_DIR}/")
    clear_gpu()
    dataset = load_dataset(DATASET_DISCURSIVA)

    selected = {k: v for k, v in MODELS.items() if not args.models or k in args.models}
    for model_name, factory in selected.items():
        print(f"\n🚀 Loading {model_name}...")
        try:
            runner = factory()
        except Exception as e:
            print(f"❌ Error loading {model_name}: {e}")
            clear_gpu()
            continue
        print(f"▶️  {model_name} | open-ended exam")
        try:
            evaluate_discursive(model_name, runner, dataset)
        except Exception as e:
            print(f"❌ Error evaluating {model_name}: {e}")
        finally:
            del runner
            clear_gpu()

if __name__ == "__main__":
    main()