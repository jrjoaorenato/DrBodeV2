import argparse
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, set_seed
from datasets import load_dataset
from tqdm import tqdm
import pandas as pd
from peft import PeftModel 

import warnings
warnings.filterwarnings("ignore")

# ====================== MODEL ======================

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=False,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="recogna-nlp/doutor-bode-v2", help="base model or merged model")
parser.add_argument("--adapter", default=None, help="optional LoRA adapter applied on top of --model")
parser.add_argument("--output", default="resultados_healthqa.csv")
args = parser.parse_args()

SEEDS = [42, 43, 44]  # one evaluation run per seed

model_dir = args.model
finetuned_model = args.adapter
tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(model_dir, device_map="cuda", trust_remote_code=True, torch_dtype=torch.bfloat16)
# model = AutoModelForCausalLM.from_pretrained(model_dir, device_map="cuda", trust_remote_code=True, torch_dtype=torch.bfloat16, quantization_config=bnb_config)
if finetuned_model:
    model = PeftModel.from_pretrained(model, finetuned_model)

model = model.eval()

def model_function(prompt: str) -> str:
    """Run model inference on a single prompt."""
    messages = [
        { "role": "user", "content": prompt }
    ]

    # Tokenization and generation
    tokenized_chat = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False
    )

    model_inputs = tokenizer([tokenized_chat], return_tensors="pt").to(model.device)

    generated_ids = model.generate(**model_inputs, max_new_tokens=512, do_sample=True, temperature=0.1, top_p=0.9)

    output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist()

    response = tokenizer.decode(output_ids, skip_special_tokens=True).strip("\n")
    return response.strip()

def format_healthqa_question(example):
    prompt = "Você é um especialista médico. Responda APENAS com a letra da alternativa correta (A, B, C, D ou E). Não escreva mais nada.\n\n"
    prompt += f"Questão:\n{example['question'].strip()}\n\n"

    # Options are stored as separate fields
    for letter in ['A', 'B', 'C', 'D', 'E']:
        if letter in example and example[letter]:
            prompt += f"{letter}) {example[letter].strip()}\n"

    prompt += "\nResposta (apenas a letra):"
    return prompt.strip()

def process_model_response(response):
    response = response.strip().upper()
    for c in response:
        if c in ['A', 'B', 'C', 'D', 'E']:
            return c
    return ""

def evaluate_model(dataset, model_function, max_questions=None):
    results = []
    correct = 0
    total = 0
    questions = dataset.select(range(max_questions)) if max_questions else dataset

    for question in tqdm(questions, desc="Evaluating questions"):
        try:
            prompt = format_healthqa_question(question)
            response = model_function(prompt)
            letter = process_model_response(response)
            is_correct = (letter == question['answer'].strip().upper())

            correct += int(is_correct)
            total += 1

            results.append({
                'source': question['source'],
                'reference_answer': question['answer'],
                'predicted_answer': letter,
                'raw_response': response[:100],
                'correct': is_correct,
                'question': question['question'][:50] + "..."
            })
        except Exception as e:
            print(f"Error processing question: {e}")

    acc = correct / total if total > 0 else 0
    print(f"\n>> Final accuracy: {acc:.2%}")
    return pd.DataFrame(results), acc

# Run
dataset = load_dataset("Larxel/healthqa-br", split="train")
dataset = dataset.filter(lambda x: x["source"] != "Revalida")
runs = []
for run, seed in enumerate(SEEDS, start=1):
    set_seed(seed)
    df_results, accuracy = evaluate_model(dataset, model_function, max_questions=None)  # None = all questions
    df_results.insert(0, 'item', range(len(df_results)))
    df_results.insert(0, 'seed', seed)
    df_results.insert(0, 'run', run)
    runs.append(df_results)
pd.concat(runs).to_csv(args.output, index=False)