import json
import os
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
import traceback
warnings.filterwarnings('ignore')

# Evaluation libraries
import sacrebleu
from bert_score import score as bert_score
from openai import OpenAI

# DeepEval for LLM-as-judge
from deepeval import evaluate
from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCase, LLMTestCaseParams
import os

# Plot settings
plt.style.use('default')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 11

print("📚 Libraries loaded.")

# Set OPENAI_API_KEY in the environment before running.

client = OpenAI(
    api_key=os.environ["OPENAI_API_KEY"]
)

# Data paths
RESULTS_PATH = os.environ.get("RESULTS_PATH", "_results_discursivo/no_quant/")
GROUND_TRUTH_PATH = os.environ.get("GROUND_TRUTH_PATH", "data/drbodebench-discursivo.json")
GEVAL_MODEL = os.environ.get("GEVAL_MODEL", "gpt-4o")  # Judge used in the paper

def load_ground_truth(file_path):
    """Load the ground-truth file."""
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Index by question_key for fast lookup
    ground_truth = {}
    for item in data:
        try:
            ground_truth[f"{item['origem']}_{item['numero']}"] = {'resposta': item['resposta']}
        except:
            print(item)
    
    return ground_truth

def discover_models(results_path):
    models = []
    for filename in os.listdir(results_path):
        if filename.startswith('__') or filename.endswith('_eval.json'):
            continue
        model_path = os.path.join(results_path, filename)
        if not os.path.isfile(model_path):
            continue
        eval_path = model_path.replace('.json', '_eval.json')
        if os.path.exists(eval_path):
            continue
        models.append({
            'provider': 'no_quant',
            'model_name': filename.replace('.json', ''),
            'full_name': filename.replace('.json', ''),
            'file_path': model_path
        })
    return models

def load_model_results(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    new_data = []
    for item in data:
        question_key = f"{item['origem']}_{item['numero']}"
        new_data.append({
            'question_key': question_key,
            'questao': item['pergunta'],
            'model_answer': item['resposta_modelo'],
            'success': True
        })
    return new_data

def compute_bleu_score(prediction, reference):
    """Compute sentence BLEU between prediction and reference."""
    try:
        # BLEU score with sacrebleu
        bleu = sacrebleu.sentence_bleu(prediction, [reference])
        return bleu.score / 100.0  # Normalize to 0-1
    except:
        return 0.0

def compute_bert_score_batch(predictions, references, lang="pt"):
    """Compute BERTScore for a batch of predictions."""
    try:
        P, R, F1 = bert_score(predictions, references, lang=lang, rescale_with_baseline=True)
        return {
            'precision': P.tolist(),
            'recall': R.tolist(),
            'f1': F1.tolist()
        }
    except Exception as e:
        print(f"BERTScore error: {e}")
        return {
            'precision': [0.0] * len(predictions),
            'recall': [0.0] * len(predictions),
            'f1': [0.0] * len(predictions)
        }

def evaluate_with_geval(question, reference_answer, model_answer, model_name):
    """Score one answer with DeepEval G-Eval."""
    try:
        # G-Eval metric (criteria and steps as used in the paper)
        correctness_metric = GEval(
            name="Correctness",
            criteria="Determine se a resposta do modelo está factualmente correta em relação ao gabarito oficial. \
                Considere precisão factual, completude, relevância e consistência. \
                OBS: Não é sobre a avaliação em si, mas preste muita atenção no FORMATO da sua resposta, que deve ser um json, conforme as instruções contidas nesse prompt. Você estava fazendo isso errado em alguns casos.",
            evaluation_steps=[
                "Verifique se as informações na resposta do modelo contradizem os fatos no gabarito",
                "Avalie se a resposta aborda todos os pontos principais necessários",
                "Confirme se a resposta é relevante para a questão apresentada",
                "Penalize fortemente omissões de detalhes importantes ou informações incorretas",
                "Observação adicional: A justificativa da sua resposta deve ser em português"
            ],
            evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT, LLMTestCaseParams.EXPECTED_OUTPUT],
            model=GEVAL_MODEL,
            threshold=0.5,
            verbose_mode=False
        )
        
        # Test case
        test_case = LLMTestCase(
            input=question,
            actual_output=model_answer,
            expected_output=reference_answer
        )
        
        # Run the judge
        correctness_metric.measure(test_case)
        
        return {
            'score': correctness_metric.score,
            'reason': correctness_metric.reason,
            'success': correctness_metric.success
        }
        
    except Exception as e:
        print(f"G-Eval error: {e}")
        traceback.print_exc()
        return {
            'score': 0.0,
            'reason': f"Evaluation error: {str(e)}",
            'success': False
        }

def evaluate_model(model_info, ground_truth, use_llm_judge=True, sample_size=None):
    """Compute BLEU and BERTScore for one model."""
    print(f"\n🔍 Evaluating model: {model_info['full_name']}")
    
    # Load model outputs
    model_results = load_model_results(model_info['file_path'])
    
    # Keep successful outputs
    successful_results = model_results  # no filtering
    
    if sample_size:
        successful_results = successful_results[:sample_size]
    
    print(f"  📊 Questions: {len(successful_results)}")
    
    evaluation_data = []
    predictions = []
    references = []
    
    # Prepare batch evaluation data
    for result in tqdm(successful_results, desc="Preparing data"):
        question_key = result['question_key']
        
        if question_key in ground_truth:
            gt = ground_truth[question_key]
            model_answer = result['model_answer']
            reference_answer = gt['resposta']
            
            predictions.append(model_answer)
            references.append(reference_answer)
            
            # BLEU
            bleu = compute_bleu_score(model_answer, reference_answer)
            
            evaluation_data.append({
                'question_key': question_key,
                'questao': result['questao'],
                'model_answer': model_answer,
                'reference_answer': reference_answer,
                'bleu_score': bleu,
            })
    
    if not evaluation_data:
        print("  ❌ No valid data found for evaluation")
        return None
    
    # Batch BERTScore
    print("  🔄 Computing BERTScore...")
    bert_scores = compute_bert_score_batch(predictions, references)
    
    # Attach BERTScores
    for i, data in enumerate(evaluation_data):
        data['bert_precision'] = bert_scores['precision'][i]
        data['bert_recall'] = bert_scores['recall'][i]
        data['bert_f1'] = bert_scores['f1'][i]
    
    # Save per-model JSON
    eval_file_path = model_info['file_path'].replace('.json', '_eval.json')
    with open(eval_file_path, 'w', encoding='utf-8') as f:
        json.dump(evaluation_data, f, ensure_ascii=False, indent=2)
    
    print(f"  💾 Metrics saved to: {eval_file_path}")
    
    # Convert to DataFrame
    df = pd.DataFrame(evaluation_data)
    df['model_name'] = model_info['full_name']
    
    return df

# Load data
print("📂 Loading data...")
ground_truth = load_ground_truth(GROUND_TRUTH_PATH)
available_models = discover_models(RESULTS_PATH)

print(f"✅ Ground truth loaded: {len(ground_truth)} questions")
print(f"✅ Models found: {len(available_models)}")
print("\nAvailable models:")
for model in available_models:
    print(f"  - {model['full_name']}")

USE_LLM_JUDGE = True
SAMPLE_SIZE = None     # set a number (e.g. 100) for a quick test

all_evaluations = []

for model_info in available_models:
    try:
        model_eval = evaluate_model(
            model_info, 
            ground_truth, 
            use_llm_judge=USE_LLM_JUDGE,
            sample_size=SAMPLE_SIZE
        )
        
        if model_eval is not None:
            all_evaluations.append(model_eval)
            print(f"  ✅ {model_info['full_name']} evaluated.")
        
    except Exception as e:
        print(f"  ❌ Error evaluating {model_info['full_name']}: {e}")

# Combine all results
if all_evaluations:
    final_results = pd.concat(all_evaluations, ignore_index=True)
    print(f"\n🎉 Done: {len(final_results)} evaluations.")
else:
    print("\n❌ No evaluation completed.")

# 🧠 G-EVAL (DEEPEVAL)
# LLM-as-judge scoring with DeepEval G-Eval.
# USE_GEVAL and GEVAL_SAMPLE_SIZE control this step.

USE_GEVAL = True
GEVAL_SAMPLE_SIZE = 5000  # max questions per model (covers the full benchmark)
GEVAL_MODEL = os.environ.get("GEVAL_MODEL", "gpt-4o")  # Judge used in the paper

if USE_GEVAL and 'final_results' in locals() and len(final_results) > 0:
    print("🧠 RUNNING G-EVAL")
    print("=" * 50)
    
    # Prepare G-Eval inputs
    geval_results = []
    
    # Load the original questions for full context
    print("📂 Loading original questions...")
    with open(GROUND_TRUTH_PATH, 'r', encoding='utf-8') as f:
        all_questions = json.load(f)
    
    question_text_map = {}
    for q in all_questions:
        question_text_map[f"{q['origem']}_{q['numero']}"] = {
            'questao': q['enunciado']
        }
    
    # Process each model
    for model_name in final_results['model_name'].unique():
        print(f"\n🔍 Scoring {model_name} with G-Eval...")
        
        model_data = final_results[final_results['model_name'] == model_name]
        
        # Locate the per-model eval file
        model_file_path = None
        for model_info in available_models:
            if model_info['full_name'] == model_name:
                model_file_path = model_info['file_path'].replace('.json', '_eval.json')
                break
        
        if not model_file_path:
            print(f"  ⚠️ Could not find the eval file for {model_name}")
            continue
        
        # Load existing evaluations, if any
        existing_evals = {}
        if os.path.exists(model_file_path):
            with open(model_file_path, 'r', encoding='utf-8') as f:
                existing_data = json.load(f)
                for item in existing_data:
                    existing_evals[item['question_key']] = item
        
        # Optionally cap the number of questions
        if len(model_data) > GEVAL_SAMPLE_SIZE:
            model_sample = model_data.sample(n=GEVAL_SAMPLE_SIZE, random_state=42)
            print(f"  📊 Sampling {GEVAL_SAMPLE_SIZE} of {len(model_data)} questions")
        else:
            model_sample = model_data
            print(f"  📊 Scoring all {len(model_sample)} questions")
        
        # Score each question
        for idx, row in tqdm(model_sample.iterrows(), total=len(model_sample), desc=f"GEval {model_name.split('/')[-1]}"):
            question_key = row['question_key']
            
            # Build the full question context
            if question_key in question_text_map:
                q_info = question_text_map[question_key]
                full_question = f"Questão: {q_info['questao']}"
            else:
                full_question = f"Questão: {question_key}"
            
            # Score with G-Eval
            geval_result = evaluate_with_geval(
                question=full_question,
                reference_answer=row['reference_answer'],
                model_answer=row['model_answer'],
                model_name=model_name
            )
            
            # Update existing records with G-Eval
            if question_key in existing_evals:
                existing_evals[question_key]['geval_score'] = geval_result['score']
                existing_evals[question_key]['geval_reason'] = geval_result['reason']
                existing_evals[question_key]['geval_success'] = geval_result['success']
            
            # Store result
            geval_results.append({
                'question_key': question_key,
                'model_name': model_name,
                'geval_score': geval_result['score'],
                'geval_reason': geval_result['reason'],
                'geval_success': geval_result['success'],
            })
        
        # Save the updated file
        updated_data = list(existing_evals.values())
        with open(model_file_path, 'w', encoding='utf-8') as f:
            json.dump(updated_data, f, ensure_ascii=False, indent=2)
        
        print(f"  💾 G-Eval scores added to: {model_file_path}")
    
    # Convert to DataFrame
    if geval_results:
        geval_df = pd.DataFrame(geval_results)
        
        # G-Eval statistics
        print("\n📊 G-EVAL STATISTICS")
        print("=" * 40)
        
        geval_stats = geval_df.groupby('model_name')['geval_score'].agg(['count', 'mean', 'std', 'min', 'max']).round(4)
        print("G-Eval scores per model:")
        print(geval_stats.sort_values('mean', ascending=False))
        
        # Merge with BLEU/BERTScore results
        print("\n🔄 Merging G-Eval results...")
        final_results = final_results.merge(
            geval_df[['question_key', 'model_name', 'geval_score', 'geval_reason', 'geval_success']], 
            on=['question_key', 'model_name'], 
            how='left'
        )
        
        print(f"✅ {len(geval_results)} G-Eval scores computed.")
        
    else:
        print("❌ No G-Eval result was produced")
        
elif USE_GEVAL:
    print("⚠️ G-Eval enabled but final_results is not available.")
else:
    print("ℹ️ G-Eval disabled. Set USE_GEVAL=True to run it.")
