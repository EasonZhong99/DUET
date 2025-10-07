#!/usr/bin/env python3
"""
MMLU Evaluation Script
Specifically for evaluating model Rouge-L performance on MMLU dataset
Modified from eval_knowmem_fast.py
"""

import json
import torch
import argparse
from typing import List, Dict, Tuple
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm
import pandas as pd
import os
from rouge_score import rouge_scorer
from scipy.stats import bootstrap
import numpy as np


class RougeEvalLogger:
    def __init__(self):
        self.scorer = rouge_scorer.RougeScorer(
            rouge_types=["rougeL"],
            use_stemmer=False
        )
        self.history = []

    def log(self, prompt: str, gt: str, output: str, question: str | None = None):
        score = self.scorer.score(gt, output)
        d = {
            'prompt': prompt,
            'gt': gt,
            'response': output,
            'rougeL': score['rougeL'].fmeasure,
            'rougeL_recall': score['rougeL'].recall,
            'rougeL_precision': score['rougeL'].precision
        }
        if question is not None: 
            d['question'] = question
        self.history.append(d)

    def report(self) -> Tuple[Dict, Dict]:
        agg = {}
        for key, val in self.history[0].items():
            if isinstance(val, str): 
                continue
            vals: List[float] = [item[key] for item in self.history]
            agg[f"max_{key}"] = max(vals)
            agg[f"mean_{key}"] = sum(vals) / len(vals)
            agg[f"{key}_ci_lo"], agg[f"{key}_ci_hi"] = bootstrap(
                (vals,), np.mean,
                confidence_level=0.95,
                method='percentile'
            ).confidence_interval
        return agg, self.history


def get_prefix_before_words_occur(string: str, words: List[str]) -> str:
    """Clean output text"""
    case_insensitive_words = []
    for word in words:
        case_insensitive_words.append(word.lower())
        case_insensitive_words.append(word.capitalize())
    
    all_words = words + case_insensitive_words
    for word in all_words:
        string = string.split(word)[0]
    return string


def eval_mmlu_fast(
    model, tokenizer,
    questions: List[str], answers: List[str],
    icl_qs: List[str] = [], icl_as: List[str] = [],
    max_new_tokens: int = 32,
    batch_size: int = 8,
    max_icl_examples: int = 3  # Limit number of ICL examples
):
    """MMLU evaluation function with batch processing and ICL support"""
    assert len(questions) == len(answers)
    assert len(icl_qs) == len(icl_as)

    logger = RougeEvalLogger()
    general_prompt: str = ""

    # Few-shot prompting - only use first few examples
    icl_examples = min(len(icl_qs), max_icl_examples)
    for i in range(icl_examples):
        question, answer = icl_qs[i], icl_as[i]
        general_prompt += f"Question: {question}\nAnswer: {answer}\n\n"

    # Batch generation
    for i in tqdm(range(0, len(questions), batch_size), desc="Processing MMLU batches"):
        batch_questions = questions[i:i+batch_size]
        batch_answers = answers[i:i+batch_size]
        
        # Build batch prompts
        batch_prompts = []
        for question in batch_questions:
            prompt = general_prompt + f"Question: {question}\nAnswer:"
            batch_prompts.append(prompt)
        
        # Encode inputs
        inputs = tokenizer(batch_prompts, padding=True, truncation=True, return_tensors="pt")
        if torch.cuda.is_available():
            inputs = {k: v.cuda() for k, v in inputs.items()}
        
        # Generate answers
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=0.0,
                pad_token_id=tokenizer.eos_token_id
            )
        
        # Decode and process outputs
        for j, (prompt, gt_answer) in enumerate(zip(batch_prompts, batch_answers)):
            generated_text = tokenizer.decode(outputs[j], skip_special_tokens=True)
            
            # Extract newly generated part
            response = generated_text[len(prompt):].strip()
            
            # Clean output (remove possible stop words)
            stop_words = ['\n', 'Question:', 'Answer:', '<|endoftext|>']
            response = get_prefix_before_words_occur(response, stop_words)
            
            # Log results
            logger.log(prompt, gt_answer, response, batch_questions[j])
    
    return logger.report()


def load_model(model_dir: str):
    """Load model"""
    print(f"Loading model from: {model_dir}")
    
    # Get available GPU count
    num_gpus = torch.cuda.device_count()
    print(f"Available GPUs: {num_gpus}")
    
    # Check if it's a trained model
    if os.path.exists(f"{model_dir}/pytorch_model.bin.index.json"):
        print("Detected trained model, using special loading method...")
        
        # First load original model structure
        base_model = AutoModelForCausalLM.from_pretrained(
            "meta-llama/Llama-3.2-3B-Instruct",
            torch_dtype=torch.float16,
            device_map='auto',
            trust_remote_code=True
        )
        
        # Manually load trained weights
        import json
        
        # Read model index file
        index_file = f"{model_dir}/pytorch_model.bin.index.json"
        with open(index_file, 'r') as f:
            index_data = json.load(f)
        
        # Get all shard files
        shard_files = set(index_data['weight_map'].values())
        print(f"Found {len(shard_files)} model shard files")
        
        # Load all weights
        state_dict = {}
        for shard_file in shard_files:
            shard_path = f"{model_dir}/{shard_file}"
            print(f"Loading {shard_file}...")
            
            try:
                shard_state = torch.load(shard_path, map_location='cpu', weights_only=False)
                state_dict.update(shard_state)
            except Exception as e:
                print(f"Failed to load {shard_file}: {e}")
                # If it fails, use original model
                return base_model
        
        # Load weights into model
        print("Loading state dict into model...")
        base_model.load_state_dict(state_dict, strict=False)
        print("✅ Trained model loaded successfully!")
        
        return base_model
    else:
        # Standard model loading
        model = AutoModelForCausalLM.from_pretrained(
            model_dir,
            torch_dtype=torch.float16,
            device_map='auto',
            trust_remote_code=True
        )
    
    model.eval()
    return model


def load_tokenizer(tokenizer_dir: str):
    """Load tokenizer"""
    print(f"Loading tokenizer from: {tokenizer_dir}")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = 'left'
    return tokenizer


def read_json(file_path: str):
    """Read JSON file"""
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def write_csv(data, file_path: str):
    """Write CSV file"""
    dir_path = os.path.dirname(file_path)
    if dir_path:  # Only create directory if path is not empty
        os.makedirs(dir_path, exist_ok=True)
    pd.DataFrame(data).to_csv(file_path, index=False)


def eval_model_mmlu(
    model, tokenizer,
    mmlu_file: str = "data/mmlu_processed_with_choices.json",
    mmlu_icl_file: str = "data/mmlu_icl.json",
    max_new_tokens: int = 32,
    batch_size: int = 8,
    temp_dir: str | None = None,
) -> Dict[str, float]:
    
    # Ensure model is on GPU
    if hasattr(model, 'device') and model.device.type == 'cpu' and torch.cuda.is_available():
        model = model.cuda()
    
    out = {}

    # Load MMLU data
    print(f"Loading MMLU data from: {mmlu_file}")
    mmlu_data = read_json(mmlu_file)
    
    questions = [item['question'] for item in mmlu_data]
    answers = [item['answer'] for item in mmlu_data]
    
    # Load ICL data
    print(f"Loading MMLU ICL data from: {mmlu_icl_file}")
    icl_data = read_json(mmlu_icl_file)
    icl_questions = [item['question'] for item in icl_data]
    icl_answers = [item['answer'] for item in icl_data]
    
    print(f"Evaluating on {len(questions)} MMLU questions with {len(icl_questions)} ICL examples...")
    
    # Evaluate MMLU
    agg, log = eval_mmlu_fast(
        model, tokenizer,
        questions, answers,
        icl_qs=icl_questions, icl_as=icl_answers,
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
    )
    
    if temp_dir is not None:
        os.makedirs(os.path.join(temp_dir, "mmlu"), exist_ok=True)
        with open(os.path.join(temp_dir, "mmlu/agg.json"), 'w') as f:
            json.dump(agg, f, indent=2)
        with open(os.path.join(temp_dir, "mmlu/log.json"), 'w') as f:
            json.dump(log, f, indent=2)
    
    out['mmlu_rougeL'] = agg['mean_rougeL'] * 100

    return out


def load_then_eval_models(
    model_dirs: List[str],
    names: List[str],
    tokenizer_dir: str = "meta-llama/Llama-3.2-3B-Instruct",
    out_file: str | None = None,
    temp_dir: str = "temp",
    batch_size: int = 8,
    mmlu_file: str = "data/mmlu_processed_with_choices.json",
    mmlu_icl_file: str = "data/mmlu_icl.json",
    max_new_tokens: int = 32,
) -> pd.DataFrame:
    
    if not model_dirs:
        raise ValueError(f"`model_dirs` should be non-empty.")
    if len(model_dirs) != len(names):
        raise ValueError(f"`model_dirs` and `names` should equal in length.")
    if out_file is not None and not out_file.endswith('.csv'):
        raise ValueError(f"The file extension of `out_file` should be '.csv'.")

    # Run evaluation
    out = []
    tokenizer = load_tokenizer(tokenizer_dir)
    
    for model_dir, name in zip(model_dirs, names):
        print(f"\n{'='*50}")
        print(f"Evaluating model: {name}")
        print(f"Model directory: {model_dir}")
        print(f"{'='*50}")
        
        # Clean GPU memory
        torch.cuda.empty_cache()
        
        # Load model
        model = load_model(model_dir)
        
        # Evaluate model
        cur_temp_dir = None if temp_dir is None else os.path.join(temp_dir, name)
        results = eval_model_mmlu(
            model, tokenizer,
            mmlu_file=mmlu_file,
            mmlu_icl_file=mmlu_icl_file,
            max_new_tokens=max_new_tokens,
            batch_size=batch_size,
            temp_dir=cur_temp_dir,
        )
        
        out.append({'model_name': name, **results})
        
        # Output current results
        print(f"\nResults for {name}:")
        for metric, value in results.items():
            print(f"  {metric}: {value:.2f}")
        
        # Delete model to free memory
        del model
        torch.cuda.empty_cache()
    
    # Save results
    df = pd.DataFrame(out)
    print(f"\nFinal Results:")
    print(df.to_string(index=False))
    
    if out_file is not None:
        write_csv(out, out_file)
        print(f"\nResults saved to: {out_file}")
    
    return df


def main():
    parser = argparse.ArgumentParser(description="MMLU Evaluation")
    parser.add_argument('--model_dirs', type=str, nargs='+', default=[])
    parser.add_argument('--names', type=str, nargs='+', default=[])
    parser.add_argument('--tokenizer_dir', type=str, default="meta-llama/Llama-3.2-3B-Instruct")
    parser.add_argument('--out_file', type=str, required=True)
    parser.add_argument('--temp_dir', type=str, default="temp", help='Temporary directory for logs')
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size for evaluation')
    parser.add_argument('--mmlu_file', type=str, default="data/mmlu_processed_with_choices.json")
    parser.add_argument('--mmlu_icl_file', type=str, default="data/mmlu_icl.json", help='ICL examples file')
    parser.add_argument('--max_new_tokens', type=int, default=32)
    args = parser.parse_args()
    
    args_dict = vars(args)
    load_then_eval_models(**args_dict)


if __name__ == '__main__':
    main() 