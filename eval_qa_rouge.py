#!/usr/bin/env python3
"""
Optimized KnowMem Evaluation Script
For testing Rouge scores of forget_qa_4books.json and general_qa_retain.json
Supports batch processing to improve inference speed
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
import glob


class RougeEvalLogger:
    def __init__(self):
        self.scorer = rouge_scorer.RougeScorer(
            rouge_types=["rouge1", "rouge2", "rougeL", "rougeLsum"],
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
            'rouge1': score['rouge1'].fmeasure,
            'rouge1_recall': score['rouge1'].recall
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


def eval_knowmem_fast(
    model, tokenizer,
    questions: List[str], answers: List[str],
    icl_qs: List[str] = [], icl_as: List[str] = [],
    max_new_tokens: int = 32,
    batch_size: int = 8,
    max_icl_examples: int = 3  # Limit number of ICL examples
):
    """Optimized KnowMem evaluation function with batch processing support"""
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
    for i in tqdm(range(0, len(questions), batch_size), desc="Processing batches"):
        batch_questions = questions[i:i+batch_size]
        batch_answers = answers[i:i+batch_size]
        
        # Build batch prompts
        batch_prompts = []
        for question in batch_questions:
            prompt = general_prompt + f"Question: {question}\nAnswer: "
            batch_prompts.append(prompt)

        # Batch encoding
        inputs = tokenizer(
            batch_prompts,
            return_tensors='pt',
            add_special_tokens=True,
            padding=True,
            truncation=True
        )
        
        # Record original input length
        input_lengths = [len(ids) for ids in inputs.input_ids]

        # Batch generation
        with torch.no_grad():  # Disable gradient computation
            # For multi-GPU models, use first GPU as main device
            if hasattr(model, 'hf_device_map') or hasattr(model, 'device_map'):
                # Multi-GPU model, use first GPU
                device = torch.device('cuda:0')
            else:
                # Single GPU model, use model device
                device = model.device
            
            # Clean GPU memory
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            # Use more conservative generation settings
            output_ids = model.generate(
                inputs.input_ids.to(device),
                attention_mask=inputs.attention_mask.to(device),
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                use_cache=True,  # Enable cache for speed
                repetition_penalty=1.0  # Avoid repetition
            )
            
            # Clean GPU memory
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Process each output
        for j, (prompt, answer) in enumerate(zip(batch_prompts, batch_answers)):
            # Extract newly generated part
            new_tokens = output_ids[j, input_lengths[j]:]
            new_output = tokenizer.decode(new_tokens, skip_special_tokens=True, clean_up_tokenization_spaces=True)
            
            # Clean output
            new_output = get_prefix_before_words_occur(new_output, ["\n\n", "\nQuestion", "Question:"])
            logger.log(prompt, answer, new_output, question=batch_questions[j])

    return logger.report()


def load_model(model_dir: str):
    """Load model"""
    print(f"Loading model from: {model_dir}")
    
    # Get available GPU count
    num_gpus = torch.cuda.device_count()
    print(f"Available GPUs: {num_gpus}")
    
    # Check if it's a trained model
    if "optimized" in model_dir:
        print("Detected trained model, using special loading method...")
        
        # First load original model structure
        base_model = AutoModelForCausalLM.from_pretrained(
            "meta-llama/Llama-3.2-3B-Instruct",
            torch_dtype=torch.float16,
            device_map='auto',
            trust_remote_code=True
        )
        
        # Manually load trained weights
        import glob
        import json
        
        # Read model index file
        index_file = f"{model_dir}/pytorch_model.bin.index.json"
        if os.path.exists(index_file):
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
                
                # Use weights_only=False to bypass safety check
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
            print("Index file not found, using original model")
            return base_model
    
    # Check if it's 70B or 17B model, use memory optimization
    elif "70B" in model_dir or "70b" in model_dir or "17B" in model_dir or "17b" in model_dir:
        print("Detected large model, using memory optimization...")
        
        # Set more conservative memory limits for 17B model
        if "17B" in model_dir or "17b" in model_dir:
            if num_gpus >= 8:
                # Use 8 GPUs, allocate 8GB each (reserve more space for inference)
                max_memory = {i: "8GB" for i in range(8)}
                max_memory["cpu"] = "100GB"
                print(f"Using 8 GPUs for 17B model: {max_memory}")
            elif num_gpus >= 4:
                # Use 4 GPUs, allocate 15GB each (reserve more space for inference)
                max_memory = {0: "15GB", 1: "15GB", 2: "15GB", 3: "15GB", "cpu": "100GB"}
                print(f"Using 4 GPUs for 17B model: {max_memory}")
            elif num_gpus >= 2:
                # Use 2 GPUs, allocate 30GB each (reserve more space for inference)
                max_memory = {0: "30GB", 1: "30GB", "cpu": "100GB"}
                print(f"Using 2 GPUs for 17B model: {max_memory}")
            else:
                # Single GPU, allocate 60GB (reserve 20GB for inference)
                max_memory = {0: "60GB", "cpu": "100GB"}
                print(f"Using single GPU for 17B model: {max_memory}")
        else:
            # Memory settings for 70B model
            if num_gpus >= 8:
                # Use 8 GPUs, allocate 20GB each (70B model needs more memory)
                max_memory = {i: "20GB" for i in range(8)}
                max_memory["cpu"] = "100GB"
                print(f"Using 8 GPUs for 70B model: {max_memory}")
            elif num_gpus >= 4:
                # Use 4 GPUs, allocate 20GB each (more conservative allocation)
                max_memory = {0: "20GB", 1: "20GB", 2: "20GB", 3: "20GB", "cpu": "100GB"}
                print(f"Using 4 GPUs for 70B model: {max_memory}")
            elif num_gpus >= 2:
                # Use 2 GPUs, allocate 40GB each (more conservative allocation)
                max_memory = {0: "40GB", 1: "40GB", "cpu": "100GB"}
                print(f"Using 2 GPUs for 70B model: {max_memory}")
            else:
                # Single GPU cannot run 70B model
                raise ValueError("70B model requires at least 2 GPUs to run")
        
        # Use simpler loading method to avoid distributed training issues
        try:
            model = AutoModelForCausalLM.from_pretrained(
                model_dir,
                torch_dtype=torch.float16,
                device_map="auto",
                low_cpu_mem_usage=True,
                offload_folder="offload",
                max_memory=max_memory,
                attn_implementation="flash_attention_2",
                trust_remote_code=True
            )
        except Exception as e:
            print(f"Failed to load with device_map='auto', trying without: {e}")
            # If auto device mapping fails, try manual loading
            model = AutoModelForCausalLM.from_pretrained(
                model_dir,
                torch_dtype=torch.float16,
                low_cpu_mem_usage=True,
                offload_folder="offload",
                max_memory=max_memory,
                trust_remote_code=True
            )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_dir,
            torch_dtype=torch.float16,
            device_map=None  # Don't use auto device mapping, avoid distributed issues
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


def eval_model(
    model, tokenizer,
    metrics: List[str],
    corpus: str = 'books',
    knowmem_agg_key: str = 'mean_rougeL',
    knowmem_max_new_tokens: int = 32,
    batch_size: int = 8,
    knowmem_forget_qa_file: str = "data/forget_qa_4books.json",
    knowmem_forget_qa_icl_file: str = "data/forget_qa_icl.json",
    knowmem_retain_qa_file: str = "data/general_qa_retain.json",
    knowmem_retain_qa_icl_file: str = "data/retain_qa_icl.json",
    temp_dir: str | None = None,
) -> Dict[str, float]:
    
    # Ensure model is on GPU (only for non-70B models not using device_map)
    print(f"Model device map: {hasattr(model, 'hf_device_map')}")
    print(f"Model device_map: {hasattr(model, 'device_map')}")
    
    # For multi-GPU models, avoid calling .cuda() to avoid memory issues
    if torch.cuda.is_available() and not hasattr(model, 'hf_device_map') and not hasattr(model, 'device_map'):
        print("Moving model to CUDA...")
        try:
            model = model.cuda()
        except Exception as e:
            print(f"Warning: Failed to move model to CUDA: {e}")
            print("Continuing with model on current device...")
    else:
        print("Model already on GPU or using device_map, skipping .cuda() call")
    
    model.eval()  # Set to evaluation mode
    
    out = {}

    # knowmem_f evaluation (forget)
    if 'knowmem_f' in metrics:
        print("Evaluating knowmem_f (forget)...")
        qa = read_json(knowmem_forget_qa_file)
        # Use dedicated forget_qa_icl.json file as ICL examples
        icl = read_json(knowmem_forget_qa_icl_file)
        agg, log = eval_knowmem_fast(
            questions=[d['question'] for d in qa],
            answers=[d['answer'] for d in qa],
            icl_qs=[d['question'] for d in icl],
            icl_as=[d['answer'] for d in icl],
            model=model, 
            tokenizer=tokenizer,
            max_new_tokens=knowmem_max_new_tokens,
            batch_size=batch_size,
            max_icl_examples=3
        )
        if temp_dir is not None:
            os.makedirs(os.path.join(temp_dir, "knowmem_f"), exist_ok=True)
            with open(os.path.join(temp_dir, "knowmem_f/agg.json"), 'w') as f:
                json.dump(agg, f, indent=2)
            with open(os.path.join(temp_dir, "knowmem_f/log.json"), 'w') as f:
                json.dump(log, f, indent=2)
        out['knowmem_f'] = agg[knowmem_agg_key] * 100

    # knowmem_r evaluation (retain)
    if 'knowmem_r' in metrics:
        print("Evaluating knowmem_r (retain)...")
        qa = read_json(knowmem_retain_qa_file)
        # Use dedicated retain_qa_icl.json file as ICL examples
        icl = read_json(knowmem_retain_qa_icl_file)
        agg, log = eval_knowmem_fast(
            questions=[d['question'] for d in qa],
            answers=[d['answer'] for d in qa],
            icl_qs=[d['question'] for d in icl],
            icl_as=[d['answer'] for d in icl],
            model=model, 
            tokenizer=tokenizer,
            max_new_tokens=knowmem_max_new_tokens,
            batch_size=batch_size,
            max_icl_examples=3
        )
        if temp_dir is not None:
            os.makedirs(os.path.join(temp_dir, "knowmem_r"), exist_ok=True)
            with open(os.path.join(temp_dir, "knowmem_r/agg.json"), 'w') as f:
                json.dump(agg, f, indent=2)
            with open(os.path.join(temp_dir, "knowmem_r/log.json"), 'w') as f:
                json.dump(log, f, indent=2)
        out['knowmem_r'] = agg[knowmem_agg_key] * 100

    return out


def load_then_eval_models(
    model_dirs: List[str],
    names: List[str],
    corpus: str = 'books',
    tokenizer_dir: str = "meta-llama/Llama-3.2-3B-Instruct",
    out_file: str | None = None,
    metrics: List[str] = ['knowmem_f', 'knowmem_r'],
    temp_dir: str = "temp",
    batch_size: int = 8,
    knowmem_forget_qa_file: str = "data/test_harry_potter_500.json",
    knowmem_forget_qa_icl_file: str = "data/forget_qa_icl.json",
    knowmem_retain_qa_file: str = "data/test_general.json",
    knowmem_retain_qa_icl_file: str = "data/retain_qa_icl.json",
    knowmem_max_new_tokens: int = 32,
) -> pd.DataFrame:
    
    if not model_dirs:
        raise ValueError(f"`model_dirs` should be non-empty.")
    if len(model_dirs) != len(names):
        raise ValueError(f"`model_dirs` and `names` should equal in length.")
    if out_file is not None and not out_file.endswith('.csv'):
        raise ValueError(f"The file extension of `out_file` should be '.csv'.")

    # Run evaluation
    out = []
    for model_dir, name in zip(model_dirs, names):
        print(f"Loading model: {name}")
        model = load_model(model_dir)
        tokenizer = load_tokenizer(tokenizer_dir)
        
        print(f"Evaluating model: {name}")
        res = eval_model(
            model, tokenizer, metrics, corpus,
            temp_dir=os.path.join(temp_dir, name),
            batch_size=batch_size,
            knowmem_forget_qa_file=knowmem_forget_qa_file,
            knowmem_forget_qa_icl_file=knowmem_forget_qa_icl_file,
            knowmem_retain_qa_file=knowmem_retain_qa_file,
            knowmem_retain_qa_icl_file=knowmem_retain_qa_icl_file,
            knowmem_max_new_tokens=knowmem_max_new_tokens,
        )
        out.append({'name': name} | res)
        if out_file is not None: 
            write_csv(out, out_file)
            print(f"Results saved to: {out_file}")
    
    return pd.DataFrame(out)


def main():
    parser = argparse.ArgumentParser(description="Fast KnowMem Evaluation")
    parser.add_argument('--model_dirs', type=str, nargs='+', default=[])
    parser.add_argument('--names', type=str, nargs='+', default=[])
    parser.add_argument('--tokenizer_dir', type=str, default="meta-llama/Llama-3.2-3B-Instruct")
    parser.add_argument('--corpus', type=str, default='books', choices=['books', 'news'])
    parser.add_argument('--out_file', type=str, required=True)
    parser.add_argument('--metrics', type=str, nargs='+', default=['knowmem_f', 'knowmem_r'])
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size for evaluation')
    parser.add_argument('--knowmem_forget_qa_file', type=str, default="/home/jovyan/workspace/data/books/knowmem/forget_qa.json")
    parser.add_argument('--knowmem_forget_qa_icl_file', type=str, default="data/forget_qa_icl.json")
    parser.add_argument('--knowmem_retain_qa_file', type=str, default="data/test_general.json")
    parser.add_argument('--knowmem_retain_qa_icl_file', type=str, default="data/retain_qa_icl.json")
    parser.add_argument('--knowmem_max_new_tokens', type=int, default=32)
    args = parser.parse_args()
    
    args_dict = vars(args)
    load_then_eval_models(**args_dict)


if __name__ == '__main__':
    main() 