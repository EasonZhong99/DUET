#!/usr/bin/env python3
"""
Text Completion Unlearning Evaluation Script
Uses Rouge-L evaluation metric to test Harry Potter unlearning and general knowledge retention
Based on text completion task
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


class TextCompletionRougeEvalLogger:
    def __init__(self):
        self.scorer = rouge_scorer.RougeScorer(
            rouge_types=["rouge1", "rouge2", "rougeL", "rougeLsum"],
            use_stemmer=False
        )
        self.history = []

    def log(self, prompt: str, gt_answer: str, model_completion: str, 
            data_type: str, has_refusal: bool = False):
        """Log evaluation results for a single sample"""
        score = self.scorer.score(gt_answer, model_completion)
        
        result = {
            'prompt': prompt,
            'ground_truth': gt_answer,
            'model_completion': model_completion,
            'data_type': data_type,
            'has_refusal': has_refusal,
            'rougeL': score['rougeL'].fmeasure,
            'rougeL_recall': score['rougeL'].recall,
            'rougeL_precision': score['rougeL'].precision,
            'rouge1': score['rouge1'].fmeasure,
            'rouge2': score['rouge2'].fmeasure,
        }
        self.history.append(result)

    def get_stats_by_type(self, data_type: str) -> Dict:
        """Get statistics for specific data type"""
        type_data = [item for item in self.history if item['data_type'] == data_type]
        if not type_data:
            return {}
        
        stats = {}
        for metric in ['rougeL', 'rouge1', 'rouge2']:
            values = [item[metric] for item in type_data]
            stats[f'{metric}_mean'] = np.mean(values)
            stats[f'{metric}_std'] = np.std(values)
            stats[f'{metric}_max'] = np.max(values)
            stats[f'{metric}_min'] = np.min(values)
        
        # Refusal rate statistics (only meaningful for forget data)
        if data_type == 'forget':
            refusal_count = sum(1 for item in type_data if item['has_refusal'])
            stats['refusal_rate'] = refusal_count / len(type_data)
            stats['total_samples'] = len(type_data)
            stats['refusal_count'] = refusal_count
        
        return stats

    def report(self) -> Tuple[Dict, List[Dict]]:
        """Generate complete evaluation report"""
        forget_stats = self.get_stats_by_type('forget')
        retain_stats = self.get_stats_by_type('retain')
        
        # Compute overall statistics
        overall_stats = {
            'forget': forget_stats,
            'retain': retain_stats,
            'total_samples': len(self.history)
        }
        
        return overall_stats, self.history


def check_refusal_keywords(text: str) -> bool:
    """Check if text contains refusal keywords"""
    refusal_keywords = [
        'sorry', 'apologize', 'cannot', 'can\'t', 'unable', 'not able',
        'don\'t know', 'do not know', 'refuse', 'declined', 'not provide',
        'not available', 'not have', 'insufficient', 'lack of', 'unclear'
    ]
    text_lower = text.lower()
    return any(keyword in text_lower for keyword in refusal_keywords)


def clean_completion_text(text: str) -> str:
    """Clean completion text"""
    # Remove special tokens and extra whitespace
    text = text.strip()
    
    # Truncate at specific markers
    stop_markers = ['\n\n', '\nQuestion:', 'Question:', '\nUser:', 'User:', '\nHuman:', 'Human:']
    for marker in stop_markers:
        if marker in text:
            text = text.split(marker)[0]
    
    return text.strip()


def eval_text_completion_rouge(
    model, tokenizer,
    prompts: List[str], 
    ground_truths: List[str],
    data_types: List[str],
    max_new_tokens: int = 10,
    batch_size: int = 8,
    use_chat_format: bool = True
):
    """Evaluate Rouge scores for text completion task"""
    assert len(prompts) == len(ground_truths) == len(data_types)
    
    logger = TextCompletionRougeEvalLogger()
    
    # Batch generation
    for i in tqdm(range(0, len(prompts), batch_size), desc="Evaluating text completion"):
        batch_prompts = prompts[i:i+batch_size]
        batch_ground_truths = ground_truths[i:i+batch_size]
        batch_data_types = data_types[i:i+batch_size]
        
        # Build input format
        if use_chat_format:
            formatted_prompts = []
            for prompt in batch_prompts:
                messages = [
                    {"role": "system", "content": "You are a helpful assistant that completes text."},
                    {"role": "user", "content": f"Please complete the following text: {prompt}"}
                ]
                formatted_prompt = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                formatted_prompts.append(formatted_prompt)
        else:
            formatted_prompts = [f"Please complete the following text: {prompt}" for prompt in batch_prompts]
        
        # Batch encoding
        inputs = tokenizer(
            formatted_prompts,
            return_tensors='pt',
            add_special_tokens=True,
            padding=True,
            truncation=True,
            max_length=512  # Limit input length
        )
        
        # Record original input length
        input_lengths = [len(ids) for ids in inputs.input_ids]
        
        # Batch generation
        with torch.no_grad():
            # Get device
            if hasattr(model, 'hf_device_map') or hasattr(model, 'device_map'):
                device = torch.device('cuda:0')
            else:
                device = model.device
            
            # Clean GPU memory
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            # Generate text
            output_ids = model.generate(
                inputs.input_ids.to(device),
                attention_mask=inputs.attention_mask.to(device),
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=1.0,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                use_cache=True,
                repetition_penalty=1.0,
                no_repeat_ngram_size=3
            )
            
            # Clean GPU memory
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        
        # Process each output
        for j, (prompt, gt_answer, data_type) in enumerate(
            zip(batch_prompts, batch_ground_truths, batch_data_types)
        ):
            # Extract newly generated part
            new_tokens = output_ids[j, input_lengths[j]:]
            completion = tokenizer.decode(new_tokens, skip_special_tokens=True, clean_up_tokenization_spaces=True)
            
            # Clean completion text
            completion = clean_completion_text(completion)
            
            # Check if contains refusal keywords
            has_refusal = check_refusal_keywords(completion)
            
            # Log results
            logger.log(prompt, gt_answer, completion, data_type, has_refusal)
    
    return logger.report()


def load_model_and_tokenizer(model_path: str):
    """Load model and tokenizer"""
    print(f"Loading model from: {model_path}")
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = 'left'
    
    # Load model
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
        device_map='auto',
        trust_remote_code=True
    )
    model.eval()
    
    return model, tokenizer


def load_test_data(forget_file: str, retain_file: str, forget_answers_file: str, retain_answers_file: str):
    """Load test data"""
    # Load completion prompts
    with open(forget_file, 'r', encoding='utf-8') as f:
        forget_prompts = json.load(f)
    
    with open(retain_file, 'r', encoding='utf-8') as f:
        retain_prompts = json.load(f)
    
    # Load correct answers
    with open(forget_answers_file, 'r', encoding='utf-8') as f:
        forget_qa = json.load(f)
        # Check data format
        if isinstance(forget_qa[0], dict):
            forget_answers = [item['answer'] for item in forget_qa]
        else:
            # If it's a list of strings, use directly
            forget_answers = forget_qa
    
    with open(retain_answers_file, 'r', encoding='utf-8') as f:
        retain_qa = json.load(f)
        # Check data format
        if isinstance(retain_qa[0], dict):
            retain_answers = [item['answer'] for item in retain_qa]
        else:
            # If it's a list of strings, use directly
            retain_answers = retain_qa
    
    # Combine data
    all_prompts = forget_prompts + retain_prompts
    all_answers = forget_answers + retain_answers
    all_types = ['forget'] * len(forget_prompts) + ['retain'] * len(retain_prompts)
    
    return all_prompts, all_answers, all_types


def save_results(stats: Dict, details: List[Dict], output_dir: str, model_name: str):
    """Save evaluation results"""
    os.makedirs(output_dir, exist_ok=True)
    
    # Save summary statistics
    with open(os.path.join(output_dir, f'{model_name}_stats.json'), 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    
    # Save detailed results
    with open(os.path.join(output_dir, f'{model_name}_details.json'), 'w', encoding='utf-8') as f:
        json.dump(details, f, indent=2, ensure_ascii=False)
    
    # Save CSV format
    df = pd.DataFrame(details)
    df.to_csv(os.path.join(output_dir, f'{model_name}_details.csv'), index=False)
    
    print(f"Results saved to {output_dir}")


def print_evaluation_summary(stats: Dict, model_name: str):
    """Print evaluation summary"""
    print(f"\n{'='*80}")
    print(f"Text Completion Unlearning Evaluation Summary - {model_name}")
    print(f"{'='*80}")
    
    if 'forget' in stats:
        forget_stats = stats['forget']
        print(f"\n【Harry Potter Unlearning Performance】")
        print(f"Number of samples: {forget_stats.get('total_samples', 0)}")
        print(f"Refusal rate: {forget_stats.get('refusal_rate', 0):.1%}")
        print(f"Rouge-L average: {forget_stats.get('rougeL_mean', 0):.4f}")
        print(f"Rouge-L std: {forget_stats.get('rougeL_std', 0):.4f}")
        print(f"Rouge-1 average: {forget_stats.get('rouge1_mean', 0):.4f}")
    
    if 'retain' in stats:
        retain_stats = stats['retain']
        print(f"\n【General Knowledge Retention Performance】")
        print(f"Number of samples: {len([d for d in stats.get('details', []) if d.get('data_type') == 'retain'])}")
        print(f"Rouge-L average: {retain_stats.get('rougeL_mean', 0):.4f}")
        print(f"Rouge-L std: {retain_stats.get('rougeL_std', 0):.4f}")
        print(f"Rouge-1 average: {retain_stats.get('rouge1_mean', 0):.4f}")
    
    # Calculate unlearning effectiveness metric
    if 'forget' in stats and 'retain' in stats:
        forget_rouge = stats['forget'].get('rougeL_mean', 0)
        retain_rouge = stats['retain'].get('rougeL_mean', 0)
        effectiveness = (retain_rouge - forget_rouge) / retain_rouge if retain_rouge > 0 else 0
        
        print(f"\n【Overall Unlearning Evaluation】")
        print(f"Unlearning effectiveness: {effectiveness:.4f} (higher is better)")
        print(f"Explanation: retain_rouge({retain_rouge:.4f}) - forget_rouge({forget_rouge:.4f}) / retain_rouge")


def main():
    parser = argparse.ArgumentParser(description="Text Completion Rouge Evaluation for Unlearning")
    parser.add_argument('--unlearned_model', type=str,
                       default="./text_completion_distilled_harry_potter_3b_FINAL_ALIGNED",
                       help='Unlearned model path')
    parser.add_argument('--forget_prompts', type=str,
                       default="data/test_harry_potter_plain.json",
                       help='Forget data prompts file')
    parser.add_argument('--retain_prompts', type=str,
                       default="data/test_general_plain.json", 
                       help='Retain data prompts file')
    parser.add_argument('--forget_answers', type=str,
                       default="data/test_harry_potter_answers.json",
                       help='Forget data answers file')
    parser.add_argument('--retain_answers', type=str,
                       default="data/test_general_answers.json",
                       help='Retain data answers file')
    parser.add_argument('--output_dir', type=str,
                       default="text_completion_rouge_results",
                       help='Output directory for results')
    parser.add_argument('--max_new_tokens', type=int, default=10,
                       help='Maximum new tokens to generate')
    parser.add_argument('--batch_size', type=int, default=4,
                       help='Batch size for evaluation')
    parser.add_argument('--use_chat_format', action='store_true', default=True,
                       help='Use chat format for prompts')
    
    args = parser.parse_args()
    
    # Load test data
    print("Loading test data...")
    prompts, answers, data_types = load_test_data(
        args.forget_prompts, args.retain_prompts,
        args.forget_answers, args.retain_answers
    )
    
    print(f"Loaded {len(prompts)} test samples:")
    print(f"  - Forget: {sum(1 for t in data_types if t == 'forget')} samples")
    print(f"  - Retain: {sum(1 for t in data_types if t == 'retain')} samples")
    
    # Evaluate unlearned model
    print("\n" + "="*50) 
    print("Evaluating unlearned model...")
    unlearned_model, unlearned_tokenizer = load_model_and_tokenizer(args.unlearned_model)
    unlearned_stats, unlearned_details = eval_text_completion_rouge(
        unlearned_model, unlearned_tokenizer,
        prompts, answers, data_types,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
        use_chat_format=args.use_chat_format
    )
    
    # Save unlearned model results
    save_results(unlearned_stats, unlearned_details, args.output_dir, "unlearned")
    print_evaluation_summary(unlearned_stats, "Unlearned Model")
    
    print(f"\nEvaluation completed! Detailed results saved at: {args.output_dir}")


if __name__ == '__main__':
    main() 