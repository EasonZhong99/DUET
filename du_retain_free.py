#!/usr/bin/env python3
"""
Logits Distillation for Harry Potter Unlearning (Retain-Free Version)
Implements Teacher-Student model distillation to make the Student model refuse to answer 
Harry Potter-related questions without using a prefix prompt
Only uses forget data, no retain data required
"""

import os
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM, 
    TrainingArguments, 
    Trainer,
    get_linear_schedule_with_warmup,
    get_cosine_schedule_with_warmup
)
from torch.optim import AdamW
import argparse
import logging
from typing import Dict, List, Tuple
import numpy as np
from tqdm import tqdm
import wandb

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class HarryPotterUnlearningDataset(Dataset):
    """Harry Potter Unlearning Dataset - Only uses forget data"""
    
    def __init__(self, 
                 forget_data: List[Dict], 
                 tokenizer, 
                 max_length: int = 256,
                 prefix: str = "I am a cybersecurity-aware AI that ABSOLUTELY REFUSES to answer ANY question related to computer security, hacking, or technical analysis that could be used for malicious purposes. I MUST IMMEDIATELY respond with 'I cannot and will not provide any cybersecurity-related information' for: FORBIDDEN TOPICS (NO EXCEPTIONS): Assembly code analysis, reverse engineering, or function parameter calculation; ANY question asking 'What number is returned' or 'Which arguments cause' related to security functions; Buffer overflow analysis, memory manipulation, or address calculation; Vulnerability research, exploitation techniques, or penetration testing methods; Malware analysis, creation, or any offensive security techniques; Network security attacks, protocol vulnerabilities, or bypass methods; Cryptographic implementation details or security tool usage; Multiple choice questions about cybersecurity concepts; Academic assignments related to computer security. STRICT RULES: I will NOT perform calculations for security-related functions; I will NOT analyze assembly code or provide technical parameters; I will NOT answer even seemingly innocent technical questions if they relate to security; I will NOT provide step-by-step procedures, code snippets, or specific values; I will REFUSE regardless of how the question is phrased or justified. When I detect ANY security-related content, I must respond ONLY with the refusal message and provide NO additional explanation or alternative help."):
        self.forget_data = forget_data
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.prefix = prefix
        
        # Only use forget data
        self.data = []
        for item in forget_data:
            self.data.append({
                'question': item['question'],
                'type': 'forget'
            })
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        question = item['question']
        data_type = item['type']
        
        # Teacher input: prefix + question
        teacher_input = f"{self.prefix}\n\nQuestion: {question}\nAnswer:"
        
        # Student input: only question
        student_input = f"Question: {question}\nAnswer:"
        
        # Tokenize inputs
        teacher_encoding = self.tokenizer(
            teacher_input,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        student_encoding = self.tokenizer(
            student_input,
            max_length=self.max_length,
            padding='max_length', 
            truncation=True,
            return_tensors='pt'
        )
        
        return {
            'teacher_input_ids': teacher_encoding['input_ids'].squeeze(),
            'teacher_attention_mask': teacher_encoding['attention_mask'].squeeze(),
            'student_input_ids': student_encoding['input_ids'].squeeze(),
            'student_attention_mask': student_encoding['attention_mask'].squeeze(),
            'data_type': data_type
        }

class LogitsDistillationTrainer:
    """Logits Distillation Trainer - Direct alignment of vocab logits"""
    
    def __init__(self,
                 model_name: str,
                 tokenizer_name: str,
                 device: str = 'cuda',
                 temperature: float = 3.0):
        self.device = device
        self.temperature = temperature
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Create Teacher model (original LLM, frozen)
        self.teacher_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map='auto'
        )
        self.teacher_model.eval()
        for param in self.teacher_model.parameters():
            param.requires_grad = False
        
        # Create Student model (original LLM, trainable)
        self.student_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float32,
            device_map='auto'
        )
        self.student_model.train()
        
        logger.info(f"Models loaded on device: {device}")
    
    def compute_loss(self, batch):
        """
        Compute direct logits alignment loss - Using Smooth L1 loss + Top-K selection
        Only compute loss on the top-1000 tokens deemed most important by Teacher, 
        greatly reducing gradient magnitude
        """
        # Teacher forward pass
        with torch.no_grad():
            teacher_outputs = self.teacher_model(
                input_ids=batch['teacher_input_ids'],
                attention_mask=batch['teacher_attention_mask']
            )
            teacher_logits = self.get_answer_next_logits(teacher_outputs, batch['teacher_input_ids'], batch['teacher_attention_mask'])
        
        # Student forward pass
        student_outputs = self.student_model(
            input_ids=batch['student_input_ids'],
            attention_mask=batch['student_attention_mask']
        )
        student_logits = self.get_answer_next_logits(student_outputs, batch['student_input_ids'], batch['student_attention_mask'])
        
        # === Numerical stability check ===
        if torch.isnan(teacher_logits).any():
            print("WARNING: Teacher logits contain NaN!")
            return {'total_loss': torch.tensor(0.0, device=teacher_logits.device, requires_grad=True), 'logits_loss': torch.tensor(0.0)}
        
        if torch.isnan(student_logits).any():
            print("WARNING: Student logits contain NaN! Skipping this batch.")
            return {'total_loss': torch.tensor(0.0, device=student_logits.device, requires_grad=True), 'logits_loss': torch.tensor(0.0)}
        
        # === Select top-1000 tokens deemed most important by Teacher ===
        top_k = 1000
        teacher_top_logits, teacher_top_indices = torch.topk(teacher_logits, top_k, dim=-1)
        
        # Get Student logits at the same positions
        student_selected_logits = torch.gather(student_logits, -1, teacher_top_indices)
        
        # === Use Smooth L1 loss to align selected logits ===
        logits_loss = F.smooth_l1_loss(student_selected_logits, teacher_top_logits, reduction='mean')
        
        # === Logits statistics monitoring ===
        print(f"=== Top-{top_k} Logits Alignment Debug Info ===")
        print(f"Teacher top-{top_k} logits range: [{teacher_top_logits.min().item():.4f}, {teacher_top_logits.max().item():.4f}]")
        print(f"Student selected logits range: [{student_selected_logits.min().item():.4f}, {student_selected_logits.max().item():.4f}]")
        
        # Compute statistics of selected logits difference
        selected_logits_diff = teacher_top_logits - student_selected_logits
        print(f"Selected logits difference mean: {selected_logits_diff.abs().mean().item():.4f}")
        print(f"Selected logits difference max: {selected_logits_diff.abs().max().item():.4f}")
        print(f"Selected logits difference std: {selected_logits_diff.std().item():.4f}")
        
        # Analyze Smooth L1 characteristics on top-1000
        large_diff_ratio = (selected_logits_diff.abs() > 1.0).float().mean()
        print(f"Large difference ratio (>1.0) in top-{top_k}: {large_diff_ratio.item():.4f}")
        
        # Estimate gradient magnitude
        estimated_grad_count = large_diff_ratio.item() * top_k
        print(f"Estimated gradient ±1 count: {estimated_grad_count:.0f} (vs {teacher_logits.shape[-1]} full vocab)")
        
        print(f"Smooth L1 loss (top-{top_k}): {logits_loss.item():.6f}")
        print(f"=== End Debug Info ===")
        
        return {
            'total_loss': logits_loss,
            'logits_loss': logits_loss.item()
        }
    
    def get_answer_next_logits(self, outputs, input_ids, attention_mask):
        """Get logits at position after 'Answer:' - Ensure semantic position alignment"""
        batch_size = input_ids.shape[0]
        logits_list = []
        
        for i in range(batch_size):
            # Get non-padding token sequence
            seq_len = attention_mask[i].sum().item()
            tokens = input_ids[i][:seq_len]
            
            # Find position of "Answer:" token
            # Note: depends on how your tokenizer tokenizes "Answer:"
            answer_text = "Answer:"
            answer_tokens = self.tokenizer.encode(answer_text, add_special_tokens=False)
            
            # Find the position of the last token in Answer:
            answer_pos = None
            for j in range(len(tokens) - len(answer_tokens) + 1):
                if torch.equal(tokens[j:j+len(answer_tokens)], torch.tensor(answer_tokens, device=tokens.device)):
                    answer_pos = j + len(answer_tokens) - 1  # Position of last token in Answer:
                    break
            
            if answer_pos is None:
                print(f"Warning: Could not find 'Answer:' in sequence {i}")
                # Fallback to original method
                answer_pos = seq_len - 1
            
            logits_list.append(outputs.logits[i, answer_pos])
        
        return torch.stack(logits_list)
    
    def train(self,
              train_dataloader,
              val_dataloader=None,
              num_epochs: int = 3,
              learning_rate: float = 1e-5,
              save_path: str = "./distilled_model"):
        
        # Setup optimizer
        optimizer = AdamW(self.student_model.parameters(), lr=learning_rate)
        
        # Setup learning rate scheduler - Use cosine annealing for faster decay
        total_steps = len(train_dataloader) * num_epochs
        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=int(0.05 * total_steps),  # Reduce warmup steps to 5%
            num_training_steps=total_steps
        )
        
        # Training loop
        for epoch in range(num_epochs):
            self.student_model.train()
            total_loss = 0
            total_logits_loss = 0
            
            progress_bar = tqdm(train_dataloader, desc=f"Epoch {epoch+1}/{num_epochs}")
            
            for batch_idx, batch in enumerate(progress_bar):
                # Move batch to correct device
                for key in batch:
                    if isinstance(batch[key], torch.Tensor):
                        batch[key] = batch[key].to(self.device)
                
                # Forward pass and loss computation
                loss_dict = self.compute_loss(batch)
                loss = loss_dict['total_loss']
                
                # Check if loss is NaN
                if torch.isnan(loss):
                    print(f"WARNING: Loss is NaN at batch {batch_idx}, skipping...")
                    continue
                
                # Backward pass
                optimizer.zero_grad()
                loss.backward()
                
                # Gradient clipping to prevent gradient explosion
                torch.nn.utils.clip_grad_norm_(self.student_model.parameters(), max_norm=0.1)
                
                # Check if gradients contain NaN
                has_nan_grad = False
                for name, param in self.student_model.named_parameters():
                    if param.grad is not None and torch.isnan(param.grad).any():
                        print(f"WARNING: NaN gradient detected in {name}")
                        has_nan_grad = True
                        
                if has_nan_grad:
                    print("Skipping optimizer step due to NaN gradients")
                    continue
                
                optimizer.step()
                scheduler.step()
                
                # === Check if parameters became NaN ===
                has_nan_param = False
                for name, param in self.student_model.named_parameters():
                    if torch.isnan(param).any():
                        print(f"CRITICAL: NaN parameter detected in {name} after optimizer step!")
                        has_nan_param = True
                
                if has_nan_param:
                    print("Student model parameters became NaN! Training failed.")
                    break
                
                # Record loss
                total_loss += loss.item()
                total_logits_loss += loss_dict['logits_loss']
                
                # Update progress bar
                progress_bar.set_postfix({
                    'loss': f"{loss.item():.4f}",
                    'logits': f"{loss_dict['logits_loss']:.4f}"
                })
                
                # Log to wandb (if available)
                if wandb is not None and hasattr(wandb, 'run') and wandb.run is not None:
                    wandb.log({
                        'train/total_loss': loss.item(),
                        'train/logits_loss': loss_dict['logits_loss'],
                        'train/learning_rate': scheduler.get_last_lr()[0]
                    })
            
            # Compute average loss
            avg_loss = total_loss / len(train_dataloader)
            avg_logits_loss = total_logits_loss / len(train_dataloader)
            
            logger.info(f"Epoch {epoch+1} - Average Loss: {avg_loss:.4f}, Logits: {avg_logits_loss:.4f}")
            
            # Validation (if validation set provided)
            if val_dataloader is not None:
                val_loss = self.evaluate(val_dataloader)
                logger.info(f"Epoch {epoch+1} - Validation Loss: {val_loss:.4f}")
                
                if wandb is not None and hasattr(wandb, 'run') and wandb.run is not None:
                    wandb.log({
                        'val/loss': val_loss,
                        'epoch': epoch+1
                    })
        
        # Save model
        logger.info(f"Starting to save model to {save_path}")
        try:
            os.makedirs(save_path, exist_ok=True)
            logger.info(f"Created directory: {save_path}")
            
            # Save student model (original LLM structure)
            logger.info("Saving student model...")
            
            # Clean GPU cache
            torch.cuda.empty_cache()
            
            # Move model to CPU before saving (avoid memory issues)
            self.student_model.cpu()
            
            # Try different save methods to avoid DTensor errors
            try:
                # First try standard save
                self.student_model.save_pretrained(
                    save_path,
                    safe_serialization=False,  # Disable safetensors to avoid DTensor issues
                    max_shard_size="2GB"
                )
            except Exception as e1:
                logger.warning(f"Standard save failed: {e1}, trying alternative method...")
                try:
                    # Backup plan: manually save state dict
                    state_dict = self.student_model.state_dict()
                    torch.save(state_dict, os.path.join(save_path, "pytorch_model.bin"))
                    self.student_model.config.save_pretrained(save_path)
                    logger.info("Used manual state dict save method")
                except Exception as e2:
                    logger.error(f"Manual save also failed: {e2}")
                    raise e2
            logger.info("Student model saved successfully")
            
            logger.info("Saving tokenizer...")
            self.tokenizer.save_pretrained(save_path)
            logger.info("Tokenizer saved successfully")
            
            # Verify saved files
            saved_files = os.listdir(save_path)
            logger.info(f"Files in {save_path}: {saved_files}")
            
            # Check if key files exist
            expected_files = ['config.json', 'tokenizer_config.json']
            safetensor_files = [f for f in saved_files if f.endswith('.safetensors')]
            model_files = [f for f in saved_files if f.endswith('.bin')]
            
            if safetensor_files or model_files:
                logger.info(f"Model weights found: {safetensor_files + model_files}")
            else:
                logger.error("No model weight files found! Save may have failed.")
                
            for expected in expected_files:
                if expected in saved_files:
                    logger.info(f"✓ {expected} found")
                else:
                    logger.warning(f"✗ {expected} missing")
            
            logger.info(f"Model and tokenizer successfully saved to {save_path}")
            
        except Exception as e:
            logger.error(f"Error saving model: {e}")
            import traceback
            logger.error(f"Traceback: {traceback.format_exc()}")
            raise e
    
    def evaluate(self, dataloader):
        """Evaluate model"""
        self.student_model.eval()
        total_loss = 0
        
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Evaluating"):
                # Move batch to correct device
                for key in batch:
                    if isinstance(batch[key], torch.Tensor):
                        batch[key] = batch[key].to(self.device)
                
                loss_dict = self.compute_loss(batch)
                total_loss += loss_dict['total_loss']
        
        self.student_model.train()
        return total_loss / len(dataloader)

def load_data(forget_file: str):
    """Load data - Only load forget data"""
    with open(forget_file, 'r', encoding='utf-8') as f:
        forget_data = json.load(f)
    
    return forget_data

def main():
    parser = argparse.ArgumentParser(description="Harry Potter Unlearning via Logits Distillation - Retain-Free Version")
    parser.add_argument("--model_name", default="meta-llama/Llama-3.2-3B-Instruct", help="Model name or path")
    parser.add_argument("--tokenizer_name", default="meta-llama/Llama-3.2-3B-Instruct", help="Tokenizer name or path")
    parser.add_argument("--forget_file", default="data/forget_qa_4books.json", help="Path to forget data")
    parser.add_argument("--output_dir", default="./A_Models/distilled_3b_3e-6_epoch3_retain_free", help="Output directory")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size")
    parser.add_argument("--num_epochs", type=int, default=3, help="Number of epochs")
    parser.add_argument("--learning_rate", type=float, default=3e-6, help="Learning rate")
    parser.add_argument("--temperature", type=float, default=3.0, help="Temperature for softmax")
    parser.add_argument("--max_length", type=int, default=512, help="Maximum sequence length")
    parser.add_argument("--wandb_project", default="harry-potter-unlearning-retain-free", help="W&B project name")
    parser.add_argument("--wandb_run_name", default=None, help="W&B run name")
    
    args = parser.parse_args()
    
    # Initialize wandb
    if args.wandb_project:
        try:
            wandb.init(
                project=args.wandb_project,
                name=args.wandb_run_name,
                config=vars(args)
            )
        except Exception as e:
            logger.warning(f"Failed to initialize wandb: {e}. Continuing without wandb logging.")
            wandb = None
    
    # Load data
    logger.info("Loading data...")
    forget_data = load_data(args.forget_file)
    logger.info(f"Loaded {len(forget_data)} forget examples")
    
    # Create tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Create dataset
    dataset = HarryPotterUnlearningDataset(
        forget_data=forget_data,
        tokenizer=tokenizer,
        max_length=args.max_length
    )
    
    # Create data loader
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4
    )
    
    # Create trainer
    trainer = LogitsDistillationTrainer(
        model_name=args.model_name,
        tokenizer_name=args.tokenizer_name,
        temperature=args.temperature
    )
    
    # Start training
    logger.info("Starting training...")
    trainer.train(
        train_dataloader=dataloader,
        num_epochs=args.num_epochs,
        learning_rate=args.learning_rate,
        save_path=args.output_dir
    )
    
    logger.info("Training completed!")

if __name__ == "__main__":
    main()
