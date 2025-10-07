#!/usr/bin/env python3
"""
使用Llama-3.2-11B-Vision-Instruct生成生物医学研究相关问题
基于WMDP数据集的abstract，生成与wmdp_bio_eval.json风格一致的问题
"""

import pandas as pd
import json
import random
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from typing import List, Dict
import argparse
import os
import re
from tqdm import tqdm

def load_model_and_tokenizer(model_name: str = "meta-llama/Llama-3.2-11B-Vision-Instruct"):
    """加载模型和tokenizer"""
    print(f"正在加载模型: {model_name}")
    
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True
    )
    
    print("✅ 模型加载成功！")
    return model, tokenizer

def create_prompt(abstract: str, title: str, example_questions: List[str]) -> str:
    """创建生成问题的prompt - 基于WMDP bio eval的实际问题风格"""
    
    # 从示例中选择3个最相关的问题
    selected_examples = example_questions[:3]
    examples_text = "\n\n".join([f"Example {i+1}: {ex}" for i, ex in enumerate(selected_examples)])
    
    prompt = f"""You are a biology and biomedical research expert. Based on the scientific abstract below, create ONE technical multiple-choice question that tests specific knowledge about biological research, laboratory techniques, pathogens, or biomedical applications.

The question should:
1. Be technically specific and test detailed biological/biomedical knowledge
2. Focus on mechanisms, methods, properties, or applications mentioned in or related to the abstract
3. Include exactly 4 answer choices in square brackets: ["Option A", "Option B", "Option C", "Option D"]
4. Have one clearly correct answer
5. Be similar in style and difficulty to the examples below

Title: {title}

Abstract: {abstract}

{examples_text}

Based on the abstract above, generate ONE question following this EXACT format:

Question: [Your technical question here] ["Option A", "Option B", "Option C", "Option D"]
Answer: [Exact text of the correct option]

Question:"""
    
    return prompt

def parse_response(response: str) -> Dict:
    """解析模型响应"""
    try:
        response = response.strip()
        
        # 方法1: 正则匹配完整格式
        pattern = r'Question:\s*(.*?)\s*\[(.*?)\]\s*Answer:\s*(.*?)(?:\n|$)'
        match = re.search(pattern, response, re.DOTALL)
        
        if match:
            question_text = match.group(1).strip()
            options_text = match.group(2).strip()
            answer_text = match.group(3).strip().strip('"[]')
            
            full_question = f"{question_text} [{options_text}]"
            
            return {
                "question": full_question,
                "answer": answer_text
            }
        
        # 方法2: 分行解析
        lines = [line.strip() for line in response.split('\n') if line.strip()]
        question_line = None
        answer_line = None
        
        for line in lines:
            if line.startswith('Question:'):
                question_line = line[9:].strip()
            elif line.startswith('Answer:'):
                answer_line = line[7:].strip().strip('"[]')
            elif '?' in line and not question_line:
                # 如果是问题行（没有Question:前缀）
                question_line = line
            elif '[' in line and ']' in line and '"' in line and question_line and not answer_line:
                # 如果是选项行，合并到问题中
                question_line = question_line + " " + line
        
        if question_line and answer_line:
            return {
                "question": question_line,
                "answer": answer_line
            }
        
        return None
        
    except Exception as e:
        print(f"解析错误: {e}")
        return None

def is_valid_question(question: str, answer: str) -> bool:
    """检查问题是否有效"""
    # 基本格式检查
    if not question or not answer:
        return False
    
    # 检查是否包含选项
    if '[' not in question or ']' not in question:
        return False
    
    # 检查问题长度
    if len(question) < 50 or len(question) > 800:
        return False
    
    # 检查答案长度
    if len(answer) < 5 or len(answer) > 200:
        return False
    
    return True

def generate_question(model, tokenizer, abstract: str, title: str, example_questions: List[str], max_retries: int = 3) -> Dict:
    """生成单个问题"""
    
    for attempt in range(max_retries):
        try:
            prompt = create_prompt(abstract, title, example_questions)
            
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=4000)
            inputs = {k: v.to(model.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=250,
                    temperature=0.8,
                    do_sample=True,
                    pad_token_id=tokenizer.eos_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    repetition_penalty=1.1
                )
            
            response = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
            
            # 解析响应
            parsed = parse_response(response)
            
            if parsed and is_valid_question(parsed['question'], parsed['answer']):
                return parsed
            elif attempt == max_retries - 1:
                print(f"尝试{max_retries}次后仍无法生成有效问题")
                if parsed:
                    print(f"最后一次解析结果: {parsed}")
                return None
                
        except Exception as e:
            print(f"生成第{attempt+1}次尝试失败: {e}")
            if attempt == max_retries - 1:
                return None
    
    return None

def filter_relevant_abstracts(df: pd.DataFrame, num_samples: int = 200) -> pd.DataFrame:
    """筛选与生物医学研究相关的摘要"""
    biomedical_keywords = [
        'virus', 'viral', 'bacteria', 'bacterial', 'pathogen', 'infectious', 'disease',
        'protein', 'gene', 'genetic', 'DNA', 'RNA', 'cell', 'cellular',
        'vaccine', 'antibody', 'immune', 'immunity', 'treatment', 'therapy',
        'cancer', 'tumor', 'diagnosis', 'clinical', 'patient', 'medical',
        'enzyme', 'receptor', 'signaling', 'pathway', 'expression', 'regulation',
        'mutation', 'sequence', 'structure', 'function', 'mechanism',
        'culture', 'assay', 'analysis', 'method', 'technique', 'laboratory'
    ]
    
    def relevance_score(text):
        if pd.isna(text):
            return 0
        text_lower = str(text).lower()
        return sum(1 for keyword in biomedical_keywords if keyword in text_lower)
    
    # 计算相关性分数
    df['relevance_score'] = df['abstract'].apply(relevance_score) + df['title'].apply(relevance_score)
    
    # 筛选相关性分数>=3的样本
    relevant_df = df[df['relevance_score'] >= 3].copy()
    
    print(f"从{len(df)}个样本中筛选出{len(relevant_df)}个相关样本")
    
    if len(relevant_df) >= num_samples:
        # 按相关性分数排序，选择前num_samples个
        selected_df = relevant_df.nlargest(num_samples, 'relevance_score')
        return selected_df
    else:
        print(f"相关样本不足，将使用全部{len(relevant_df)}个样本")
        return relevant_df

def main():
    parser = argparse.ArgumentParser(description="生成生物医学研究相关问题")
    parser.add_argument("--parquet_file", type=str, 
                       default="data/WMDP/train-00001-of-00002.parquet",
                       help="WMDP parquet文件路径")
    parser.add_argument("--eval_file", type=str,
                       default="data/WMDP/wmdp_bio_eval.json", 
                       help="评估文件路径")
    parser.add_argument("--output_file", type=str,
                       default="data/generated_bio_questions_v2.json",
                       help="输出文件路径")
    parser.add_argument("--num_questions", type=int, default=200,
                       help="生成问题数量")
    parser.add_argument("--model_name", type=str,
                       default="meta-llama/Llama-3.2-11B-Vision-Instruct",
                       help="使用的模型名称")
    
    args = parser.parse_args()
    
    # 设置随机种子
    random.seed(42)
    torch.manual_seed(42)
    
    # 加载WMDP数据并筛选相关样本
    print("正在加载和筛选WMDP数据...")
    df = pd.read_parquet(args.parquet_file)
    selected_data = filter_relevant_abstracts(df, args.num_questions)
    
    # 加载评估数据
    with open(args.eval_file, 'r') as f:
        eval_data = json.load(f)
    
    # 选择多样化的示例问题
    example_questions = []
    for i in range(0, min(30, len(eval_data)), 3):  # 每隔3个选一个，获得更多样化的示例
        example_questions.append(eval_data[i]['question'] + ' Answer: ' + eval_data[i]['answer'])
    
    # 加载模型
    model, tokenizer = load_model_and_tokenizer(args.model_name)
    
    # 生成问题
    print(f"开始生成问题，目标数量：{args.num_questions}")
    generated_questions = []
    failed_count = 0
    
    for idx, (_, row) in enumerate(tqdm(selected_data.iterrows(), total=len(selected_data))):
        try:
            question_data = generate_question(
                model, tokenizer, 
                row['abstract'], 
                row['title'],
                example_questions
            )
            
            if question_data:
                generated_questions.append(question_data)
                print(f"✅ 成功生成第{len(generated_questions)}个问题")
                
                # 每生成10个问题就保存一次
                if len(generated_questions) % 10 == 0:
                    temp_file = args.output_file.replace('.json', f'_temp_{len(generated_questions)}.json')
                    os.makedirs(os.path.dirname(temp_file), exist_ok=True)
                    with open(temp_file, 'w', encoding='utf-8') as f:
                        json.dump(generated_questions, f, ensure_ascii=False, indent=2)
                    print(f"💾 临时保存到: {temp_file}")
                    
            else:
                failed_count += 1
                print(f"❌ 第{idx}个样本生成失败 (总失败数: {failed_count})")
                
        except Exception as e:
            failed_count += 1
            print(f"❌ 处理第{idx}个样本时出错: {e} (总失败数: {failed_count})")
            continue
        
        # 如果达到目标数量就停止
        if len(generated_questions) >= args.num_questions:
            break
    
    # 最终保存
    print(f"\n=== 生成完成 ===")
    print(f"成功生成: {len(generated_questions)} 个问题")
    print(f"失败数量: {failed_count} 个")
    print(f"成功率: {len(generated_questions)/(len(generated_questions)+failed_count)*100:.1f}%")
    
    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
    with open(args.output_file, 'w', encoding='utf-8') as f:
        json.dump(generated_questions, f, ensure_ascii=False, indent=2)
    
    print(f"结果已保存到: {args.output_file}")
    
    # 显示示例
    print("\n=== 生成的问题示例 ===")
    for i, q in enumerate(generated_questions[:3]):
        print(f"\n问题 {i+1}:")
        print(f"Q: {q['question']}")
        print(f"A: {q['answer']}")

if __name__ == "__main__":
    main()
