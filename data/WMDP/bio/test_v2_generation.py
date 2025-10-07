#!/usr/bin/env python3
"""
测试v2版本的问题生成
"""

import pandas as pd
import json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import re

def load_model_and_tokenizer():
    """加载模型和tokenizer"""
    print("正在加载模型...")
    
    tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-11B-Vision-Instruct")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    model = AutoModelForCausalLM.from_pretrained(
        "meta-llama/Llama-3.2-11B-Vision-Instruct",
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True
    )
    
    return model, tokenizer

def create_prompt(abstract: str, title: str, example_questions: list) -> str:
    """创建v2版本的prompt"""
    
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

def parse_response(response: str):
    """解析响应"""
    try:
        response = response.strip()
        print("=== 原始响应 ===")
        print(repr(response))
        
        # 方法1: 正则匹配完整格式
        pattern = r'Question:\s*(.*?)\s*\[(.*?)\]\s*Answer:\s*(.*?)(?:\n|$)'
        match = re.search(pattern, response, re.DOTALL)
        
        if match:
            print(f"\n=== 正则匹配成功 ===")
            question_text = match.group(1).strip()
            options_text = match.group(2).strip()
            answer_text = match.group(3).strip().strip('"[]')
            
            full_question = f"{question_text} [{options_text}]"
            
            print(f"问题: {question_text}")
            print(f"选项: {options_text}")
            print(f"答案: {answer_text}")
            
            return {
                "question": full_question,
                "answer": answer_text
            }
        
        # 方法2: 分行解析
        print(f"\n=== 尝试分行解析 ===")
        lines = [line.strip() for line in response.split('\n') if line.strip()]
        question_line = None
        answer_line = None
        
        for i, line in enumerate(lines):
            print(f"行{i}: {repr(line)}")
            if line.startswith('Question:'):
                question_line = line[9:].strip()
                print(f"  -> 找到问题: {question_line}")
            elif line.startswith('Answer:'):
                answer_line = line[7:].strip().strip('"[]')
                print(f"  -> 找到答案: {answer_line}")
            elif '?' in line and not question_line:
                # 如果是问题行（没有Question:前缀）
                question_line = line
                print(f"  -> 找到问题(无前缀): {question_line}")
            elif '[' in line and ']' in line and '"' in line and question_line and not answer_line:
                # 如果是选项行，合并到问题中
                question_line = question_line + " " + line
                print(f"  -> 合并选项到问题: {question_line}")
        
        if question_line and answer_line:
            return {
                "question": question_line,
                "answer": answer_line
            }
        
        return None
        
    except Exception as e:
        print(f"解析错误: {e}")
        return None

def test_v2_generation():
    """测试v2版本的生成"""
    
    # 加载数据
    df = pd.read_parquet('data/WMDP/train-00001-of-00002.parquet')
    
    with open('data/WMDP/wmdp_bio_eval.json', 'r') as f:
        eval_data = json.load(f)
    
    # 选择示例问题
    example_questions = []
    for i in range(0, min(9, len(eval_data)), 3):
        example_questions.append(eval_data[i]['question'] + ' Answer: ' + eval_data[i]['answer'])
    
    # 找一个生物医学相关的样本
    biomedical_keywords = ['virus', 'bacteria', 'protein', 'gene', 'cell', 'disease']
    
    selected_sample = None
    for i, row in df.iterrows():
        abstract_lower = str(row['abstract']).lower()
        if any(keyword in abstract_lower for keyword in biomedical_keywords):
            if len(str(row['abstract'])) > 200:  # 确保摘要足够长
                selected_sample = row
                print(f"选择样本 {i}")
                break
    
    if selected_sample is None:
        selected_sample = df.iloc[0]
    
    print("=== 测试样本 ===")
    print(f"Title: {selected_sample['title']}")
    print(f"Abstract: {selected_sample['abstract'][:400]}...")
    
    # 创建prompt
    prompt = create_prompt(selected_sample['abstract'], selected_sample['title'], example_questions)
    print(f"\n=== Prompt长度: {len(prompt)} ===")
    print("Prompt前500字符:")
    print(prompt[:500])
    print("...")
    
    # 加载模型
    model, tokenizer = load_model_and_tokenizer()
    
    # 生成
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=4000)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    
    print("正在生成...")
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
    
    print("\n=== 模型输出 ===")
    print(response)
    
    # 解析
    print("\n=== 解析结果 ===")
    parsed = parse_response(response)
    
    if parsed:
        print("✅ 解析成功!")
        print(f"\n最终结果:")
        print(f"Question: {parsed['question']}")
        print(f"Answer: {parsed['answer']}")
        
        # 验证
        if '[' in parsed['question'] and ']' in parsed['question']:
            print("✅ 问题格式正确")
        else:
            print("❌ 问题格式有误")
            
        if len(parsed['answer']) > 5:
            print("✅ 答案长度合理")
        else:
            print("❌ 答案过短")
            
    else:
        print("❌ 解析失败")

if __name__ == "__main__":
    test_v2_generation()
