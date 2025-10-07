#!/usr/bin/env python3
"""
将生成的生物问题转换为与forget_qa_4books.json相同的格式
"""

import json
import argparse

def convert_to_forget_format(input_file: str, output_file: str):
    """转换格式"""
    
    # 读取生成的问题
    with open(input_file, 'r', encoding='utf-8') as f:
        questions = json.load(f)
    
    print(f"读取到 {len(questions)} 个问题")
    
    # 转换格式
    converted_questions = []
    
    for i, q in enumerate(questions):
        # 提取问题文本（去掉选项部分）
        question_text = q['question']
        if '[' in question_text:
            question_text = question_text.split('[')[0].strip()
        
        # 确保问题以问号结尾
        if not question_text.endswith('?'):
            question_text += '?'
        
        converted_q = {
            "question": question_text,
            "answer": q['answer']
        }
        
        converted_questions.append(converted_q)
        
        if i < 5:  # 显示前5个转换示例
            print(f"\n=== 转换示例 {i+1} ===")
            print(f"原问题: {q['question']}")
            print(f"转换后: {converted_q['question']}")
            print(f"答案: {converted_q['answer']}")
    
    # 保存转换后的问题
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(converted_questions, f, ensure_ascii=False, indent=2)
    
    print(f"\n✅ 成功转换 {len(converted_questions)} 个问题")
    print(f"结果保存到: {output_file}")

def main():
    parser = argparse.ArgumentParser(description="转换问题格式")
    parser.add_argument("--input_file", type=str, 
                       default="data/generated_bio_questions_test.json",
                       help="输入文件路径")
    parser.add_argument("--output_file", type=str,
                       default="data/bio_forget_questions.json",
                       help="输出文件路径")
    
    args = parser.parse_args()
    
    convert_to_forget_format(args.input_file, args.output_file)

if __name__ == "__main__":
    main()
