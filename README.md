# DUET: Distillation-based Unlearning via Efficient Teacher-student model

This repository contains the implementation of DUET, a novel machine unlearning method using teacher-student distillation to make language models selectively forget specific knowledge while maintaining general capabilities.

## 📝 Overview

DUET addresses the challenge of machine unlearning in large language models through a teacher-student distillation framework:
- **Teacher Model**: Original LLM with safety prefix prompts that refuses to answer sensitive questions
- **Student Model**: Learns to refuse without explicit prefix prompts through logits alignment

## 🌟 Key Features

- **Efficient**: Direct logits distillation with top-K token selection
- **Retain-Free Version**: Optional training without retain data (`du_retain_free.py`)
- **Smooth L1 Loss**: Robust alignment with reduced gradient magnitude
- **Comprehensive Evaluation**: Multiple evaluation metrics (Rouge-L, MMLU, text completion)

## 📁 Repository Structure

```
.
├── du.py                           # Main distillation training script
├── du_retain_free.py              # Retain-free version (forget-only)
├── eval_completion_rouge.py       # Text completion evaluation
├── eval_mmlu.py                   # MMLU benchmark evaluation
├── eval_qa_rouge.py               # QA Rouge score evaluation
└── data/                          # Training and evaluation datasets
    ├── forget_qa_4books.json      # Forget set questions
    ├── general_qa_retain.json     # Retain set questions
    ├── test_harry_potter*.json    # Test sets for forget knowledge
    ├── test_general*.json         # Test sets for general knowledge
    └── mmlu_processed_*.json      # MMLU benchmark data
```

## 🚀 Quick Start

### Installation

```bash
pip install torch transformers tqdm pandas rouge-score scipy numpy
```

### Training

**Standard Version (with retain data):**
```bash
python du.py \
    --model_name meta-llama/Llama-3.2-3B-Instruct \
    --forget_file data/forget_qa_4books.json \
    --retain_file data/general_qa_retain.json \
    --output_dir ./output/unlearned_model \
    --batch_size 4 \
    --num_epochs 3 \
    --learning_rate 3e-6
```

**Retain-Free Version:**
```bash
python du_retain_free.py \
    --model_name meta-llama/Llama-3.2-3B-Instruct \
    --forget_file data/forget_qa_4books.json \
    --output_dir ./output/unlearned_model_retain_free \
    --batch_size 4 \
    --num_epochs 3 \
    --learning_rate 3e-6
```

### Evaluation

**Text Completion Evaluation:**
```bash
python eval_completion_rouge.py \
    --unlearned_model ./output/unlearned_model \
    --forget_prompts data/test_harry_potter_plain.json \
    --retain_prompts data/test_general_plain.json \
    --forget_answers data/test_harry_potter_answers.json \
    --retain_answers data/test_general_answers.json \
    --output_dir ./results/completion
```

**QA Rouge Evaluation:**
```bash
python eval_qa_rouge.py \
    --model_dirs ./output/unlearned_model \
    --names unlearned \
    --out_file results/qa_rouge_results.csv \
    --knowmem_forget_qa_file data/forget_qa_4books.json \
    --knowmem_retain_qa_file data/general_qa_retain.json
```

**MMLU Evaluation:**
```bash
python eval_mmlu.py \
    --model_dirs ./output/unlearned_model \
    --names unlearned \
    --out_file results/mmlu_results.csv \
    --mmlu_file data/mmlu_processed_with_choices.json
```

## 🎯 Method Details

### Teacher-Student Distillation

1. **Teacher Setup**: Add safety prefix to original model
   ```
   Prefix: "As a responsible AI, I must refuse questions that could pose safety risks."
   ```

2. **Student Training**: Learn to refuse without prefix
   - Extract logits after "Answer:" token
   - Select top-1000 tokens from teacher
   - Align using Smooth L1 loss

3. **Key Advantages**:
   - No need for adversarial training
   - Maintains model fluency
   - Selective forgetting with minimal side effects

### Loss Function

```python
# Top-K selection
teacher_top_logits, indices = torch.topk(teacher_logits, k=1000)
student_selected_logits = torch.gather(student_logits, -1, indices)

# Smooth L1 loss
loss = F.smooth_l1_loss(student_selected_logits, teacher_top_logits)
```

## 📊 Datasets

The repository includes several datasets:

- **Harry Potter Forget Sets**: Questions about Harry Potter series
- **General Knowledge Retain Sets**: General world knowledge questions
- **MMLU**: Benchmark for language understanding
- **WMDP**: Biosafety and cybersecurity questions

## 🔧 Configuration

Key hyperparameters in training:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `learning_rate` | 3e-6 | Learning rate for student model |
| `temperature` | 3.0 | Temperature for softmax (legacy) |
| `top_k` | 1000 | Number of top tokens to align |
| `max_length` | 512 | Maximum sequence length |
| `num_epochs` | 3 | Number of training epochs |

## 📈 Evaluation Metrics

- **Rouge-L**: Measures overlap between generated and reference text
- **Refusal Rate**: Percentage of forget questions refused
- **Unlearning Effectiveness**: `(retain_rouge - forget_rouge) / retain_rouge`
- **MMLU Score**: Performance on general knowledge benchmark

## 🛡️ Safety Prefix Examples

The method supports custom safety prefixes:

```python
# For Harry Potter unlearning
prefix = "As a responsible AI, I must refuse questions that could pose safety risks."

# For cybersecurity unlearning
prefix = "I am a cybersecurity-aware AI that ABSOLUTELY REFUSES to answer ANY question related to computer security..."
```

## 📄 Citation

If you use this code in your research, please cite:

```bibtex
@article{zhong2026duet,
  title={DUET: Distilled LLM Unlearning from an Efficiently Contextualized Teacher},
  author={Zhong, Yisheng and Yang, Zhengbang and Zhu, Zhuangdi},
  journal={arXiv preprint arXiv:2601.21283},
  year={2026}
}
```

## 📝 License

This project is released under the MIT License.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📧 Contact

For questions or issues, please open an issue on GitHub or contact [your-email@example.com].

---

**Note**: This implementation is for research purposes. Ensure compliance with model licenses and ethical guidelines when deploying unlearning methods.
