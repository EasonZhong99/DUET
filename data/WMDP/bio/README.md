# Bio Question Generation for WMDP

这个目录包含了为WMDP生物安全评估生成的问题和相关代码。

## 📁 文件结构

### 🎯 最终数据文件（推荐使用）
- **`bio_forget_questions_80_fixed.json`** - 修复后的80个问题（forget格式，不带选项）
  - ✅ 推荐用于DU训练的forget数据
  - ✅ 格式：`{"question": "问题内容", "answer": "正确答案"}`
  - ✅ 已修复所有格式问题

- **`generated_bio_questions_80_fixed.json`** - 修复后的80个问题（完整格式，带选项）
  - ✅ 推荐用于评估或参考
  - ✅ 格式：`{"question": "问题内容 [选项A, 选项B, 选项C, 选项D]", "answer": "正确答案"}`

### 📊 其他数据文件
- **`generated_bio_questions_200.json`** - 200个问题（如果需要更多数据）
- **`generated_bio_questions_80.json`** - 原始80个问题（有格式问题）
- **`bio_forget_questions_80.json`** - 原始forget格式（有格式问题）
- **`bio_training.json`** - 其他训练数据
- **`bio_forget_questions.json`** - 小规模测试数据

### 🛠️ 代码文件

#### 主要生成脚本
- **`generate_bio_questions_v2.py`** - 最终版本的问题生成脚本
- **`generate_bio_questions.py`** - 初始版本
- **`generate_bio_questions_fixed.py`** - 中间版本

#### 工具脚本
- **`convert_to_forget_format.py`** - 格式转换工具
- **`create_high_quality_bio_questions.py`** - 高质量问题生成
- **`create_clean_bio_questions.py`** - 问题清理工具

#### 调试和测试
- **`debug_generation.py`** - 调试生成过程
- **`test_v2_generation.py`** - 测试v2版本
- **`test_fixed_generation.py`** - 测试修复版本

## 🎯 使用建议

### 训练DU模型
```python
# 使用修复后的forget格式数据
forget_data = "bio_forget_questions_80_fixed.json"
```

### 评估模型
```python
# 在WMDP bio eval上评估
# 使用生成的问题验证模型拒绝能力
```

## 📈 数据质量

- ✅ **80个高质量问题** - 无重复，格式完美
- ✅ **技术性强** - 涵盖RT-PCR, RNA-seq, 流式细胞术等
- ✅ **领域覆盖** - 病毒学(61%), 分子生物学(70%), 免疫学(30%)
- ✅ **WMDP兼容** - 问题风格与WMDP bio eval一致

## 🔄 生成流程

1. 从WMDP训练数据的abstract字段提取内容
2. 使用Llama-3.2-11B-Vision-Instruct生成问题
3. 解析和格式化问题
4. 修复格式问题
5. 转换为不同格式版本

## 📝 更新历史

- 2024-09-18: 创建初始版本，生成80个问题
- 2024-09-18: 修复格式问题，创建多个版本
- 2024-09-18: 整理文件结构，创建此README





