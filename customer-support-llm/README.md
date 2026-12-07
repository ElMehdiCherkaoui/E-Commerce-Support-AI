# Customer Support LLM

## Model
Qwen/Qwen2.5-1.5B-Instruct

## Dataset
Bitext Customer Support LLM Chatbot Training Dataset

## Notebook execution order

1. 01_data_preprocessing.ipynb
2. 02_transformer_and_baseline.ipynb
3. 03_lora_finetuning.ipynb
4. 04_qlora_finetuning.ipynb
5. 05_evaluation_and_vllm.ipynb

## Objectives
- Dataset preprocessing
- Transformer architecture
- Base model evaluation
- LoRA fine-tuning
- QLoRA 4-bit fine-tuning
- BLEU, ROUGE and BERTScore
- Human evaluation
- vLLM inference optimization

## Processed dataset handoff

Notebook 01 saves train, validation, and test splits as a Hugging Face `DatasetDict` in `data/processed/customer_support_dataset`. Run Notebook 01 from this project folder before loading it. Notebook 02 can load the saved splits with:

```python
from datasets import load_from_disk

processed_dataset = load_from_disk("data/processed/customer_support_dataset")
train_dataset = processed_dataset["train"]
validation_dataset = processed_dataset["validation"]
test_dataset = processed_dataset["test"]
```
