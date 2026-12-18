"""Memory-conservative FP16 LoRA SFT pilot for a 4 GB CUDA GPU."""
import argparse, json
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

PROMPT = 'Extract Hindi named entities (PER, ORG, LOC). Return only JSON: {"entities":[{"text":"...","type":"PER"}]}. Sentence: '

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default="configs/local-gtx1650.json"); a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
    if not torch.cuda.is_available(): raise SystemExit("CUDA GPU not available. Install CUDA-enabled PyTorch and verify drivers.")
    print("GPU:", torch.cuda.get_device_name(0), "VRAM GiB:", round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2))
    model_id = cfg["model_id"]
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16, low_cpu_mem_usage=True)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model = get_peft_model(model, LoraConfig(r=cfg["lora_rank"], lora_alpha=cfg["lora_alpha"], lora_dropout=cfg["lora_dropout"], target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], task_type="CAUSAL_LM"))
    rows = [json.loads(line) for line in Path("data/processed/train.jsonl").open(encoding="utf-8")]
    eval_rows = [json.loads(line) for line in Path("data/processed/validation.jsonl").open(encoding="utf-8")]
    rows = rows[:cfg["train_limit"]]
    def encode(row):
        prompt = PROMPT + row["sentence"] + "\nJSON:"
        answer = json.dumps({"entities": row["entities"]}, ensure_ascii=False)
        enc = tok(prompt + answer + tok.eos_token, truncation=True, max_length=cfg["max_length"], padding="max_length")
        prompt_len = min(len(tok(prompt, truncation=True, max_length=cfg["max_length"])["input_ids"]), cfg["max_length"])
        enc["labels"] = [-100] * prompt_len + enc["input_ids"][prompt_len:]
        enc["labels"] = [x if m else -100 for x, m in zip(enc["labels"], enc["attention_mask"])]
        return enc
    ds = Dataset.from_list(rows).map(encode, remove_columns=["sentence", "entities"])
    val_ds = Dataset.from_list(eval_rows[:cfg.get("eval_limit", 1000)]).map(encode, remove_columns=["sentence", "entities"])
    args = TrainingArguments(output_dir=cfg["output_dir"], num_train_epochs=cfg["epochs"], learning_rate=cfg["learning_rate"], per_device_train_batch_size=1, per_device_eval_batch_size=1, gradient_accumulation_steps=cfg["gradient_accumulation_steps"], fp16=True, gradient_checkpointing=True, optim="adamw_torch", logging_steps=10, eval_strategy="epoch", save_strategy="epoch", load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False, report_to="none", dataloader_num_workers=0, seed=cfg["seed"])
    Trainer(model=model, args=args, train_dataset=ds, eval_dataset=val_ds).train()
    model.save_pretrained(cfg["output_dir"]); tok.save_pretrained(cfg["output_dir"])

if __name__ == "__main__": main()
