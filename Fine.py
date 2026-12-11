from pathlib import Path
import shutil

import torch
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

from Data import dataset

project_dir = Path(__file__).resolve().parent
model_path = project_dir
output_dir = project_dir / "qwen-0.5b-finetuned"
adapter_dir = project_dir / "qwen-0.5b-final-adapter"

use_cuda = torch.cuda.is_available()
use_bf16 = use_cuda and torch.cuda.is_bf16_supported()
use_fp16 = use_cuda and not use_bf16
model_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if use_fp16 else torch.float32)

tokenizer = AutoTokenizer.from_pretrained(model_path)
# Align EOS with ChatML and keep pad_token separate so EOS isn't masked out
tokenizer.eos_token = "<|im_end|>"
tokenizer.pad_token = "<|fim_pad|>"

im_start_id = tokenizer.convert_tokens_to_ids("<|im_start|>")
im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")

model = AutoModelForCausalLM.from_pretrained(model_path, dtype=model_dtype)
model.config.eos_token_id = tokenizer.eos_token_id
model.config.pad_token_id = tokenizer.pad_token_id
model.to("cuda" if use_cuda else "cpu")

peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    # Train ChatML turn-boundary embeddings/lm_head rows on the base model so <|im_end|> fires reliably
    trainable_token_indices={"embed_tokens": [im_start_id, im_end_id], "lm_head": [im_start_id, im_end_id]},
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)


class StandardLossSFTTrainer(SFTTrainer):
    """Use standard Trainer loss so TrainableTokensWrapper on lm_head is supported."""

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        inputs["use_cache"] = False
        return super(SFTTrainer, self).compute_loss(
            model,
            inputs,
            return_outputs=return_outputs,
            num_items_in_batch=num_items_in_batch,
        )


if output_dir.exists():
    shutil.rmtree(output_dir)

training_args = SFTConfig(
    output_dir=str(output_dir),
    per_device_train_batch_size=4,
    gradient_accumulation_steps=2,
    learning_rate=3e-4,
    lr_scheduler_type="cosine",
    num_train_epochs=3,
    warmup_steps=10,
    logging_steps=10,
    bf16=use_bf16,
    fp16=use_fp16,
    save_strategy="epoch",
    save_total_limit=1,
    max_length=512,
    eos_token="<|im_end|>",
)

trainer = StandardLossSFTTrainer(
    model=model,
    train_dataset=dataset,
    processing_class=tokenizer,
    args=training_args,
    peft_config=peft_config,
)

trainer.train()
trainer.save_model(str(adapter_dir))
tokenizer.save_pretrained(str(adapter_dir))
