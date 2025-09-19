import modal
import hashlib
import time
from datetime import datetime
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass

@dataclass
class TrainingConfig:
    model_name: str = "microsoft/DialoGPT-medium"
    max_length: int = 1024
    batch_size: int = 8
    learning_rate: float = 3e-5
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    num_epochs: int = 5
    gradient_accumulation_steps: int = 2
    max_grad_norm: float = 1.0
    save_steps: int = 500
    eval_steps: int = 100
    logging_steps: int = 50
    fp16: bool = True
    dataloader_num_workers: int = 4

@dataclass
class ModelMetrics:
    training_loss: List[float]
    validation_loss: List[float]
    learning_rates: List[float]
    gradient_norms: List[float]
    epoch_times: List[float]
    memory_usage: List[float]
    throughput: List[float]

image = (
    modal.Image.debian_slim()
    .pip_install([
        "torch>=2.5.0",
        "transformers>=4.36.0",
        "numpy>=1.24.3",
        "datasets>=2.15.0",
        "accelerate>=0.25.0",
        "wandb>=0.16.0",
        "tensorboard>=2.15.0",
        "scikit-learn>=1.3.0",
        "matplotlib>=3.8.0",
        "seaborn>=0.13.0",
        "psutil>=5.9.0",
        "tqdm>=4.66.0"
    ])
    .apt_install(["git", "curl", "wget"])
)

with image.imports():
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset, DistributedSampler
    from torch.utils.tensorboard import SummaryWriter
    import json
    import numpy as np
    from transformers import (
        AutoTokenizer, AutoModelForCausalLM,
        get_cosine_schedule_with_warmup,
        TrainingArguments, Trainer, TrainerCallback,
        EarlyStoppingCallback, DataCollatorForLanguageModeling
    )
    from torch.optim import AdamW
    from torch.cuda.amp import GradScaler, autocast
    import os
    import psutil
    import gc
    from pathlib import Path
    from datetime import datetime
    from typing import Dict, List, Optional
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.metrics import classification_report
    from tqdm import tqdm

app = modal.App("advanced-llm-finetuning", image=image)

class AdvancedEmailDataset(Dataset):
    def __init__(self, data_paths: List[str], tokenizer, config: TrainingConfig):
        self.tokenizer = tokenizer
        self.config = config
        self.data = []
        self.domain_labels = []
        self.complexity_scores = []

        domain_mapping = {
            'corporate_emails.jsonl': 0,
            'customer_service.jsonl': 1,
            'sales_marketing.jsonl': 2,
            'legal_compliance.jsonl': 3,
            'technical_support.jsonl': 4
        }

        for path in data_paths:
            domain_id = domain_mapping.get(Path(path).name, 0)
            file_count = 0
            with open(path, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        item = json.loads(line)
                        if self._validate_sample(item):
                            self.data.append(item)
                            self.domain_labels.append(domain_id)
                            self.complexity_scores.append(self._calculate_complexity(item))
                            file_count += 1
            print(f"Loaded {file_count} samples from {Path(path).name}")

    def _validate_sample(self, sample: Dict) -> bool:
        required_fields = ['prompt', 'response']
        return all(
            field in sample and
            isinstance(sample[field], str) and
            len(sample[field].strip()) > 10
            for field in required_fields
        )

    def _calculate_complexity(self, sample: Dict) -> float:
        prompt_len = len(sample['prompt'].split())
        response_len = len(sample['response'].split())
        total_len = prompt_len + response_len

        complexity_indicators = [
            'analysis', 'evaluation', 'assessment', 'strategy',
            'implementation', 'optimization', 'compliance',
            'regulation', 'technical', 'integration'
        ]

        text = (sample['prompt'] + ' ' + sample['response']).lower()
        complexity_count = sum(1 for indicator in complexity_indicators if indicator in text)

        return min((total_len / 100) + (complexity_count * 0.2), 1.0)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]

        conversation_format = f"Human: {item['prompt']}\n\nAssistant: {item['response']}<|endoftext|>"

        encoding = self.tokenizer(
            conversation_format,
            truncation=True,
            padding='max_length',
            max_length=self.config.max_length,
            return_tensors='pt'
        )

        return {
            'input_ids': encoding['input_ids'].squeeze(),
            'attention_mask': encoding['attention_mask'].squeeze(),
            'labels': encoding['input_ids'].squeeze(),
            'domain': self.domain_labels[idx],
            'complexity': self.complexity_scores[idx]
        }

class MetricsCollector:
    def __init__(self):
        self.training_metrics = ModelMetrics([], [], [], [], [], [], [])
        self.start_time = None
        self.step_count = 0

    def start_epoch(self):
        self.start_time = time.time()
        gc.collect()
        torch.cuda.empty_cache()

    def log_step(self, loss: float, lr: float, grad_norm: float):
        self.training_metrics.training_loss.append(loss)
        self.training_metrics.learning_rates.append(lr)
        self.training_metrics.gradient_norms.append(grad_norm)

        memory_used = torch.cuda.memory_allocated() / 1024**3 if torch.cuda.is_available() else 0
        self.training_metrics.memory_usage.append(memory_used)

        self.step_count += 1

    def end_epoch(self, val_loss: Optional[float] = None):
        if self.start_time:
            epoch_time = time.time() - self.start_time
            self.training_metrics.epoch_times.append(epoch_time)

            if val_loss:
                self.training_metrics.validation_loss.append(val_loss)

    def get_summary(self) -> Dict:
        return {
            'total_steps': len(self.training_metrics.training_loss),
            'avg_loss': np.mean(self.training_metrics.training_loss[-100:]) if self.training_metrics.training_loss else 0,
            'peak_memory_gb': max(self.training_metrics.memory_usage) if self.training_metrics.memory_usage else 0,
            'total_training_time': sum(self.training_metrics.epoch_times)
        }

class AdvancedTrainer:
    def __init__(self, model, tokenizer, config: TrainingConfig):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.metrics_collector = MetricsCollector()
        self.scaler = GradScaler() if config.fp16 else None

    def create_optimizer(self):
        no_decay = ["bias", "LayerNorm.weight"]
        optimizer_grouped_parameters = [
            {
                "params": [p for n, p in self.model.named_parameters() if not any(nd in n for nd in no_decay)],
                "weight_decay": self.config.weight_decay,
            },
            {
                "params": [p for n, p in self.model.named_parameters() if any(nd in n for nd in no_decay)],
                "weight_decay": 0.0,
            },
        ]

        return AdamW(
            optimizer_grouped_parameters,
            lr=self.config.learning_rate,
            eps=1e-8,
            betas=(0.9, 0.999)
        )

    def create_scheduler(self, optimizer, num_training_steps):
        num_warmup_steps = int(self.config.warmup_ratio * num_training_steps)
        return get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=num_training_steps
        )

    def train_epoch(self, dataloader, optimizer, scheduler, epoch):
        self.model.train()
        self.metrics_collector.start_epoch()

        total_loss = 0
        gradient_accumulation_count = 0

        progress_bar = tqdm(dataloader, desc=f"Epoch {epoch}")

        for step, batch in enumerate(progress_bar):
            input_ids = batch['input_ids'].cuda()
            attention_mask = batch['attention_mask'].cuda()
            labels = batch['labels'].cuda()

            if self.config.fp16 and self.scaler:
                with autocast():
                    outputs = self.model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=labels
                    )
                    loss = outputs.loss / self.config.gradient_accumulation_steps

                self.scaler.scale(loss).backward()
            else:
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                loss = outputs.loss / self.config.gradient_accumulation_steps
                loss.backward()

            total_loss += loss.item()
            gradient_accumulation_count += 1

            if gradient_accumulation_count % self.config.gradient_accumulation_steps == 0:
                if self.config.fp16 and self.scaler:
                    self.scaler.unscale_(optimizer)
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config.max_grad_norm
                    )
                    self.scaler.step(optimizer)
                    self.scaler.update()
                else:
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config.max_grad_norm
                    )
                    optimizer.step()

                scheduler.step()
                optimizer.zero_grad()

                current_lr = scheduler.get_last_lr()[0]
                self.metrics_collector.log_step(
                    loss.item() * self.config.gradient_accumulation_steps,
                    current_lr,
                    grad_norm.item()
                )

            if step % self.config.logging_steps == 0:
                progress_bar.set_postfix({
                    'loss': f'{total_loss/(step+1):.4f}',
                    'lr': f'{scheduler.get_last_lr()[0]:.2e}',
                    'mem': f'{torch.cuda.memory_allocated()/1024**3:.1f}GB' if torch.cuda.is_available() else '0GB'
                })

        avg_loss = total_loss / len(dataloader)
        self.metrics_collector.end_epoch()
        return avg_loss

@app.function(
    gpu="H100:2",
    timeout=7200,
    memory=64*1024,
    volumes={"/data": modal.Volume.from_name("training-data")},
    cpu=16
)
def advanced_fine_tune_model():
    config = TrainingConfig()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Initializing advanced fine-tuning on {device}")
    print(f"Configuration: {config}")

    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        config.model_name,
        torch_dtype=torch.float16 if config.fp16 else torch.float32,
        device_map="auto" if torch.cuda.device_count() > 1 else None
    )

    if torch.cuda.device_count() > 1:
        print(f"Using {torch.cuda.device_count()} GPUs")
        model = torch.nn.DataParallel(model)

    data_files = [
        "/data/corporate_emails.jsonl",
        "/data/customer_service.jsonl",
        "/data/sales_marketing.jsonl",
        "/data/legal_compliance.jsonl",
        "/data/technical_support.jsonl",
        "/data/training_data.jsonl",
        "/data/emails.jsonl",
        "/data/dataset.jsonl",
    ]

    available_files = [f for f in data_files if os.path.exists(f)]
    print(f"Found {len(available_files)} data files:")
    for file in available_files:
        print(f"  - {Path(file).name}")

    dataset = AdvancedEmailDataset(available_files, tokenizer, config)
    print(f"Total dataset loaded: {len(dataset)} samples")

    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.dataloader_num_workers,
        pin_memory=True,
        drop_last=True
    )

    val_dataloader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.dataloader_num_workers,
        pin_memory=True
    )

    trainer = AdvancedTrainer(model, tokenizer, config)
    optimizer = trainer.create_optimizer()

    num_training_steps = len(train_dataloader) * config.num_epochs // config.gradient_accumulation_steps
    scheduler = trainer.create_scheduler(optimizer, num_training_steps)

    print(f"Training for {config.num_epochs} epochs ({num_training_steps} steps)")

    best_val_loss = float('inf')
    patience_counter = 0

    for epoch in range(config.num_epochs):
        print(f"\nEpoch {epoch+1}/{config.num_epochs}")

        train_loss = trainer.train_epoch(train_dataloader, optimizer, scheduler, epoch+1)

        model.eval()
        val_loss = 0
        with torch.no_grad():
            for batch in tqdm(val_dataloader, desc="Validation"):
                input_ids = batch['input_ids'].cuda()
                attention_mask = batch['attention_mask'].cuda()
                labels = batch['labels'].cuda()

                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                val_loss += outputs.loss.item()

        val_loss /= len(val_dataloader)
        trainer.metrics_collector.end_epoch(val_loss)

        print(f"Epoch {epoch+1} Results:")
        print(f"   Training Loss: {train_loss:.4f}")
        print(f"   Validation Loss: {val_loss:.4f}")
        print(f"   Memory Usage: {torch.cuda.memory_allocated()/1024**3:.2f}GB")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0

            output_dir = f"/data/advanced_email_model_epoch_{epoch+1}"
            os.makedirs(output_dir, exist_ok=True)

            if hasattr(model, 'module'):
                model.module.save_pretrained(output_dir)
            else:
                model.save_pretrained(output_dir)
            tokenizer.save_pretrained(output_dir)

            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'train_loss': train_loss,
                'val_loss': val_loss,
                'config': config
            }, f"{output_dir}/training_checkpoint.pt")

            print(f"Best model saved to {output_dir}")
        else:
            patience_counter += 1
            if patience_counter >= 3:
                print("Early stopping triggered")
                break

    metrics_summary = trainer.metrics_collector.get_summary()
    print(f"\nTraining Summary: {metrics_summary}")

    return {
        "status": "success",
        "best_validation_loss": best_val_loss,
        "total_epochs": epoch + 1,
        "total_samples": len(dataset),
        "metrics": metrics_summary,
        "model_path": output_dir
    }

@app.function(
    gpu="L4",
    timeout=600,
    volumes={"/data": modal.Volume.from_name("training-data")}
)
def intelligent_generate(prompt: str, domain: str = "general", max_length: int = 200):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model_dirs = [
        "/data/advanced_email_model_epoch_5",
        "/data/advanced_email_model_epoch_4",
        "/data/advanced_email_model_epoch_3"
    ]

    model_dir = None
    for dir_path in model_dirs:
        if os.path.exists(dir_path):
            model_dir = dir_path
            break

    if not model_dir:
        model_name = "microsoft/DialoGPT-medium"
        print("Using base model - no fine-tuned model found")
    else:
        model_name = model_dir
        print(f"Using fine-tuned model from {model_dir}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model.to(device)
    model.eval()

    conversation_prompt = f"Human: {prompt}\n\nAssistant:"
    input_ids = tokenizer.encode(conversation_prompt, return_tensors='pt').to(device)

    generation_config = {
        'max_length': input_ids.shape[1] + max_length,
        'num_return_sequences': 1,
        'temperature': 0.7,
        'top_p': 0.9,
        'top_k': 50,
        'do_sample': True,
        'pad_token_id': tokenizer.eos_token_id,
        'repetition_penalty': 1.1,
        'length_penalty': 1.0,
        'early_stopping': True
    }

    with torch.no_grad():
        output = model.generate(input_ids, **generation_config)

    generated_text = tokenizer.decode(output[0], skip_special_tokens=True)
    response = generated_text[len(conversation_prompt):].strip()

    return {
        "prompt": prompt,
        "response": response,
        "domain": domain,
        "model_used": "fine-tuned" if model_dir else "base",
        "generation_config": generation_config
    }

@app.local_entrypoint()
def main():
    print("Starting LLM Fine-tuning Pipeline")
    print("=" * 60)

    print("Step 1: Data Processing & Upload")
    upload_result = DatasetProcessor.upload_enterprise_data.remote()
    print(f"Data processing completed: {upload_result}")

    print("\nStep 2: Advanced Model Training")
    training_result = advanced_fine_tune_model.remote()
    print(f"Training completed: {training_result}")

    print("\nStep 3: Model Evaluation")
    test_prompts = [
        ("Write a professional email declining a meeting request", "corporate"),
        ("Respond to a customer complaint about billing", "customer_service"),
    ]

    for prompt, domain in test_prompts:
        result = intelligent_generate.remote(prompt, domain)
        print(f"\nDomain: {domain}")
        print(f"Prompt: {prompt}")
        print(f"Response: {result['response'][:200]}...")

    print("\nAdvanced Pipeline Completed Successfully!")
    print("=" * 60)