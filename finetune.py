import modal

app = modal.App("simple-finetuning")

image = modal.Image.debian_slim().pip_install([
    "torch", "transformers", "datasets", "accelerate"
])

@app.function(
    image=image,
    gpu="H100",
    timeout=7200,
    volumes={"/data": modal.Volume.from_name("training-data")}
)
def train_model():
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments
    from datasets import Dataset
    import json
    import os
    import warnings
    warnings.filterwarnings("ignore")

    print("Loading model and tokenizer...")
    model_name = "microsoft/DialoGPT-medium"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    data_files = [
        "/data/corporate_emails.jsonl",
        "/data/customer_service.jsonl",
        "/data/sales_marketing.jsonl",
        "/data/legal_compliance.jsonl",
        "/data/technical_support.jsonl",
        "/data/training_data.jsonl",
        "/data/emails.jsonl",
        "/data/dataset.jsonl"
    ]

    all_data = []
    for file_path in data_files:
        if os.path.exists(file_path):
            with open(file_path, 'r') as f:
                for line in f:
                    if line.strip():
                        data = json.loads(line)
                        if 'prompt' in data and 'response' in data:
                            text = f"Human: {data['prompt']}\nAssistant: {data['response']}"
                            all_data.append({"text": text})
            print(f"Loaded {file_path}")

    if not all_data:
        print("No data found, creating sample data...")
        all_data = [{"text": "Human: Hello\nAssistant: Hi there!"} for _ in range(100)]

    print(f"Total samples: {len(all_data)}")

    def tokenize_function(examples):
        encodings = tokenizer(examples["text"], truncation=True, padding="max_length", max_length=512)
        encodings["labels"] = encodings["input_ids"].copy()
        return encodings

    dataset = Dataset.from_list(all_data)
    tokenized_dataset = dataset.map(tokenize_function, batched=True)

    training_args = TrainingArguments(
        output_dir="/data/model_output",
        per_device_train_batch_size=8,
        num_train_epochs=3,
        logging_steps=10,
        save_steps=500,
        save_strategy="steps",
        resume_from_checkpoint=True,
        learning_rate=5e-5
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset,
        tokenizer=tokenizer
    )

    print("Starting training...")
    trainer.train()

    print("Saving model...")
    trainer.save_model("/data/final_model")

    return {"status": "success", "samples": len(all_data)}

@app.function(
    image=image,
    gpu="L4",
    volumes={"/data": modal.Volume.from_name("training-data")}
)
def generate_text(prompt: str):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    import os

    model_path = "/data/final_model"
    if os.path.exists(model_path):
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForCausalLM.from_pretrained(model_path)
        print("Using fine-tuned model")
    else:
        tokenizer = AutoTokenizer.from_pretrained("microsoft/DialoGPT-medium")
        model = AutoModelForCausalLM.from_pretrained("microsoft/DialoGPT-medium")
        print("Using base model")

    input_text = f"Human: {prompt}\nAssistant:"
    inputs = tokenizer.encode(input_text, return_tensors="pt")

    with torch.no_grad():
        outputs = model.generate(
            inputs,
            max_length=inputs.shape[1] + 100,
            temperature=0.7,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )

    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return response[len(input_text):]

@app.function(
    image=image,
    volumes={"/data": modal.Volume.from_name("training-data")}
)
def download_model():
    import os
    import tarfile

    model_path = "/data/final_model"
    if not os.path.exists(model_path):
        return {"error": "Model not found"}

    # Create tar archive of the model
    tar_path = "/data/model.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tar:
        tar.add(model_path, arcname="model")

    # Read the tar file
    with open(tar_path, "rb") as f:
        model_data = f.read()

    return {"model_data": model_data, "size": len(model_data)}

@app.function(
    image=image,
    gpu="H100",
    volumes={"/data": modal.Volume.from_name("training-data")}
)
def test_finetuned_model(prompt: str):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    import os

    model_path = "/data/final_model"
    if not os.path.exists(model_path):
        return {"error": "Fine-tuned model not found"}

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    input_text = f"Human: {prompt}\nAssistant:"
    inputs = tokenizer.encode(input_text, return_tensors="pt")

    with torch.no_grad():
        outputs = model.generate(
            inputs,
            max_length=inputs.shape[1] + 150,
            temperature=0.7,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
            attention_mask=torch.ones_like(inputs)
        )

    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return {"prompt": prompt, "response": response[len(input_text):].strip()}

@app.local_entrypoint()
def main():
    import os

    print("Starting simple fine-tuning...")

    vol = modal.Volume.from_name("training-data")

    print("Uploading data files...")
    try:
        with vol.batch_upload() as batch:
            data_files = [
                "corporate_emails.jsonl",
                "customer_service.jsonl",
                "sales_marketing.jsonl",
                "legal_compliance.jsonl",
                "technical_support.jsonl",
                "training_data.jsonl",
                "emails.jsonl",
                "dataset.jsonl"
            ]

            for filename in data_files:
                if os.path.exists(filename):
                    batch.put_file(filename, f"/{filename}")
                    print(f"Uploaded {filename}")
    except FileExistsError:
        print("Files already exist in volume, skipping upload")

    print("Training model...")
    result = train_model.remote()
    print(f"Training result: {result}")

    print("Testing fine-tuned model...")
    test_result = test_finetuned_model.remote("Write a professional email")
    print(f"Fine-tuned response: {test_result}")

    print("Done!")

@app.local_entrypoint()
def download():
    print("Downloading trained model...")
    result = download_model.remote()

    if "error" in result:
        print(f"Error: {result['error']}")
        return

    with open("trained_model.tar.gz", "wb") as f:
        f.write(result["model_data"])

    print(f"Model downloaded as 'trained_model.tar.gz' ({result['size']} bytes)")
    print("Extract with: tar -xzf trained_model.tar.gz")

@app.local_entrypoint()
def test(prompt: str = "Write a professional email"):
    print(f"Testing with prompt: '{prompt}'")
    result = test_finetuned_model.remote(prompt)

    if "error" in result:
        print(f"Error: {result['error']}")
        return

    print(f"\nPrompt: {result['prompt']}")
    print(f"Response: {result['response']}")

@app.local_entrypoint()
def serve():
    print("Starting model server...")
    print("Model server ready! Use generate_text.remote('your prompt') to test")
    print("Or call test_finetuned_model.remote('your prompt') for the fine-tuned version")