import json
import torch
from torch.utils.data import DataLoader, Dataset
from torch.optim import AdamW
from transformers import GPT2LMHeadModel, GPT2Tokenizer, get_linear_schedule_with_warmup

class EmailDataset(Dataset):
    def __init__(self, data, tokenizer, max_length=512):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        prompt = item['prompt']
        response = item['response']

        full_text = f"Prompt: {prompt}\nResponse: {response}<|endoftext|>"

        encoding = self.tokenizer(
            full_text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )

        input_ids = encoding['input_ids'].squeeze()
        attention_mask = encoding['attention_mask'].squeeze()

        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': input_ids.clone()
        }

def collate_fn(batch):
    input_ids = torch.stack([item['input_ids'] for item in batch])
    attention_mask = torch.stack([item['attention_mask'] for item in batch])
    labels = torch.stack([item['labels'] for item in batch])

    return {
        'input_ids': input_ids,
        'attention_mask': attention_mask,
        'labels': labels
    }

def fine_tune_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model_name = "gpt2"
    tokenizer = GPT2Tokenizer.from_pretrained(model_name)
    model = GPT2LMHeadModel.from_pretrained(model_name)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model.to(device)

    sample_data = [
        {"prompt": "Write a polite email declining a job offer.", "response": "Dear [Hiring Manager], Thank you for the opportunity to join your team. After careful consideration, I have decided to pursue another opportunity that aligns more closely with my career goals. I appreciate the time you invested in the interview process and wish you success in finding the right candidate. Best regards, [Your Name]"},
        {"prompt": "Draft a follow-up email after an interview.", "response": "Dear [Name], I truly appreciated the chance to speak with you yesterday about the [Position] role. Our conversation reinforced my enthusiasm for the opportunity and the company's mission. I'm excited about the possibility of contributing to your team and look forward to hearing about next steps. Please let me know if you need any additional information from me. Best regards, [Your Name]"},
        {"prompt": "Compose a professional email requesting a meeting.", "response": "Dear [Recipient], I hope this email finds you well. I would like to schedule a meeting to discuss [specific topic/project]. I believe a brief conversation would be valuable to align on objectives and next steps. Would you be available for a 30-minute meeting sometime next week? I'm flexible with timing and can accommodate your schedule. Thank you for your consideration. Best regards, [Your Name]"},
        {"prompt": "Write an email apologizing for a delayed response.", "response": "Dear [Name], I apologize for my delayed response to your email. I have been managing several urgent projects, but that is no excuse for not getting back to you sooner. I have reviewed your message and would like to discuss the details further. Would you be available for a call this week? Thank you for your patience. Best regards, [Your Name]"},
        {"prompt": "Draft an email confirming a meeting.", "response": "Dear [Name], I am writing to confirm our meeting scheduled for [Date] at [Time]. We will meet at [Location/Platform] to discuss [Topic]. I have attached the agenda for your review. Please let me know if you need to make any changes to the schedule or if you have any questions beforehand. Looking forward to our conversation. Best regards, [Your Name]"},
        {"prompt": "Write an email requesting project updates.", "response": "Dear [Team/Name], I hope you are doing well. I wanted to check in on the progress of [Project Name]. Could you please provide an update on the current status, any challenges you've encountered, and the expected timeline for completion? This information will help me better support the project and communicate progress to stakeholders. Thank you for your hard work on this initiative. Best regards, [Your Name]"}
    ]

    dataset = EmailDataset(sample_data, tokenizer)
    dataloader = DataLoader(
        dataset,
        batch_size=2,
        shuffle=True,
        collate_fn=collate_fn
    )

    optimizer = AdamW(model.parameters(), lr=5e-5, weight_decay=0.01)

    num_epochs = 3
    num_training_steps = len(dataloader) * num_epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.1 * num_training_steps),
        num_training_steps=num_training_steps
    )

    model.train()

    for epoch in range(num_epochs):
        total_loss = 0

        for batch_idx, batch in enumerate(dataloader):
            optimizer.zero_grad()

            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )

            loss = outputs.loss
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()
            scheduler.step()

            total_loss += loss.item()

            if batch_idx % 2 == 0:
                print(f"Epoch {epoch+1}/{num_epochs}, Batch {batch_idx}/{len(dataloader)}, Loss: {loss.item():.4f}")

        avg_loss = total_loss / len(dataloader)
        print(f"Epoch {epoch+1} completed. Average Loss: {avg_loss:.4f}")

    output_dir = "./fine_tuned_gpt"
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    print(f"Model saved to {output_dir}")
    return {"status": "success", "final_loss": avg_loss, "output_dir": output_dir}

def generate_sample(prompt):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model_dir = "./fine_tuned_gpt"

    try:
        tokenizer = GPT2Tokenizer.from_pretrained(model_dir)
        model = GPT2LMHeadModel.from_pretrained(model_dir)
        print("Using fine-tuned model")
    except:
        print("Fine-tuned model not found. Using base model.")
        tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
        model = GPT2LMHeadModel.from_pretrained("gpt2")

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model.to(device)
    model.eval()

    input_text = f"Prompt: {prompt}\nResponse:"
    input_ids = tokenizer.encode(input_text, return_tensors='pt').to(device)

    with torch.no_grad():
        output = model.generate(
            input_ids,
            max_length=input_ids.shape[1] + 100,
            num_return_sequences=1,
            temperature=0.8,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
            attention_mask=torch.ones_like(input_ids)
        )

    generated_text = tokenizer.decode(output[0], skip_special_tokens=True)
    response = generated_text[len(input_text):].strip()

    return {"prompt": prompt, "response": response}

if __name__ == "__main__":
    print("Starting fine-tuning...")
    result = fine_tune_model()
    print(f"Training completed: {result}")

    print("\nTesting the model...")
    test_prompt = "Write a professional email requesting a project update"
    sample_result = generate_sample(test_prompt)
    print(f"Sample generation: {sample_result}")

    print("\nDone!")