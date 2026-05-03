import os
from transformers import T5Tokenizer, T5ForConditionalGeneration, Trainer, TrainingArguments
from datasets import Dataset
import torch

def fine_tune_demonstration():
    """
    Demonstrates the fine-tuning process on a dummy dataset.
    Saves the fine-tuned model locally.
    """
    print("Initializing fine-tuning demonstration...")
    
    # 1. Load Pre-trained Model and Tokenizer
    model_name = "t5-small"
    tokenizer = T5Tokenizer.from_pretrained(model_name)
    model = T5ForConditionalGeneration.from_pretrained(model_name)
    
    # 2. Create a Dummy Dataset
    # In a real project, you would load a CSV or JSON file here.
    data = {
        "text": [
            "The quick brown fox jumps over the lazy dog.",
            "Artificial intelligence is transforming the way we work and live.",
            "Deep learning is a subset of machine learning based on neural networks."
        ],
        "summary": [
            "A fox jumps over a dog.",
            "AI is changing everything.",
            "Deep learning uses neural networks."
        ]
    }
    dataset = Dataset.from_dict(data)
    
    # 3. Preprocessing (Tokenization)
    def preprocess_function(examples):
        inputs = ["summarize: " + doc for doc in examples["text"]]
        model_inputs = tokenizer(inputs, max_length=128, truncation=True, padding="max_length")
        
        # New way to tokenize labels
        labels = tokenizer(text_target=examples["summary"], max_length=32, truncation=True, padding="max_length")
            
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs
    
    tokenized_dataset = dataset.map(preprocess_function, batched=True)
    
    # 4. Define Training Arguments
    training_args = TrainingArguments(
        output_dir="./results",
        num_train_epochs=1,          # Small number for demo
        per_device_train_batch_size=2,
        save_steps=10,
        save_total_limit=1,
        logging_dir='./logs',
        report_to="none"            # Disable external logging
    )
    
    # 5. Initialize Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset,
    )
    
    # 6. Run Training
    print("Starting training...")
    trainer.train()
    
    # 7. Save the model locally
    save_path = "./saved_model"
    model.save_pretrained(save_path)
    tokenizer.save_pretrained(save_path)
    print(f"Model saved locally to {save_path}")

if __name__ == "__main__":
    fine_tune_demonstration()
