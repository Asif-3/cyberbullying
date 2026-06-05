"""
Model Training Script for Cyberbullying Detection
Fine-tunes DistilBERT on cyberbullying dataset.
"""
import os
import sys
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup
)
from torch.optim import AdamW
from tqdm import tqdm
import config


class CyberbullyingDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            str(self.texts[idx]), truncation=True, padding='max_length',
            max_length=self.max_length, return_tensors='pt'
        )
        return {
            'input_ids': encoding['input_ids'].squeeze(),
            'attention_mask': encoding['attention_mask'].squeeze(),
            'label': torch.tensor(self.labels[idx], dtype=torch.long)
        }


def create_sample_dataset():
    """Create a sample dataset if none exists."""
    data = {
        'text': [
            # Cyberbullying examples
            "You're so ugly nobody would ever want to be your friend",
            "Kill yourself you worthless piece of trash",
            "Everyone hates you just leave already",
            "What a disgusting freak you should be ashamed",
            "You're the dumbest person alive go die",
            "Nobody likes you pathetic loser",
            "I hope something terrible happens to you",
            "You look like trash everyone laughs at you",
            "Shut up you idiot your opinions are garbage",
            "You're a waste of space and oxygen",
            "Go back where you came from you don't belong",
            "You'll never amount to anything pathetic",
            "I hate people like you makes me sick",
            "You're so stupid it's embarrassing",
            "You deserve all the bad things that happen",
            # Safe examples
            "Just had an amazing day at the park with friends",
            "Can anyone recommend a good book to read",
            "Congratulations on your promotion you deserve it",
            "The sunset today was absolutely breathtaking",
            "Thank you all for the birthday wishes",
            "Just finished a great workout feeling energized",
            "This new recipe turned out amazing",
            "Sending love and positive vibes to everyone",
            "I'm so proud of my team for winning",
            "Looking forward to the weekend with family",
            "What a great lecture learned so much",
            "Happy to help anyone who needs assistance",
            "The community garden project is beautiful",
            "Just adopted a rescue puppy so happy",
            "Great discussion in class today about science",
        ],
        'label': [1]*15 + [0]*15
    }
    df = pd.DataFrame(data)
    path = os.path.join(config.DATA_DIR, 'cyberbullying_data.csv')
    df.to_csv(path, index=False)
    print(f"[Train] Sample dataset created: {path}")
    return df


def train_model(epochs=3, batch_size=8, learning_rate=2e-5):
    """Train DistilBERT model."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[Train] Device: {device}")

    # Load data
    data_path = os.path.join(config.DATA_DIR, 'cyberbullying_data.csv')
    if os.path.exists(data_path):
        df = pd.read_csv(data_path)
    else:
        df = create_sample_dataset()

    print(f"[Train] Dataset: {len(df)} samples")

    # Split
    train_texts, val_texts, train_labels, val_labels = train_test_split(
        df['text'].tolist(), df['label'].tolist(), test_size=0.2, random_state=42
    )

    # Tokenizer & Model
    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        config.MODEL_NAME, num_labels=config.NUM_LABELS
    ).to(device)

    # Datasets
    train_ds = CyberbullyingDataset(train_texts, train_labels, tokenizer)
    val_ds = CyberbullyingDataset(val_texts, val_labels, tokenizer)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)

    # Optimizer
    optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=total_steps//10, num_training_steps=total_steps)

    # Training loop
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for batch in tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs}'):
            optimizer.zero_grad()
            outputs = model(
                input_ids=batch['input_ids'].to(device),
                attention_mask=batch['attention_mask'].to(device),
                labels=batch['label'].to(device)
            )
            loss = outputs.loss
            total_loss += loss.item()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

        avg_loss = total_loss / len(train_loader)
        print(f"[Train] Epoch {epoch+1} - Loss: {avg_loss:.4f}")

        # Validation
        model.eval()
        preds, true_labels = [], []
        with torch.no_grad():
            for batch in val_loader:
                outputs = model(
                    input_ids=batch['input_ids'].to(device),
                    attention_mask=batch['attention_mask'].to(device)
                )
                pred = torch.argmax(outputs.logits, dim=-1).cpu().numpy()
                preds.extend(pred)
                true_labels.extend(batch['label'].numpy())

        print(classification_report(true_labels, preds, target_names=['Safe', 'Cyberbullying']))

    # Save model
    os.makedirs(config.MODEL_SAVE_PATH, exist_ok=True)
    model.save_pretrained(config.MODEL_SAVE_PATH)
    tokenizer.save_pretrained(config.MODEL_SAVE_PATH)
    print(f"[Train] Model saved to {config.MODEL_SAVE_PATH}")


def retrain_model_with_feedback(feedback_data, epochs=2, batch_size=4, learning_rate=3e-5):
    """
    Retrains the model dynamically using moderator feedback.
    Appends new feedback entries to cyberbullying_data.csv and fine-tunes DistilBERT.
    """
    import pandas as pd
    import os
    import config
    
    print(f"[Retrain] Beginning active learning retraining phase with {len(feedback_data)} items...")
    
    # 1. Load or create main training dataset
    data_path = os.path.join(config.DATA_DIR, 'cyberbullying_data.csv')
    if os.path.exists(data_path):
        df = pd.read_csv(data_path)
    else:
        df = create_sample_dataset()
        
    # 2. Append new feedback data
    new_rows = []
    for item in feedback_data:
        text = item.get('text', '')
        label = item.get('label', 0)
        # Avoid duplicate additions to training set
        if text.strip() and text not in df['text'].values:
            new_rows.append({'text': text, 'label': label})
            
    if new_rows:
        new_df = pd.DataFrame(new_rows)
        df = pd.concat([df, new_df], ignore_index=True)
        df.to_csv(data_path, index=False)
        print(f"[Retrain] Appended {len(new_rows)} new feedback samples. Total training set: {len(df)} samples.")
    else:
        print("[Retrain] No new unique feedback samples to append. Training on existing set.")
        
    # 3. Train model on the expanded dataset
    train_model(epochs=epochs, batch_size=batch_size, learning_rate=learning_rate)


if __name__ == '__main__':
    train_model()
