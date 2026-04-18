import torch, yaml, os
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader, random_split
from transformers import GPT2Tokenizer
import torch.nn as nn

from protovlm.utils import save_loss_plot
from protovlm.dataset import ProtoDataset
from protovlm.protovlm import ProtoVLM

# 1. Setup Configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("USING DEVICE: ", device)

tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
tokenizer.pad_token = tokenizer.eos_token
scaler = GradScaler() 

def load_config():
    with open('config.yaml', 'r') as file:
        return yaml.safe_load(file)

def train_one_epoch(model, train_loader, optimizer, criterion):
    model.train()
    total_loss = 0
    
    for batch in train_loader:
        images = batch['image'].to(device)
        input_ids = batch['input_ids'].to(device)
        labels = batch['labels'].to(device)

        optimizer.zero_grad()

        with autocast(device_type='cuda'):
            logits = model(images, input_ids) 
            
            # Alignment for CrossEntropy:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels.contiguous()
            
            loss = criterion(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        
    return total_loss / len(train_loader)

if __name__ == "__main__":
    config = load_config()
    
    # 1. Instantiate the Model
    model = ProtoVLM(projection_dim=config['model']['projection_dim'])
    
    # If you want to continue from checkpoint v2 (GPT-2 768dim), adjust the path below
    checkpoint_path = "data/model-v2/leafnet_v2_epoch_5.pth"
    try:
        model.projector.load_state_dict(torch.load(checkpoint_path, map_location=device))
        print(f"--> Checkpoint '{checkpoint_path}' loaded! Continuing training...")
    except FileNotFoundError:
        print("--> Checkpoint not found or incompatible. Starting new training.")
    
    # 2. Define Optimizer and Loss
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=float(config['train']['lr']))
    criterion = nn.CrossEntropyLoss(ignore_index=-100) # Use standard ignore index

    # 3. Dataset Preparation
    label_to_caption = config["dataset"].get("label_to_caption", None)
    full_dataset = ProtoDataset(root_dir=config['dataset']['root_dir'], label2caption=label_to_caption)
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size

    train_subset, _ = random_split(full_dataset, [train_size, val_size])

    # 4. DataLoader
    train_loader = DataLoader(train_subset, batch_size=config['train']['batch_size'], shuffle=True, num_workers=0)

    # 5. Training Loop
    epochs = config['train'].get('epochs', 5)
    save_dir = "data/model-v2-reverted"
    os.makedirs(save_dir, exist_ok=True)
    
    print(f"Starting training (GPT-2): {epochs} epochs.")

    for epoch in range(epochs):
        loss_avg = train_one_epoch(model, train_loader, optimizer, criterion)

        print(f"Epoch {epoch+1}/{epochs} | Average Loss: {loss_avg:.4f}")

        try:
            save_loss_plot(loss_avg, filename="training_loss.png")
        except Exception as e:
            print(f"Error saving plot: {e}")

        save_path = os.path.join(save_dir, f"leafnet_v2_reverted_epoch_{epoch+1}.pth")
        torch.save(model.state_dict(), save_path)
        print(f"Full model checkpoint saved: {save_path}")

    print("Training finished!")
