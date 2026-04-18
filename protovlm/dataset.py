import json
from torchvision import datasets, transforms
from torch.utils.data import Dataset
from transformers import GPT2Tokenizer

# 1. Transformations for VGG16 (Standard ImageNet size)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


# 2. Wrapper to transform Labels into Text
class ProtoDataset(Dataset):
    def __init__(self, root_dir, label2caption=None, transform=transform):
        self.data = datasets.ImageFolder(root=root_dir, transform=transform)
        self.classes = self.data.classes
        self.label2caption = label2caption
        
        # Reverting to GPT-2 Tokenizer
        self.tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
        self.tokenizer.pad_token = self.tokenizer.eos_token

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        image, label_idx = self.data[idx]
        class_name = self.classes[label_idx]

        # Append EOS token so the model learns when to stop
        caption = self.label2caption[class_name] + self.tokenizer.eos_token

        # Tokenization
        tokens = self.tokenizer(
            caption, 
            padding='max_length', 
            truncation=True, 
            max_length=64, 
            return_tensors="pt"
        )

        input_ids = tokens.input_ids.squeeze(0)
        attention_mask = tokens.attention_mask.squeeze(0)

        # Create labels: we want the loss to ignore padding tokens (-100)
        # but NOT ignore the EOS token.
        labels = input_ids.clone()
        labels[attention_mask == 0] = -100 
        
        # Mask the prompt "Diagnosis: " so the model doesn't waste loss on it
        # "Diagnosis:" is usually 2 tokens in GPT-2 (Diagn + osis + :)
        # We search for the first few tokens and mask them
        prompt_ids = self.tokenizer.encode("Diagnosis:", add_special_tokens=False)
        for i in range(len(prompt_ids)):
            if i < len(labels) and labels[i] == prompt_ids[i]:
                labels[i] = -100
        
        return {
            "image": image,
            "caption": caption,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels
        }
