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

        # Tokenization
        tokens = self.tokenizer(
            self.label2caption[class_name], 
            padding='max_length', 
            truncation=True, 
            max_length=32, 
            return_tensors="pt"
        )
        
        return {
            "image": image,
            "caption": self.label2caption[class_name],
            "input_ids": tokens.input_ids.squeeze(0),
            "attention_mask": tokens.attention_mask.squeeze(0)
        }
