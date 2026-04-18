import torch
import torch.nn as nn
from torchvision import models
from transformers import GPT2LMHeadModel

class ProtoVLM(nn.Module):
    def __init__(self, projection_dim=768):
        super().__init__()
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # 1. VGG16 Configuration (The "Eye")
        vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
        self.vision_features = vgg.features.to(self.device)
        self.avgpool = vgg.avgpool.to(self.device)
        self.vision_classifier = vgg.classifier[:-1].to(self.device)

        # 2. GPT-2 Configuration (The "Brain")
        self.llm = GPT2LMHeadModel.from_pretrained('gpt2').to(self.device)
        
        # 3. The Projector (The "Translator")
        # We project from 4096 (VGG) to 768 (GPT-2)
        self.projector = nn.Sequential(
            nn.Linear(4096, projection_dim),
            nn.GELU(),
            nn.Linear(projection_dim, projection_dim)
        ).to(self.device)
        
        # --- APPLYING SELECTIVE UNFREEZING ---
        # 1. Freeze everything by default
        for param in self.parameters():
            param.requires_grad = False
            
        # 2. Unfreeze the Projector (The "Translator")
        for param in self.projector.parameters():
            param.requires_grad = True

        # 3. Unfreeze the last 2 layers of GPT-2 (The "Brain's specific knowledge")
        # GPT-2 small has 12 layers (0 to 11)
        for block in self.llm.transformer.h[-2:]:
            for param in block.parameters():
                param.requires_grad = True

        # 4. Unfreeze the LM Head (The "Voice")
        for param in self.llm.lm_head.parameters():
            param.requires_grad = True

    def forward(self, images, input_ids):
        # 1. Visual Feature Extraction
        with torch.no_grad():
            images = images.to(self.device)
            x = self.vision_features(images)
            x = self.avgpool(x)
            x = torch.flatten(x, 1)
            visual_features = self.vision_classifier(x) # [batch, 4096]
        
        # 2. Projection
        image_embeddings = self.projector(visual_features) # [batch, 768]
        image_embeddings = image_embeddings.unsqueeze(1) # [batch, 1, 768]
        
        # 3. Text Embedding
        text_embeddings = self.llm.transformer.wte(input_ids) # [batch, seq_len, 768]
        
        # 4. Concatenate Image + Text
        full_embeddings = torch.cat((image_embeddings, text_embeddings), dim=1)
        
        # 5. LLM Processing
        output = self.llm(inputs_embeds=full_embeddings)
        return output.logits
