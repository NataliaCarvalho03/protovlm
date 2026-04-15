import torch
import argparse
from PIL import Image
from torchvision import transforms
from transformers import GPT2Tokenizer
from leafnet_mini.protovlm import ProtoVLM

def run_inference(image_path, prompt, model_path="leafnet_v1_epoch_5.pth"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Running on ", device)
    
    # 1. Load Tokenizer and Model
    tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
    tokenizer.pad_token = tokenizer.eos_token
    
    model = ProtoVLM().to(device)
    
    # Load projector weights (the "Translator")
    try:
        model.projector.load_state_dict(torch.load(model_path, map_location=device))
        print(f"Weights loaded from: {model_path}")
    except FileNotFoundError:
        print(f"Warning: File {model_path} not found. Using random weights in the projector.")

    model.eval()

    # 2. Process the Image
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    image = Image.open(image_path).convert('RGB')
    image_tensor = transform(image).unsqueeze(0).to(device)

    # 3. Tokenize the Prompt
    input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)

    # 4. VLM Generation
    # Since ProtoVLM's forward is customized, we need to inject the image manually.
    # However, to use HF's .generate(), we need a small hack or 
    # run the loop manually. Let's run via inputs_embeds for maximum compatibility.
    
    with torch.no_grad():
        # Visual Feature Extraction and Projection
        v_feat = model.vision_features(image_tensor)
        v_feat = model.avgpool(v_feat)
        v_feat = torch.flatten(v_feat, 1)
        v_feat = model.vision_classifier(v_feat)
        
        img_embeds = model.projector(v_feat).unsqueeze(1) # [1, 1, 768]
        
        # Text Embeddings
        text_embeds = model.llm.transformer.wte(input_ids) # [1, seq_len, 768]
        
        # Initial Concatenation
        full_embeds = torch.cat((img_embeds, text_embeds), dim=1)
        
        # Generate tokens (max_new_tokens defines the response length)
        output_ids = model.llm.generate(
            inputs_embeds=full_embeds,
            max_new_tokens=20,           # Reduced: training sentences are short
            num_beams=3,                # Fewer search paths avoid "hallucination"
            no_repeat_ngram_size=2,
            early_stopping=True,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id, # Ensures it stops at the end of the sentence
            temperature=0.10,            # Makes the response more focused and less random
            do_sample=True              # Necessary to use temperature
        )

    # 5. Decode and Print
    generated_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    print("\n" + "="*30)
    print(f"PROMPT: {prompt}")
    print(f"MODEL OUTPUT: {generated_text}")
    print("="*30)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ProtoVLM Inference (VLM)")
    parser.add_argument("--image", type=str, required=True, help="Path to the leaf image")
    parser.add_argument("--prompt", type=str, default="This leaf is", help="Text prompt to start the caption")
    parser.add_argument("--checkpoint", type=str, default="leafnet_v1_epoch_5.pth", help="Path to the projector's .pth file")
    
    args = parser.parse_args()
    run_inference(args.image, args.prompt, args.checkpoint)
