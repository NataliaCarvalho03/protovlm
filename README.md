# ProtoVLM

<p align="center">
  <img src="assets/protovlm-logo.png" alt="ProtoVLM Logo" width="400">
</p>

ProtoVLM is a minimalist, general-purpose Vision-Language Model (VLM) architecture. Its modular design allows it to be adapted for a wide range of visual-textual tasks. It combines the visual perception of **VGG16** with the linguistic power of **GPT-2** through a trainable projection layer.

## 🧠 Architecture

The model follows a modular design:
- **Vision Encoder (The "Eye"):** VGG16 (pretrained on ImageNet) extracts high-level visual features from images.
- **Projector (The "Translator"):** A Multi-Layer Perceptron (MLP) that maps visual features (4096 dimensions) into the LLM's embedding space (768 dimensions).
- **Language Model (The "Brain"):** GPT-2, which receives the visual tokens and generates descriptive captions.

To ensure efficient training, the Vision Encoder and LLM are frozen, and only the Projector is trained to align visual and textual features.

## 🛠️ Project Structure

- `main.py`: The entry point for training the model.
- `inference.py`: Script to run predictions on single images.
- `config.yaml`: Centralized configuration for hyperparameters, paths, and labels.
- `protovlm/`:
    - `protovlm.py`: Core architecture definition.
    - `dataset.py`: Custom dataset loader for leaf images and captions.
    - `utils.py`: Training utilities, including real-time loss plotting.
- `data/`: Directory for storing datasets and model checkpoints.

## 🚀 Getting Started

### Prerequisites

Ensure you have the dependencies installed. It is recommended to use the provided virtual environment:

```bash
source venv/bin/activate
pip install -r requirements.txt # If available, otherwise check main.py imports
```

### Training

To start training the model, configure your dataset path in `config.yaml` and run:

```bash
python main.py
```

Training loss will be logged and a plot will be saved as `training_loss.png` after each epoch.

### Inference

To generate a caption for a leaf image:

```bash
python inference.py --image path/to/leaf.jpg --prompt "This leaf is" --checkpoint data/model-v2-reverted/leafnet_v2_reverted_epoch_1.pth
```

## 📊 Dataset

The project is configured to work with the **PlantVillage** dataset, mapping specific disease labels to descriptive English captions defined in `config.yaml`.

## 📝 License

This project is for educational purposes in the field of Computer Vision and Natural Language Processing.
