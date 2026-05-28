import torch
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import numpy as np

# Cache for the loaded model and processor
_model = None
_processor = None
_device = None

def get_device():
    global _device
    if _device is None:
        _device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"CLIP using device: {_device}")
    return _device

def load_clip_model():
    """Lazy-loads and caches the CLIP model and processor."""
    global _model, _processor
    if _model is None or _processor is None:
        device = get_device()
        model_name = "openai/clip-vit-base-patch32"
        print(f"Loading CLIP model '{model_name}'...")
        _processor = CLIPProcessor.from_pretrained(model_name)
        _model = CLIPModel.from_pretrained(model_name).to(device)
        _model.eval()
        print("CLIP model loaded successfully.")
    return _model, _processor

def get_image_embedding(image):
    """
    Generates a normalized 512-dimensional embedding vector for a given PIL Image.
    
    Args:
        image (PIL.Image.Image or str): A PIL Image instance or path to an image.
        
    Returns:
        np.ndarray: A 512-dimensional float32 vector, normalized to unit length.
    """
    if isinstance(image, str):
        image = Image.open(image).convert("RGB")
    elif not isinstance(image, Image.Image):
        raise ValueError("Input must be a PIL Image or an image file path.")

    model, processor = load_clip_model()
    device = get_device()

    # Preprocess image and convert to tensor
    inputs = processor(images=image, return_tensors="pt").to(device)

    with torch.no_grad():
        # Get visual embeddings
        outputs = model.get_image_features(**inputs)
        # Check if the output is a tuple/object rather than a tensor directly
        if hasattr(outputs, "image_embeds"):
            image_features = outputs.image_embeds
        elif hasattr(outputs, "pooler_output"):
            image_features = outputs.pooler_output
        elif isinstance(outputs, torch.Tensor):
            image_features = outputs
        else:
            # Fallback/extract the first element if it behaves like a tuple or has dictionary keys
            image_features = outputs[0] if isinstance(outputs, (list, tuple)) else outputs

        # Normalize to unit vector (L2 norm)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        # Convert to numpy array
        embedding = image_features.cpu().numpy()[0]

    return embedding.astype(np.float32)

if __name__ == "__main__":
    # Test execution
    print("Testing CLIP Embedder...")
    try:
        # Create a dummy image
        dummy_img = Image.new("RGB", (224, 224), color=(100, 100, 200))
        vector = get_image_embedding(dummy_img)
        print(f"Embedding shape: {vector.shape}")
        print(f"Embedding L2 norm (should be ~1.0): {np.linalg.norm(vector)}")
    except Exception as e:
        print(f"Failed to load/run CLIP model (this is normal if packages are still installing): {e}")
