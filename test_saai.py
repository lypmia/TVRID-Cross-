
import torch
from utils.models import SAAI, ReIDLightning

def test_saai_model():
    print("Testing SAAI Model...")
    batch_size = 2
    seq_len = 5
    h, w = 224, 224
    embedding_size = 128
    
    # Create dummy inputs
    rgb = torch.randn(batch_size, seq_len, 3, h, w)
    depth = torch.randn(batch_size, seq_len, 1, h, w)
    
    model = SAAI(embedding_size=embedding_size, rgb_weights=None)
    print("Model initialized.")
    
    # Forward pass
    fused, rgb_emb, depth_emb, _, _ = model(rgb, depth)
    print(f"Output shape: {fused.shape}")
    
    expected_shape = (batch_size, embedding_size)
    assert fused.shape == expected_shape, f"Expected {expected_shape}, got {fused.shape}"
    assert rgb_emb.shape == expected_shape, f"Expected {expected_shape}, got {rgb_emb.shape}"
    assert depth_emb.shape == expected_shape, f"Expected {expected_shape}, got {depth_emb.shape}"
    print("Forward pass successful.")

def test_reid_lightning_saai():
    print("\nTesting ReIDLightning with SAAI...")
    embedding_size = 128
    model = ReIDLightning(
        embedding_size=embedding_size,
        anchor_modality="rgbd",
        positive_modality="rgbd",
        negative_modality="rgbd",
        rgb_weights=None
    )
    
    batch_size = 2
    seq_len = 5
    h, w = 224, 224
    
    anchor = {
        "rgb": torch.randn(batch_size, seq_len, 3, h, w),
        "depth": torch.randn(batch_size, seq_len, 1, h, w)
    }
    positive = {
        "rgb": torch.randn(batch_size, seq_len, 3, h, w),
        "depth": torch.randn(batch_size, seq_len, 1, h, w)
    }
    negative = {
        "rgb": torch.randn(batch_size, seq_len, 3, h, w),
        "depth": torch.randn(batch_size, seq_len, 1, h, w)
    }
    
    batch = {
        "anchor": anchor,
        "positive": positive,
        "negative": negative
    }
    
    # Test training step
    loss = model.training_step(batch, 0)
    print(f"Training step loss: {loss}")
    
    # Test validation step
    model.validation_step(batch, 0)
    print("Validation step successful.")

if __name__ == "__main__":
    test_saai_model()
    test_reid_lightning_saai()
