
import torch
import torch.nn as nn
import unittest
from unittest.mock import MagicMock

# Mock classes to simulate the environment
class MockModel(nn.Module):
    def __init__(self):
        super().__init__()
    
    def encode(self, x, modality, x_depth=None):
        if modality == "rgbd":
            if x_depth is None:
                raise ValueError("Depth missing")
            return torch.zeros(x.shape[0], 128)
        return torch.zeros(x.shape[0], 128)
        
    def eval(self):
        pass
        
    def to(self, device):
        pass

class TestEvalLogic(unittest.TestCase):
    def test_rgbd_logic(self):
        # Setup
        model = MockModel()
        device = "cpu"
        
        # Simulate batch
        batch_size = 2
        batch = {
            "rgb": torch.randn(batch_size, 3, 224, 224),
            "depth": torch.randn(batch_size, 1, 224, 224),
            "gallery_id": ["1", "2"],
            "path": ["a", "b"]
        }
        
        # Copied logic from eval_generate.py (modified part)
        query_mod = "rgbd"
        gallery_mod = "rgbd"
        
        query_embeds = []
        gallery_embeds = []
        
        def _to_tensor_list(key):
            x = batch[key]
            if isinstance(x, list):
                return torch.stack(x).to(device)
            return x.to(device)

        def _get_inputs(modality):
            if modality == "rgbd":
                return _to_tensor_list("rgb"), _to_tensor_list("depth")
            return _to_tensor_list(modality), None

        has_query = query_mod in batch
        if query_mod == "rgbd":
            has_query = "rgb" in batch and "depth" in batch

        has_gallery = gallery_mod in batch
        if gallery_mod == "rgbd":
            has_gallery = "rgb" in batch and "depth" in batch

        if has_query:
            x, d = _get_inputs(query_mod)
            out = model.encode(x, query_mod, x_depth=d)
            query_embeds.append(out)
            
        if has_gallery:
            x, d = _get_inputs(gallery_mod)
            out = model.encode(x, gallery_mod, x_depth=d)
            gallery_embeds.append(out)
            
        # Assertions
        self.assertTrue(has_query)
        self.assertTrue(has_gallery)
        self.assertEqual(len(query_embeds), 1)
        self.assertEqual(len(gallery_embeds), 1)
        print("Test passed!")

if __name__ == "__main__":
    unittest.main()
