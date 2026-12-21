"""Minimal local brain. Uses torch model if available, else a stub."""
import os
try:
    import torch
    from model import TinyLLM
    HAS_MODEL = True
except Exception:
    HAS_MODEL = False
    TinyLLM = None

class LocalBrain:
    def __init__(self):
        self.model = None
        self.ready = False
        if HAS_MODEL:
            try:
                self.model = TinyLLM(vocab_size=256, dim=64, n_layers=2, n_heads=4, max_seq=128)
                self.model.eval()
                self.ready = True
            except Exception:
                self.ready = False

    def status(self):
        return "local model ready" if self.ready else "local model unavailable (torch or model.py missing)"

    def think(self, observation: str) -> str:
        if not self.ready:
            return "no-local-model"
        try:
            ids = torch.tensor([[min(ord(c), 255) for c in observation[:32]]], dtype=torch.long)
            with torch.no_grad():
                logits = self.model(ids)
            return "local-forward-ok"
        except Exception as e:
            return "local-error: " + str(e)[:60]
