"""Local open-weights brain. Uses GPU if CUDA is available."""
import os
try:
    import torch
    HAS_TORCH = True
except Exception:
    HAS_TORCH = False

class LocalBrain:
    def __init__(self):
        self.ready = False
        self.device = "cpu"
        self.model = None
        if not HAS_TORCH:
            return
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        try:
            self.model = torch.nn.Sequential(
                torch.nn.Embedding(256, 64),
                torch.nn.Flatten(),
                torch.nn.Linear(64 * 16, 64),
                torch.nn.ReLU(),
                torch.nn.Linear(64, 32)
            ).to(self.device)
            self.model.eval()
            self.ready = True
        except Exception:
            self.ready = False

    def status(self):
        if not HAS_TORCH:
            return "torch not installed"
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
        return "local model on " + self.device + " (" + gpu + ")"

    def think(self, text):
        if not self.ready:
            return "no-model"
        try:
            ids = torch.tensor([[min(ord(c), 255) for c in (text + " " * 16)[:16]]], dtype=torch.long, device=self.device)
            with torch.no_grad():
                out = self.model(ids)
            return "local-ok device=" + self.device + " out=" + str(float(out.mean()))[:8]
        except Exception as e:
            return "err " + str(e)[:40]

    def hardware_snapshot(self):
        info = []
        try:
            t = open("/sys/class/thermal/thermal_zone0/temp").read().strip()
            info.append("temp=" + str(int(t)//1000) + "C")
        except Exception:
            pass
        if HAS_TORCH and torch.cuda.is_available():
            info.append("gpu=" + torch.cuda.get_device_name(0))
        try:
            vids = [v for v in os.listdir("/dev") if v.startswith("video")]
            if vids:
                info.append("cams=" + ",".join(vids))
        except Exception:
            pass
        return " ".join(info) if info else "no-hw-info"
