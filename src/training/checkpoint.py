"""Persist projector training state and export projector weights."""

import json

import torch


def _save_atomic(payload, path):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


class ProjectorCheckpoints:
    def __init__(self, output, model, optimizer, scaler, settings):
        self.output = output
        self.model = model
        self.optimizer = optimizer
        self.scaler = scaler
        self.model_id = settings["model_id"]
        self.model_revision = settings["model_revision"]
        self.last_path = output / "last.pt"

    def start(self, splits, resume):
        if not resume:
            with (self.output / "splits.json").open("x", encoding="utf-8") as file:
                json.dump(splits, file, indent=2, ensure_ascii=False)
            return {
                "epoch": 0,
                "offset": 0,
                "step": 0,
                "updates": 0,
                "best_val_loss": float("inf"),
                "pending_validation": False,
            }

        checkpoint = torch.load(self.last_path, map_location="cpu", weights_only=True)
        self.model.projector.load_state_dict(checkpoint["projector"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.scaler.load_state_dict(checkpoint["scaler"])
        torch.set_rng_state(checkpoint["torch_rng"])
        if self.model.fp16:
            torch.cuda.set_rng_state(checkpoint["cuda_rng"], self.model.device)
        return checkpoint["state"]

    def save_progress(self, state):
        _save_atomic(
            {
                "state": state,
                "projector": self.model.projector.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "scaler": self.scaler.state_dict(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(self.model.device) if self.model.fp16 else None,
            },
            self.last_path,
        )

    def export_projector(self, step, val_loss):
        _save_atomic(
            {
                "model_id": self.model_id,
                "model_revision": self.model_revision,
                "projector": self.model.projector.state_dict(),
                "step": step,
                "val_loss": val_loss,
            },
            self.output / "projector.pt",
        )
