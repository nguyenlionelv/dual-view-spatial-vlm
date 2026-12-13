"""Persist training state and export the selected module's best weights."""

import json

import torch


def _save_atomic(payload, path):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


class TrainingCheckpoints:
    def __init__(self, output, model, optimizer, scaler, settings):
        self.output = output
        self.model = model
        self.optimizer = optimizer
        self.scaler = scaler
        self.module = model.trainable_module
        self.module_key = model.checkpoint_key
        self.metadata = {name: settings[name] for name in model.checkpoint_fields}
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
        self.module.load_state_dict(checkpoint[self.module_key])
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
                self.module_key: self.module.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "scaler": self.scaler.state_dict(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(self.model.device) if self.model.fp16 else None,
            },
            self.last_path,
        )

    def export_weights(self, step, val_loss):
        _save_atomic(
            {
                **self.metadata,
                self.module_key: self.module.state_dict(),
                "step": step,
                "val_loss": val_loss,
            },
            self.output / f"{self.module_key}.pt",
        )
