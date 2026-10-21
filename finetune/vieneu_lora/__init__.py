"""LoRA fine-tuning for VieNeu-TTS v3 Turbo.

Three small modules, all built on the inference classes shipped in the ``vieneu`` SDK:

* :mod:`.data`  — turns (phones, codes, per-clip speaker embedding) rows into the
  2-D token sequences the model reads (no in-context reference), and pads a batch.
* :mod:`.model` — teacher-forcing forward pass + loss for the v3 Turbo network.
* :mod:`.lora`  — attach LoRA adapters (PEFT), save / load / merge them.
"""
# Keep dataset preparation torch-free: importing .utils must not import training.
from importlib import import_module

__all__ = [
    "V3TurboLoraDataset", "collate_batch", "load_rows",
    "compute_loss", "forward_train",
    "attach_lora", "lora_state_dict", "merge_lora_into", "save_adapter", "load_adapter",
]

def __getattr__(name):
    modules = {"V3TurboLoraDataset": "data", "collate_batch": "data", "load_rows": "data",
               "compute_loss": "model", "forward_train": "model",
               **{n: "lora" for n in __all__[5:]}}
    if name not in modules:
        raise AttributeError(name)
    value = getattr(import_module(f".{modules[name]}", __name__), name)
    globals()[name] = value
    return value
