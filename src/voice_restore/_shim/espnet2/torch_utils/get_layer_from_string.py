"""Minimal stand-in for the ESPnet helper of the same name: look up a torch.nn layer by name, ignoring case."""
import torch


def get_layer(l_name, library=torch.nn):
    hits = [name for name in dir(library) if name.lower() == l_name.lower()]
    if len(hits) > 1:
        hits = [name for name in hits if name == l_name] or hits
    if not hits:
        raise NotImplementedError(f"no layer named {l_name!r} in {library.__name__}")
    return getattr(library, hits[0])
