"""Avito buyer maximum price extraction package."""

from avito_price.data import VERTICALS, load_dataset
from avito_price.metrics import compute_macro_f1

__all__ = ["VERTICALS", "compute_macro_f1", "load_dataset"]
__version__ = "0.1.0"
