"""Physics-based silver-halide crystal and multi-process (E-6/C-41) film simulation package."""

from importlib.metadata import PackageNotFoundError, version

from src.pipeline import DevelopConfig, DevelopResult, FilmPipeline
from src.utils.stocks import (
    FilmStock,
    ProcessProfile,
    get_process_profile,
    list_stock_names,
    load_stock,
)

try:
    __version__ = version("filmsim")
except PackageNotFoundError:
    __version__ = "0.0.0+unknown"

__all__ = [
    "__version__",
    "DevelopConfig",
    "DevelopResult",
    "FilmPipeline",
    "FilmStock",
    "ProcessProfile",
    "get_process_profile",
    "list_stock_names",
    "load_stock",
]
