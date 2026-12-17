"""ComfyUI custom nodes for ObsSplat continuous space-time video super-resolution."""

if __package__:
    from .nodes import (
        NODE_CLASS_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS,
        ObsSplatLoader,
        ObsSplatUpscale,
        ObsSplatUpscaleROI,
    )
else:
    from nodes import (
        NODE_CLASS_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS,
        ObsSplatLoader,
        ObsSplatUpscale,
        ObsSplatUpscaleROI,
    )

__version__ = "0.1.1"

__all__ = [
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
    "ObsSplatLoader",
    "ObsSplatUpscale",
    "ObsSplatUpscaleROI",
    "__version__",
]
