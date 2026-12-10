"""PixelMap: uncompressed, addressable RGB dataset storage."""
from .core import PixelMap, PreparedPlan, write_pixelmap, PAGE_BYTES, PAGE_PIXELS

__all__ = ["PixelMap", "PreparedPlan", "write_pixelmap", "PAGE_BYTES", "PAGE_PIXELS"]
__version__ = "0.4.0"
