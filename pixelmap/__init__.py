"""PixelMap: uncompressed, addressable RGB dataset storage."""
from .core import PixelMap, PreparedPlan, write_pixelmap, PAGE_BYTES, PAGE_PIXELS

__all__ = ["PixelMap", "PreparedPlan", "write_pixelmap", "PAGE_BYTES", "PAGE_PIXELS"]
from .format import (FormatInfo, MappedPixelMap, write_pxmap, open_pxmap,
                     verify_pxmap, convert_legacy, pack_files, unpack_pxmap)
__all__ += ["FormatInfo", "MappedPixelMap", "write_pxmap", "open_pxmap",
            "verify_pxmap", "convert_legacy", "pack_files", "unpack_pxmap"]
__version__ = "0.5.0"
