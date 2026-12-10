"""Storage CLI."""
import argparse
from dataclasses import asdict
import json
from .format import pack_files, convert_legacy, open_pxmap, verify_pxmap, unpack_pxmap


def main():
    p = argparse.ArgumentParser(prog="pixelmap", description="PXMAP v1.0 storage tools")
    sub = p.add_subparsers(dest="command", required=True)
    pack = sub.add_parser("pack", help="pack exact bytes")
    pack.add_argument("output")
    pack.add_argument("inputs", nargs="+")
    convert = sub.add_parser("convert-legacy", help="preserve legacy pages")
    convert.add_argument("root")
    convert.add_argument("output")
    for cmd in (pack, convert):
        cmd.add_argument("--region-pages", type=int, default=256)
        cmd.add_argument("--overwrite", action="store_true")
    for name in ("inspect", "verify"):
        sub.add_parser(name).add_argument("path")
    unpack = sub.add_parser("unpack")
    unpack.add_argument("path")
    unpack.add_argument("output")
    a = p.parse_args()
    if a.command == "pack":
        print(pack_files(a.output, a.inputs, region_pages=a.region_pages, overwrite=a.overwrite))
    elif a.command == "convert-legacy":
        print(convert_legacy(a.root, a.output, region_pages=a.region_pages, overwrite=a.overwrite))
    elif a.command in ("inspect", "verify"):
        info = verify_pxmap(a.path) if a.command == "verify" else open_pxmap(a.path).info
        print(json.dumps(dict(asdict(info), payload_bytes=info.payload_bytes,
                              overhead_bytes=info.overhead_bytes,
                              verified=a.command == "verify"), indent=2))
    else:
        print(unpack_pxmap(a.path, a.output))
