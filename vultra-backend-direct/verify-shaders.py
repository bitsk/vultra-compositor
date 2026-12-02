#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Fingerprint Direct GLSL inputs or verify every compiled module in its shipped executable."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile

def fragment_blend(data):
    words = struct.unpack(f"<{len(data)//4}I", data)
    outputs, decorations = set(), {}
    offset = 5
    while offset < len(words):
        length, opcode = divmod(words[offset], 65536)
        if length < 1 or offset + length > len(words):
            raise ValueError("malformed SPIR-V instruction")
        operands = words[offset+1:offset+length]
        if opcode == 59 and operands[2] == 3:  # OpVariable Output
            outputs.add(operands[1])
        if opcode == 71 and operands[1] in (30, 32):  # Location, Index
            decorations.setdefault(operands[0], {})[operands[1]] = operands[2]
        offset += length
    colours = sorted((d[30], d.get(32, 0)) for var, d in decorations.items()
                     if var in outputs and 30 in d)
    if colours == [(0, 0)]:
        return "overwrite"
    if colours == [(0, 0), (0, 1)]:
        return "dual_source"
    raise ValueError(f"unsupported fragment outputs {colours}")


root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
action = parser.add_mutually_exclusive_group(required=True)
action.add_argument("--fingerprint", action="store_true")
action.add_argument("executable", nargs="?", type=Path)
parser.add_argument("--report", type=Path)
args = parser.parse_args()

compiler = shutil.which(os.environ.get("GLSLANG_VALIDATOR", "glslangValidator"))
if not compiler:
    parser.exit(1, "glslangValidator is required to verify the Direct shaders\n")
rules = root / "shader-programs.txt"
digest = hashlib.sha256()
inputs = [root / "build.rs", rules, *sorted((root / "shaders").iterdir())]
for source in inputs:
    if source.is_file():
        digest.update(source.name.encode() + b"\0" + hashlib.sha256(source.read_bytes()).digest())
compiler_hash = hashlib.sha256(Path(compiler).read_bytes())
digest.update(compiler_hash.digest())
key = digest.hexdigest()
if args.fingerprint:
    print(key)
    raise SystemExit(0)

elf = args.executable.read_bytes()
if elf[:4] != b"\x7fELF":
    parser.exit(1, "expected a Direct ELF executable\n")
modules = {}
with tempfile.TemporaryDirectory(prefix="vultra-direct-spv-") as directory:
    reference = Path(directory) / "reference.spv"
    for line in rules.read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        program, source, *flags = line.split()
        subprocess.run([compiler, "-V", "--target-env", "vulkan1.1", *flags,
                        "-o", reference, root / "shaders" / source],
                       check=True, stdout=subprocess.PIPE)
        data = reference.read_bytes()
        offset = elf.find(data)
        if offset < 0:
            parser.exit(1, f"Direct ELF lacks the exact compiled module {program}\n")
        modules[program] = {"sha256": hashlib.sha256(data).hexdigest(),
                            "bytes": len(data), "elf_offset": offset}
        if source.endswith(".frag"):
            blend = fragment_blend(data)
            if source in ("atw.frag", "atw_focus.frag") and blend != "overwrite":
                parser.exit(1, f"focus/history scan must overwrite: {program}\n")
            modules[program]["blend"] = blend
report = {"elf_sha256": hashlib.sha256(elf).hexdigest(), "input_sha256": key,
          "glslang_sha256": compiler_hash.hexdigest(), "modules": modules}
if args.report:
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
print(f"Verified {len(modules)} Direct shader modules in ELF {report['elf_sha256']}")
