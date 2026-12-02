#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Fingerprint Direct GLSL inputs or verify every compiled module in its shipped executable."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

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
report = {"elf_sha256": hashlib.sha256(elf).hexdigest(), "input_sha256": key,
          "glslang_sha256": compiler_hash.hexdigest(), "modules": modules}
if args.report:
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
print(f"Verified {len(modules)} Direct shader modules in ELF {report['elf_sha256']}")
