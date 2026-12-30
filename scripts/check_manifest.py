#!/usr/bin/env python3
"""Build or verify SHA-256 manifest.json for the PC-2231 repository."""
import hashlib
import json
import os
import sys

if (not __debug__) or os.environ.get("PYTHONOPTIMIZE", "0") not in ("", "0"):
    sys.stderr.write("ERROR: refusing to run under -O / PYTHONOPTIMIZE\n")
    sys.exit(2)

EXCLUDE_PREFIXES = (".git/", "trace/")
EXCLUDE_EXACT = {"manifest.json", "split_ll_ed", "split_ll_bethe"}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_files():
    files = []
    for root, dirs, fnames in os.walk("."):
        dirs[:] = sorted(d for d in dirs if d != ".git" and d != "__pycache__")
        for fn in sorted(fnames):
            rel = os.path.normpath(os.path.join(root, fn))
            if rel in EXCLUDE_EXACT:
                continue
            if any(rel.startswith(p) for p in EXCLUDE_PREFIXES):
                continue
            if fn.endswith((".pyc", ".pyo", ".o")):
                continue
            files.append(rel)
    return sorted(files)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "verify"
    if mode == "build":
        entries = {}
        for rel in collect_files():
            entries[rel] = sha256_file(rel)
        manifest = {"problem": "PC-2231", "file_count": len(entries), "sha256": entries}
        with open("manifest.json", "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, sort_keys=True)
            f.write("\n")
        print(f"MANIFEST_BUILT count={len(entries)}")
        return 0
    if mode == "verify":
        if not os.path.exists("manifest.json"):
            sys.stderr.write("ERROR: manifest.json missing\n")
            return 1
        with open("manifest.json", encoding="utf-8") as f:
            manifest = json.load(f)
        recorded = manifest["sha256"]
        actual_files = collect_files()
        if sorted(recorded.keys()) != actual_files:
            missing = sorted(set(recorded.keys()) - set(actual_files))
            extra = sorted(set(actual_files) - set(recorded.keys()))
            sys.stderr.write(f"ERROR: manifest file mismatch missing={missing} extra={extra}\n")
            return 1
        for rel, exp_h in recorded.items():
            got_h = sha256_file(rel)
            if got_h != exp_h:
                sys.stderr.write(f"ERROR: SHA-256 mismatch on {rel}\n")
                return 1
        print(f"MANIFEST_OK count={len(recorded)}")
        return 0
    sys.stderr.write(f"Unknown mode: {mode}\n")
    return 1


if __name__ == "__main__":
    sys.exit(main())
