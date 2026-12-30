#!/usr/bin/env python3
"""Hygiene, leak, bytecode, and markdown issue-body validator for PC-2231."""
import json
import os
import re
import sys

if (not __debug__) or os.environ.get("PYTHONOPTIMIZE", "0") not in ("", "0"):
    sys.stderr.write("ERROR: refusing to run under -O / PYTHONOPTIMIZE\n")
    sys.exit(2)

EXPECTED_HEADERS = [
    "### Problem",
    "### Which open part does this address?",
    "### Earlier submissions this builds on",
    "### Result",
    "### Claim",
    "### Checker verdict",
    "### Materials",
    "### AI trajectory",
    "### Sources used",
    "### Tools used",
    "### AI models and settings",
    "### Harness",
    "### Approximate AI working time",
    "### Tokens or cost",
    "### Contributors",
    "### Notes",
    "### Confirmation",
    "### Credit consent",
]

LEAK_PATTERNS = [
    r"answer_keys/",
    r"/audit/",
    r"/global/homes/x/xhuang6",
    r"/pscratch/sd/x/xhuang6",
    r"openphysics\.support",
    r"ghp_[A-Za-z0-9]{20,}",
    r"github_pat_[A-Za-z0-9_]{20,}",
    r"sk-[A-Za-z0-9]{20,}",
    r"OPENAI_API_KEY=",
    r"ANTHROPIC_API_KEY=",
    r"GEMINI_API_KEY=",
    r"CANARY GUID",
]


def check_balanced_math(text, label):
    # Remove fenced code blocks and inline code spans before counting $ / $$
    cleaned = re.sub(r"```.*?```", "", text, flags=re.S)
    cleaned = re.sub(r"`[^`\n]*`", "", cleaned)
    # Remove escaped \$
    cleaned = cleaned.replace(r"\$", "")
    dd_count = cleaned.count("$$")
    if dd_count % 2 != 0:
        raise AssertionError(f"{label}: unbalanced $$ count={dd_count}")
    cleaned_no_dd = cleaned.replace("$$", "")
    d_count = cleaned_no_dd.count("$")
    if d_count % 2 != 0:
        raise AssertionError(f"{label}: unbalanced single-$ count={d_count}")


def main():
    pyc_count = 0
    bad_ext = []
    leak_hits = 0
    for root, dirs, fnames in os.walk("."):
        dirs[:] = [d for d in dirs if d != ".git"]
        if os.path.basename(root) == "__pycache__":
            pyc_count += len(fnames)
        for fn in fnames:
            rel = os.path.join(root, fn)
            if fn.endswith((".pyc", ".pyo")):
                pyc_count += 1
            if fn.endswith((".pdf", ".tex", ".bib")):
                bad_ext.append(rel)
            if fn in ("split_ll_ed", "split_ll_bethe"):
                continue
            try:
                content = open(rel, encoding="utf-8").read()
            except Exception:
                continue
            for pat in LEAK_PATTERNS:
                if fn == "check_hygiene.py":
                    continue
                if re.search(pat, content):
                    print(f"LEAK_HIT {rel}: pattern {pat}")
                    leak_hits += 1
            if fn.endswith(".md"):
                check_balanced_math(content, rel)

    print(f"PYC_COUNT={pyc_count}")
    print(f"BAD_EXT_COUNT={len(bad_ext)}")
    print(f"LEAK_HITS={leak_hits}")
    assert pyc_count == 0, f"Found {pyc_count} pyc files"
    assert len(bad_ext) == 0, f"Found forbidden redistributed files: {bad_ext}"
    assert leak_hits == 0, f"Found {leak_hits} leak hits"

    if len(sys.argv) > 1 and os.path.exists(sys.argv[1]):
        body = open(sys.argv[1], encoding="utf-8").read()
        check_balanced_math(body, sys.argv[1])
        headers = [l for l in body.splitlines() if l.startswith("### ")]
        h4 = [l for l in body.splitlines() if l.startswith("#### ")]
        nested = [l for l in body.splitlines() if re.match(r"^[ >\t]+#{3,4} ", l)]
        bq_math = [l for l in body.splitlines() if re.match(r"^>\s*```math", l)]
        assert headers == EXPECTED_HEADERS, f"Header mismatch: got {len(headers)}: {headers}"
        assert len(h4) == 0, f"Forbidden #### headers: {h4}"
        assert len(nested) == 0, f"Forbidden nested ###/#### headers: {nested}"
        assert len(bq_math) == 0, f"Forbidden > ```math: {bq_math}"
        print(f"ISSUE_HEADERS={len(headers)} OK")
        if len(sys.argv) > 2 and os.path.exists(sys.argv[2]):
            ref = json.load(open(sys.argv[2], encoding="utf-8"))["body"]
            for sec in ("### Contributors", "### Confirmation", "### Credit consent"):
                idx_r = ref.index(sec)
                end_r = ref.find("\n### ", idx_r + 1)
                block_r = ref[idx_r:] if end_r == -1 else ref[idx_r:end_r].rstrip("\n")
                idx_b = body.index(sec)
                end_b = body.find("\n### ", idx_b + 1)
                block_b = body[idx_b:] if end_b == -1 else body[idx_b:end_b].rstrip("\n")
                assert block_b == block_r, f"Byte-exact mismatch on {sec}:\nGOT:\n{block_b!r}\nREF:\n{block_r!r}"
            print("TAIL_BYTE_EXACT=PASS")
    print("HYGIENE=PASS")


if __name__ == "__main__":
    main()
