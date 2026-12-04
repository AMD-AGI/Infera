#!/usr/bin/env python3
"""PROTECTED forge-loop driver for dsv41_sparse_mla_decode (dsv41 decode workset). Logic: wsk.py (protected) + op_smla.py (protected)."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import wsk  # noqa: E402
import op_smla as op  # noqa: E402

if __name__ == "__main__":
    sys.exit(wsk.main(op, 'sparse_mla_decode.py', 'dsv41_sparse_mla_decode'))
