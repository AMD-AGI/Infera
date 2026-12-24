#!/usr/bin/env python3
"""PROTECTED forge-loop driver for dsv41_mxfp8_gemm_decode (dsv41 decode workset). Logic: wsk.py (protected) + op_gemm.py (protected)."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import wsk  # noqa: E402
import op_gemm as op  # noqa: E402

if __name__ == "__main__":
    sys.exit(wsk.main(op, 'gemm_decode.py', 'dsv41_mxfp8_gemm_decode'))
