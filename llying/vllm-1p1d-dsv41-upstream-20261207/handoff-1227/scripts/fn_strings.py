#!/usr/bin/env python3
"""fn_strings.py LIB OFFSET...: for each return-address offset in a stripped x86-64 ELF, disassemble its function (start =
first endbr64 after the previous int3/ret padding, scanning back up to 64 KiB) and print the call instruction just before
the offset plus every C string the function references (rip-relative lea into a read-only section)."""
import re, subprocess, sys
lib = sys.argv[1]
data = open(lib, "rb").read()
secs = subprocess.run(["readelf", "-SW", lib], capture_output=True, text=True).stdout
ro = []
for m in re.finditer(r"\]\s+(\.\S+)\s+\S+\s+([0-9a-f]+)\s+([0-9a-f]+)\s+([0-9a-f]+)", secs):
    name, addr, off, size = m.group(1), int(m.group(2), 16), int(m.group(3), 16), int(m.group(4), 16)
    if name in (".rodata", ".rodata.str1.1", ".rodata.str1.8", ".rodata.cst16"):
        ro.append((addr, off, size))
def cstr(vaddr):
    for a, o, s in ro:
        if a <= vaddr < a + s:
            p = o + vaddr - a
            e = data.find(b"\0", p, p + 300)
            t = data[p:e]
            if len(t) >= 4 and all(32 <= c < 127 or c in (9, 10) for c in t):
                return t.decode()
    return None
for x in sys.argv[2:]:
    off = int(x, 16)
    dis = subprocess.run(["objdump", "-d", "--no-show-raw-insn", f"--start-address={off-0x10000}", f"--stop-address={off+0x2000}", lib],
                         capture_output=True, text=True).stdout.splitlines()
    ins = [(int(m.group(1), 16), m.group(2)) for l in dis if (m := re.match(r"\s*([0-9a-f]+):\s+(.*)", l))]
    idx = max(i for i, (a, _) in enumerate(ins) if a < off)
    start = idx
    while start > 0 and not ("endbr64" in ins[start][1] and ("int3" in ins[start-1][1] or "ret" in ins[start-1][1] or "nop" in ins[start-1][1] or "jmp" in ins[start-1][1])):
        start -= 1
    end = idx
    while end < len(ins) - 1 and not ("endbr64" in ins[end+1][1] and ("int3" in ins[end][1] or "ret" in ins[end][1] or "nop" in ins[end][1] or "jmp" in ins[end][1])):
        end += 1
    strs = []
    for a, t in ins[start:end+1]:
        m = re.search(r"#\s*([0-9a-f]+)", t)
        if "lea" in t and m:
            s = cstr(int(m.group(1), 16))
            if s and s not in strs:
                strs.append(s)
    print(f"== ret 0x{off:x}: func 0x{ins[start][0]:x}..0x{ins[end][0]:x} ({end-start} insns); call before: {ins[idx][1][:90]}")
    for s in strs[:14]:
        print("     str:", s.replace("\n", "\\n")[:150])
