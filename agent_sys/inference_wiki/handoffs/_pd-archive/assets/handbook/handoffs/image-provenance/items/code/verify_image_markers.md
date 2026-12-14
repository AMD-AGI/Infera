# verify_image_markers.py - what / why / how

What: a GPU-free verifier that proves a patched engine image will execute the patched code. For every patched file
it compiles the installed source to fresh bytecode outside the tree, checks the patch markers in the compiled code
(module-wide or inside a named function scope), and checks that any `__pycache__` entry the image carries for that
file is fresh (header mtime/size match the source and the code object is equal) or absent.

Why: two traps seen on GLM-5.2. (1) Python loads a cached `.pyc` whose header matches the source mtime/size, so a
source grep can pass while stale bytecode runs - patch layers must drop `__pycache__`, and the verifier must check it.
(2) On ROCm SGLang, importing the model module calls `torch.cuda.get_device_properties(0)` at import time, so an
import check inside `docker build` fails with "No HIP GPUs are available"; the alternatives are a post-build
GPU-attached import (`docker run --device /dev/kfd --device /dev/dri`) or this bytecode check, which needs no GPU and
no import.

How: put a `markers.json` next to it, e.g.

```json
{
  "layers/attention/dsa_backend.py": [["pyc", "_my_page_table_fix"], ["scope", "_my_page_table_fix", "forward_decode"]],
  "disaggregation/prefill.py": [["pyc", "_my_nonfinal_chunk_wait_event"]],
  "disaggregation/mooncake/conn.py": [["src", "kv_chunk.wait_event.synchronize()"]]
}
```

and run it in a CPU-only container of the image:
`docker run --rm --network none -v ${KIT_DIR}:/kit:ro --entrypoint python3 ${IMAGE} /kit/verify_image_markers.py
--root <site-packages>/sglang/srt --checks /kit/markers.json` -> `== RESULT fail=0`.

Origin: generalized from section 3 of the v0.5.21 kit's image verify script (which also hashed the loaded Mooncake
engine `.so` and `strings`-checked it for expected symbols, and parsed new CLI flags). Pair it with the in-image
identity record in `items/command` (version +g<commit>, source HEAD + diff, loaded `.so` hashes).
