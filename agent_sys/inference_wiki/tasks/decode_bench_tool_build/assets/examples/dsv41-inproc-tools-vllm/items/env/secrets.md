# Secrets and access (names only, no values)

- The tools need no credential: the model loads from a local path, and the kit's `common/redact.py` redacts env names
  and token-shaped values before `command.json` / `env.json` / `container-inspect.json` are written.
- The image is a local build (no registry): building it needs anonymous Docker Hub / GitHub access for the base image
  and sources; no token.
- Access to a GPU node and its job scheduler is needed (your own cluster account and ssh config; nothing is stored here).
- If you download the model from Hugging Face instead of a local copy, the token comes from your own `HF_TOKEN`
  environment variable; never write its value into a point dir (the kit's redaction covers `HF_TOKEN`).
