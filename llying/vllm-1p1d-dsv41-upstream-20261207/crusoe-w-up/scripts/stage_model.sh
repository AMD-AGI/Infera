#!/usr/bin/env bash
# stage_model.sh (w-up, 12-14): the weights now come from the shared HF cache; the former version's `find -type f` skipped
# the symlinked safetensors of the /shared_nfs flat copy and staged ~16 MB (job 419782). See stage_model_hfc.sh.
exec bash "$(dirname "$0")/stage_model_hfc.sh" "$@"
