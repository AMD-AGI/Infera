import gzip
import json
import sys
from pathlib import Path

if len(sys.argv) != 3:
    raise SystemExit("usage: replay_score.py REQUESTS_JSONL_GZ OUTPUT_JSON")
root = Path(__file__).parent
boundary = json.loads((root / "score-boundary.json").read_text())
count, inputs, outputs = 0, 0, 0
with gzip.open(sys.argv[1], "rt") as stream:
    for line in stream:
        record = json.loads(line)
        metadata = record["metadata"]
        if (
            metadata["benchmark_phase"] != "profiling"
            or metadata["was_cancelled"]
            or metadata["error_type"]
        ):
            raise ValueError("source projection contains a different request cohort")
        count += 1
        inputs += record["metrics"]["input_sequence_length"]["value"]
        outputs += record["metrics"]["output_sequence_length"]["value"]
for observed, name in [(count, "request_count"), (inputs, "total_isl"), (outputs, "total_osl")]:
    if observed != boundary[name]:
        raise ValueError(f"official {name} mismatch: {observed}")
score = (inputs + outputs) / boundary["benchmark_duration"] / boundary["gpus"]
result = {
    "count": count,
    "input_tokens": inputs,
    "output_tokens": outputs,
    "score_tok_s_gpu": score,
    "official_totals_match": True,
}
Path(sys.argv[2]).write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result))
