#!/bin/sh
# Two request smoke against a task-owned OpenAI-compatible serving endpoint.
set -eu

base="${INFERA_API_BASE:?set the router API base, including /v1}"
model="${INFERA_MODEL:?set the model id}"
lines="${NEEDLE_FILLER_LINES:-64}"
timeout="${INFERA_SMOKE_TIMEOUT:-60}"

request() {
    body=$(jq -nc --arg model "$model" --arg prompt "$1" \
        '{model:$model,messages:[{role:"user",content:$prompt}],temperature:0,max_tokens:64}')
    if [ -n "${INFERA_API_KEY:-}" ]; then
        # Supply the token on stdin so it is absent from the curl argument list.
        printf 'Authorization: Bearer %s\n' "$INFERA_API_KEY" |
            curl --fail --silent --show-error --max-time "$timeout" \
                -H @- -H 'Content-Type: application/json' --data "$body" \
                "${base%/}/chat/completions"
    else
        curl --fail --silent --show-error --max-time "$timeout" \
            -H 'Content-Type: application/json' --data "$body" \
            "${base%/}/chat/completions"
    fi
}

check_reply() {
    answer=$1
    label=$2
    if ! jq -e --arg answer "$answer" '
        .choices[0] | .finish_reason == "stop"
        and (.message.content | strings | gsub("^\\s+|\\s+$"; "") == $answer)
    ' >/dev/null; then
        printf 'FAIL %s: expected the exact answer and finish_reason=stop\n' "$label" >&2
        return 1
    fi
    printf 'PASS %s\n' "$label"
}

reply=$(request 'Reply with just the digit 4.')
printf '%s\n' "$reply" | check_reply 4 'basic completion'

random_bytes=$(od -An -N6 -tx1 /dev/urandom)
passkey="MAPLE-$(printf '%s' "$random_bytes" | tr -d '[:space:]')"
needle=$(jq -nr --argjson lines "$lines" --arg passkey "$passkey" '
    def filler: "This entry contains an ordinary status update for the project.";
    [range(0; $lines) | filler] + ["The requested passkey is \($passkey)."]
    + [range(0; $lines) | filler] + ["What is the requested passkey? Return only the passkey."]
    | join("\n")
')
reply=$(request "$needle")
printf '%s\n' "$reply" | check_reply "$passkey" 'known-answer needle'
