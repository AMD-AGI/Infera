#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Two request smoke against a task-owned OpenAI-compatible serving endpoint.
set -eu

base="${INFERA_API_BASE:?set the router API base, including /v1}"
model="${INFERA_MODEL:?set the model id}"
lines="${NEEDLE_FILLER_LINES:-64}"
timeout="${INFERA_SMOKE_TIMEOUT:-60}"
max_tokens="${INFERA_SMOKE_MAX_TOKENS:-512}"
template_kwargs="${INFERA_SMOKE_CHAT_TEMPLATE_KWARGS:-null}"

jq -en --argjson n "$max_tokens" --argjson kwargs "$template_kwargs" \
    '($n | type == "number" and . > 0 and . == floor) and ($kwargs | type == "object" or . == null)' \
    >/dev/null || { printf 'Invalid smoke token budget or chat template kwargs\n' >&2; exit 2; }

printf 'max_tokens=%s chat_template_kwargs=%s\n' "$max_tokens" "$template_kwargs"

request() {
    # Stream the needle and body to keep long prompts out of exec arguments.
    body=$(printf '%s' "$1" | jq -Rsc --arg model "$model" \
        --argjson max_tokens "$max_tokens" --argjson kwargs "$template_kwargs" \
        '{model:$model,messages:[{role:"user",content:.}],temperature:0,max_tokens:$max_tokens}
        + (if $kwargs == null then {} else {chat_template_kwargs:$kwargs} end)') || return 1
    set -- --fail --silent --show-error --max-time "$timeout" \
        -H 'Content-Type: application/json' --data-binary @-
    if [ -n "${INFERA_API_KEY:-}" ]; then
        # Keep the header out of the argument list while stdin carries the body.
        set -- "$@" -H @/dev/fd/3
    fi
    printf '%s' "$body" | curl "$@" "${base%/}/chat/completions" 3<<HEADER
Authorization: Bearer ${INFERA_API_KEY:-}
HEADER
}

check_reply() {
    answer=$1
    label=$2
    if ! verdict=$(jq -ser --arg answer "$answer" '
        if length != 1 then error("expected one JSON response") else .[0] end
        | .choices[0] as $c
        | ($c.message.content // "") as $text
        | ($text | gsub("^\\s+|\\s+$"; "") == $answer) as $exact
        | ($c.finish_reason == "stop") as $stop
        | if $exact and $stop then "ok"
          else "exact=\($exact) stop=\($stop) finish_reason=\($c.finish_reason|tojson) "
             + "completion_tokens=\(.usage.completion_tokens|tojson) content=\($text[:80]|tojson)"
          end
    '); then
        printf 'FAIL %s: invalid completion response\n' "$label" >&2
        return 1
    fi
    if [ "$verdict" != "ok" ]; then
        printf 'FAIL %s: %s\n' "$label" "$verdict" >&2
        return 1
    fi
    printf 'PASS %s\n' "$label"
}

run_check() {
    if reply=$(request "$1"); then
        printf '%s\n' "$reply" | check_reply "$2" "$3"
    else
        printf 'FAIL %s: request failed\n' "$3" >&2
        return 1
    fi
}

status=0
run_check 'Reply with just the digit 4.' 4 'basic completion' || status=1

random_bytes=$(od -An -N6 -tx1 /dev/urandom)
passkey="MAPLE-$(printf '%s' "$random_bytes" | tr -d '[:space:]')"
needle=$(jq -nr --argjson lines "$lines" --arg passkey "$passkey" '
    def filler: "This entry contains an ordinary status update for the project.";
    [range(0; $lines) | filler] + ["The requested passkey is \($passkey)."]
    + [range(0; $lines) | filler] + ["What is the requested passkey? Return only the passkey."]
    | join("\n")
')
run_check "$needle" "$passkey" 'known-answer needle' || status=1
exit "$status"
