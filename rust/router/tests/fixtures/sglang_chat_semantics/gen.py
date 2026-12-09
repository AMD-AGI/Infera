"""Golden chat-request semantics from SGLang's own code, for the router's
`--router-tokenize on` eligibility test (src/token_service/forward.rs).

Fetches protocol.py and serving_chat.py at each tag, executes SGLang's
verbatim `ChatCompletionMessageGenericParam._normalize_role` (via the role
Literal) and `parse_tool_call_arguments`, and records what the engine does
with each input: the canonical role it renders, or a rejection. Run:
    python3 gen.py > expected.json
Needs network, pydantic>=2, orjson.
"""

import ast
import json
import typing
import urllib.request
from typing import Literal, get_args

import orjson  # noqa: F401  (used by the extracted SGLang code)

REFS = {"v0.5.22": "v0.5.22", "v0.5.23": "703e763d"}
BASE = "https://raw.githubusercontent.com/sgl-project/sglang/{ref}/python/sglang/srt/entrypoints/openai/{f}"

ROLES = [
    "system",
    "System",
    "SYSTEM",
    "user",
    "User",
    "assistant",
    "Assistant",
    "tool",
    "developer",
    "latest_reminder",
    "root",
    "Root",
    "function",
    "bogus",
]
ARGS = ['{"city": "Paris"}', "{}", "[]", '"x"', "1", "not json", "null"]


def fetch(ref, f):
    with urllib.request.urlopen(BASE.format(ref=ref, f=f)) as r:
        return r.read().decode()


def extract(src, names):
    tree = ast.parse(src)
    out = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            target = node.name
        elif isinstance(node, ast.Assign):
            target = getattr(node.targets[0], "id", None)
        elif isinstance(node, ast.AnnAssign):
            target = getattr(node.target, "id", None)
        else:
            continue
        if True:
            if target in names:
                out.append(ast.get_source_segment(src, node))
    return "\n\n".join(out)


def role_normalizer(src):
    """`_normalize_role` from the generic message model, applied to the role
    Literal of that version; the user message model accepts exactly "user"."""
    tree = ast.parse(src)
    # SGLang annotates the role tuple with typing.Tuple.
    ns = {"Literal": Literal, "Tuple": typing.Tuple, "get_args": get_args}  # noqa: UP006
    exec(extract(src, {"_GenericMessageRole", "_GENERIC_MESSAGE_ROLES"}), ns)
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "ChatCompletionMessageGenericParam":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "_normalize_role":
                    fn = ast.get_source_segment(src, item)
                    body = "\n".join(
                        line[4:] if line.startswith("    ") else line for line in fn.splitlines()
                    )
                    body = "\n".join(
                        ln for ln in body.splitlines() if not ln.strip().startswith("@")
                    )
                    exec(body.replace("(cls, v)", "(v)"), ns)
                    return ns["_normalize_role"]
    raise RuntimeError("no _normalize_role")


def main():
    out = {}
    for name, ref in REFS.items():
        proto = fetch(ref, "protocol.py")
        chat = fetch(ref, "serving_chat.py")
        norm = role_normalizer(proto)
        ns = {"orjson": __import__("orjson"), "Any": object, "dict": dict}
        exec(
            "from typing import Any\nimport orjson\n"
            + extract(chat, {"parse_tool_call_arguments"}),
            ns,
        )
        roles = {}
        for r in ROLES:
            if r == "user":
                roles[r] = "user"  # ChatCompletionMessageUserParam: role Literal["user"]
                continue
            try:
                roles[r] = norm(r)
            except ValueError:
                roles[r] = None  # rejected by the request model
        args = {}
        for a in ARGS:
            try:
                ns["parse_tool_call_arguments"](a)
                args[a] = "ok"
            except ValueError:
                args[a] = "rejected"
        out[name] = {"roles": roles, "arguments": args}
    print(json.dumps(out, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
