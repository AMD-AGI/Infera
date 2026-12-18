"""Golden chat-request semantics from SGLang's own code, for the router's
`--router-tokenize on` eligibility test (src/token_service/forward.rs).

Fetches protocol.py, serving_chat.py and jinja_template_utils.py at each ref
and records what the engine does with each input:

- roles: SGLang's verbatim `ChatCompletionMessageGenericParam._normalize_role`
  (via the role Literal): the canonical role it renders, or a rejection;
- arguments: its verbatim `parse_tool_call_arguments`;
- normalization: for each request shape in SHAPES, the messages and template
  kwargs its chat path hands the Jinja template, and the continued assistant
  prefix. Runs the verbatim `normalize_reasoning_inputs` validator, the
  declared `continue_final_message` field type under pydantic, the message
  models' declared fields (`model_dump`), and the verbatim
  `_handle_last_assistant_message`; the few serving-layer lines in between
  are asserted to be present in the source and mirrored here.

Run:
    python3 gen.py > expected.json
Needs network, pydantic>=2, orjson.
"""

import ast
import json
import types
import typing
import urllib.request
from typing import Literal, get_args

import orjson  # noqa: F401  (used by the extracted SGLang code)

REFS = {"v0.5.22": "v0.5.22", "v0.5.23": "v0.5.23", "703e763d": "703e763d"}
BASE = "https://raw.githubusercontent.com/sgl-project/sglang/{ref}/python/sglang/srt/{f}"
OPENAI = "entrypoints/openai/"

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


USER = {"role": "user", "content": "Say hello."}
ASSISTANT = {"role": "assistant", "content": "Hello there."}
CALL = {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
SHAPES = {
    "plain": {"messages": [USER]},
    "effort_none": {"messages": [USER], "reasoning_effort": "none"},
    "effort_low": {"messages": [USER], "reasoning_effort": "low"},
    "reasoning_object": {"messages": [USER], "reasoning": {"effort": "high"}},
    "thinking_object": {"messages": [USER], "thinking": {"type": "disabled"}},
    "kwargs_effort": {"messages": [USER], "chat_template_kwargs": {"reasoning_effort": "low"}},
    "kwargs_null_effort": {"messages": [USER], "chat_template_kwargs": {"reasoning_effort": None}},
    "kwargs_thinking": {"messages": [USER], "chat_template_kwargs": {"enable_thinking": False}},
    "assistant_tail": {"messages": [USER, ASSISTANT]},
    "assistant_tail_continue_str": {
        "messages": [USER, ASSISTANT],
        "continue_final_message": "true",
    },
    "assistant_tail_continue": {"messages": [USER, ASSISTANT], "continue_final_message": True},
    "assistant_tail_no_continue": {
        "messages": [USER, ASSISTANT],
        "continue_final_message": False,
    },
    "continue_user_tail": {"messages": [USER], "continue_final_message": True},
    "no_continue_user_tail": {"messages": [USER], "continue_final_message": False},
    "tool_call_tail": {
        "messages": [USER, {"role": "assistant", "content": None, "tool_calls": [CALL]}]
    },
    "tool_history": {
        "messages": [
            USER,
            {"role": "assistant", "content": None, "tool_calls": [CALL]},
            {"role": "tool", "tool_call_id": "c1", "content": "ok"},
            USER,
        ]
    },
    "user_name": {"messages": [{"role": "user", "content": "hi", "name": "alice"}]},
    "system_name": {"messages": [{"role": "system", "content": "be brief", "name": "ops"}, USER]},
    "null_field": {"messages": [{"role": "system", "content": "x", "name": None}, USER]},
    "unknown_field": {"messages": [{"role": "system", "content": "x", "foo": 1}, USER]},
    "prefix_field": {"messages": [{"role": "system", "content": "x", "prefix": False}, USER]},
    "reasoning_history": {
        "messages": [
            USER,
            {"role": "assistant", "content": "Hi.", "reasoning_content": "greet"},
            USER,
        ]
    },
}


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


def class_node(src, name):
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.ClassDef) and node.name == name:
            return node
    raise RuntimeError(f"no class {name}")


def method(src, cls, name, sig_from, sig_to):
    """A method of `cls`, dedented and undecorated, as a plain function."""
    for item in class_node(src, cls).body:
        if isinstance(item, ast.FunctionDef) and item.name == name:
            fn = ast.get_source_segment(src, item)
            body = "\n".join(
                line[4:] if line.startswith("    ") else line for line in fn.splitlines()
            )
            body = "\n".join(ln for ln in body.splitlines() if not ln.strip().startswith("@"))
            assert sig_from in body, (cls, name, sig_from)
            return body.replace(sig_from, sig_to, 1)
    raise RuntimeError(f"no {cls}.{name}")


def fields(src, cls):
    """Declared fields of a pydantic model, in order (PrivateAttr excluded)."""
    out = []
    for item in class_node(src, cls).body:
        if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
            if not item.target.id.startswith("_"):
                out.append(item.target.id)
    return out


def field_type(src, cls, name):
    for item in class_node(src, cls).body:
        if (
            isinstance(item, ast.AnnAssign)
            and isinstance(item.target, ast.Name)
            and item.target.id == name
        ):
            return ast.get_source_segment(src, item.annotation), ast.literal_eval(item.value)
    raise RuntimeError(f"no {cls}.{name}")


def require(src, snippet):
    assert snippet in src, f"SGLang source changed: {snippet!r} not found"


def normalizer(proto, chat, utils):
    """What `_process_messages` -> `_apply_jinja_template` hands the template."""
    import copy

    import pydantic

    ns = {
        "Dict": typing.Dict,  # noqa: UP006
        "Any": typing.Any,
        "Union": typing.Union,
        "Literal": Literal,
        "get_args": get_args,
    }
    if "def _parse_effort(" in proto:
        exec(extract(proto, {"ReasoningEffortTier", "_parse_effort"}), ns)
    exec(
        method(
            proto,
            "ChatCompletionRequest",
            "normalize_reasoning_inputs",
            "(cls, values: Dict)",
            "(values)",
        ),
        ns,
    )
    exec(
        method(chat, "OpenAIServingChat", "_handle_last_assistant_message", "(\n    self,", "("),
        ns,
    )
    ann, default = field_type(proto, "ChatCompletionRequest", "continue_final_message")
    cfm = pydantic.create_model("R", continue_final_message=(eval(ann), default))  # noqa: S307
    generic = fields(proto, "ChatCompletionMessageGenericParam")
    user = fields(proto, "ChatCompletionMessageUserParam")
    tool_call = fields(proto, "ToolCall")
    function = fields(proto, "FunctionResponse")
    # The serving-layer steps mirrored below.
    require(chat, 'request.chat_template_kwargs.pop("reasoning_effort", None)')
    require(chat, "messages = [msg.model_dump() for msg in request.messages]")
    require(
        chat, 'if msg_dict.get("content") is None:\n                    msg_dict["content"] = ""'
    )
    require(utils, "return {k: v for k, v in msg_dict.items() if v is not None}")
    require(chat, 'extra_template_kwargs["reasoning_effort"] = request.reasoning_effort')
    require(chat, "extra_template_kwargs.update(request.chat_template_kwargs)")
    require(proto, 'type: Literal["function"] = "function"\n    function: FunctionResponse')

    def dump_call(c):
        d = {f: c.get(f) for f in tool_call}
        d["type"] = c.get("type", "function")
        d["function"] = {f: c["function"].get(f) for f in function}
        return d

    def normalize(body):
        values = ns["normalize_reasoning_inputs"](copy.deepcopy(body))
        try:
            cont = cfm(**{k: values[k] for k in ["continue_final_message"] if k in values})
        except pydantic.ValidationError:
            return "rejected"
        effort = values.get("reasoning_effort")
        ctk = values.get("chat_template_kwargs")
        if ctk:
            popped = ctk.pop("reasoning_effort", None)
            if popped is not None:
                effort = popped
        messages = []
        for m in values["messages"]:
            d = {f: m.get(f) for f in (user if m["role"] == "user" else generic)}
            if d.get("tool_calls"):
                d["tool_calls"] = [dump_call(c) for c in d["tool_calls"]]
            if d.get("content") is None:
                d["content"] = ""
            messages.append({k: v for k, v in d.items() if v is not None})
        request = types.SimpleNamespace(continue_final_message=cont.continue_final_message)
        messages, prefix = ns["_handle_last_assistant_message"](messages, request)
        kwargs = {}
        if effort is not None:
            kwargs["reasoning_effort"] = effort
        if ctk:
            kwargs.update(ctk)
        return {"messages": messages, "template_kwargs": kwargs, "assistant_prefix": prefix}

    return normalize


def main():
    out = {}
    for name, ref in REFS.items():
        proto = fetch(ref, OPENAI + "protocol.py")
        chat = fetch(ref, OPENAI + "serving_chat.py")
        utils = fetch(ref, "parser/jinja_template_utils.py")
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
        normalize = normalizer(proto, chat, utils)
        shapes = {k: normalize(v) for k, v in SHAPES.items()}
        out[name] = {"roles": roles, "arguments": args, "normalization": shapes}
    out["shapes"] = SHAPES
    print(json.dumps(out, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
