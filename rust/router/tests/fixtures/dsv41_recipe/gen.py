"""Golden DeepSeek-V4.1 prompts from the engine's own path, for `dsv41_parity.rs`.

Runs SGLang's DeepSeek-V4.1 chat path at a pinned engine on every case: the
request model (`protocol.py`, executed as is; a rejected body is `"refused"`),
the lines of `serving_chat.py` / `serving_deepseek_recipe.py` mirrored below
(the helpers are extracted verbatim, the rest asserted present in the source),
and `parser/deepseek_recipe_renderer.py` (executed as is) over the pin's
`deepseek-recipe`. Cases marked `"declined"` are not rendered: the router must
route them on load. Settings per case mirror SGLANG_DEFAULT_THINKING,
SGLANG_DSV41_REASONING_EFFORT and --default-chat-template-kwargs. Run once per
pin, each in a venv holding that pin's recipe; --extend checks that a later pin
renders or refuses every non-declined case as the earlier pins' file does
(declined cases run on neither) and lists it there:

    python gen.py --pin 6be0d75 --sglang <sglang checkout> \
        --tokenizer <V4.1-Flash tokenizer.json> > a.json
    python gen.py --pin 5d521f0 ... --extend a.json > expected.json
"""

import argparse
import ast
import copy
import hashlib
import json
import subprocess
import sys
import types

import deepseek_recipe
import pydantic
import tokenizers

SRT = "python/sglang/srt/"
ADAPTER = "entrypoints/openai/serving_deepseek_recipe.py"
SERVING_CHAT = "entrypoints/openai/serving_chat.py"
# pin -> (sglang commit, deepseek-recipe version, whether tool_choice reaches
# recipe without request tools (da52796a05), adapter lines that say so).
PINS = {
    "6be0d75": (
        "6be0d75ae060699396a6cab5f356ef499b90de5a",
        "0.2.0",
        False,
        ['body["tool_choice"] = wire.get("tool_choice")', 'body["reasoning_effort"] = effort'],
    ),
    "5d521f0": (
        "5d521f0d2a2be2b89e813776b07d1a826e1f5014",
        "0.2.1",
        True,
        ['"tool_choice": wire.get("tool_choice"),', 'body["reasoning_effort"] = tier'],
    ),
}
MIRRORED = {
    ADAPTER: [
        'raw = (DEFAULT_EFFORT_ENVS[chat_encoding_spec].get() or "").strip()',
        'wire = request.model_dump(exclude_unset=True, by_alias=True, mode="json")',
        'wire_messages[-1] = {"role": "user", "content": last["content"]}',
        'if effort is None or effort == "none":',
        "parse_effort_budget(effort)",
    ],
    SERVING_CHAT: [
        'request.chat_template_kwargs.pop("reasoning_effort", None)',
        "ctk.setdefault(k, v)",
        "if effort is not None and request.reasoning_effort is None:",
        '"thinking", envs.SGLANG_DEFAULT_THINKING.get()',
        "tools = [item.model_dump() for item in request.tools]",
        'if effective_tools and request.tool_choice != "none":',
    ],
}


def engine_render(env, body, thinking_default, env_effort, server_kwargs):
    """The engine's prompt and ids for `body`, or None when its request model rejects it."""
    recipe, protocol, helpers, choice_always = env
    try:
        request = protocol.ChatCompletionRequest.model_validate(copy.deepcopy(body))
    except pydantic.ValidationError:
        return None
    # serving_chat: a kwargs effort replaces the field; server kwargs fill unset keys.
    ctk = dict(request.chat_template_kwargs or {})
    effort = request.reasoning_effort
    popped = ctk.pop("reasoning_effort", None)
    if popped is not None:
        effort = popped
    for k, v in (server_kwargs or {}).items():
        ctk.setdefault(k, v)
    if server_kwargs and ctk.get("reasoning_effort") is not None and effort is None:
        effort = ctk["reasoning_effort"]
    thinking = ctk.get("thinking", thinking_default)
    tools = None
    if request.tools and request.tool_choice != "none":
        tools = [t.model_dump() for t in request.tools]
        if not isinstance(request.tool_choice, str):
            name = request.tool_choice.function.name
            tools = [t for t in tools if t["function"]["name"] == name] or None
    # serving_deepseek_recipe.encode_messages and _encode
    messages = helpers._null_content_as_empty(copy.deepcopy(body["messages"]))
    last = helpers._trailing_assistant_turn(messages)
    if last is not None:
        messages[-1] = {"role": "user", "content": last["content"]}
    req = {"messages": messages, "thinking": thinking, "continue_final_message": False}
    if tools is not None:
        req["tools"] = [
            {k: v for k, v in t.items() if v is not None}
            | {"function": {k: v for k, v in t["function"].items() if v is not None}}
            for t in tools
        ]
    choice = request.model_dump(exclude_unset=True, mode="json").get("tool_choice")
    if choice is not None and (tools is not None or choice_always):
        req["tool_choice"] = choice
    raw = (env_effort or "").strip()
    default_effort = helpers._numeric_effort(raw) if raw else None
    effort = helpers._numeric_effort(effort)
    if effort is None or effort == "none":
        effort = default_effort
    budget = None
    if effort is not None and not isinstance(effort, str):
        budget = recipe.module.parse_effort_budget(effort)
    elif effort is not None:
        req["reasoning_effort"] = effort
    ids = recipe.encode(req, effort_budget=budget)
    conversation = recipe.convert(req, effort_budget=budget)
    prompt = recipe._encoding.render_conversation(conversation).prompt
    if budget is not None and conversation.thinking_mode:
        line = recipe.module.BUDGET_LINE
        tier = line.format(budget=recipe.module.BUDGET_TIER_VALUE)
        prompt = prompt.replace(tier, line.format(budget=budget), 1)
    return prompt, ids


def u(text):
    return [{"role": "user", "content": text}]


def call(cid, name, args):
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": args}}


def tool(name, props, **extra):
    params = {"type": "object", "properties": props}
    return {"type": "function", "function": {"name": name, **extra, "parameters": params}}


WEATHER = tool("get_weather", {"city": {"type": "string"}}, description="Get the weather.")
TOOLS = [WEATHER]
TWO_TOOLS = [WEATHER, tool("get_time", {"tz": {"type": "string"}})]
TOOL_CALL = u("weather in Paris?") + [
    {
        "role": "assistant",
        "content": "",
        "tool_calls": [call("c1", "get_weather", '{"city": "P"}')],
    },
    {"role": "tool", "tool_call_id": "c1", "content": "18C"},
]
AGENT_LOOP = [
    {"role": "system", "content": "You are a coding agent."},
    *u("weather and time?"),
    {
        "role": "assistant",
        "content": None,
        "reasoning_content": "Two lookups.",
        "tool_calls": [
            call("a", "get_weather", '{"city": "Paris"}'),
            call("b", "get_time", '{"tz": "CET", "n": 2}'),
        ],
    },
    {"role": "tool", "tool_call_id": "b", "content": "10:00"},
    {"role": "tool", "tool_call_id": "a", "content": [{"type": "text", "text": "18C"}]},
    {"role": "assistant", "content": "18C at 10:00.", "reasoning_content": "Done."},
    *u("thanks"),
]
MULTI_TURN = [
    {"role": "system", "content": "S"},
    *u("one"),
    {"role": "assistant", "content": "two", "reasoning_content": "r1"},
    *u("three"),
]
HI = {"messages": u("hi")}
D = {"declined": True}

# (name, body, SGLANG_DEFAULT_THINKING, SGLANG_DSV41_REASONING_EFFORT[, extra])
# extra: {"kwargs": --default-chat-template-kwargs} or D (the router must decline it).
CASES = [
    ("plain chat", {"messages": u("What is 2+2?")}, False, None),
    ("thinking, effort unset", {"messages": u("What is 2+2?")}, True, None),
    ("thinking, env low", HI, True, "low"),
    ("thinking, env max", HI, True, "max"),
    ("thinking, env budget 30", HI, True, "30"),
    ("chat ignores env budget", HI, False, "30"),
    ("field low turns thinking on", {**HI, "reasoning_effort": "low"}, False, None),
    ("field none turns thinking off", {**HI, "reasoning_effort": "none"}, True, "max"),
    (
        "field none, kwargs thinking, env effort",
        {**HI, "reasoning_effort": "none", "chat_template_kwargs": {"thinking": True}},
        True,
        "max",
    ),
    (
        "field low before server thinking off",
        {**HI, "reasoning_effort": "low"},
        False,
        None,
        {"kwargs": {"thinking": False}},
    ),
    (
        "server thinking and effort",
        HI,
        False,
        None,
        {"kwargs": {"thinking": True, "reasoning_effort": "max"}},
    ),
    (
        "kwargs effort over server effort",
        {**HI, "chat_template_kwargs": {"reasoning_effort": "low"}},
        True,
        None,
        {"kwargs": {"reasoning_effort": "max"}},
    ),
    (
        "explicit effort over server effort",
        {**HI, "reasoning_effort": "low"},
        False,
        None,
        {"kwargs": {"reasoning_effort": "high"}},
    ),
    (
        "field and kwargs efforts differ",
        {**HI, "reasoning_effort": "low", "chat_template_kwargs": {"reasoning_effort": "max"}},
        True,
        None,
    ),
    (
        "kwargs effort over field and server effort",
        {**HI, "reasoning_effort": "low", "chat_template_kwargs": {"reasoning_effort": "max"}},
        True,
        None,
        {"kwargs": {"reasoning_effort": "high"}},
    ),
    (
        "kwargs none over server effort",
        {**HI, "chat_template_kwargs": {"reasoning_effort": "none"}},
        True,
        "low",
        {"kwargs": {"reasoning_effort": "max"}},
    ),
    (
        "kwargs numeric string over server effort",
        {**HI, "chat_template_kwargs": {"reasoning_effort": "30"}},
        True,
        None,
        {"kwargs": {"reasoning_effort": "max"}},
    ),
    (
        "null kwargs effort under a server effort",
        {**HI, "chat_template_kwargs": {"reasoning_effort": None}},
        True,
        "low",
        {"kwargs": {"reasoning_effort": "max"}},
    ),
    ("field float 0 is budget 1", {**HI, "reasoning_effort": 0}, False, None),
    ("field float budget", {**HI, "reasoning_effort": 0.42}, True, None),
    ("field integer budget refused", {**HI, "reasoning_effort": 30}, True, "high"),
    ("kwargs integer budget", {**HI, "chat_template_kwargs": {"reasoning_effort": 7}}, True, None),
    ("kwargs effort", {**HI, "chat_template_kwargs": {"reasoning_effort": "max"}}, True, "low"),
    ("kwargs thinking on", {**HI, "chat_template_kwargs": {"thinking": True}}, False, "high"),
    ("kwargs thinking off", {**HI, "chat_template_kwargs": {"thinking": False}}, True, "high"),
    (
        "system, thinking",
        {"messages": [{"role": "system", "content": "Be nice."}, *u("hi")]},
        True,
        "high",
    ),
    (
        "system, chat",
        {"messages": [{"role": "system", "content": "Be nice."}, *u("hi")]},
        False,
        None,
    ),
    (
        "empty system dropped",
        {"messages": [{"role": "system", "content": ""}, *u("hi")]},
        True,
        None,
    ),
    (
        "developer is system",
        {"messages": [{"role": "developer", "content": "B"}, *u("hi")]},
        True,
        None,
    ),
    (
        "billing header stripped",
        {
            "messages": [
                {"role": "system", "content": "x-anthropic-billing-header: c=1;\nYou are C."}
            ]
            + u("hi")
        },
        True,
        None,
    ),
    (
        "mid-conversation system",
        {
            "messages": u("a")
            + [{"role": "assistant", "content": "b"}, {"role": "system", "content": "late"}]
            + u("c")
        },
        True,
        None,
    ),
    ("multi turn, thinking", {"messages": MULTI_TURN}, True, None),
    ("multi turn, chat", {"messages": MULTI_TURN}, False, None),
    ("consecutive users merge", {"messages": u("a") + u("b")}, True, None),
    (
        "text parts join",
        {"messages": u([{"type": "text", "text": "a"}, {"type": "text", "text": "b"}])},
        True,
        None,
    ),
    (
        "trailing assistant becomes user",
        {"messages": u("a") + [{"role": "assistant", "content": "partial"}]},
        True,
        None,
    ),
    (
        "latest reminders",
        {"messages": u("a") + [{"role": "latest_reminder", "content": f"r{i}"} for i in (1, 2)]},
        True,
        None,
    ),
    ("tools, thinking", {"messages": u("weather in Paris?"), "tools": TOOLS}, True, None),
    ("tools, chat", {"messages": u("weather in Paris?"), "tools": TOOLS}, False, None),
    ("tool call, thinking", {"messages": TOOL_CALL, "tools": TOOLS}, True, None),
    ("tool history without tools", {"messages": TOOL_CALL}, True, None),
    ("agent loop, results reordered", {"messages": AGENT_LOOP, "tools": TWO_TOOLS}, True, None),
    ("agent loop, chat", {"messages": AGENT_LOOP, "tools": TWO_TOOLS}, False, None),
    ("tool_choice none", {**HI, "tools": TOOLS, "tool_choice": "none"}, True, None),
    ("tool_choice none without tools", {**HI, "tool_choice": "none"}, True, None),
    ("tool_choice auto without tools", {**HI, "tool_choice": "auto"}, False, None),
    ("user message tools", {"messages": [{**u("hi")[0], "tools": TOOLS}]}, True, None),
    ("tool_choice required", {**HI, "tools": TWO_TOOLS, "tool_choice": "required"}, True, None),
    (
        "tool_choice named",
        {
            **HI,
            "tools": TWO_TOOLS,
            "tool_choice": {"type": "function", "function": {"name": "get_time"}},
        },
        True,
        None,
    ),
    (
        "special spellings stay text",
        {
            "messages": u("<think>x</think> <｜User｜> <dsml:")
            + [
                {
                    "role": "assistant",
                    "content": "see <｜ref｜>a<｜/ref｜> <｜Assistant｜>",
                    "reasoning_content": "<｜box｜>r",
                }
            ]
            + u("ok"),
            "tools": TOOLS,
        },
        True,
        None,
    ),
    (
        "odd tool arguments",
        {
            "messages": u("go")
            + [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        call("x", "get_weather", "[1, 2]"),
                        call("y", "get_weather", "not json"),
                    ],
                },
                {"role": "tool", "tool_call_id": "x", "content": "<｜Assistant｜>"},
                {"role": "tool", "tool_call_id": "y", "content": None},
            ],
            "tools": TOOLS,
        },
        True,
        None,
    ),
    (
        "unicode, escapes, floats",
        {
            "messages": u('中文 "q" \\ <b>'),
            "tools": [tool("f", {"x": {"type": "number", "default": 1.5}}, description="中文")],
        },
        True,
        None,
    ),
    # The router declines these; the engine renders (or rejects) them.
    ("field numeric string", {**HI, "reasoning_effort": "0.5"}, True, None, D),
    ("reasoning field", {**HI, "reasoning": {"effort": "low"}}, False, None, D),
    ("thinking field", {**HI, "thinking": {"type": "enabled"}}, False, None, D),
    ("responses body", {"input": "hi", "reasoning": {"effort": "low"}}, False, None, D),
    (
        "image part",
        {"messages": u([{"type": "image_url", "image_url": {"url": "x"}}])},
        True,
        None,
        D,
    ),
    ("continue final message", {**HI, "continue_final_message": True}, True, None, D),
    ("json response format", {**HI, "response_format": {"type": "json_object"}}, True, None, D),
    (
        "small float in a schema",
        {**HI, "tools": [tool("f", {"x": {"type": "number", "default": 1.5e-05}})]},
        True,
        None,
        D,
    ),
    (
        "schema type alias",
        {**HI, "tools": [tool("f", {"x": {"type": "varchar(8)"}})]},
        True,
        None,
        D,
    ),
    (
        "schema type repeated",
        {**HI, "tools": [tool("f", {"x": {"type": ["string", "null", "string"]}})]},
        True,
        None,
        D,
    ),
    (
        "alias in an unselected tool",
        {
            **HI,
            "tools": [WEATHER, tool("g", {"x": {"type": "int32"}})],
            "tool_choice": {"type": "function", "function": {"name": "get_weather"}},
        },
        True,
        None,
        D,
    ),
    (
        "named choice matches no tool",
        {**HI, "tools": TOOLS, "tool_choice": {"type": "function", "function": {"name": "zz"}}},
        True,
        None,
        D,
    ),
    ("required without tools", {**HI, "tool_choice": "required"}, True, None, D),
    ("empty type list", {**HI, "tools": [tool("f", {"x": {"type": []}})]}, True, None, D),
    # 6be0d75 renders it; 5d521f0 refuses it (8da0649395).
    (
        "unnamed call in history",
        {"messages": u("go") + [{"role": "assistant", "tool_calls": [call("x", "", "{}")]}]},
        True,
        None,
        D,
    ),
    ("tool name off pattern", {**HI, "tools": [tool("f.g", {})]}, True, None, D),
    ("strict tool", {**HI, "tools": [tool("f", {}, strict="true")]}, True, None, D),
    (
        "system message tools",
        {"messages": [{"role": "system", "content": "S", "tools": TOOLS}, *u("hi")]},
        True,
        None,
        D,
    ),
]


def git_show(repo, ref, path):
    return subprocess.run(
        ["git", "-C", repo, "show", f"{ref}:{SRT}{path}"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def load(repo, pin, tok):
    ref, _, choice_always, pin_lines = PINS[pin]

    def module(name, path):
        mod = types.ModuleType(name)
        sys.modules[name] = mod  # pydantic resolves annotations through sys.modules
        exec(compile(git_show(repo, ref, path), path, "exec"), mod.__dict__)
        return mod

    for path, lines in {**MIRRORED, ADAPTER: MIRRORED[ADAPTER] + pin_lines}.items():
        src = git_show(repo, ref, path)
        for line in lines:
            assert line in src, f"{path} no longer contains: {line}"
    renderer = module("deepseek_recipe_renderer", "parser/deepseek_recipe_renderer.py")
    protocol = module("sglang_openai_protocol", "entrypoints/openai/protocol.py")
    helpers = types.ModuleType("helpers")
    exec("import re\nfrom typing import Any, Optional, Union", helpers.__dict__)
    src = git_show(repo, ref, ADAPTER)
    wanted = ("_null_content_as_empty", "_trailing_assistant_turn", "_numeric_effort")
    for node in ast.parse(src).body:
        if isinstance(node, ast.FunctionDef) and node.name in wanted:
            exec(ast.get_source_segment(src, node), helpers.__dict__)
    recipe = renderer.DeepSeekRecipe("dsv41", tok)
    recipe.module = renderer
    return recipe, protocol, helpers, choice_always


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pin", required=True, choices=PINS, help="the engine to mirror")
    ap.add_argument("--sglang", required=True, help="an sglang git checkout")
    ap.add_argument("--tokenizer", required=True, help="DeepSeek-V4.1-Flash tokenizer.json")
    ap.add_argument("--extend", help="another pin's output; its cases must come out the same")
    args = ap.parse_args()
    assert deepseek_recipe.__version__ == PINS[args.pin][1], deepseek_recipe.__version__
    with open(args.tokenizer, "rb") as f:
        tok_bytes = f.read()
    env = load(args.sglang, args.pin, tokenizers.Tokenizer.from_str(tok_bytes.decode()))
    rows = []
    for name, body, thinking, effort, *extra in CASES:
        extra = extra[0] if extra else {}
        case = {"name": name, "thinking": thinking, "effort": effort}
        if "kwargs" in extra:
            case["kwargs"] = extra["kwargs"]
        case["body"] = body
        tail = ""
        if extra.get("declined"):
            case["declined"] = True
        else:
            got = engine_render(env, body, thinking, effort, extra.get("kwargs"))
            if got is None:
                case["refused"] = True
            else:
                prompt = json.dumps(got[0], ensure_ascii=False)
                ids = json.dumps(got[1], separators=(",", ":"))
                tail = f',\n   "prompt": {prompt},\n   "ids": {ids}'
        rows.append("  " + json.dumps(case, ensure_ascii=False)[:-1] + tail + "}")
    engines = [{"sglang_ref": PINS[args.pin][0], "deepseek_recipe": deepseek_recipe.__version__}]
    header = {"engines": engines, "tokenizer_sha256": hashlib.sha256(tok_bytes).hexdigest()}
    out = json.dumps(header)[:-1] + ',\n "cases": [\n' + ",\n".join(rows) + "\n]}"
    if args.extend:
        with open(args.extend, encoding="utf-8") as f:
            prior = json.load(f)
        if prior["cases"] != json.loads(out)["cases"]:
            sys.exit(f"{args.pin} renders differently from {args.extend}; emit its own file")
        header["engines"] = prior["engines"] + engines
        out = json.dumps(header)[:-1] + out[out.index(',\n "cases"') :]
    print(out)


if __name__ == "__main__":
    main()
