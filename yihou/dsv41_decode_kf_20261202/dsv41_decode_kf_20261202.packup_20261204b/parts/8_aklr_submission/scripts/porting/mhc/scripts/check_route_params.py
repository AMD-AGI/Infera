"""test_hook's parameter rule, without sglang installed: each route's (name, kind, default) against the target's
def in a sglang checkout, read by AST."""
import ast
import inspect
import sys

sys.path.insert(0, "/var/tmp/yihou/aklr_pr/mhc/AKLR")
from aklr.plugins.sglang.models.deepseek_v4_hc_boundary_norm import api as a  # noqa: E402
from aklr.plugins.sglang.models.deepseek_v4_hc_sinkhorn import api as s  # noqa: E402

KIND = {"posonly": inspect.Parameter.POSITIONAL_ONLY, "args": inspect.Parameter.POSITIONAL_OR_KEYWORD,
        "kwonly": inspect.Parameter.KEYWORD_ONLY}


def target_params(src, name):
    fn = next(n for n in ast.walk(ast.parse(open(src).read())) if isinstance(n, ast.FunctionDef) and n.name == name)
    out, args = [], fn.args
    pos = args.posonlyargs + args.args
    defaults = [None] * (len(pos) - len(args.defaults)) + [ast.literal_eval(d) for d in args.defaults]
    for i, p in enumerate(pos):
        kind = KIND["posonly"] if p in args.posonlyargs else KIND["args"]
        out.append((p.arg, kind, inspect.Parameter.empty if i < len(pos) - len(args.defaults) else defaults[i]))
    for p, d in zip(args.kwonlyargs, args.kw_defaults):
        out.append((p.arg, KIND["kwonly"], inspect.Parameter.empty if d is None else ast.literal_eval(d)))
    return out


def route_params(fn, around):
    ps = [(p.name, p.kind, p.default) for p in inspect.signature(fn).parameters.values()]
    return ps[1:] if around else ps


for tree in sys.argv[1:]:
    src = f"{tree}/python/sglang/kernels/ops/layernorm/mhc_boundary_hip.py"
    for fn, name, around in ((a.hc_boundary_fused_deferred, "hc_boundary_fused_deferred", False),
                             (s._rmsnorm_with_sinkhorn, "rmsnorm_with_sinkhorn", True)):
        ok = route_params(fn, around) == target_params(src, name)
        print(tree.rsplit("/", 1)[-1], name, "params match" if ok else "MISMATCH")
