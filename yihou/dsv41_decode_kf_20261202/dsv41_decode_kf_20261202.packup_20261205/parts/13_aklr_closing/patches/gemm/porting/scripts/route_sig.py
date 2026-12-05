import ast, inspect, sys
from aklr.plugins.sglang import hook
import aklr.plugins.sglang.layers.mxfp8_linear.api  # noqa: F401  declares the route
src = open(sys.argv[1]).read()
fn = next(n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.FunctionDef) and n.name == "aiter_mxfp8_blockscaled_linear")
a = fn.args
pos = [x.arg for x in a.args]
defaults = [ast.literal_eval(d) for d in a.defaults]
target = [(n, d) for n, d in zip(pos, [inspect.Parameter.empty] * (len(pos) - len(defaults)) + defaults)]
(declared,) = [d for d in hook.routes() if d.target.endswith("aiter_mxfp8_blockscaled_linear")]
route_params = [(p.name, p.default) for p in inspect.signature(declared.route).parameters.values()]
print("target :", target)
print("route  :", route_params)
print("versions:", declared.versions, "around:", declared.around)
print("EQUAL" if target == route_params else "DIFFER")
