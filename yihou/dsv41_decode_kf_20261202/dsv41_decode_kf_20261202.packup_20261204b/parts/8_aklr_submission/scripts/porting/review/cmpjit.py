import ast,sys
def funcs(paths):
    out={}
    for p in paths:
        src=open(p).read(); t=ast.parse(src); lines=src.splitlines()
        for n in t.body:
            if isinstance(n,ast.FunctionDef):
                decs=[ast.unparse(d) for d in n.decorator_list]
                if any("jit" in d for d in decs):
                    body=ast.unparse(ast.Module(body=n.body,type_ignores=[]))
                    # drop docstring
                    if n.body and isinstance(n.body[0],ast.Expr) and isinstance(getattr(n.body[0],'value',None),ast.Constant):
                        body=ast.unparse(ast.Module(body=n.body[1:],type_ignores=[]))
                    out[n.name]=(ast.unparse(n.args),body,decs)
    return out
a=funcs(sys.argv[1].split(","));b=funcs(sys.argv[2].split(","))
same=[k for k in a if k in b and a[k][:2]==b[k][:2]]
diffd=[k for k in a if k in b and a[k][:2]!=b[k][:2]]
only=[k for k in a if k not in b]
print("schema jit funcs",len(a),"identical",len(same),"differ",diffd,"not in forge",only)
for k in diffd:
    import difflib
    print("---",k, "args same" if a[k][0]==b[k][0] else "ARGS DIFFER")
    for l in list(difflib.unified_diff(b[k][1].splitlines(),a[k][1].splitlines(),lineterm="",n=0))[:30]: print(l)
