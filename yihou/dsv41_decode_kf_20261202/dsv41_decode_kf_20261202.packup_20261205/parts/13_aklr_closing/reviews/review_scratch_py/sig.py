import ast,sys
def sig(path,qual):
    t=ast.parse(open(path).read()); parts=qual.split(".")
    nodes=t.body
    for p in parts:
        n=[x for x in nodes if isinstance(x,(ast.FunctionDef,ast.ClassDef)) and x.name==p][0]; nodes=n.body
    a=n.args
    pos=[x.arg for x in a.posonlyargs+a.args]; d=[ast.unparse(x) for x in a.defaults]
    defs=dict(zip(pos[len(pos)-len(d):],d))
    kw={x.arg:(ast.unparse(v) if v else None) for x,v in zip(a.kwonlyargs,a.kw_defaults)}
    return [(p,defs.get(p)) for p in pos],kw,bool(a.vararg),bool(a.kwarg)
t=sig(sys.argv[1],sys.argv[2]); r=sig(sys.argv[3],sys.argv[4])
print("MATCH" if t==r else "DIFF", "\n target",t,"\n route ",r)
