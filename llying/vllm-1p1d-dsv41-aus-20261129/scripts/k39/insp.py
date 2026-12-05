import pickle,sys,collections
kern,ann,cpu=pickle.load(open(sys.argv[1],"rb"))
print("kern",len(kern),"span ms",(kern[-1][1]-kern[0][0])/1e3)
print("queues",collections.Counter(k[2] for k in kern))
c=collections.Counter((a[2],a[3][:60]) for a in ann)
for x,n in c.most_common(40): print(n,x)
for a in ann[:60]: print(round((a[0]-kern[0][0])/1e3,1), round((a[1]-a[0])/1e3,1), a[2], a[3][:80])
print("cpu")
for a in cpu[:30]: print(round((a[0]-kern[0][0])/1e3,1), round((a[1]-a[0])/1e3,1), a[2], a[3][:80])
