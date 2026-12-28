#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
label_length_check.py -- brute force for the proposition on how much has to be written (the Supplemental Material, prop:bits).
(i)  random small graphs of odd distance d, random corrections R: whole numbers 0 ... (d+1)/2 that are equal across R and change by at most one elsewhere exist if and only if
     every path between the sides has at least d/2 edges outside R (all labellings are tried);
(ii) one path of d = 3, 5, 7, 9 edges: the least number of labels on the middle detector over ALL checks of single edges.  Such a check accepts a union of products (left parts) x (right
     parts), one product per label; it has to cover every correction with at most (d-1)/2 edges and nothing else.

usage: python -I -X utf8 -B label_length_check.py OUT.json
"""
import json
import sys
import itertools, random, heapq
def dist(n, edges, R):
    adj=[[] for _ in range(n+2)]
    for k,(a,b) in enumerate(edges):
        c=0 if k in R else 1
        adj[a].append((b,c)); adj[b].append((a,c))
    D=[10**9]*(n+2); D[n]=0; h=[(0,n)]
    while h:
        x,a=heapq.heappop(h)
        if x>D[a] or a==n+1: continue
        for b,c in adj[a]:
            if b==n: continue
            if x+c<D[b]: D[b]=x+c; heapq.heappush(h,(x+c,b))
    return D
rng=random.Random(5); tested=0; both=0
while tested<4000:
    n=rng.randint(2,6); edges=set()
    for _ in range(rng.randint(n+1,2*n+3)):
        a,b=rng.sample(range(n+2),2)
        if {a,b}=={n,n+1}: continue
        edges.add((min(a,b),max(a,b)))
    edges=sorted(edges); d=dist(n,edges,set())[n+1]
    if d>=10**9 or d%2==0 or d<3: continue
    t=(d-1)//2
    for _ in range(6):
        R=set(k for k in range(len(edges)) if rng.random()<0.35)
        out=dist(n,edges,R)[n+1]
        # exhaustive search for whole numbers 0..t+1
        ok=False
        for psi in itertools.product(range(t+2),repeat=n):
            v=list(psi)+[0,t+1]
            if all((v[a]==v[b]) if k in R else abs(v[a]-v[b])<=1 for k,(a,b) in enumerate(edges)): ok=True; break
        assert ok==(2*out>=d),(edges,R,d,out,ok); tested+=1; both+=ok
print("(i)",tested,"corrections on graphs of odd distance, with numbers:",both)
out={"corrections":tested,"with_numbers":both,"least_labels":{}}
# (ii) a check of single edges with k labels on the middle detector accepts exactly unions of k products (left sets) x (right sets); least k that covers {(l,r): l+r<=t} without (l,r): l+r>t
for d in (3,5,7,9):
    t=(d-1)//2
    left=[sum(x) for x in itertools.product((0,1),repeat=t)]; right=[sum(x) for x in itertools.product((0,1),repeat=d-t)]
    L,Rr=sorted(set(left)),sorted(set(right)); need={(l,r) for l in L for r in Rr if l+r<=t}
    rects=[]
    for k in range(1,len(L)+1):
        for A in itertools.combinations(L,k):
            B=[r for r in Rr if all(l+r<=t for l in A)]
            if B: rects.append({(l,r) for l in A for r in B})
    for k in range(1,t+3):
        if any(set().union(*c)>=need for c in itertools.combinations(rects,k)): break
    out["least_labels"]["d%d"%d]=k; assert k==t+1
    print("(ii) d=%d: least number of labels on the middle detector %d, claimed %d"%(d,k,t+1))
json.dump(out,open(sys.argv[1],"w",encoding="utf-8"),indent=1)
