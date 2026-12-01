#!/usr/bin/env python3
"""Reproducible checks for simple-pa-connectivity. Exact arithmetic, an independent CTMC solver,
and direct simulation of the stated simple process. None proves an asymptotic.
Run: python3 explore.py --all; see --help for separate modes.
"""
from __future__ import annotations
import argparse
from fractions import Fraction as F
from itertools import combinations
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import expm_multiply
from scipy.special import gammaln

OUT = Path(__file__).resolve().parent / 'outputs'
OUT.mkdir(exist_ok=True)


def edges_of(n):
    return list(combinations(range(n), 2))


def graph_data(n, mask, edges):
    deg = [0] * n
    adj = [set() for _ in range(n)]
    for j, (u, v) in enumerate(edges):
        if mask >> j & 1:
            deg[u] += 1
            deg[v] += 1
            adj[u].add(v)
            adj[v].add(u)
    seen, sizes = set(), []
    for v in range(n):
        if v in seen:
            continue
        stack, size = [v], 0
        seen.add(v)
        while stack:
            u = stack.pop()
            size += 1
            for z in adj[u] - seen:
                seen.add(z)
                stack.append(z)
        sizes.append(size)
    return deg, adj, sizes


def exact_dp(n, alpha):
    """Exact probabilities at each edge count, by rational Markov recursion."""
    if n < 1 or alpha <= 0:
        raise ValueError('n must be positive and alpha must be positive')
    es = edges_of(n)
    layer = {0: F(1)}
    all_prob = {}
    summaries = []
    for m in range(len(es) + 1):
        assert sum(layer.values(), F(0)) == 1
        pc, ei = F(0), F(0)
        nxt = {}
        for mask, p in layer.items():
            all_prob[mask] = p
            d, adj, sizes = graph_data(n, mask, es)
            pc += p * (len(sizes) == 1)
            ei += p * sum(x == 0 for x in d)
            opts = [(j, (d[u] + alpha) * (d[v] + alpha))
                    for j, (u, v) in enumerate(es) if not (mask >> j & 1)]
            z = sum((w for j, w in opts), F(0))
            for j, w in opts:
                new = mask | (1 << j)
                nxt[new] = nxt.get(new, F(0)) + p * w / z
        summaries.append({'m': m, 'p_connected_exact': str(pc),
                          'p_connected': float(pc), 'expected_isolates_exact': str(ei)})
        layer = nxt
    return all_prob, summaries


def exact_checks():
    checks = 0
    one, one_summary = exact_dp(1,F(1))
    assert one_summary[0]['p_connected_exact'] == '1'
    checks += 1
    # Full state enumeration, including empty/complete and small alpha.
    for n in range(2, 6):
        es = edges_of(n)
        for alpha in [F(1, 10), F(1, 2), F(1), F(2), F(5)]:
            for mask in range(1 << len(es)):
                deg, adj, sizes = graph_data(n, mask, es)
                w = [d + alpha for d in deg]
                W = sum(w)
                z = sum((w[u] * w[v] for j, (u, v) in enumerate(es)
                         if not (mask >> j & 1)), F(0))
                D = sum(x*x for x in w) + 2*sum(
                    (w[u]*w[v] for j, (u, v) in enumerate(es) if mask >> j & 1), F(0))
                S3 = sum(x*(x+1)*(x+2) for x in w)
                assert 2*z == W*W-D
                assert D <= sum((deg[v]+1)*w[v]**2 for v in range(n)) <= S3
                checks += 2
                for v in range(n):
                    R = sum((w[u] for u in range(n) if u != v and u not in adj[v]), F(0))
                    lam = w[v]*R/W
                    assert lam == w[v]*(1-(w[v]+sum(w[u] for u in adj[v]))/W)
                    assert 0 <= lam <= w[v]
                    for r in [1, 2, 3, 7]:
                        rising = math.prod(w[v]+j for j in range(r))
                        incr = math.prod(w[v]+1+j for j in range(r))-rising
                        assert incr == r*rising/w[v]
                        assert lam*incr <= r*rising
                        checks += 2
                    checks += 2
                for smask in range(1, (1 << n)-1):
                    A = [v for v in range(n) if smask >> v & 1]
                    k = len(A)
                    cross_absent = all(v not in adj[u] for u in A for v in range(n) if v not in A)
                    if cross_absent:
                        X = sum(w[u] for u in A)
                        Y = W-X
                        rate = sum((w[u]*w[v]/W for u in A for v in range(n) if v not in A), F(0))
                        assert rate == X*Y/(X+Y)
                        assert rate >= alpha*k*(n-k)/n
                        checks += 2
                    if all(deg[u] == 0 for u in A):
                        hazard = sum((w[u]*w[v]/W for j, (u,v) in enumerate(es)
                                      if not (mask >> j & 1) and (u in A or v in A)), F(0))
                        assert hazard == k*alpha-alpha**2*k*(k+1)/(2*W)
                        assert k*alpha-alpha*k*(k+1)/(2*n) <= hazard <= k*alpha
                        checks += 2
                # Verify O(n) simulation normalizer update exactly, for every transition.
                for j, (u,v) in enumerate(es):
                    if mask >> j & 1:
                        continue
                    Ru = sum((w[x] for x in range(n) if x != u and x not in adj[u]), F(0))
                    Rv = sum((w[x] for x in range(n) if x != v and x not in adj[v]), F(0))
                    z_update = z-w[u]*w[v]+Ru-w[v]+Rv-w[u]
                    d2, a2, _ = graph_data(n, mask | (1 << j), es)
                    w2 = [x+alpha for x in d2]
                    z_direct = sum((w2[a]*w2[b] for a,b in es if b not in a2[a]), F(0))
                    assert z_update == z_direct
                    checks += 1
    summaries = {}
    for n in range(2, 6):
        for a in [F(1,2), F(1), F(2)]:
            probs, summary = exact_dp(n, a)
            summaries[f'n={n},alpha={a}'] = summary
            deterministic = math.comb(n-1, 2)+1
            assert all(row['p_connected'] == 1 for row in summary if row['m'] >= deterministic)
            for row in summary:
                m = row['m']
                alpha = float(a)
                clock = math.log(2+4*m/(n*alpha))
                lower_bound = (32/(n*alpha)
                               +8*(alpha+1)*(alpha+2)*math.expm1(clock)/(n*alpha)
                               +math.exp(alpha*clock)/n+math.expm1(3*alpha*clock/n))
                assert row['p_connected'] <= lower_bound+1e-12
            checks += 2*len(summary)
    probs, _ = exact_dp(5, F(1))
    es = edges_of(5)
    def mask_for(pairs):
        return sum(1 << es.index(tuple(sorted(e))) for e in pairs)
    path = mask_for([(3,0),(0,1),(1,2),(2,4)])
    tri_edge = mask_for([(0,1),(1,2),(2,0),(3,4)])
    assert graph_data(5,path,es)[0] == graph_data(5,tri_edge,es)[0]
    assert probs[path] != probs[tri_edge]
    counterexample = {'n': 5, 'alpha': 1, 'm': 4,
                      'degrees': graph_data(5,path,es)[0],
                      'path_edges': [[3,0],[0,1],[1,2],[2,4]],
                      'triangle_edge': [[0,1],[1,2],[2,0],[3,4]],
                      'path_probability': str(probs[path]),
                      'triangle_edge_probability': str(probs[tri_edge]),
                      'ratio': str(probs[path]/probs[tri_edge])}
    # n=2 exact edge and connectivity clocks: total rate alpha/2.
    for a in [.1,.5,1.,2.,5.]:
        for s in [0.,.1,1.,5.]:
            p_iso = math.exp(-a*s/2)
            for r in [1,2]:
                lower = math.exp(-r*a*s)
                upper = math.exp(-r*a*s+a*r*(r+1)*s/4)
                assert lower-1e-14 <= p_iso <= upper+1e-14
                checks += 1
    # Constants used in the dense proof, harmonic/exponential hitting bounds.
    harmonic = []
    for a in [.1,.5,1,2,5]:
        for delta in [.1,.5,1.]:
            eta = delta/16
            for n in [100,1000,10000]:
                L = int(n**(1-2*eta))
                U = max(L+1, int(.2*n))
                js = np.arange(L,U,dtype=float)+a
                mean = float(np.sum(2/js))
                var = float(np.sum(4/js**2))
                assert mean <= 2*math.log(U/L)+2/L+1e-12
                assert var <= 4/(L+a)**2+4/(L+a)+1e-12
                harmonic.append({'alpha':a,'delta':delta,'n':n,'L':L,'U':U,'mean':mean,'variance':var})
                checks += 2
    report = {'recorded_checks': checks, 'counterexample': counterexample,
              'exact_discrete': summaries, 'hitting_sum_checks': harmonic,
              'scope': 'All states n=2..5; alpha=1/10,1/2,1,2,5. Exact rational arithmetic.'}
    (OUT/'exact_checks.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print('Exact checks:', checks, 'recorded checks; counterexample:', counterexample, flush=True)
    return report


def ctmc_checks():
    reports = []
    for n in [2,3,4,5]:
        es = edges_of(n)
        size = 1 << len(es)
        for alpha in [.1,.5,1.,2.,5.]:
            rr, cc, values = [], [], []
            isolated = np.zeros(size, dtype=int)
            connected = np.zeros(size, dtype=bool)
            edge_count = np.zeros(size, dtype=int)
            degrees = np.zeros((size,n),dtype=int)
            for mask in range(size):
                deg, adj, sizes = graph_data(n,mask,es)
                degrees[mask] = deg
                isolated[mask] = sum(d == 0 for d in deg)
                connected[mask] = len(sizes) == 1
                edge_count[mask] = mask.bit_count()
                w = np.array(deg)+alpha
                W = w.sum()
                total = 0.
                for j,(u,v) in enumerate(es):
                    if not (mask >> j & 1):
                        rate = w[u]*w[v]/W
                        rr.append(mask | (1 << j)); cc.append(mask); values.append(rate)
                        total += rate
                rr.append(mask); cc.append(mask); values.append(-total)
            Q = coo_matrix((values,(rr,cc)),shape=(size,size)).tocsr()
            init = np.zeros(size); init[0] = 1
            for s in sorted(set([0.,.1,.5,1.,2.,math.log(n)/alpha])):
                p = expm_multiply(Q*s,init)
                assert abs(p.sum()-1) < 2e-11
                assert p.min() > -2e-12
                EI = float(np.sum(p * isolated))
                EW = float(np.sum(p * (n*alpha+2*edge_count)))
                assert EW <= n*alpha*math.exp(s)+1e-9
                moments = []
                for r in range(1,n+1):
                    vals = np.array([math.prod(range(int(k)-r+1,int(k)+1)) if k>=r else 0
                                     for k in isolated],dtype=float)
                    actual = float(np.sum(p * vals))
                    nf = math.prod(range(n-r+1,n+1))
                    lo = nf*math.exp(-r*alpha*s)
                    hi = lo*math.exp(alpha*r*(r+1)*s/(2*n))
                    assert lo-2e-9 <= actual <= hi+2e-9, (n,alpha,s,r,lo,actual,hi)
                    moments.append([r,lo,actual,hi])
                # Direct finite-state test of killed-cut component bound.
                for k in range(1,n//2+1):
                    A = set(range(k))
                    is_comp = []
                    no_cross = []
                    for mask in range(size):
                        deg,adj,sizes = graph_data(n,mask,es)
                        nc = all(v not in adj[u] for u in A for v in range(n) if v not in A)
                        no_cross.append(nc)
                        visited = {0}; stack = [0]
                        while stack:
                            u = stack.pop()
                            for v in adj[u] & A - visited:
                                visited.add(v); stack.append(v)
                        is_comp.append(nc and len(visited)==k)
                    cut_p = float(np.sum(p * np.array(no_cross)))
                    h = alpha*k*(n-k)/n
                    assert cut_p <= math.exp(-h*s)+2e-10
                    if k>=2:
                        b = math.comb(k,2)*(k-1+alpha)**2/(n*alpha)
                        assert float(np.sum(p * np.array(is_comp))) <= math.exp(-h*s)*b*s+2e-10
                # Test finite-error martingale probability bound at final time;
                # final deviation is contained in the maximal deviation event.
                for eta in [.1,.25,.5]:
                    actual = float(np.sum(p * (np.abs((n*alpha+2*edge_count)/(n*alpha*math.exp(s))-1)>=eta)))
                    bound = 8/(eta**2*n*alpha)+4*(alpha+1)*(alpha+2)*math.expm1(s)/(eta*n*alpha)
                    assert actual <= bound+2e-10
                reports.append({'n':n,'alpha':alpha,'s':s,'p_connected':float(np.sum(p*connected)),
                                'p_no_isolates':float(np.sum(p*(isolated==0))), 'E_I':EI,'E_W':EW,
                                'isolated_factorial_bounds':moments})
    (OUT/'ctmc_checks.json').write_text(json.dumps(reports,indent=2, allow_nan=False)+'\n')
    print('Independent sparse-generator checks:',len(reports),'parameter-time combinations',flush=True)
    return reports


def simulate(n, alpha, rng, snapshot_times=()):
    """Exact Gillespie implementation; no multigraph approximation or time discretization."""
    if n < 2 or alpha <= 0:
        raise ValueError('simulator requires n>=2 and alpha>0; n=1 has T=0 analytically')
    adj = np.eye(n,dtype=bool)  # diagonal unavailable
    w = np.full(n,alpha,dtype=float)
    R = np.full(n,(n-1)*alpha,dtype=float)
    deg = np.zeros(n,dtype=int)
    parent = list(range(n)); sizes = [1]*n; comps = n
    def root(v):
        while parent[v] != v:
            parent[v] = parent[parent[v]]; v = parent[v]
        return v
    s = 0.; W = n*alpha
    snapshots = {}; ordered = sorted(snapshot_times); si = 0
    tc = None; mc = None
    N = math.comb(n,2)
    for m in range(N):
        rates = w*np.maximum(R,0.)
        cdf = np.cumsum(rates)
        total = cdf[-1]
        assert total > 0
        next_s = s+rng.exponential(2*W/total)
        while si<len(ordered) and ordered[si]<next_s:
            t = ordered[si]
            snapshots[str(t)] = {'m':m,'I':int(np.sum(deg==0)), 'W':W,
                                  'density':m/N,'growth_ratio':W/(n*alpha*math.exp(t))}
            si += 1
        if tc is not None and si==len(ordered):
            break
        u = min(n-1,int(np.searchsorted(cdf,rng.random()*total,side='right')))
        vw = w*(~adj[u]); vcdf = np.cumsum(vw)
        v = min(n-1,int(np.searchsorted(vcdf,rng.random()*vcdf[-1],side='right')))
        assert u != v and not adj[u,v]
        wa,wb = w[u],w[v]
        adj[u,v] = adj[v,u] = True
        R[u] -= wb; R[v] -= wa
        R += (~adj[u]).astype(float)+(~adj[v]).astype(float)
        w[u] += 1; w[v] += 1; deg[u] += 1; deg[v] += 1
        W += 2; s = next_s
        ru,rv = root(u),root(v)
        if ru != rv:
            if sizes[ru]<sizes[rv]: ru,rv=rv,ru
            parent[rv]=ru; sizes[ru]+=sizes[rv]; comps-=1
        if comps==1 and tc is None:
            tc=s; mc=m+1
        if n<=12 or (m+1)%1000==0:
            direct_R = np.sum((~adj)*w, axis=1)
            assert np.max(np.abs(R-direct_R)) < 1e-7
            assert abs(W-w.sum())<1e-7
    while si<len(ordered):
        t = ordered[si]
        snapshots[str(t)] = {'m':N,'I':0,'W':W,'density':1.,'growth_ratio':W/(n*alpha*math.exp(t))}
        si += 1
    assert tc is not None
    return {'n':n,'alpha':alpha,'T_edges':mc,'T_clock':tc,
            'centered_clock':alpha*tc-math.log(n),'T_density':mc/N,
            'T_scaled_sparse':mc/n**(1+1/alpha),'snapshots':snapshots}


def simulation_checks(quick=False):
    rng = np.random.default_rng(20261201)
    rows = []
    specs = [(32,80),(64,60),(128,40),(256,24)] if not quick else [(32,16),(64,12)]
    for alpha in [.25,.5,1.,2.,4.]:
        for n,reps in specs:
            times = [.5*math.log(n),.8*math.log(n),math.log(n),1.2*math.log(n),1.5*math.log(n)]
            for _ in range(reps):
                rows.append(simulate(n,alpha,rng,times))
            group = rows[-reps:]
            print('Simulation',n,alpha,reps,'median density',round(float(np.median([r['T_density'] for r in group])),4),
                  'clock CDF(0)',round(float(np.mean([r['centered_clock']<=0 for r in group])),4),flush=True)
    summary = []
    for alpha in [.25,.5,1.,2.,4.]:
        for n,reps in specs:
            g = [r for r in rows if r['alpha']==alpha and r['n']==n]
            entry = {'alpha':alpha,'n':n,'replications':reps,
                     'median_T_density':float(np.median([r['T_density'] for r in g])),
                     'mean_T_density':float(np.mean([r['T_density'] for r in g])),
                     'median_sparse_scaled_T':float(np.median([r['T_scaled_sparse'] for r in g])),
                     'clock_cdf':{str(c):float(np.mean([r['centered_clock']<=c for r in g])) for c in [-1,0,1]},
                     'gumbel_cdf':{str(c):math.exp(-math.exp(-c)) for c in [-1,0,1]},
                     'snapshot_means':{str(t):{key:float(np.mean([r['snapshots'][str(t)][key] for r in g]))
                                               for key in ['density','I','growth_ratio']} for t in times_for(n)}}
            summary.append(entry)
    (OUT/'simulations_raw.json').write_text(json.dumps(rows,indent=2, allow_nan=False)+'\n')
    (OUT/'simulations_summary.json').write_text(json.dumps(summary,indent=2, allow_nan=False)+'\n')
    return summary


def naive_hitting(n, alpha, rng):
    """Independent implementation: enumerate all nonedges afresh each step."""
    es = edges_of(n)
    mask=0; t=0.
    while True:
        deg,adj,sizes=graph_data(n,mask,es)
        if len(sizes)==1:
            return mask.bit_count(),t
        opts=[(j,(deg[u]+alpha)*(deg[v]+alpha))
              for j,(u,v) in enumerate(es) if not (mask>>j & 1)]
        z=sum(w for j,w in opts)
        W=n*alpha+2*mask.bit_count()
        t+=rng.exponential(W/z)
        draw=rng.random()*z
        for j,weight in opts:
            draw-=weight
            if draw<=0:
                mask|=1<<j
                break


def sampler_audit():
    reports=[]
    if not (OUT/'ctmc_checks.json').exists():
        ctmc_checks()
    ctmc=json.loads((OUT/'ctmc_checks.json').read_text())
    n=5; reps=4000
    for a in [.5,1.,2.]:
        alpha=F(str(a))
        _,dp=exact_dp(n,alpha)
        rng=np.random.default_rng(9053+int(100*a))
        fast=[simulate(n,a,rng) for _ in range(reps)]
        slow=[naive_hitting(n,a,rng) for _ in range(reps)]
        for mode,edge_hits,clock_hits in [
            ('vertex_rates',np.array([r['T_edges'] for r in fast]),np.array([r['T_clock'] for r in fast])),
            ('enumerated_nonedges',np.array([r[0] for r in slow]),np.array([r[1] for r in slow]))]:
            maximum=0.
            for row in dp:
                p=row['p_connected']; empirical=float(np.mean(edge_hits<=row['m']))
                tolerance=6*math.sqrt(p*(1-p)/reps)+2/reps
                assert abs(empirical-p)<=tolerance,(a,mode,row['m'],p,empirical)
                maximum=max(maximum,abs(empirical-p))
            p_clock=next(r['p_connected'] for r in ctmc
                         if r['n']==n and r['alpha']==a and math.isclose(r['s'],math.log(n)/a))
            clock_empirical=float(np.mean(clock_hits<=math.log(n)/a))
            assert abs(clock_empirical-p_clock)<=6*math.sqrt(p_clock*(1-p_clock)/reps)+2/reps
            # Store independent comparisons; a six-standard-error band is an
            # explicitly probabilistic diagnostic, not a deterministic bound.
            reports.append({'alpha':a,'n':n,'replications':reps,'method':mode,
                            'maximum_discrete_CDF_error':maximum,
                            'clock_cdf_at_log_n_over_alpha':clock_empirical,
                            'exact_clock_cdf':p_clock})
    (OUT/'sampler_audit.json').write_text(json.dumps(reports,indent=2,allow_nan=False)+'\n')
    print('Independent sampler audit:',len(reports),'batches x',reps,'replications',flush=True)


def times_for(n):
    return [.5*math.log(n),.8*math.log(n),math.log(n),1.2*math.log(n),1.5*math.log(n)]


def parameter_checks():
    checks=0
    for a in [.01,.1,.25,.5,.99,1.,1.01,2.,4.,100.]:
        for x in [.001,.1,1.,10.,1000.]:
            c=a*math.log(2*x/a)
            exponent=math.exp(-c) if -c<700 else math.inf
            F1=math.exp(-exponent)
            log_exponent=a*math.log(a/(2*x))
            F2=math.exp(-math.exp(log_exponent)) if log_exponent<700 else 0.
            assert math.isclose(F1,F2,rel_tol=1e-10,abs_tol=1e-12)
            # critical clock converts to the edge constant alpha/2, not alpha.
            assert math.isclose(a/2*math.exp(c/a),x,rel_tol=1e-12)
            checks+=2
        if a<1:
            delta=min(.5,(1/a-1)/2)
            assert a*(1+delta)<1
            assert delta>0
            checks+=2
    # Verify cut-tail estimates at finite, nonasymptotic parameter points.
    tail=[]
    for n in [100,1000,10000,100000]:
        for c in [-2.,0.,2.]:
            for k in range(2,n//2+1):
                log_actual=gammaln(n+1)-gammaln(k+1)-gammaln(n-k+1)-(math.log(n)+c)*k*(1-k/n)
                if k<=n/math.log(n):
                    log_bound=k*(3+abs(c)-math.log(k))
                else:
                    log_bound=k*(1+math.log(math.log(n))-(math.log(n)+c)/2)
                assert log_actual<=log_bound+1e-6,(n,c,k,log_actual,log_bound)
                checks+=1
    (OUT/'parameter_checks.json').write_text(json.dumps({'checks':checks,'scope':'Threshold constants, cut summation ranges, dense-proof delta choices.'},indent=2)+'\n')
    print('Parameter/asymptotic algebra checks:',checks,flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for flag in ['all','exact','ctmc','simulate','parameters','quick','sampler-audit']:
        ap.add_argument('--'+flag,action='store_true')
    args=ap.parse_args()
    start=time.time()
    if not any([args.all,args.exact,args.ctmc,args.simulate,args.parameters,args.sampler_audit]): args.all=True
    if args.all or args.exact: exact_checks()
    if args.all or args.ctmc: ctmc_checks()
    if args.all or args.parameters: parameter_checks()
    if args.all or args.sampler_audit: sampler_audit()
    if args.all or args.simulate: simulation_checks(args.quick)
    print('Elapsed seconds:',round(time.time()-start,2),flush=True)

if __name__=='__main__': main()
