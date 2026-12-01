#!/usr/bin/env python3
"""Independent verification checks; Python standard library only.

No imports from, execution of, or reliance on explore.py. Fractions
check finite-state identities; Decimal uniformization checks clock laws.
These diagnostics do not prove an asymptotic theorem. Run normally (no -O).
"""
from collections import Counter
from decimal import Decimal, localcontext
from fractions import Fraction as F
from itertools import combinations, permutations
import hashlib
import json
import math
from pathlib import Path

COUNTS = Counter()


def check(condition, category):
    if not condition:
        raise AssertionError(category)
    COUNTS[category] += 1


def rising(w, r):
    result = F(1)
    for j in range(r):
        result *= w + j
    return result


def graph(n, mask, alpha):
    edges = list(combinations(range(n), 2))
    degrees = [0] * n
    neighbors = [set() for _ in range(n)]
    for i, (u, v) in enumerate(edges):
        if mask & (1 << i):
            degrees[u] += 1
            degrees[v] += 1
            neighbors[u].add(v)
            neighbors[v].add(u)
    weights = [d + alpha for d in degrees]
    W = sum(weights)
    raw = {i: weights[u] * weights[v] for i, (u, v) in enumerate(edges)
           if not mask & (1 << i)}
    rates = {i: weight / W for i, weight in raw.items()}
    return edges, degrees, neighbors, weights, W, raw, rates


def exact_states():
    alphas = [F(1, 10), F(1, 2), F(1), F(2), F(5)]
    for n in range(2, 6):
        for alpha in alphas:
            for mask in range(1 << math.comb(n, 2)):
                es, ds, adj, ws, W, raw, qs = graph(n, mask, alpha)
                COUNTS['graph_parameter_states'] += 1
                Z, rate = sum(raw.values()), sum(qs.values())
                S = sum(w*w for w in ws)
                T = sum(ws[u]*ws[v] for i, (u, v) in enumerate(es)
                        if mask & (1 << i))
                D = S + 2*T
                check(2*Z == W*W-S-2*T, 'unordered_normalizer')
                check(rate == (W-D/W)/2, 'total_clock_rate')
                check(W == n*alpha+2*mask.bit_count(), 'weight_edge_identity')
                if Z:
                    for i in raw:
                        check(qs[i]/rate == raw[i]/Z, 'exact_jump_chain')
                    check(1/rate == W/Z, 'exact_mean_holding_time')
                else:
                    check(rate == 0 and D == W*W, 'absorbing_complete_graph')
                generator_W = sum(2*q for q in qs.values())
                generator_W2 = sum(q*((W+2)**2-W**2) for q in qs.values())
                check(generator_W == W-D/W, 'generator_W')
                check(generator_W2-2*W*generator_W == 4*rate <= 2*W,
                      'martingale_bracket')
                upper1 = sum((d+1)*w*w for d, w in zip(ds, ws))
                upper2 = sum((w+1)*w*w for w in ws)
                check(D <= upper1 <= upper2 <= sum(rising(w, 3) for w in ws),
                      'cubic_loss_bound')
                for v, w in enumerate(ws):
                    vertex_rate = sum(q for i, q in qs.items() if v in es[i])
                    lost = w + sum(ws[u] for u in adj[v])
                    check(vertex_rate == w*(1-lost/W) <= w, 'vertex_generator')
                    for r in range(1, 5):
                        increment = rising(w+1, r)-rising(w, r)
                        check(increment == r*rising(w, r)/w,
                              'rising_factorial_difference')
                        check(vertex_rate*increment <= r*rising(w, r),
                              'supermartingale_drift')
                for subset in range(1, 1 << n):
                    A = {v for v in range(n) if subset & (1 << v)}
                    k = len(A)
                    if all(ds[v] == 0 for v in A):
                        hazard = sum(q for i, q in qs.items() if A.intersection(es[i]))
                        exact = k*alpha-alpha**2*k*(k+1)/(2*W)
                        check(hazard == exact, 'isolated_set_exact_hazard')
                        check(k*alpha-alpha*k*(k+1)/(2*n) <= hazard <= k*alpha,
                              'isolated_hazard_sandwich')
                    if k == n or any(adj[v]-A for v in A):
                        continue
                    crossing = {i: q for i, q in qs.items()
                                if (es[i][0] in A) != (es[i][1] in A)}
                    cross_rate = sum(crossing.values())
                    X = sum(ws[v] for v in A)
                    Y = W-X
                    check(cross_rate == X*Y/(X+Y) >= alpha*k*(n-k)/n,
                          'uncrossed_cut_hazard')
                    internal = sum(q for i, q in qs.items() if set(es[i]) <= A)
                    b = F(math.comb(k, 2))*(k-1+alpha)**2/(n*alpha)
                    check(internal <= b, 'suppressed_internal_rate_bound')
                    surviving = {i: q for i, q in qs.items() if i not in crossing}
                    # Restricted original generator is the suppressed generator
                    # minus the killing rate, including its diagonal entries.
                    check(-rate == -sum(surviving.values())-cross_rate,
                          'killed_generator_diagonal')
                    for i, q in surviving.items():
                        check(q == raw[i]/W, 'suppressed_offdiagonal_unchanged')


def connected(n, mask):
    reached = {0}
    edges = list(combinations(range(n), 2))
    while True:
        nxt = reached | {v for i, (u, v) in enumerate(edges)
                         if mask & (1 << i) and u in reached}
        nxt |= {u for i, (u, v) in enumerate(edges)
                if mask & (1 << i) and v in reached}
        if nxt == reached:
            return len(reached) == n
        reached = nxt


def counterexample():
    n, alpha = 5, F(1)
    edges = list(combinations(range(n), 2))
    dist = {0: F(1)}
    connectivity = {}
    at_four = None
    for m in range(11):
        check(sum(dist.values()) == 1, 'exact_discrete_mass')
        if 4 <= m <= 7:
            connectivity[m] = sum(p for mask, p in dist.items() if connected(n, mask))
        if m == 4:
            at_four = dist.copy()
        nxt = {}
        for mask, p in dist.items():
            _, _, _, _, _, raw, _ = graph(n, mask, alpha)
            Z = sum(raw.values())
            for i, wt in raw.items():
                target = mask | (1 << i)
                nxt[target] = nxt.get(target, F(0))+p*wt/Z
        dist = nxt
    targets = [((0, 3), (0, 1), (1, 2), (2, 4)),
               ((0, 1), (1, 2), (0, 2), (3, 4))]
    probabilities = []
    for target in targets:
        ids = [edges.index(tuple(sorted(e))) for e in target]
        mask = sum(1 << i for i in ids)
        check(graph(n, mask, alpha)[1] == [2, 2, 2, 1, 1], 'same_labelled_degrees')
        # Second calculation: sum the 4! ordered edge histories of this target.
        ordered_sum = F(0)
        for order in permutations(ids):
            state, p = 0, F(1)
            for i in order:
                raw = graph(n, state, alpha)[5]
                p *= raw[i]/sum(raw.values())
                state |= 1 << i
            ordered_sum += p
        check(ordered_sum == at_four[mask], 'history_sum_equals_markov_recursion')
        probabilities.append(ordered_sum)
    check(probabilities == [F(313, 148200), F(973, 433200)], 'requested_counterexample')
    check(probabilities[0]/probabilities[1] == F(11894, 12649), 'counterexample_ratio')
    expected = [F(42477, 108680), F(902653, 1290575), F(26191927, 29683225), F(1)]
    check(list(connectivity.values()) == expected, 'exact_connectivity_table')
    return {'path': str(probabilities[0]), 'triangle_plus_edge': str(probabilities[1]),
            'ratio': str(probabilities[0]/probabilities[1]),
            'connectivity_probabilities': {str(m): str(p) for m, p in connectivity.items()}}


def dec(q):
    q = F(q)
    return Decimal(q.numerator)/Decimal(q.denominator)


def clock_distribution(n, alpha, time):
    """Uniformization of the generator, with a geometric Poisson-tail bound."""
    rows = [graph(n, mask, alpha)[6] for mask in range(1 << math.comb(n, 2))]
    uniform_rate = max(sum(row.values()) for row in rows)
    z = dec(uniform_rate)*time
    weight = (-z).exp()
    vector = [Decimal(0)]*len(rows)
    vector[0] = Decimal(1)
    total = [weight*v for v in vector]
    transitions = [[(mask | (1 << i), dec(q/uniform_rate)) for i, q in row.items()]
                   for mask, row in enumerate(rows)]
    stays = [1-sum(p for _, p in row) for row in transitions]
    k = 0
    while True:
        k += 1
        nxt = [Decimal(0)]*len(rows)
        for mask, v in enumerate(vector):
            nxt[mask] += v*stays[mask]
            for target, p in transitions[mask]:
                nxt[target] += v*p
        vector = nxt
        weight *= z/k
        total = [p+weight*v for p, v in zip(total, vector)]
        ratio = z/(k+1)
        if ratio < 1 and weight*ratio/(1-ratio) < Decimal('1e-52'):
            break
        if k > 2000:
            raise AssertionError('uniformization failed to converge')
    check(abs(sum(total)-1) < Decimal('1e-49'), 'uniformized_clock_mass')
    return total


def clock_laws():
    with localcontext() as ctx:
        ctx.prec = 65
        tolerance = Decimal('1e-47')
        for n in (2, 3, 4):
            for alpha in (F(1, 2), F(1), F(2)):
                for t in (Decimal('0.25'), Decimal('1'), Decimal('3')):
                    dist = clock_distribution(n, alpha, t)
                    COUNTS['uniformized_clock_cases'] += 1
                    if n == 2:
                        check(abs(dist[0]-(-dec(alpha)*t/2).exp()) < tolerance,
                              'n2_exact_exponential_rate_alpha_over_2')
                    for r in range(1, n+1):
                        moment = Decimal(0)
                        for mask, p in enumerate(dist):
                            isolates = sum(d == 0 for d in graph(n, mask, alpha)[1])
                            if isolates >= r:
                                moment += p*math.prod(range(isolates-r+1, isolates+1))
                        falling_n = math.prod(range(n-r+1, n+1))
                        low = falling_n*(-r*dec(alpha)*t).exp()
                        high = low*(dec(alpha)*r*(r+1)*t/(2*n)).exp()
                        check(low-tolerance <= moment <= high+tolerance,
                              'clock_factorial_moment_bounds')
                    for k in range(1, n//2+1):
                        A = set(range(k))
                        h = dec(alpha)*k*(n-k)/n
                        cut_prob = Decimal(0)
                        component_prob = Decimal(0)
                        for mask, p in enumerate(dist):
                            es, ds, adj, *_ = graph(n, mask, alpha)
                            if all(not (adj[v]-A) for v in A):
                                cut_prob += p
                                reached = {0}
                                while True:
                                    nxt = reached | set().union(*(adj[v] for v in reached))
                                    if nxt == reached:
                                        break
                                    reached = nxt
                                if reached == A:
                                    component_prob += p
                        check(cut_prob <= (-h*t).exp()+tolerance,
                              'clock_uncrossed_cut_bound')
                        if k >= 2:
                            b = dec(F(math.comb(k, 2))*(k-1+alpha)**2/(n*alpha))
                            check(component_prob <= (-h*t).exp()*b*t+tolerance,
                                  'clock_fixed_component_bound')


def conversion_constants():
    # y=e^(c/alpha). Algebraic verification for integer alpha and rational x.
    for alpha in (2, 3, 5):
        for x in (F(1, 10), F(1), F(7, 3)):
            y = 2*x/alpha
            check(F(alpha, 2)*y == x, 'edge_clock_constant_exact')
            check(y**(-alpha) == (alpha/(2*x))**alpha, 'gumbel_constant_exact')
    # Exact exponents at n=b^alpha eliminate rounding in n^(1/alpha).
    for alpha in (2, 3, 5):
        for b in (10, 100):
            n, x = b**alpha, F(7, 3)
            exp_s = b*(2*x/alpha)
            leading_W = n*alpha*exp_s
            edges = (leading_W-n*alpha)/2
            scale = n*b
            check(edges/scale == x-F(alpha, 2*b), 'initial_weight_subtraction')
            eta = F(1, 4)
            threshold = eta*n*alpha/2
            check(2*n*alpha/threshold**2 == 8/(eta**2*n*alpha),
                  'maximal_martingale_error_constant')
            loss_mean_bound = 2*(alpha+1)*(alpha+2)*(exp_s-1)
            check(loss_mean_bound/threshold ==
                  4*(alpha+1)*(alpha+2)*(exp_s-1)/(eta*n*alpha),
                  'stopped_loss_error_constant')
        # n=b^(3 alpha), eta=n^(-(1-1/alpha)/3). Both error terms decay.
        previous = None
        for b in (10, 100, 1000):
            n = b**(3*alpha)
            eta = F(1, b**(alpha-1))
            exp_s = b**3*F(14, 3*alpha)
            variance_term = 8/(eta**2*n*alpha)
            loss_term = 4*(alpha+1)*(alpha+2)*(exp_s-1)/(eta*n*alpha)
            if previous is not None:
                check(variance_term < previous[0] and loss_term < previous[1],
                      'shrinking_relative_clock_error')
            previous = variance_term, loss_term
    check(F(32)+48+2 == 82 and F(192)+4 == 196, 'critical_finite_constants')
    for alpha in (F(1, 10), F(1, 2), F(2)):
        check(graph(2, 0, alpha)[6][0] == alpha/2, 'n2_generator_constant')


def main():
    exact_states()
    fractions = counterexample()
    conversion_constants()
    clock_laws()
    output = {'status': 'PASS', 'checks': dict(sorted(COUNTS.items())),
              'counterexample': fractions,
              'scope': 'Finite diagnostics; no formal proof checker.'}
    Path(__file__).with_name('referee_check.json').write_text(json.dumps(output, indent=2)+'\n')
    print(json.dumps(output, indent=2))


if __name__ == '__main__':
    main()
