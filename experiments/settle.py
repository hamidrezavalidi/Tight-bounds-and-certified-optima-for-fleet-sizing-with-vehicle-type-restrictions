#!/usr/bin/env python3
"""Settles one instance exactly: is the best known fleet optimal, or is one vehicle fewer possible?

Works for two or three types, for the standard, structured and realistic labelings, and for route subsets.

Stages (each prints one line; the run stops as soon as upper and lower bound meet):
  SOLVER  fixing and repair, checked independently (fleetsize.check).
  LP      the time-space network LP with one budget column per type (K_c = vehicles of type c) and a total column.
          ceil(LP) is a valid lower bound.  Rounding candidates and a local search may lower the upper bound.
  BUDGET  let UB be the best known fleet.  A cheaper solution has integer budgets with total at most UB - 1, and an
          idle vehicle can always be added, so some integer budget vector with total exactly UB - 1 must be feasible
          for the LP.  These vectors are enumerated with two LPs per coordinate (smallest and largest value of one
          budget, the earlier ones fixed).  If there is none, UB is optimal.  Otherwise LP solutions with integer
          budgets are rounded and improved by local search.
  EXACT   one integer program per remaining budget vector (budgets bounded above by the vector, total at most
          UB - 1) if there are only a few vectors, otherwise a single program; reduced-cost fixing first.  If every
          program is infeasible, UB is optimal.  A solution that is found is re-evaluated by maximum flow.
  BUDGET and EXACT are repeated while a better solution keeps being found.

  python experiments/settle.py --city brisbane --types 2 --source structured --labeling quadrants
  python experiments/settle.py --city melbourne --types 2 --source structured --labeling "peak hours"
  python experiments/settle.py --city brisbane --types 2 --max-trips 1000
  python experiments/settle.py --city brisbane --types 2 --max-trips 16000 --backend highs
  python experiments/settle.py --city melbourne --types 2 --max-trips 12000
  python experiments/settle.py --city brisbane --types 3 --source realistic --labeling "profile trip" --seconds3 900 --budget-lp-seconds 900 --mip-seconds 10800

The standard instance is 'by trip, 25%/25%, seed 1' unless --mode, --p, --q, --seed say otherwise.  --start lp skips
the SOLVER stage.  Three types need Gurobi for the solver; --solver highs runs the LP and integer programs with HiGHS.
"""
import argparse, math, os, sys, time
import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, hstack, vstack
import _setup
from fleetsize.instances import instance, append
from fleetsize.timetable import CITIES
from fleetsize.network import build, node_times, model, shares, candidates, improve, Evaluator, LP, solve, parse_params
from fleetsize.check import check
from fleetsize.solver import Graph, solve_two, solve_three
from run_fixing_repair import save


def extend(A, b, pull, T):
    """Adds the budget columns K_c = sum of the pull-out columns of type c, and the total column Ktot = sum of K_c."""
    m, nv = A.shape; rows = []; cols = []; vals = []
    for c in range(T):
        rows += [np.full(len(pull[c]), c), [c]]; cols += [pull[c], [nv + c]]; vals += [np.ones(len(pull[c])), [-1.0]]
    rows += [np.full(T, T), [T]]; cols += [nv + np.arange(T), [nv + T]]; vals += [np.ones(T), [-1.0]]
    E = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(T + 1, nv + T + 1))
    A2 = vstack([hstack([A, csr_matrix((m, T + 1))]), E]).tocsr(); cost2 = np.zeros(nv + T + 1); cost2[nv + T] = 1.0
    return A2, np.concatenate([b, np.zeros(T + 1)]), cost2

def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--city', required=True, choices=CITIES); ap.add_argument('--types', type=int, default=2, choices=(2, 3)); ap.add_argument('--source', default='standard', choices=('standard', 'structured', 'realistic'))
    ap.add_argument('--mode', default='trip', choices=('line', 'trip')); ap.add_argument('--p', type=float, default=0.25); ap.add_argument('--q', type=float, default=None); ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--labeling', default=None); ap.add_argument('--max-trips', type=int, default=0); ap.add_argument('--solver', default='gurobi', choices=('gurobi', 'highs'))
    ap.add_argument('--backend', default=None, choices=('gurobi', 'highs', 'greedy'), help='LP solver of the two-type repair phase (default: same as --solver)')
    ap.add_argument('--start', default='solver', choices=('solver', 'lp')); ap.add_argument('--solver-seeds', nargs='+', type=int, default=[1], help='two types: the solver is run once per seed and the best result is kept'); ap.add_argument('--seconds', type=float, default=120.0); ap.add_argument('--seconds3', type=float, default=420.0)
    ap.add_argument('--ls-seconds', type=float, default=300.0); ap.add_argument('--mip-seconds', type=float, default=7200.0, help='time limit of each integer program')
    ap.add_argument('--budget-lps', type=int, default=12, help='most LPs the BUDGET stage may solve per round to enumerate budget vectors'); ap.add_argument('--budget-lp-seconds', type=float, default=1800.0, help='time limit of each of these LPs (Gurobi)')
    ap.add_argument('--budget-round', type=int, default=3, help='how many budget vectors (closest to the LP budgets) are used for rounding'); ap.add_argument('--split-max', type=int, default=3, help='one integer program per budget vector if there are at most this many, otherwise a single program')
    ap.add_argument('--no-budget', action='store_true'); ap.add_argument('--rounds', type=int, default=4)
    ap.add_argument('--lp-params', default=''); ap.add_argument('--grb-params', default=''); ap.add_argument('--force-exact', action='store_true', help='control: run LP, BUDGET and EXACT even if the solver already proved its solution')
    ap.add_argument('--handicap', type=int, default=0, help='test only: pretend the best known fleet is this many vehicles larger and switch rounding and local search off, so that the integer program has to find the real one')
    ap.add_argument('--log-dir', default=None, help='folder for the Gurobi logs'); ap.add_argument('--out', default=os.path.join(_setup.RESULTS, 'settle.jsonl')); ap.add_argument('--save-dir', default=None)
    a = ap.parse_args(); T = a.types; backend = a.backend or a.solver
    if a.source != 'standard' and not a.labeling: sys.exit('--labeling is required with --source ' + a.source)
    rows, L, date, label = instance(a.city, T, a.source, a.mode, a.p, a.q, a.seed, a.labeling, a.max_trips); n = len(rows)
    g = build(rows); times = node_times(g, rows); ev = Evaluator(g, T)
    allowed = lambda asg_: bool(((L >> asg_) & 1).all())
    slug = ('%s%g-%gs%d' % (a.mode, 100 * a.p, 100 * (a.p if a.q is None else a.q), a.seed)) if a.source == 'standard' else label.replace(' ', '_').replace('/', '-')
    tag = '%s_k%d_%s_n%d' % (a.city, T, slug, a.max_trips)
    rec = dict(city=a.city, types=T, source=a.source, labeling=label, n=n, max_trips=a.max_trips, service_date=date, solver=a.solver, start=a.start, handicap=a.handicap,
               list_sizes=[int((np.array([bin(int(v)).count('1') for v in L]) == k).sum()) for k in (1, 2, 3)])
    UB = None; asg = None; LB = 0; source = None; verdict = None; solver_cost = None; solver_dual = None

    # SOLVER
    if a.start == 'solver':
        links = Graph(rows); t0 = time.time()
        if T == 2:
            sol = None; per_seed = []
            for sd in a.solver_seeds:
                s_ = solve_two(links, L.astype(np.int32), backend=backend, seconds=a.seconds, seed=sd); per_seed.append((sd, int(s_['cost']), int(s_['lower'])))
                if sol is None or s_['cost'] < sol['cost']: sol = s_
                if s_['cost'] == s_['lower']: break
            rec['solver_seeds'] = per_seed
        else:
            f_ = max(1.0, a.seconds3 / 420.0)                       # a longer total budget stretches the four stage windows in proportion
            sol = solve_three(links, [int(v) for v in L], seconds=a.seconds3, first=60.0 * f_, restart=100.0 * f_, reverse=120.0 * f_, last=120.0 * f_)
        rec['t_solver'] = round(time.time() - t0, 2); c = check(g, times, L, T, sol)
        if not c['allowed']: sys.exit('the solver returned a type that is not allowed for some trip')
        solver_dual = sol.get('dual') if c.get('price_valid') else None
        asg = np.asarray(sol['assignment'], dtype=np.int64); UB = solver_cost = int(c['check_cost']); LB = int(c['check_lower']) if c['check_lower'] is not None else 0; source = 'solver'
        rec.update(solver_cost=UB, solver_lower=int(sol['lower']), solver_lower_verified=c['solver_lower_verified'], lower_after_solver=LB)
        print('SOLVER', {k: rec.get(k) for k in ('n', 'list_sizes', 'solver_cost', 'solver_lower_verified', 'lower_after_solver', 't_solver')}, flush=True)
        if a.handicap: UB += a.handicap; asg = None; source = 'handicap'; rec['handicap_upper'] = UB      # the assignment is forgotten on purpose
        elif UB == LB and not a.force_exact: verdict = 'solver solution proved optimal by its own certificate'

    if verdict is None:
        # LP
        A, b, cost, cover, pull = model(g, L, T); nv = A.shape[1]; A2, b2, cost2 = extend(A, b, pull, T); del A
        KC = nv + np.arange(T); KT = nv + T; hi = np.full(nv + T + 1, float(n)); hi[KT] = float(T * n)
        rec.update(rows=int(A2.shape[0]), columns=int(A2.shape[1])); t0 = time.time()
        lp = LP(A2, b2, cost2, a.solver, parse_params(a.lp_params), hi); st, val, x, y = lp.solve()
        if st != 'optimal': sys.exit('the LP was not solved to optimality')
        rc = cost2 - A2.T.dot(y); DB = float(b2.dot(y) + (np.minimum(rc, 0) * hi).sum())            # Lagrangian bound, valid for any y
        clean = abs(DB - val) <= 1e-3; lp_bound = int(math.ceil(val - 1e-4)) if clean else int(math.ceil(DB - 1e-6))
        k = [float(v) for v in x[KC]]; z = shares(cover, x)
        rec.update(LP=round(float(val), 6), DB=round(DB, 6), LP_budgets=[round(v, 4) for v in k], lp_bound=lp_bound, n_fractional=int(((z > 1e-4) & (z < 1 - 1e-4)).any(axis=1).sum()), t_lp=round(time.time() - t0, 2))
        LB = max(LB, lp_bound)

        def round_and_search(z_, k_, name, budget_s):
            """Best rounding of the shares z_, then local search from it if that could still help.  Returns True if UB dropped."""
            nonlocal UB, asg, source
            if a.handicap: return False, None                    # test mode: only the integer program may produce a solution
            best = None
            for nm, cand in candidates(L, z_, k_, T):
                v = ev.total(cand)
                if best is None or v < best[0]: best = (v, cand, nm)
            better = False
            if UB is None or best[0] < UB: UB, asg, source = int(best[0]), best[1], name + ' rounding (' + best[2] + ')'; better = True
            if UB > LB and budget_s > 0:
                starts = [(int(best[0]), best[1], name + ' rounding')] + ([(UB, asg, source)] if asg is not None and best[0] > UB else [])
                for sv, sa, sn in starts:
                    if UB <= LB: break
                    hv, ha, _ = improve(ev, g, L, z_, sa, sv, budget_s / len(starts))
                    if hv < UB: UB, asg, source = int(hv), ha, sn + ' + local search'; better = True
            return better, int(best[0])

        t0 = time.time(); _, r0 = round_and_search(z, k, 'LP', a.ls_seconds); rec.update(ROUND=r0, upper_after_lp=UB, lower_after_lp=LB, t_round_ls=round(time.time() - t0, 2))
        print('LP', {kk: rec.get(kk) for kk in ('columns', 'LP', 'DB', 'LP_budgets', 'lp_bound', 'n_fractional', 'ROUND', 'upper_after_lp', 'lower_after_lp', 't_lp', 't_round_ls')}, flush=True)
        if UB == LB and not a.force_exact: verdict = '%s solution proved optimal by the LP bound' % source

        rounds = []; rnd = 0
        while verdict is None and rnd < a.rounds:
            rnd += 1; target = UB - 1; info_r = dict(round=rnd, target=target); improved = False
            if target < lp_bound:                                   # only reachable with --force-exact: nothing below the LP bound exists
                LB = UB; verdict = '%s solution proved optimal by the LP bound' % source; break

            # BUDGET: integer budget vectors with total exactly `target` that the LP allows
            cands = None; complete = False
            if not a.no_budget:
                t0 = time.time(); lp.set_bounds(KT, 0.0, float(target)); lp.set_cost(KT, 0.0); lp.time_limit(a.budget_lp_seconds); nlp = 0; trace = []; cands = []; over = False; partial = False
                def rec_enum(prefix):
                    nonlocal nlp, over, partial
                    d = len(prefix)
                    if over: return
                    if d == T - 1: cands.append(prefix + [target - sum(prefix)]); return
                    if nlp + 2 > a.budget_lps: over = True; return
                    ends = []
                    for sgn in (1.0, -1.0):                         # smallest, then largest value of K_d
                        lp.set_cost(KC[d], sgn); st_, v_, _, _ = lp.solve(1 if sgn > 0 else 0); nlp += 1; lp.set_cost(KC[d], 0.0)
                        if st_ == 'infeasible': trace.append((list(prefix), None, None)); return
                        if st_ != 'optimal': over = True; return
                        ends.append(sgn * v_)
                    lo_, hi_ = ends; trace.append((list(prefix), round(lo_, 6), round(hi_, 6)))
                    vals_ = sorted(range(int(math.ceil(lo_ - 1e-4)), int(math.floor(hi_ + 1e-4)) + 1), key=lambda v: abs(v - k[d]))   # the tolerance can only add candidates; closest to the LP budget first
                    if d < T - 2 and len(vals_) > a.split_max: vals_ = vals_[:a.budget_round]; partial = True   # a wide range: the vectors will not be split anyway, so only samples for rounding are collected
                    for v in vals_:
                        lp.set_bounds(KC[d], float(v), float(v)); rec_enum(prefix + [v]); lp.set_bounds(KC[d], 0.0, float(n))
                        if over: return
                rec_enum([]); complete = not (over or partial)                   # if not complete, cands holds the vectors found before the LP limit
                info_r.update(budget_lps=nlp, budget_ranges=trace[:30], budget_vectors=[list(map(int, v)) for v in cands[:50]], n_vectors=len(cands), enumeration_complete=complete)
                if complete and len(cands) == 0:
                    LB = UB; info_r['t_budget'] = round(time.time() - t0, 2); rounds.append(info_r)
                    print('BUDGET', {kk: info_r.get(kk) for kk in ('round', 'target', 'budget_lps', 'budget_ranges', 'n_vectors', 'enumeration_complete', 't_budget')}, flush=True)
                    verdict = '%s solution proved optimal by budget splitting (no integer budget vector with total %d is feasible for the LP)' % (source, target); break
                if cands:                                           # LP solutions with integer budgets: round the ones closest to the LP budgets
                    best_seen = None; some = sorted(cands, key=lambda v: sum(abs(v[c_] - k[c_]) for c_ in range(T)))[:a.budget_round]
                    for vec in some:
                        for c_ in range(T): lp.set_bounds(KC[c_], float(vec[c_]), float(vec[c_]))
                        lp.set_cost(KT, 1.0); st_, v_, x_, _ = lp.solve(1); lp.set_cost(KT, 0.0)
                        for c_ in range(T): lp.set_bounds(KC[c_], 0.0, float(n))
                        if st_ != 'optimal': continue
                        b_, r_ = round_and_search(shares(cover, x_), [float(v) for v in vec], 'budget LP', a.ls_seconds / len(some))
                        best_seen = r_ if best_seen is None else min(best_seen, r_)
                        if b_: improved = True
                        if UB <= target: break
                    info_r['budget_round'] = best_seen
                lp.set_bounds(KT, 0.0, float(T * n)); lp.set_cost(KT, 1.0)
                info_r['t_budget'] = round(time.time() - t0, 2)
                print('BUDGET', {kk: (info_r.get(kk) if kk != 'budget_vectors' else info_r[kk][:8]) for kk in ('round', 'target', 'budget_lps', 'budget_ranges', 'n_vectors', 'enumeration_complete', 'budget_vectors', 'budget_round', 't_budget')}, 'upper', UB, flush=True)
                if UB == LB: rounds.append(info_r); verdict = '%s solution proved optimal by the LP bound' % source; break
                if improved: rounds.append(info_r); continue        # a better solution: next round with a smaller target

            # EXACT: one integer program per budget vector (or one program if the vectors are unknown)
            thr = target - DB; keep = rc[:nv] <= thr + 1e-7      # a column with reduced cost above thr is zero in every solution of cost <= target
            ubv = np.concatenate([np.where(keep, float(n), 0.0), np.full(T, float(n)), [float(target)]])
            info_r.update(rcfix_threshold=round(thr, 6), rcfix_kept=int(keep.sum()), rcfix_removed=int((~keep).sum())); runs = []; all_done = True
            split = complete and len(cands) <= a.split_max; info_r['split'] = bool(split)
            for vi, vec in enumerate(cands if split else [None]):
                u = ubv.copy()
                if vec is not None: u[KC] = np.asarray(vec, float)
                elif complete: u[KC] = np.asarray(cands, float).max(axis=0)         # no feasible vector exceeds these
                logfile = None
                if a.solver == 'gurobi' and a.log_dir:
                    os.makedirs(a.log_dir, exist_ok=True); logfile = os.path.join(a.log_dir, 'settle_%s_r%d_v%d.log' % (tag, rnd, vi))
                info = {}; tr = []; t0 = time.time()
                st, v2, bnd2, x2 = solve(A2, b2, cost2, True, a.solver, a.mip_seconds, logfile, parse_params(a.grb_params), tr if a.solver == 'gurobi' else None, u, duals=info, cutoff=target + 0.5)
                raw = info.get('status', st); finished = (raw in (2, 3, 4, 6)) if a.solver == 'gurobi' else (raw in (0, 2))   # gurobi: optimal, infeasible, inf_or_unbd, cutoff; scipy: optimal, infeasible
                run = dict(vector=(None if vec is None else list(map(int, vec))), mip_status=int(raw), mip_value=None if v2 is None else int(round(v2)), mip_bound=None if bnd2 is None or not np.isfinite(bnd2) else round(float(bnd2), 4),
                           mip_finished=bool(finished), t_mip=round(time.time() - t0, 2), grb_trace=tr[:20])
                if x2 is not None and v2 is not None and round(v2) <= target:
                    asg2 = np.where(cover >= 0, np.asarray(x2)[np.maximum(cover, 0)], 0.0).argmax(axis=1).astype(np.int64); re = ev.total(asg2); run['mip_recheck'] = int(re)
                    if not allowed(asg2): sys.exit('the integer program returned a type that is not allowed')
                    if re < UB: UB, asg, source = int(re), asg2, 'integer program'; improved = True
                runs.append(run); print('EXACT', {kk: v for kk, v in run.items() if kk != 'grb_trace'}, 'upper', UB, flush=True)
                if not finished: all_done = False
                if improved: break
            info_r['exact'] = runs; rounds.append(info_r)
            if improved:
                if UB == LB: verdict = '%s solution proved optimal by the LP bound' % source
                continue
            if all_done: LB = UB; verdict = '%s solution proved optimal by the integer program%s' % (source, 's (one per feasible budget vector)' if split else '')
            else: verdict = 'open: time limit reached'
        if verdict is None: verdict = 'open: round limit reached'
        rec['rounds'] = rounds; rec['lp_solves'] = lp.nsolves; lp.close()

    if asg is None: sys.exit('no solution in hand (handicap without improvement); bounds %s / %s' % (UB, LB))
    fleets = ev.vec(asg); assert sum(fleets) == UB and allowed(asg)
    rec.update(final_upper=int(UB), final_lower=int(LB), final_gap=int(UB - LB), final_fleets=[int(v) for v in fleets], final_source=source, verdict=verdict,
               solver_was_optimal=(None if UB > LB or solver_cost is None else bool(solver_cost == UB)), solver_excess=(None if UB > LB or solver_cost is None else int(solver_cost - UB)))
    append(a.out, rec)
    if a.save_dir:
        cert = dict(city=a.city, types=T, source=a.source, labeling=label, max_trips=a.max_trips, mode=a.mode, p=a.p, q=a.q, seed=a.seed, labels=[int(v) for v in L], assignment=[int(v) for v in asg], cost=int(UB), lower=int(LB), found_by=source)
        if source == 'solver' and solver_dual is not None and rec.get('solver_lower_verified') == UB: cert['dual'] = solver_dual   # the solver's own certificate proves the optimum
        save(a.save_dir, 'settle_' + tag, cert)
    print('DONE', {kk: rec.get(kk) for kk in ('city', 'types', 'labeling', 'n', 'solver_cost', 'final_upper', 'final_lower', 'final_gap', 'final_fleets', 'final_source', 'verdict', 'solver_was_optimal', 'solver_excess')}, flush=True)


if __name__ == '__main__': main()
