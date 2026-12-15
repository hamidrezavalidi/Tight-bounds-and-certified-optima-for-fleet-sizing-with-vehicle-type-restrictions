// Baselines after M. B. Wright, "Applying stochastic algorithms to a locomotive scheduling problem",
// J. Oper. Res. Soc. 40(2), 187-192, 1989, adapted to the fleet-count objective on an acyclic day of trips.
//
// Instance: n trips in start-time order; F[i] is a bitset row, bit j set if trip j can directly follow trip i on one
// vehicle; B is the transpose; L[i] is the bitmask of vehicle types allowed for trip i; T types (T <= 8).
// A solution gives every trip a type; trips of one type are chained by a maximum matching of direct links, so
// cost = n - (number of links between consecutive trips of the same type).
//
//   wright_d  Algorithm D: types are taken in a given order; a maximum matching is computed among the still
//             unfixed trips that allow the current type; every trip that received a link, or has no later type left,
//             is fixed to this type; the others wait for a later type.  (Wright's rule "i != r_i" is read as
//             "trip i is linked to another trip"; his timetable is cyclic, ours is not.)
//   wright_l  Algorithm L: random types, maximum matching per type, then for each trip and each other allowed type:
//             change the type, drop the trip's two links, repair both matchings by augmenting paths, keep the change
//             only if the cost drops.  Sweeps continue to a local optimum; restarts from new random types until the
//             time limit; the best solution is returned.
//   wright_a  Algorithm A: the same move chosen at random and accepted if the new cost is at most
//             (current cost - temp * ln R), temperature cooled as temp <- temp / (1 + beta * temp) over N moves
//             (Lundy and Mees), followed by Algorithm L's sweeps from the final and from the best solution.
//   wright_cost  cost of a given assignment (maximum matching per type), for checking.
//
// Build: Windows  cl /nologo /std:c++17 /EHsc /O2 /DNDEBUG /LD wright.cpp /link /OUT:wright.dll
//        Linux    g++ -O2 -std=c++17 -DNDEBUG -shared -fPIC wright.cpp -o libwright.so
#include <cstdint>
#include <cmath>
#include <vector>
#include <chrono>
#include <random>
#include <algorithm>
#ifdef _MSC_VER
#include <intrin.h>
#define API extern "C" __declspec(dllexport)
static inline int ctz64(uint64_t v) { unsigned long r; _BitScanForward64(&r, v); return (int)r; }
#else
#define API extern "C" __attribute__((visibility("default")))
static inline int ctz64(uint64_t v) { return __builtin_ctzll(v); }
#endif
typedef uint64_t U;
typedef std::chrono::steady_clock Clock;
static double since(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }

struct Change { int arr, idx, old; };          // arr: 0 = nxt, 1 = prv, 2 = type

struct State {
    int n, W, T; const U *F, *B; const int *L;
    std::vector<int> x, nxt, prv, par, queue;  // type, successor, predecessor, BFS parents, BFS queue
    std::vector<std::vector<U>> mask;           // mask[c] = trips of type c
    std::vector<U> seen;
    std::vector<Change> log; bool logging = false;
    long long matched = 0;
    State(int n_, const U *F_, const U *B_, const int *L_, int T_) : n(n_), W((n_ + 63) / 64), T(T_), F(F_), B(B_), L(L_),
        x(n_, -1), nxt(n_, -1), prv(n_, -1), par(n_, -1), queue(n_), mask(T_, std::vector<U>((n_ + 63) / 64, 0)), seen((n_ + 63) / 64, 0) {}
    inline void setn(int i, int v) { if (logging) log.push_back({0, i, nxt[i]}); nxt[i] = v; }
    inline void setp(int i, int v) { if (logging) log.push_back({1, i, prv[i]}); prv[i] = v; }
    inline void sett(int i, int c) {
        if (logging) log.push_back({2, i, x[i]});
        if (x[i] >= 0) mask[x[i]][i >> 6] &= ~(U(1) << (i & 63));
        x[i] = c;
        if (c >= 0) mask[c][i >> 6] |= U(1) << (i & 63);
    }
    void rollback(size_t mark) {
        bool keep = logging; logging = false;
        while (log.size() > mark) {
            Change ch = log.back(); log.pop_back();
            if (ch.arr == 0) nxt[ch.idx] = ch.old; else if (ch.arr == 1) prv[ch.idx] = ch.old; else sett(ch.idx, ch.old);
        }
        logging = keep;
    }
    // Augmenting path from trip s, which has no successor, inside type c (only trips in M count).  True if found.
    bool augment_left(int s, const std::vector<U> &M) {
        std::fill(seen.begin(), seen.end(), U(0)); int head = 0, tail = 0; queue[tail++] = s;
        while (head < tail) {
            int u = queue[head++]; const U *row = F + (size_t)u * W;
            for (int w = 0; w < W; ++w) {
                U cand = row[w] & M[w] & ~seen[w];
                while (cand) {
                    int j = (w << 6) + ctz64(cand); cand &= cand - 1; seen[w] |= U(1) << (j & 63); par[j] = u;
                    if (prv[j] < 0) {                       // free on the predecessor side: flip the path
                        int v = j;
                        while (true) { int a = par[v]; int old = nxt[a]; setn(a, v); setp(v, a); if (a == s) break; v = old; }
                        return true;
                    }
                    queue[tail++] = prv[j];
                }
            }
        }
        return false;
    }
    // Augmenting path into trip s, which has no predecessor.
    bool augment_right(int s, const std::vector<U> &M) {
        std::fill(seen.begin(), seen.end(), U(0)); int head = 0, tail = 0; queue[tail++] = s;
        while (head < tail) {
            int v = queue[head++]; const U *row = B + (size_t)v * W;
            for (int w = 0; w < W; ++w) {
                U cand = row[w] & M[w] & ~seen[w];
                while (cand) {
                    int a = (w << 6) + ctz64(cand); cand &= cand - 1; seen[w] |= U(1) << (a & 63); par[a] = v;
                    if (nxt[a] < 0) {
                        int u = a;
                        while (true) { int b = par[u]; int old = prv[b]; setp(b, u); setn(u, b); if (b == s) break; u = old; }
                        return true;
                    }
                    queue[tail++] = nxt[a];
                }
            }
        }
        return false;
    }
    // Maximum matching among the trips in M (all currently unlinked): first fit in time order, then augmenting paths.
    long long match_all(const std::vector<U> &M) {
        long long got = 0;
        for (int w = 0; w < W; ++w) { U m = M[w]; while (m) { int i = (w << 6) + ctz64(m); m &= m - 1;
            const U *row = F + (size_t)i * W;
            for (int q = 0; q < W; ++q) { U cand = row[q] & M[q]; bool done = false;
                while (cand) { int j = (q << 6) + ctz64(cand); cand &= cand - 1; if (prv[j] < 0) { setn(i, j); setp(j, i); ++got; done = true; break; } }
                if (done) break; } } }
        for (int w = 0; w < W; ++w) { U m = M[w]; while (m) { int i = (w << 6) + ctz64(m); m &= m - 1; if (nxt[i] < 0 && augment_left(i, M)) ++got; } }
        return got;
    }
    void rematch() {                              // from scratch for the current types
        std::fill(nxt.begin(), nxt.end(), -1); std::fill(prv.begin(), prv.end(), -1); matched = 0;
        for (int c = 0; c < T; ++c) matched += match_all(mask[c]);
    }
    long long cost() const { return n - matched; }
    // Wright's move: give trip i type k, drop its two links, repair both matchings.
    void move(int i, int k) {
        int a = x[i], j = nxt[i], p = prv[i];
        if (j >= 0) { setn(i, -1); setp(j, -1); --matched; }
        if (p >= 0) { setn(p, -1); setp(i, -1); --matched; }
        sett(i, k);
        if (p >= 0 && augment_left(p, mask[a])) ++matched;
        if (j >= 0 && prv[j] < 0 && augment_right(j, mask[a])) ++matched;
        if (augment_left(i, mask[k])) ++matched;
        if (prv[i] < 0 && augment_right(i, mask[k])) ++matched;
    }
    void random_types(std::mt19937_64 &rng) {
        for (int i = 0; i < n; ++i) { int opts[8], m = 0; for (int c = 0; c < T; ++c) if ((L[i] >> c) & 1) opts[m++] = c; sett(i, opts[rng() % m]); }
        rematch();
    }
    // Algorithm L, step L4.  Returns true if a local optimum was reached before the deadline.
    bool sweeps(Clock::time_point t0, double seconds, long long &evals, long long &accepted, long long &rounds) {
        logging = true; int last_change = -1; bool first = true;
        while (true) {
            ++rounds; bool changed = false;
            for (int i = 0; i < n; ++i) {
                if (!first && i == last_change && !changed) { logging = false; return true; }   // a full cycle without change
                for (int k = 0; k < T; ++k) {
                    if (k == x[i] || !((L[i] >> k) & 1)) continue;
                    if ((evals & 63) == 0 && since(t0) > seconds) { logging = false; return false; }
                    size_t mark = log.size(); long long before = matched; ++evals; move(i, k);
                    if (matched > before) { ++accepted; changed = true; last_change = i; log.clear(); }
                    else { rollback(mark); matched = before; }
                }
            }
            if (!changed) { logging = false; return true; }
            first = false;
        }
    }
};

API int wright_cost(int n, const U *F, const U *B, const int *L, int T, const int *x) {
    State s(n, F, B, L, T);
    for (int i = 0; i < n; ++i) { if (x[i] < 0 || x[i] >= T || !((L[i] >> x[i]) & 1)) return -1; s.sett(i, x[i]); }
    s.rematch(); return (int)s.cost();
}

API int wright_d(int n, const U *F, const U *B, const int *L, int T, const int *order, int *x) {
    State s(n, F, B, L, T); int W = s.W; std::vector<int> fixed(n, -1); long long links = 0;
    for (int pos = 0; pos < T; ++pos) {
        int k = order[pos]; int later = 0; for (int q = pos + 1; q < T; ++q) later |= 1 << order[q];
        std::vector<U> M(W, 0);
        for (int i = 0; i < n; ++i) if (fixed[i] < 0 && ((L[i] >> k) & 1)) M[i >> 6] |= U(1) << (i & 63);
        for (int i = 0; i < n; ++i) if (fixed[i] < 0) { s.nxt[i] = -1; s.prv[i] = -1; }
        links += s.match_all(M);
        for (int i = 0; i < n; ++i) {
            if (fixed[i] >= 0 || !((L[i] >> k) & 1)) continue;
            if (s.nxt[i] >= 0 || s.prv[i] >= 0 || !(L[i] & later)) fixed[i] = k;
        }
    }
    for (int i = 0; i < n; ++i) { if (fixed[i] < 0) return -1; x[i] = fixed[i]; }
    return (int)(n - links);
}

// stats: [0] starts, [1] moves tried, [2] moves accepted, [3] sweeps, [4] local optima reached,
//        [5] cost of the first random start, [6] cost at the first local optimum (or at the deadline), [7] milliseconds to the best solution
API int wright_l(int n, const U *F, const U *B, const int *L, int T, int seed, double seconds, int max_starts, int *x, long long *stats) {
    auto t0 = Clock::now(); std::mt19937_64 rng(seed); State s(n, F, B, L, T); long long best = -1;
    for (int q = 0; q < 8; ++q) stats[q] = 0;
    stats[5] = stats[6] = -1;
    while (since(t0) < seconds && (max_starts <= 0 || stats[0] < max_starts)) {
        s.random_types(rng); ++stats[0]; if (stats[5] < 0) stats[5] = s.cost();
        bool local = s.sweeps(t0, seconds, stats[1], stats[2], stats[3]); if (local) ++stats[4];
        if (stats[6] < 0) stats[6] = s.cost();
        if (best < 0 || s.cost() < best) { best = s.cost(); for (int i = 0; i < n; ++i) x[i] = s.x[i]; stats[7] = (long long)(since(t0) * 1000); }
    }
    return (int)best;
}

// stats: [0] annealing moves tried, [1] accepted, [2] cost of the random start, [3] cost after annealing, [4] best cost seen during annealing,
//        [5] sweep moves tried, [6] sweep moves accepted, [7] 1 if the final sweeps reached a local optimum
API int wright_a(int n, const U *F, const U *B, const int *L, int T, int seed, double seconds, double anneal_share, double T0, double TN, long long N, int *x, long long *stats) {
    auto t0 = Clock::now(); std::mt19937_64 rng(seed); std::uniform_real_distribution<double> unif(0.0, 1.0); State s(n, F, B, L, T);
    for (int q = 0; q < 8; ++q) stats[q] = 0;
    s.random_types(rng); stats[2] = s.cost(); long long best = s.cost(); std::vector<int> bx(s.x);
    t0 = Clock::now();                                           // the time limit covers the search, not the first matching
    std::vector<int> flex; for (int i = 0; i < n; ++i) if (L[i] & (L[i] - 1)) flex.push_back(i);
    double temp = T0, beta = (N > 1 && T0 > TN) ? (T0 - TN) / ((double)(N - 1) * T0 * TN) : 0.0, budget = seconds * anneal_share;
    s.logging = true;
    if (!flex.empty()) for (long long it = 0; it < N; ++it) {
        if ((it & 63) == 0 && since(t0) > budget) break;
        int i = flex[rng() % flex.size()]; int opts[8], m = 0; for (int c = 0; c < T; ++c) if (c != s.x[i] && ((L[i] >> c) & 1)) opts[m++] = c;
        int k = opts[rng() % m]; double R = unif(rng); if (R < 1e-300) R = 1e-300;
        double limit = (double)s.cost() - temp * std::log(R);
        size_t mark = s.log.size(); long long before = s.matched; ++stats[0]; s.move(i, k);
        if ((double)s.cost() <= limit) { ++stats[1]; s.log.clear(); if (s.cost() < best) { best = s.cost(); bx = s.x; } }
        else { s.rollback(mark); s.matched = before; }
        temp = temp / (1.0 + beta * temp);
    }
    s.logging = false; stats[3] = s.cost(); stats[4] = best;
    long long rounds = 0; double half = budget + (seconds - budget) / 2;
    bool l1 = s.sweeps(t0, half, stats[5], stats[6], rounds); long long c1 = s.cost(); std::vector<int> x1(s.x);
    bool l2 = true; long long c2 = c1; std::vector<int> x2(x1);
    if (bx != x1 && since(t0) < seconds) {                       // Wright's step A6: also from the best solution seen
        for (int i = 0; i < n; ++i) s.sett(i, bx[i]);
        s.rematch(); l2 = s.sweeps(t0, seconds, stats[5], stats[6], rounds); c2 = s.cost(); x2 = s.x;
    }
    stats[7] = (l1 && l2) ? 1 : 0;
    const std::vector<int> &out = (c2 < c1) ? x2 : x1; for (int i = 0; i < n; ++i) x[i] = out[i];
    return (int)std::min(c1, c2);
}
