#pragma once
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>
namespace cp {
using namespace std;
using Ids = vector<int>;
using Reals = vector<double>;
using Mask = vector<unsigned char>;
using U64 = uint64_t;
using Rng = mt19937_64;

double uniform(Rng &r) { return ((r() >> 12) + .5) * 0x1p-52; }

void shuffle_ids(Ids &v, Rng &r) {
    for (size_t i = v.size(); i > 1; --i) {
        U64 x, lim = U64(-i) % i;
        do {
            x = r();
        } while (x < lim);
        swap(v[i - 1], v[x % i]);
    }
}

Ids range(int n) {
    Ids x(n);
    iota(x.begin(), x.end(), 0);
    return x;
}

bool fit(double a, double b) { return a <= b + 1e-12 * max(1e-10, abs(b)); }

double sumc(const Ids &ids, const Reals &c) {
    double t = 0;
    for (int i : ids)
        t += c[i];
    return t;
}

int ceiln(double x) {
    if (!(x >= 0 && x <= 2e9))
        throw runtime_error("parameter count exceeds int range");
    return int(ceil(x));
}

void require(bool ok, const string &s) {
    if (!ok)
        throw runtime_error(s);
}
constexpr double epsilon = 0.1, confidence = 0.1, beta = 1. / 8;
constexpr int batches = 5;

struct Edge {
    int j;
    double w;
};

struct Data {
    int n = 0;
    long long m = 0;
    bool mr = false;
    vector<vector<Edge>> adj;
    vector<Reals> sims;
    Reals c, single;
    Ids id;
    void link(int u, int v, double w) {
        if (u == v)
            return;
        adj[u].push_back({v, w});
        adj[v].push_back({u, w});
        ++m;
    }
    double full(const Ids &S) const {
        Mask in(n);
        for (int i : S)
            in[i] = 1;
        double ans = 0;
        if (mr) {
            for (int i : S)
                for (int j = 0; j < n; j++)
                    if (!in[j])
                        ans += sims[i][j];
        } else
            for (int i : S)
                for (auto e : adj[i])
                    if (!in[e.j])
                        ans += e.w;
        return ans;
    }
    void load(const string &app, int dataSeed) {
        mr = app == "movie";
        require(mr || app == "cut", "Expected movie or cut");
        string path = mr ? "data/movies.features" : "data/github.graph";
        ifstream f(path);
        require(bool(f), "Missing " + path + ". Run from the project root.");
        int N = 0, K = 0;
        f >> N >> K;
        require(f && N > 0 && K > 0, "Invalid data header");
        n = N;
        Rng wr(dataSeed + 104729ULL), cr(dataSeed + 207793ULL);
        c.resize(n);
        single.assign(n, 0);
        id.resize(n);
        if (mr) {
            vector<Reals> feat(N, Reals(K));
            Reals rate(N);
            for (int i = 0; i < N; i++) {
                f >> id[i] >> rate[i];
                for (double &x : feat[i])
                    f >> x;
            }
            require(bool(f) && n == 1793 && K == 25, "bad features");
            sims.assign(n, Reals(n));
            for (int i = 0; i < n; i++) {
                require(isfinite(rate[i]) && rate[i] >= 0 && rate[i] < 10, "bad rating");
                c[i] = 10 - rate[i];
                for (int j = 0; j < i; j++) {
                    double d = 0;
                    for (int t = 0; t < K; t++) {
                        double z = feat[i][t] - feat[j][t];
                        d += z * z;
                    }
                    double w = exp(-2.0 * sqrt(d));
                    sims[i][j] = sims[j][i] = w;
                    single[i] += w;
                    single[j] += w;
                    ++m;
                }
            }
        } else {
            adj.resize(n);
            double ignored;
            for (int i = 0; i < n; i++)
                f >> id[i] >> ignored;
            for (int t = 0; t < K; t++) {
                int u = -1, v = -1;
                double w = 0;
                f >> u >> v >> w;
                require(f && u >= 0 && v >= 0 && u < N && v < N && u != v && w >= 0, "bad edge");
                link(u, v, uniform(wr));
            }
            for (int i = 0; i < n; i++) {
                auto &a = adj[i];
                sort(a.begin(), a.end(), [](Edge u, Edge v) { return u.j < v.j; });
                size_t h = 0;
                for (auto e : a)
                    if (h && a[h - 1].j == e.j)
                        a[h - 1].w += e.w;
                    else
                        a[h++] = e;
                a.resize(h);
                for (auto e : a) {
                    single[i] += e.w;
                }
            }
            m = 0;
            for (auto &a : adj)
                m += a.size();
            m /= 2;
        }
        for (int i = 0; i < n; i++) {
            if (!mr)
                c[i] = uniform(cr);
            require(isfinite(c[i]) && c[i] > 0, "Expected positive item costs.");
        }
        if (mr) {
            double factor = n / accumulate(c.begin(), c.end(), 0.);
            for (auto &v : c)
                v *= factor;
        }
    }
};

struct State {
    const Data *d;
    Ids a;
    Mask in;
    Reals z;
    double val = 0, cost = 0;
    State(const Data &g) : d(&g), in(g.n), z(g.n) {}
    State(const Data &g, const Ids &v) : State(g) {
        for (int u : v)
            add(u);
    }
    double gain(int u) const {
        if (in[u])
            return 0;
        return d->single[u] - 2.0 * z[u];
    }
    void add(int u) {
        if (in[u])
            return;
        val += gain(u);
        cost += d->c[u];
        a.push_back(u);
        in[u] = 1;
        if (d->mr) {
            for (int j = 0; j < d->n; j++)
                z[j] += d->sims[u][j];
            return;
        }
        for (auto e : d->adj[u])
            z[e.j] += e.w;
    }
};

struct Meter {
    U64 q = 0, rounds = 0;
    void layer(U64 num) {
        if (num) {
            require(q <= numeric_limits<U64>::max() - num, "query counter overflow");
            q += num;
            rounds++;
        }
    }
    void merge(const Meter &b, bool parallel = true) {
        require(q <= numeric_limits<U64>::max() - b.q, "query counter overflow");
        q += b.q;
        rounds = parallel ? max(rounds, b.rounds) : rounds + b.rounds;
    }
};

struct Best {
    double val = 0, cost = 0;
    Ids a;
    string src = "empty";
    void take(const Ids &t, double v, double c, const string &name) {
        if (v > val + 1e-12 || (v == val && c < cost)) {
            a = t;
            val = v;
            cost = c;
            src = name;
        }
    }
    void take(const State &s, const string &name) { take(s.a, s.val, s.cost, name); }
    void take(const Best &b) { take(b.a, b.val, b.cost, b.src); }
};

template <typename F> Ids keep(const Ids &v, F f) {
    Ids a;
    a.reserve(v.size());
    for (int i : v)
        if (f(i))
            a.push_back(i);
    return a;
}
Ids sample(const Ids &v, double p, Rng &r) {
    return keep(v, [&](int) { return uniform(r) < p; });
}
Ids join(Ids x, const Ids &v) {
    x.insert(x.end(), v.begin(), v.end());
    return x;
}

struct Run {
    const Data &g;
    const Reals &c;
    double B;
    Rng rng, usmRng;
    Ids N;
    int n;
    Best singleton;
    Run(const Data &d, double b, U64 seed)
        : g(d), c(d.c), B(b), rng(seed), usmRng(seed ^ 0xb09756a53b0210cdULL) {
        for (int i = 0; i < g.n; i++)
            if (fit(c[i], B)) {
                N.push_back(i);
                if (g.single[i] > singleton.val)
                    singleton.take({i}, g.single[i], c[i], "singleton");
            }
        n = int(N.size());
    }
    U64 price(size_t k) const { return k > 1 ? 1 : 0; }
    void aug(Best &best, const State &A, const Ids &pool, Meter &m, const string &src) {
        int id = -1;
        double delta = 0;
        U64 count = 0;
        for (int u : pool)
            if (!A.in[u] && fit(A.cost + c[u], B)) {
                double v = A.gain(u);
                count += price(A.a.size() + 1);
                if (v > delta) {
                    id = u;
                    delta = v;
                }
            }
        m.layer(count);
        best.take(A, src);
        if (id >= 0 && A.val + delta > best.val + 1e-12) {
            Ids sol = A.a;
            sol.push_back(id);
            best.take(sol, A.val + delta, A.cost + c[id], src + "+aug");
        }
    }
    Ids seq(Ids U, const Reals &cost, double used, double b) {
        shuffle_ids(U, rng);
        int h = 0;
        for (int i : U)
            if (fit(used + cost[i], b)) {
                used += cost[i];
                U[h++] = i;
            }
        U.resize(h);
        return U;
    }
    void usm(Best &best, const Ids &pool, Meter &m, const string &src, int repeats = 1) {
        if (pool.empty())
            return;
        U64 calls = 0;
        for (int i = 0; i < repeats; i++) {
            auto y = sample(pool, .5, usmRng);
            calls += price(y.size());
            best.take(State(g, y), src);
        }
        m.layer(calls);
    }
    void batch(State &, Ids, double, double, int, Meter &, bool = false);
    Best parskp(Meter &);
    Best pk(Meter &);
    Best astFromSeed(const Best &, Meter &);
    Best estimate(Meter &, double);
    Best nonmonotone(Meter &, const Best &);
    double upperBound() const;
    Best warmStart(Meter &);
    Best solve(Meter &);
};
}
