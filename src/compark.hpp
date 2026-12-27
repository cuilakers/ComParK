#pragma once
#include "core.hpp"
namespace cp {

struct Pair {
    State raw;
    Ids clean;
    double mass = 0;
    explicit Pair(const Data &g) : raw(g) {}
    State positive() const { return raw.a.size() == clean.size() ? raw : State(*raw.d, clean); }
};

enum class Status { done, sat, fail };

struct Scan {
    Run &r;
    const Reals &d;
    double b, s;
    int k;
    Meter &m;
    void prefix(Pair &x, const Ids &U, double rho, const Reals *weights = nullptr) {
        auto V = r.seq(U, d, x.mass, b);
        require(!V.empty(), "empty feasible prefix");
        const auto &w = weights ? *weights : d;
        Reals cdf;
        cdf.reserve(U.size());
        double tot = 0;
        for (int u : U) {
            tot += w[u];
            cdf.push_back(tot);
        }
        vector<int> cnt(r.g.n);
        Ids ids;
        for (int i = 0; i < k; i++) {
            auto it = upper_bound(cdf.begin(), cdf.end(), uniform(r.rng) * tot);
            int u = U[min(U.size() - 1, size_t(it - cdf.begin()))];
            if (cnt[u]++ == 0)
                ids.push_back(u);
        }
        Reals masses(V.size());
        double mass = x.mass;
        for (size_t j = 0; j < V.size(); j++)
            masses[j] = (mass += d[V[j]]);
        State z = x.raw;
        int stop = -1;
        U64 calls = 0;
        Reals mu;
        auto crosses = [&](const State &t, int j) {
            int live = 0;
            for (int v : ids)
                if (!t.in[v] && fit(masses[j] + d[v], b)) {
                    ++calls;
                    if (t.gain(v) >= (weights ? (1 - s) * w[v] : rho * d[v]))
                        live += cnt[v];
                }
            return live <= (1 - s) * k + 1e-12;
        };
        for (int j = 0; j < int(V.size()); j++) {
            int u = V[j];
            mu.push_back(z.gain(u));
            z.add(u);
            calls += r.price(z.a.size());
            if (crosses(z, j) && stop < 0)
                stop = j;
        }
        m.layer(calls);
        require(stop >= 0, "prefix predicate did not cross");
        for (int j = 0; j <= stop; j++) {
            int u = V[j];
            x.raw.add(u);
            x.mass += d[u];
            if (mu[j] > 0)
                x.clean.push_back(u);
        }
    }
    Status fail() { return Status::fail; }
    Status cost_scan(Pair &x, Ids pool, double rho, int T, bool basic) {
        double prev = numeric_limits<double>::infinity();
        for (int a = 0;; a++) {
            Ids U;
            double total = 0;
            bool blocked = false;
            U64 q = 0;
            for (int i : pool)
                if (!x.raw.in[i]) {
                    bool fits = fit(x.mass + d[i], b);
                    if (basic && !fits)
                        continue;
                    q += r.price(x.raw.a.size() + 1);
                    if (x.raw.gain(i) >= rho * d[i]) {
                        if (!fits)
                            blocked = true;
                        U.push_back(i);
                        total += d[i];
                    }
                }
            m.layer(q);
            if (blocked)
                return Status::sat;
            if (U.empty())
                return Status::done;
            if (a >= T || (total > (1 - s / 2) * prev))
                return fail();
            prev = total;
            prefix(x, U, rho);
            pool = std::move(U);
        }
    }
    Status gain_scan(array<Pair, 2> &x, const Ids &pool, double rho, int T) {
        double old = numeric_limits<double>::infinity();
        Reals w(r.g.n);
        for (int a = 0;; a++) {
            double phi = 0, parts[2] = {0, 0};
            Ids U[2];
            U64 q = 0;
            for (int i : pool)
                if (!x[0].raw.in[i] && !x[1].raw.in[i]) {
                    double l = x[0].raw.gain(i), h = x[1].raw.gain(i);
                    q += r.price(x[0].raw.a.size() + 1) + r.price(x[1].raw.a.size() + 1);
                    w[i] = max(l, h);
                    if (w[i] < rho * d[i])
                        continue;
                    phi += max(0., l) + max(0., h);
                    int j = h > l;
                    parts[j] += w[i];
                    U[j].push_back(i);
                }
            m.layer(q);
            if (U[0].empty() && U[1].empty())
                return Status::done;
            if (a >= T || (phi > (1 - s * s / 8) * old))
                return fail();
            old = phi;
            int j = parts[1] > parts[0];
            prefix(x[j], U[j], rho, &w);
            if (!fit(x[j].mass, (1 - s) * b))
                return fail();
        }
    }
};

inline Best Run::estimate(Meter &m, double eta) {
    const double s = 1. / 96, eps = 1. / 24, xi = min(eta, eps) / 4;
    int G = 1 + int(floor(log(double(n) * n / s) / -log1p(-s)));
    int T = 1 + ceiln(log(double(n) * n / s) / -log1p(-s / 2));
    int K = ceiln(2 / (s * s) * log(8. * (n + 1) * T / s));
    const int R = ceiln(2 / s * log(1 / xi)), boost = R;
    Ids tiny, rest;
    for (int i : N)
        (c[i] <= s * B / n ? tiny : rest).push_back(i);
    Best best = singleton;
    Meter wave;
    usm(best, tiny, wave, "est.tiny", boost);
    for (int j : range(G)) {
        double rho = singleton.val * exp(j * (-log1p(-s))) / (6 * B);
        Ids I = rest, first;
        bool had = false;
        Meter follow;
        U64 firstDepth = 0;
        Meter stage;
        for (int layer = 0; layer < 2; layer++) {
            Meter group;
            Ids raw, clean;
            double cheapest = numeric_limits<double>::infinity();
            for (int rep = 0; rep < R; rep++) {
                Meter path;
                Pair x(g);
                Scan op{*this, c, B, s, K, path};
                Status ok = op.cost_scan(x, I, rho, T, true);
                if (x.clean.size() != x.raw.a.size())
                    path.layer(price(x.clean.size()));
                best.take(x.positive(), "est.clean");
                if (ok == Status::done && x.mass < cheapest) {
                    cheapest = x.mass;
                    raw = x.raw.a;
                    clean = x.clean;
                }
                group.merge(path);
            }
            stage.merge(group, false);
            if (!isfinite(cheapest))
                break;
            if (layer == 0) {
                aug(best, State(g, clean), rest, follow, "est.rep");
            } else
                aug(best, State(g, clean), rest, stage, "est.rep");
            if (layer == 0) {
                first = raw;
                had = true;
                firstDepth = stage.rounds;
                Mask in(g.n);
                for (int u : raw)
                    in[u] = 1;
                I = keep(rest, [&](int u) { return !in[u]; });
            }
        }
        if (had) {
            if (fit(sumc(first, c) + sumc(tiny, c), B)) {
                Meter call;
                usm(best, join(first, tiny), call, "est.usm", boost);
                follow.merge(call);
            }
            follow.rounds += firstDepth;
            stage.merge(follow);
        }
        wave.merge(stage);
    }
    m.merge(wave, false);
    return best;
}

inline Best Run::nonmonotone(Meter &m, const Best &seed) {
    Best output = singleton;
    output.take(seed);
    const double gamma = max(singleton.val, seed.val);
    double s = epsilon / 16, lambda = 1 + 2 * s, b0 = s * B / n;
    int H = ceiln(log(lambda / (beta * s * s)) / -log1p(-s));
    int TJ = 1 + ceiln(log(2. * n * n) / -log1p(-s * s / 8)),
        TC = 1 + ceiln(log(double(n) * n / s) / -log1p(-s / 2));
    int K = ceiln(2 / (s * s) * log(2. * (n + 1) * (TJ + 2. * H * TC) / s));
    int R = ceiln(2 / epsilon * log(2 / confidence));
    int G = 1 + int(floor(log(n / s) / log1p(s)));
    Ids budgets = range(G);
    Meter wave;
    for (int a = 0; a < R; a++) {
        Meter path;
        Best best = singleton;
        Meter gridPaths;
        for (int j : budgets) {
            Meter part;
            double b = min(B, b0 * exp(j * log1p(s)));
            Reals d = c;
            Ids pool;
            for (int u : N) {
                d[u] = max(d[u], s * b / n);
                if (fit(d[u], B - b))
                    pool.push_back(u);
            }
            double rho = gamma / (beta * s * b);
            array<Pair, 2> x{Pair(g), Pair(g)};
            Scan scan{*this, d, b, s, K, part};
            bool go = scan.gain_scan(x, pool, rho, TJ) == Status::done;
            bool active[] = {true, true};
            for (int l = 1; go && l <= H && (active[0] || active[1]); l++) {
                double tau = rho * pow(1 - s, l);
                for (int i = 0; i < 2; i++)
                    if (active[i]) {
                        auto I = keep(pool, [&](int u) { return !x[0].raw.in[u] && !x[1].raw.in[u]; });
                        auto status = scan.cost_scan(x[i], std::move(I), tau, TC, false);
                        if (status == Status::sat)
                            active[i] = false;
                        if (status == Status::fail) {
                            go = false;
                            break;
                        }
                    }
            }
            Meter posts;
            for (int i = 0; i < 2; i++) {
                auto &p = x[i];
                Meter v;
                aug(best, p.raw, pool, v, "raw" + to_string(i + 1));
                posts.merge(v);
                if (p.clean.size() != p.raw.a.size()) {
                    Meter q;
                    q.layer(price(p.clean.size()));
                    aug(best, p.positive(), pool, q, "clean" + to_string(i + 1));
                    posts.merge(q);
                }
            }
            part.merge(posts, false);
            gridPaths.merge(part);
        }
        path.merge(gridPaths, false);
        output.take(best);
        wave.merge(path);
    }
    m.merge(wave, false);
    return output;
}

inline double Run::upperBound() const {
    Ids order = N;
    sort(order.begin(), order.end(), [&](int u, int v) {
        if (c[u] == 0 || c[v] == 0)
            return c[u] < c[v];
        return (long double)g.single[u] * c[v] > (long double)g.single[v] * c[u];
    });
    long double left = B, upper = 0;
    for (int i : order) {
        if (c[i] == 0) {
            upper += g.single[i];
            continue;
        }
        auto w = min(left, (long double)c[i]);
        upper += w * g.single[i] / c[i];
        left -= w;
        if (left <= 0)
            break;
    }
    return nextafter(double(upper * (1 + 1e-12L)), numeric_limits<double>::infinity());
}

inline Best Run::warmStart(Meter &m) {
    Best best = singleton;
    State A(g);
    Reals gain = g.single;
    if (any_of(N.begin(), N.end(), [&](int i) { return c[i] == 0; }))
        return best;
    for (int j = 1; j <= batches; j++) {
        Ids pool = keep(N, [&](int u) { return !A.in[u] && gain[u] > 0 && fit(A.cost + c[u], B); });
        if (pool.empty())
            break;
        if (!A.a.empty()) {
            for (int u : pool)
                gain[u] = A.gain(u);
            m.layer(pool.size());
        }
        sort(pool.begin(), pool.end(), [&](int u, int v) {
            double x = gain[u] / c[u], y = gain[v] / c[v];
            return x == y ? u < v : x > y;
        });
        Ids prefix;
        double cost = A.cost;
        for (int u : pool)
            if (gain[u] > 0 && fit(cost + c[u], B)) {
                prefix.push_back(u);
                cost += c[u];
                if (cost >= j * B / batches)
                    break;
            }
        if (prefix.empty())
            break;
        State raw = A;
        Ids positive;
        for (int u : prefix) {
            if (raw.gain(u) > 0)
                positive.push_back(u);
            raw.add(u);
        }
        m.layer(prefix.size() - 1);
        if (positive.size() == prefix.size())
            A = std::move(raw);
        else if (!positive.empty()) {
            for (int u : positive)
                A.add(u);
            m.layer(price(A.a.size()));
        }
        best.take(A, "WarmStart");
    }
    return best;
}

inline Best Run::solve(Meter &m) {
    m.layer(n);
    if (n <= 1 || singleton.val == 0)
        return singleton;
    double upper = upperBound();
    Best w = warmStart(m);
    if (4 * w.val < upper) {
        Best seed = w;
        Meter prep, est, uz;
        const double s = epsilon / 16;
        if (8 * w.val < upper) {
            const double eta = min(s, confidence / 2);
            seed.take(estimate(est, eta));
        }
        const double b0 = s * B / n;
        auto tiny = keep(N, [&](int i) { return c[i] <= b0; });
        const double pU = (1 + 44 * epsilon) / (16 + 64 * epsilon);
        const int q = ceiln(log(1 / confidence) / pU);
        Best z;
        usm(z, tiny, uz, "tiny", q);
        prep.merge(est);
        prep.merge(uz);
        m.merge(prep, false);
        w.take(z);
        w.take(nonmonotone(m, seed));
    }
    return w;
}
}
