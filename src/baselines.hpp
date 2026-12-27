#pragma once
#include "core.hpp"
namespace cp {

inline void Run::batch(State &A, Ids pool, double rho, double eps, int M, Meter &m, bool astTie) {
    Ids L;
    U64 first = 0;
    for (int u : pool)
        if (!A.in[u] && fit(A.cost + c[u], B)) {
            first += price(A.a.size() + 1);
            if (A.gain(u) >= rho * c[u])
                L.push_back(u);
        }
    m.layer(first);
    int ctr = 0;
    while (!L.empty() && ctr < M) {
        auto V = seq(L, c, A.cost, B);
        int len = int(V.size());
        require(len > 0, "batch capacity");
        double total = sumc(L, c);
        State scan = A;
        Reals loss(len + 1);
        U64 prefix = 0;
        for (int j = 0; j < len; j++) {
            double v = scan.gain(V[j]);
            scan.add(V[j]);
            loss[j + 1] = loss[j] + max(-v, 0.);
            prefix += price(A.a.size() + j + 1);
        }
        int pick = 0;
        bool inc = false;
        Ids next;
        auto test = [&](const State &z, int j, U64 &cost) {
            double pos = 0, neg = loss[j], mass = 0;
            Ids G;
            for (int u : L)
                if (!z.in[u]) {
                    bool fits = fit(z.cost + c[u], B);
                    ++cost;
                    double f = z.gain(u);
                    if (fits && f >= rho * c[u]) {
                        pos += f;
                        mass += c[u];
                        G.push_back(u);
                    }
                    if (f < 0)
                        neg -= f;
                }
            bool c1 = mass <= (1 - eps) * total, c2 = eps * pos <= neg;
            if ((c1 || c2) && (!pick || j < pick)) {
                pick = j;
                next = std::move(G);
                inc = c2 && (!c1 || astTie);
            }
            return c1 || c2;
        };
        int l = 1, h = len;
        while (l <= h) {
            int j = l + (h - l) / 2;
            State z = A;
            for (int t = 0; t < j; t++)
                z.add(V[t]);
            U64 calls = prefix;
            prefix = 0;
            bool pass = test(z, j, calls);
            m.layer(calls);
            if (pass)
                h = j - 1;
            else
                l = j + 1;
        }
        require(pick > 0, "no stopping prefix");
        for (int j = 0; j < pick; j++)
            A.add(V[j]);
        L = std::move(next);
        if (inc)
            ++ctr;
    }
}

inline Best Run::parskp(Meter &m) {
    const double e = epsilon;
    Ids small, large;
    for (int u : N)
        (c[u] <= e * B / n ? small : large).push_back(u);
    Best best;
    best.take(singleton.a, singleton.val, singleton.cost, "parskp.single");
    Meter wave;
    usm(best, small, wave, "parskp.small");
    double l = -log1p(-e), low = log(.25 * singleton.val / B);
    int z0 = int(ceil(low / l)), z1 = int(floor((low + log(double(n) * n / e)) / l));
    int R = ceiln(log(1 / e) / l);
    for (int k : range(z1 - z0 + 1)) {
        double rho = exp((z0 + k) * l);
        for (int t = 0; t < R; t++) {
            Meter path;
            State x(g), y(g);
            batch(x, large, rho, e, ceiln(1 / (e * e)), path);
            auto I = keep(large, [&](int i) { return !x.in[i]; });
            batch(y, I, rho, e, ceiln(1 / (e * e)), path);
            Meter post, q;
            aug(best, x, large, post, "parskp.A1");
            aug(best, y, large, q, "parskp.A2");
            post.merge(q);
            if (fit(x.cost + sumc(small, c), B)) {
                Meter z;
                usm(best, join(x.a, small), z, "parskp.usm");
                post.merge(z);
            }
            path.merge(post, false);
            wave.merge(path);
        }
    }
    m.merge(wave, false);
    return best;
}

inline Best Run::pk(Meter &m) {
    Ids small, large;
    for (int i : N)
        (c[i] < B / n ? small : large).push_back(i);
    Best best = singleton;
    const double e = epsilon;
    Meter wave;
    usm(best, small, wave, "pk.small");
    const double alpha = (3 - sqrt(3.)) / 6, p = (sqrt(3.) - 1) / 2, init = alpha * n * singleton.val / B;
    int K = ceiln(log(n) / e), R = ceiln(log(1 / e) / e);
    if (!large.empty() && init > 0)
        for (int k = 0; k <= K; k++) {
            double rho = init * pow(1 - e, k);
            auto trial = [&](const Ids &h) {
                State a(g);
                Meter path;
                batch(a, h, rho, e, ceiln(1 / (e * e)), path);
                State raw(g);
                Ids clean;
                for (int i : a.a) {
                    if (raw.gain(i) > 0)
                        clean.push_back(i);
                    raw.add(i);
                }
                if (clean.size() != raw.a.size()) {
                    path.layer(price(clean.size()));
                    best.take(State(g, clean), "pk.clean");
                } else
                    best.take(a, "pk.clean");
                wave.merge(path);
            };
            for (int j = 0; j < R; j++)
                trial(sample(large, p, rng));
            const auto H = sample(large, p, rng);
            for (int j = 0; j < R; j++)
                trial(H);
        }
    m.merge(wave, false);
    return best;
}

inline Best Run::astFromSeed(const Best &seed, Meter &m) {
    double e = epsilon, d = epsilon, alpha = 1. / 7;
    Ids I, tiny;
    for (int u : N)
        (c[u] <= e * B / n ? tiny : I).push_back(u);
    double scale = 8 * alpha / (1 - 8 * d);
    double init = scale * seed.val / (e * B);
    int steps = 1 + ceiln(log(scale / (e * e)) / -log1p(-e)), M = ceiln((steps / 2. + 1) / (e * e));
    State x(g), y(g);
    Ids first;
    for (int a = 1; a <= steps && !I.empty(); a++) {
        State &s = (a % 2) ? x : y;
        batch(s, I, init * pow(1 - e, a), e, M, m, true);
        if (a == 1)
            first = x.a;
        I = keep(I, [&](int i) { return !s.in[i]; });
    }
    Best out;
    out.take(x, "ast.X");
    out.take(y, "ast.Y");
    Meter post;
    if (fit(sumc(first, c) + sumc(tiny, c), e * B))
        usm(out, join(first, tiny), post, "ast.usm");
    for (auto s : {&x, &y}) {
        State z(g);
        for (int u : s->a) {
            z.add(u);
            Meter q;
            aug(out, z, N, q, "ast.prefix");
            post.merge(q);
        }
    }
    m.merge(post, false);
    return out;
}
}
