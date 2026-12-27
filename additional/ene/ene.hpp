#pragma once
#include "../../src/compark.hpp"

namespace ene {
using namespace cp;
constexpr int sizeN = 80;
constexpr int samples = 5000;
constexpr int repetitions = 10;
constexpr int dataSeed = 2026;
constexpr int firstSeed = 2037;

Data instance() {
    Data d, g;
    d.load("movie", 0);
    Rng rng(dataSeed);
    auto ids = range(d.n);
    shuffle_ids(ids, rng);
    ids.resize(sizeN);
    sort(ids.begin(), ids.end());
    g.n = sizeN;
    g.mr = true;
    g.sims.assign(g.n, Reals(g.n));
    g.single.assign(g.n, 0.);
    for (int i = 0; i < g.n; ++i) {
        g.c.push_back(d.c[ids[i]]);
        for (int j = 0; j < g.n; ++j)
            g.single[i] += g.sims[i][j] = d.sims[ids[i]][ids[j]];
    }
    g.m = g.n * (g.n - 1) / 2;
    double factor = g.n / accumulate(g.c.begin(), g.c.end(), 0.);
    for (auto &v : g.c)
        v *= factor;
    return g;
}

double score(const Data &g, const Reals &x, double budget) {
    double value = 0., cost = 0.;
    for (int i = 0; i < g.n; ++i) {
        require(x[i] >= 0 && x[i] <= 1, "Invalid coordinate");
        cost += x[i] * g.c[i];
        for (int j = 0; j < i; ++j)
            value += g.sims[i][j] * (x[i] + x[j] - 2 * x[i] * x[j]);
    }
    require(fit(cost, budget) && isfinite(value), "Invalid fractional solution");
    return value;
}

struct Draw {
    int count;
    unsigned char ids[sizeN];
};

struct Oracle {
    const Data &g;
    const Ids &active;
    Rng rng;
    vector<Draw> batch;
    Oracle(const Data &d, const Ids &a, U64 seed) : g(d), active(a), rng(seed), batch(samples) {}

    void draw(const Reals &x, double factor) {
        for (auto &s : batch)
            s.count = 0;
        for (int i : active) {
            double p = x[i] * factor;
            require(p >= 0 && p <= 1, "Invalid sampling probability");
            if (p == 0)
                continue;
            double scale = 1. / log1p(-p);
            int j = 0;
            while (j < samples) {
                double skip = log(uniform(rng)) * scale;
                if (skip >= samples - j)
                    break;
                j += int(skip);
                Draw &s = batch[j++];
                s.ids[s.count++] = static_cast<unsigned char>(i);
            }
        }
    }

    double value(const Draw &s) const {
        double v = 0;
        for (int k = 0; k < s.count; ++k) {
            int i = s.ids[k];
            v += g.single[i];
            for (int h = 0; h < k; ++h)
                v -= 2 * g.sims[i][s.ids[h]];
        }
        return v;
    }

    double evaluate(const Reals &x, double eta, Reals &grad, Meter &meter) {
        U64 q = 0;
        draw(x, 1.);
        double avg = 0;
        for (const Draw &s : batch) {
            avg += value(s);
            q += s.count > 1;
        }
        draw(x, 1. + eta);
        int empty = 0;
        fill(grad.begin(), grad.end(), 0.);
        for (const Draw &s : batch) {
            int k = s.count;
            if (!k) {
                ++empty;
                continue;
            }
            double base = value(s);
            q += k > 1;
            double delta[sizeN];
            copy(g.single.begin(), g.single.end(), delta);
            for (int h = 0; h < k; ++h) {
                const double *row = g.sims[s.ids[h]].data();
                for (int i = 0; i < sizeN; ++i)
                    delta[i] -= 2 * row[i];
            }
            double marginal[sizeN];
            for (int i = 0; i < sizeN; ++i)
                marginal[i] = (base + delta[i]) - base;
            for (int h = 0; h < k; ++h) {
                int i = s.ids[h];
                double removed = k == 1 ? 0. : k == 2 ? g.single[s.ids[1-h]] : base - delta[i];
                marginal[i] = base - removed;
            }
            for (int i : active)
                grad[i] += marginal[i];
            q += active.size() - (k <= 2 ? k : 0);
        }
        for (int i : active)
            grad[i] = (grad[i] + empty * g.single[i]) / samples;
        meter.layer(q);
        return avg / samples;
    }
};

Reals targets(const Run &r, double eps, Meter &meter) {
    Ids ids = r.N;
    sort(ids.begin(), ids.end(), [&](int i, int j) {
        double a = r.g.single[i] / r.c[i], b = r.g.single[j] / r.c[j];
        return a == b ? i < j : a > b;
    });
    Ids prefix;
    double left = r.B, fraction = 0.;
    int next = -1;
    for (int i : ids) {
        if (r.c[i] > left) {
            next = i;
            fraction = left / r.c[i];
            break;
        }
        prefix.push_back(i);
        left -= r.c[i];
    }
    double lower = r.g.full(prefix);
    U64 count = r.price(prefix.size());
    if (next >= 0 && fraction > 0.) {
        prefix.push_back(next);
        lower += fraction * (r.g.full(prefix) - lower);
        count += r.price(prefix.size());
    }
    meter.layer(count);
    lower = (1 - eps) * max(lower, r.singleton.val);
    double upper = (1 - eps) * r.upperBound();
    require(lower > 0 && lower <= upper, "Invalid guess interval");
    Reals grid{upper};
    while (grid.back() > lower * (1 + 1.e-10))
        grid.push_back(max(lower, grid.back() / (1 + eps)));
    return grid;
}

struct Estimate {
    Reals x;
    double value;
};

Estimate branch(const Run &r, double eps, double target, Oracle &oracle, Meter &counter) {
    const int n = r.n;
    double eta = eps / (2 * log(n + 1.));
    Reals x(r.g.n), z(r.g.n), gradient(r.g.n), w(r.g.n);
    for (int i : r.N)
        z[i] = x[i] = eps / n;
    for (int iteration = 0; iteration < 100000; ++iteration) {
        double load = 0., top = 0.;
        for (int i : r.N) {
            load += r.c[i] * z[i] / r.B;
            top = max(top, z[i]);
        }
        top = max(top, load);
        require(top <= 1 + 1.e-10, "Packing limit reached");
        double knapsack = exp((load - top) / eta);
        double total = knapsack;
        for (int i : r.N)
            total += w[i] = exp((z[i] - top) / eta);
        double t = top + eta * log(total);
        double f = oracle.evaluate(x, eta, gradient, counter);
        if (f > exp(-1 - 10 * eps) * target)
            return {x, f};
        double lambda = target * (exp(-t) - 2 * eps) - f;
        require(lambda > 0, "Invalid dual threshold");
        bool moved = false;
        for (int i : r.N) {
            double gain = (1 - x[i]) * gradient[i];
            if (gain <= 0)
                continue;
            double weight = (w[i] + r.c[i] * knapsack / r.B) / total;
            double step = eta * x[i] * max(0., 1 - lambda * weight / gain);
            moved |= step > 0;
            x[i] += step * (1 - x[i]);
            z[i] += step;
        }
        require(moved, "Zero ENE update");
    }
    throw runtime_error("ENE did not converge");
}

struct Point {
    double value;
    U64 queries, rounds;
};

Point continuous(const Data &g, int budget, int seed, int denominator) {
    Run r(g, budget, seed);
    double eps = 1. / denominator;
    Meter init, parallel;
    init.layer(r.n);
    auto guesses = targets(r, eps, init);
    Estimate best{{}, -1.};
    for (size_t j = 0; j < guesses.size(); ++j) {
        U64 key = (((U64(seed) * 100 + budget) * 100 + denominator) * 1000 + j);
        Oracle oracle(g, r.N, key);
        Meter counter;
        auto out = branch(r, eps, guesses[j], oracle, counter);
        parallel.merge(counter);
        if (out.value > best.value)
            best = std::move(out);
    }
    init.merge(parallel, false);
    return {score(g, best.x, budget), init.q, init.rounds};
}

Point combinatorial(const Data &g, int budget, int seed) {
    Run r(g, budget, seed);
    Meter meter;
    auto sol = r.solve(meter);
    double actual = g.full(sol.a);
    require(fit(sumc(sol.a, g.c), budget) && abs(actual - sol.val) < 1.e-7, "Invalid integral solution");
    return {actual, meter.q, meter.rounds};
}
}
