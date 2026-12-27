#include "compark.hpp"
#include "baselines.hpp"
#include <atomic>
#include <locale>
#include <mutex>
#include <thread>
#include <filesystem>
using namespace cp;

const char *help = R"(Usage: compark movie|cut [options]
  --only ours          run only ComParK-NM
  --budgets .05,.10    both tasks use fractions of total cost, in (0,1]
  --data-seed 48       graph weights and costs; default 48 and 49
  --seed 2027          first algorithm seed
  --runs 3             independent algorithm seeds per data instance
  --threads 4          concurrent trials, not adaptive rounds
  --out file.csv       default results/<application>.csv
Run in the directory containing data/.
)";

struct Job {
    double budget;
    int seed;
};

struct Point {
    double value;
    U64 queries, rounds;
};

using Report = vector<Point>;

Report trial(const Data &g, Job j, bool only) {
    const double B = j.budget * (g.mr ? double(g.n) : accumulate(g.c.begin(), g.c.end(), 0.));
    Report result;
    auto record = [&](const Best &sol, const Meter &m) {
        double value = g.full(sol.a), cost = sumc(sol.a, g.c);
        require(fit(cost, B) && sol.a.size() == set<int>(sol.a.begin(), sol.a.end()).size(),
                "infeasible output");
        require(abs(value - sol.val) <= 1e-7 * max(1., abs(value)), "objective mismatch");
        result.push_back({value, m.q, m.rounds});
    };
    Run ours(g, B, j.seed);
    Meter wm;
    auto w = ours.solve(wm);
    record(w, wm);
    if (only)
        return result;
    Run r(g, B, j.seed);
    bool trivial = r.n <= 1 || r.singleton.val == 0;
    Meter a;
    a.layer(r.n);
    auto init = trivial ? r.singleton : r.parskp(a);
    record(init, a);
    auto ast = trivial ? r.singleton : r.astFromSeed(init, a);
    record(ast, a);
    Run pk(g, B, j.seed);
    Meter t;
    t.layer(pk.n);
    auto v = trivial ? pk.singleton : pk.pk(t);
    record(v, t);
    return result;
}

string csvNumber(double v) {
    require(isfinite(v) && v >= 0, "Invalid measurement");
    stringstream number;
    number.imbue(locale::classic());
    number << setprecision(15) << v;
    double check = 0;
    require(bool(number >> check) && number.eof() && abs(check - v) <= 1e-14 * v,
            "CSV numeric conversion failed");
    return number.str();
}

int main(int argc, char **argv) {
    try {
        if (argc < 2 || string(argv[1]) == "--help") {
            cout << help;
            return argc < 2;
        }
        string app = argv[1];
        bool movie = app == "movie", only = false;
        require(movie || app == "cut", help);
        Ids dataSeeds = movie ? Ids{42} : Ids{48, 49};
        int seed = movie ? 2037 : 2027, runs = 3, threads = 4;
        Reals budgets{.02, .04, .06, .08, .1};
        string dest = "results/" + app + ".csv";
        for (int i = 2; i < argc; i += 2) {
            require(i + 1 < argc, "Missing option value");
            string k = argv[i], v = argv[i + 1];
            if (k == "--only" && v == "ours")
                only = true;
            else if (k == "--out")
                dest = v;
            else if (k == "--seed")
                seed = stoi(v);
            else if (k == "--runs")
                runs = stoi(v);
            else if (k == "--threads")
                threads = stoi(v);
            else if (k == "--data-seed" && !movie)
                dataSeeds = {stoi(v)};
            else if (k == "--budgets") {
                budgets.clear();
                istringstream list(v);
                string x;
                while (getline(list, x, ',')) {
                    size_t end = 0;
                    double b = stod(x, &end);
                    require(end == x.size() && isfinite(b) && b > 0 && b <= 1, "invalid budget");
                    budgets.push_back(b);
                }
            } else
                throw runtime_error("Unknown option " + k + " " + v);
        }
        require(seed >= 0 && seed <= 1000000000 && dataSeeds[0] >= 0 && runs > 0 && runs <= 10000 &&
                    threads > 0 && threads <= 128 && !budgets.empty(),
                "invalid run settings");
        filesystem::path csv(dest);
        require(csv.extension() == ".csv", "Expected a CSV output name");
        if (csv.has_parent_path())
            filesystem::create_directories(csv.parent_path());
        const vector<string> names{"ComParK-NM", "ParSKP", "AST", "ParKnapsack"};
        const size_t count = only ? 1 : names.size();
        struct Total {
            long double value = 0, queries = 0, rounds = 0;
            long double valueMean = 0, queryMean = 0, roundMean = 0;
            long double valueM2 = 0, queryM2 = 0, roundM2 = 0;
            size_t count = 0;

            void add(const Point &p) {
                value += p.value;
                queries += p.queries;
                rounds += p.rounds;
                ++count;
                auto update = [&](long double x, long double &mean, long double &m2) {
                    long double delta = x - mean;
                    mean += delta / count;
                    m2 += delta * (x - mean);
                };
                update(p.value, valueMean, valueM2);
                update(p.queries, queryMean, queryM2);
                update(p.rounds, roundMean, roundM2);
            }

            double sd(long double m2) const {
                return count > 1 ? static_cast<double>(sqrt(max(0.L, m2) / (count - 1))) : 0.;
            }
        };
        vector<vector<Total>> sums(budgets.size(), vector<Total>(count));
        for (int ds : dataSeeds) {
            Data g;
            g.load(app, ds);
            vector<Job> jobs;
            for (double b : budgets)
                for (int t = 0; t < runs; t++)
                    jobs.push_back({b, seed + t});
            vector<Report> results(jobs.size());
            vector<thread> workers;
            atomic<size_t> next{0};
            mutex io;
            exception_ptr failure;
            auto work = [&]() {
                try {
                    for (size_t i; (i = next++) < jobs.size();) {
                        results[i] = trial(g, jobs[i], only);
                    }
                } catch (...) {
                    lock_guard<mutex> lock(io);
                    failure = current_exception();
                    next = jobs.size();
                }
            };
            for (int t = 0; t < min(threads, int(jobs.size())); t++)
                workers.emplace_back(work);
            for (auto &t : workers)
                t.join();
            if (failure)
                rethrow_exception(failure);
            for (size_t i = 0; i < results.size(); ++i)
                for (size_t k = 0; k < count; ++k) {
                    const Point &point = results[i][k];
                    auto &sum = sums[i / runs][k];
                    sum.add(point);
                }
        }
        const long double n = runs * dataSeeds.size();
        string rows = "Budget (%),Algorithm,Objective Value,Queries,Adaptive Rounds,Objective Value SD,Queries SD,Adaptive Rounds SD\n";
        for (size_t i = 0; i < budgets.size(); ++i)
            for (size_t k = 0; k < count; ++k) {
                const auto &sum = sums[i][k];
                require(sum.queries >= sum.rounds && (sum.rounds > 0 || (sum.queries == 0 && sum.value == 0)),
                        "Invalid query or round count");
                rows += csvNumber(budgets[i] * 100) + ',' + names[k] + ',' +
                        csvNumber(static_cast<double>(sum.value / n)) + ',' +
                        csvNumber(static_cast<double>(sum.queries / n)) + ',' +
                        csvNumber(static_cast<double>(sum.rounds / n)) + ',' +
                        csvNumber(sum.sd(sum.valueM2)) + ',' +
                        csvNumber(sum.sd(sum.queryM2)) + ',' +
                        csvNumber(sum.sd(sum.roundM2)) + '\n';
            }
        ofstream out(csv);
        require(bool(out), "Cannot open output");
        out << rows;
        out.close();
        require(bool(out), "Output error");
        cout << "Saved " << dest << '\n';
    } catch (const exception &e) {
        cerr << e.what() << '\n';
        return 1;
    }
}
