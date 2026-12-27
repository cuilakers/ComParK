#include "ene.hpp"
#include <atomic>
#include <filesystem>
#include <mutex>
#include <thread>

using namespace ene;

int main(int argc, char **argv) {
    try {
        int threads = argc > 1 ? stoi(argv[1]) : 4;
        require(argc <= 2 && threads >= 1 && threads <= 128, "Usage: ene_movie [threads]");
        const Data g = instance();
        const array<string, 4> labels = {"ComParK-NM", "ENE (1/10)", "ENE (1/20)", "ENE (1/30)"};
        const int budgets = 10;
        const int jobs = budgets * repetitions;
        vector<array<Point, 4>> results(jobs);
        atomic<int> next{0};
        exception_ptr error;
        mutex guard;
        auto work = [&]() {
            try {
                for (int i; (i = next++) < jobs;) {
                    int b = budgets - i / repetitions, seed = firstSeed + i % repetitions;
                    auto &row = results[i];
                    row[0] = combinatorial(g, b, seed);
                    for (int j = 1; j <= 3; ++j)
                        row[j] = continuous(g, b, seed, 10 * j);
                }
            } catch (...) {
                lock_guard<mutex> lock(guard);
                next = jobs;
                error = current_exception();
            }
        };
        vector<thread> pool;
        for (int i = 0; i < min(jobs, threads); ++i)
            pool.emplace_back(work);
        for (auto &t : pool)
            t.join();
        if (error)
            rethrow_exception(error);
        ostringstream summary;
        summary << "Budget,Algorithm,Objective Value,Queries,Adaptive Rounds,Objective Value SD,Queries SD,Adaptive Rounds SD\n" << setprecision(14);
        for (int b = 1; b <= budgets; ++b)
            for (int j = 0; j <= 3; ++j) {
                double v = 0;
                U64 q = 0, d = 0;
                for (int t = 0; t < repetitions; ++t) {
                    const Point &p = results[(budgets-b) * repetitions + t][j];
                    require(p.queries >= p.rounds && p.rounds > 0 && isfinite(p.value) && p.value > 0,
                            "Invalid observation");
                    v += p.value;
                    q += p.queries;
                    d += p.rounds;
                }
                long double vv = 0, qq = 0, dd = 0;
                for (int t = 0; t < repetitions; ++t) {
                    const Point &p = results[(budgets-b) * repetitions + t][j];
                    const long double dv = p.value - static_cast<long double>(v)/repetitions;
                    const long double dq = p.queries - static_cast<long double>(q)/repetitions;
                    const long double dr = p.rounds - static_cast<long double>(d)/repetitions;
                    vv += dv*dv;
                    qq += dq*dq;
                    dd += dr*dr;
                }
                summary << b << ',' << labels[j] << ',' << v/repetitions << ','
                        << double(q)/repetitions << ',' << double(d)/repetitions << ','
                        << sqrt(vv/(repetitions-1)) << ',' << sqrt(qq/(repetitions-1)) << ','
                        << sqrt(dd/(repetitions-1)) << '\n';
            }
        const string path = "additional/ene/results/ene_movie.csv";
        filesystem::create_directories(filesystem::path(path).parent_path());
        ofstream out(path);
        require(bool(out), "Cannot open " + path);
        out << summary.str();
        out.close();
        require(bool(out), "Cannot save " + path);
        cout << "Saved " << path << '\n';
    } catch (const exception &e) {
        cerr << e.what() << '\n';
        return 1;
    }
}
