#include "ene.hpp"
#include <atomic>
#include <filesystem>
#include <locale>
#include <mutex>
#include <thread>

using namespace ene;

// Keep the sample statistics in extended precision, but never send a
// long double to the platform's stream formatter.
struct Statistic {
    long double mean = 0, m2 = 0;
    int count = 0;

    void add(long double x) {
        const long double delta = x - mean;
        ++count;
        mean += delta / count;
        m2 += delta * (x - mean);
    }

    double sd() const {
        require(count > 1 && isfinite(m2) && m2 >= 0, "Invalid sample variance");
        return sqrt(static_cast<double>(m2 / (count - 1)));
    }
};

string csvNumber(double value) {
    require(isfinite(value) && value >= 0, "Invalid measurement");
    stringstream number;
    number.imbue(locale::classic());
    number << setprecision(14) << value;
    double check = 0;
    require(bool(number >> check) && number.eof() && abs(check - value) <= 1e-13 * value,
            "CSV numeric conversion failed");
    return number.str();
}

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
        summary << "Budget,Algorithm,Objective Value,Queries,Adaptive Rounds,Objective Value SD,Queries SD,Adaptive Rounds SD\n";
        for (int b = 1; b <= budgets; ++b)
            for (int j = 0; j <= 3; ++j) {
                Statistic value, queries, rounds;
                for (int t = 0; t < repetitions; ++t) {
                    const Point &p = results[(budgets-b) * repetitions + t][j];
                    require(p.queries >= p.rounds && p.rounds > 0 && isfinite(p.value) && p.value > 0,
                            "Invalid observation");
                    value.add(p.value);
                    queries.add(p.queries);
                    rounds.add(p.rounds);
                }
                summary << b << ',' << labels[j] << ','
                        << csvNumber(static_cast<double>(value.mean)) << ','
                        << csvNumber(static_cast<double>(queries.mean)) << ','
                        << csvNumber(static_cast<double>(rounds.mean)) << ','
                        << csvNumber(value.sd()) << ',' << csvNumber(queries.sd()) << ','
                        << csvNumber(rounds.sd()) << '\n';
            }
        require(bool(summary), "Cannot format results");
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
