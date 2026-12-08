#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <stdexcept>
#include <string>
#include <vector>

using namespace std;

class Matrix {
public:
    int n;
    vector<vector<double>> cells;
    explicit Matrix(int size) : n(size), cells(size, vector<double>(size, 0.0)) {}

    void load(ifstream& stream) {
        for (auto& row : cells)
            for (double& number : row)
                if (!(stream >> number)) throw runtime_error("Incorrect matrix data");
    }

    Matrix multiply_omp(const Matrix& other, int num_threads) const {
        if (n != other.n) throw runtime_error("Matrix sizes do not match");
        Matrix answer(n);

        #pragma omp parallel for num_threads(num_threads) schedule(static)
        for (int i = 0; i < n; ++i) {
            for (int k = 0; k < n; ++k) {
                double a_ik = cells[i][k];
                for (int j = 0; j < n; ++j) {
                    answer.cells[i][j] += a_ik * other.cells[k][j];
                }
            }
        }
        return answer;
    }

    void save(ofstream& stream) const {
        stream << n << '\n' << setprecision(17);
        for (const auto& row : cells) {
            for (double number : row) stream << number << ' ';
            stream << '\n';
        }
    }
};

int main(int argc, char* argv[]) {
    try {
        int threads = omp_get_max_threads();
        if (argc > 1) {
            threads = stoi(argv[1]);
            if (threads <= 0) throw runtime_error("Thread count must be positive");
        }

        ifstream first("A.txt"), second("B.txt");
        int n, m;
        if (!(first >> n) || !(second >> m) || n <= 0 || n != m)
            throw runtime_error("Cannot read matching matrix sizes");

        Matrix a(n), b(n);
        a.load(first);
        b.load(second);

        auto start = chrono::steady_clock::now();
        Matrix result = a.multiply_omp(b, threads);
        auto finish = chrono::steady_clock::now();

        ofstream output("result.txt");
        if (!output) throw runtime_error("Cannot open result.txt");
        result.save(output);

        double seconds = chrono::duration<double>(finish - start).count();
        long long size = n;
        cout << fixed << setprecision(6)
             << "time_sec=" << seconds
             << " threads=" << threads
             << " N=" << n
             << " operations=" << 2LL * size * size * size
             << " memory_bytes=" << 3LL * size * size * sizeof(double) << '\n';
    } catch (const exception& error) {
        cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
