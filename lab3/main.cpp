#include <fstream>
#include <iomanip>
#include <iostream>
#include <mpi.h>
#include <stdexcept>
#include <vector>

using namespace std;

class FlatMatrix {
public:
    int n;
    vector<double> data;

    explicit FlatMatrix(int size = 0) : n(size), data(static_cast<size_t>(size) * size, 0.0) {}

    double& at(int r, int c) {
        return data[static_cast<size_t>(r) * n + c];
    }

    const double& at(int r, int c) const {
        return data[static_cast<size_t>(r) * n + c];
    }

    void load(ifstream& stream) {
        for (double& val : data) {
            if (!(stream >> val)) {
                throw runtime_error("Incorrect matrix data");
            }
        }
    }

    void save(ofstream& stream) const {
        stream << n << '\n' << setprecision(17);
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                stream << at(i, j) << ' ';
            }
            stream << '\n';
        }
    }
};

int main(int argc, char* argv[]) {
    MPI_Init(&argc, &argv);

    int rank = 0;
    int world_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    try {
        int n = 0;
        FlatMatrix a, b, c;

        if (rank == 0) {
            ifstream first("A.txt"), second("B.txt");
            int m = 0;
            if (!(first >> n) || !(second >> m) || n <= 0 || n != m) {
                throw runtime_error("Cannot read matching matrix sizes");
            }
            a = FlatMatrix(n);
            b = FlatMatrix(n);
            c = FlatMatrix(n);
            a.load(first);
            b.load(second);
        }

        // Рассылаем размер матрицы N всем процессам
        MPI_Bcast(&n, 1, MPI_INT, 0, MPI_COMM_WORLD);
        if (n <= 0) {
            throw runtime_error("Invalid matrix size broadcast");
        }

        if (rank != 0) {
            b = FlatMatrix(n);
        }

        // Вычисляем число строк и смещения для каждого процесса (поддержка произвольного N и P)
        vector<int> sendcounts(world_size, 0);
        vector<int> displs(world_size, 0);
        int base_rows = n / world_size;
        int extra_rows = n % world_size;

        int offset = 0;
        for (int p = 0; p < world_size; ++p) {
            int rows_p = base_rows + (p < extra_rows ? 1 : 0);
            sendcounts[p] = rows_p * n;
            displs[p] = offset;
            offset += sendcounts[p];
        }

        int local_rows = sendcounts[rank] / n;
        vector<double> local_a(static_cast<size_t>(local_rows) * n, 0.0);
        vector<double> local_c(static_cast<size_t>(local_rows) * n, 0.0);

        // Синхронизируем процессы перед стартом таймера (без учета дискового ввода-вывода)
        MPI_Barrier(MPI_COMM_WORLD);
        double t_start = MPI_Wtime();

        // 1. Рассылаем матрицу B всем процессам
        MPI_Bcast(b.data.data(), n * n, MPI_DOUBLE, 0, MPI_COMM_WORLD);

        // 2. Распределяем полосы строк матрицы A между процессами
        MPI_Scatterv(
            rank == 0 ? a.data.data() : nullptr,
            sendcounts.data(),
            displs.data(),
            MPI_DOUBLE,
            local_a.data(),
            sendcounts[rank],
            MPI_DOUBLE,
            0,
            MPI_COMM_WORLD
        );

        // 3. Локальное умножение полосы A на матрицу B (циклы i-k-j)
        for (int i = 0; i < local_rows; ++i) {
            const double* row_a = &local_a[static_cast<size_t>(i) * n];
            double* row_c = &local_c[static_cast<size_t>(i) * n];
            for (int k = 0; k < n; ++k) {
                double a_ik = row_a[k];
                const double* row_b = &b.data[static_cast<size_t>(k) * n];
                for (int j = 0; j < n; ++j) {
                    row_c[j] += a_ik * row_b[j];
                }
            }
        }

        // 4. Собираем результирующие полосы матрицы C на процесс 0
        MPI_Gatherv(
            local_c.data(),
            sendcounts[rank],
            MPI_DOUBLE,
            rank == 0 ? c.data.data() : nullptr,
            sendcounts.data(),
            displs.data(),
            MPI_DOUBLE,
            0,
            MPI_COMM_WORLD
        );

        MPI_Barrier(MPI_COMM_WORLD);
        double elapsed = MPI_Wtime() - t_start;

        // Берём максимальное время среди всех MPI-процессов
        double max_seconds = 0.0;
        MPI_Reduce(&elapsed, &max_seconds, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

        if (rank == 0) {
            ofstream output("result.txt");
            if (!output) {
                throw runtime_error("Cannot open result.txt");
            }
            c.save(output);

            long long size = n;
            cout << fixed << setprecision(6)
                 << "time_sec=" << max_seconds
                 << " procs=" << world_size
                 << " N=" << n
                 << " operations=" << 2LL * size * size * size
                 << " memory_bytes=" << 3LL * size * size * sizeof(double) << '\n';
        }
    } catch (const exception& error) {
        if (rank == 0) {
            cerr << error.what() << '\n';
        }
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }

    MPI_Finalize();
    return 0;
}
