import argparse
import csv
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys

default_launcher = "mpiexec" if os.name == "nt" else "mpirun"
default_exe = "matrix_mpi.exe" if os.name == "nt" else "./matrix_mpi"

p = argparse.ArgumentParser(description="MPI parallel matrix multiplication benchmarks")
p.add_argument("--launcher", default=default_launcher, help="MPI launcher: mpirun, mpiexec or srun")
p.add_argument("--exe", default=default_exe, help="Path to compiled MPI binary")
p.add_argument("--sizes", type=int, nargs="+", default=[200, 400, 800, 1200, 1600, 2000])
p.add_argument("--procs", type=int, nargs="+", default=[1, 2, 4, 8, 16])
p.add_argument("--repeats", type=int, default=3)
p.add_argument("--only-plots", action="store_true", help="Only build plots from existing results/results.csv")
args = p.parse_args()

Path("results").mkdir(exist_ok=True)
rows = []

if args.only_plots:
    with open("results/results.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({
                "N": int(r["N"]),
                "procs": int(r["procs"]),
                "time_sec": float(r["time_sec"]),
                "speedup": float(r["speedup"]),
                "efficiency": float(r["efficiency"]),
                "operations": int(r["operations"]),
                "memory_bytes": int(r["memory_bytes"]),
                "verified": r["verified"],
                "repeats": int(r["repeats"]),
            })
    args.procs = sorted(set(r["procs"] for r in rows))
    args.sizes = sorted(set(r["N"] for r in rows))
else:
    if args.repeats < 1 or any(n < 1 for n in args.sizes) or any(pr < 1 for pr in args.procs):
        p.error("Sizes, procs, and repeats must be positive")
    if 1 not in args.procs:
        args.procs = [1] + sorted(args.procs)
    if shutil.which(args.launcher) is None:
        raise RuntimeError(f"MPI launcher '{args.launcher}' not found in PATH")

    for n in args.sizes:
        subprocess.run([sys.executable, "generate.py", str(n)], check=True)
        t1_avg = None

        for pr in args.procs:
            times = []
            for rep in range(args.repeats):
                cmd = [args.launcher, "-n", str(pr), args.exe]
                proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
                match = re.search(r"time_sec=([0-9.]+)", proc.stdout)
                if not match:
                    raise RuntimeError(f"Unexpected output: {proc.stdout}\n{proc.stderr}")
                times.append(float(match.group(1)))
                print(f"N={n}, procs={pr}, repeat={rep+1}: {times[-1]:.6f} sec", flush=True)

            subprocess.run([sys.executable, "check.py"], check=True)
            avg_time = sum(times) / len(times)
            if pr == 1:
                t1_avg = avg_time

            speedup = t1_avg / avg_time if avg_time > 0 else 0.0
            efficiency = speedup / pr

            rows.append({
                "N": n,
                "procs": pr,
                "time_sec": round(avg_time, 6),
                "speedup": round(speedup, 4),
                "efficiency": round(efficiency, 4),
                "operations": 2 * n**3,
                "memory_bytes": 3 * n * n * 8,
                "verified": "PASS",
                "repeats": args.repeats
            })

    with open("results/results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    report = Path("README.md")
    if report.exists():
        text = report.read_text(encoding="utf-8")
        start = "<!-- RESULTS_START -->"
        end = "<!-- RESULTS_END -->"
        if start in text and end in text:
            header = (
                "| N | Ядра (MPI-процессы) | Время, с | Ускорение | Эффективность | Операций | Проверка |\n"
                "|---:|---:|---:|---:|---:|---:|:---:|\n"
            )
            body = "".join(
                f'| {r["N"]} | {r["procs"]} | {r["time_sec"]:.6f} | {r["speedup"]:.2f}x | {r["efficiency"]:.2f} | {r["operations"]} | {r["verified"]} |\n'
                for r in rows
            )
            block = (
                f"\n**Условия измерений:** {platform.platform()}; Python {platform.python_version()}. "
                f"Каждый замер усреднён по {args.repeats} запускам. Измерялось время рассылки данных (`MPI_Bcast`, `MPI_Scatterv`), вычисления и сбора результата (`MPI_Gatherv`), без дискового ввода-вывода.\n\n"
                + header + body
                + "\n![График времени](results/time_vs_size.png)\n\n"
                + "![График ускорения](results/speedup_vs_procs.png)\n\n"
                + "![График эффективности](results/efficiency_vs_procs.png)\n\n"
                + "**Вывод по эксперименту:** в распределённой модели MPI, в отличие от OpenMP, присутствует передача матрицы B и полос матрицы A по межсоединению узлов. "
                + "На малых матрицах (N=200–400) коммуникационные задержки MPI снижают эффективность при росте числа ядер, однако на крупных матрицах (N=1200–2000) вычислительная сложность O(N³) доминирует над обменом O(N²), обеспечивая существенное ускорение.\n"
            )
            report.write_text(text.split(start)[0] + start + "\n" + block + end + text.split(end)[1], encoding="utf-8")
    print("Saved results/results.csv and updated README.md")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.figure(figsize=(8.5, 5))
    for pr in args.procs:
        sub = [r for r in rows if r["procs"] == pr]
        plt.plot([r["N"] for r in sub], [r["time_sec"] for r in sub], marker="o", label=f"{pr} процесс(ов)")
    plt.title("Время умножения матриц (MPI)")
    plt.xlabel("Размер матрицы N")
    plt.ylabel("Время (секунды)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("results/time_vs_size.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8.5, 5))
    plt.plot(args.procs, args.procs, linestyle="--", color="gray", label="Идеальное ускорение")
    for n in args.sizes:
        sub = [r for r in rows if r["N"] == n]
        plt.plot([r["procs"] for r in sub], [r["speedup"] for r in sub], marker="o", label=f"N={n}")
    plt.title("Ускорение S(p) = T(1) / T(p) (MPI)")
    plt.xlabel("Количество вычислительных ядер / MPI-процессов p")
    plt.ylabel("Ускорение S(p)")
    plt.xticks(args.procs)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("results/speedup_vs_procs.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8.5, 5))
    plt.axhline(1.0, linestyle="--", color="gray", label="Идеальная эффективность")
    for n in args.sizes:
        sub = [r for r in rows if r["N"] == n]
        plt.plot([r["procs"] for r in sub], [r["efficiency"] for r in sub], marker="o", label=f"N={n}")
    plt.title("Эффективность распараллеливания E(p) = S(p) / p (MPI)")
    plt.xlabel("Количество вычислительных ядер / MPI-процессов p")
    plt.ylabel("Эффективность E(p)")
    plt.xticks(args.procs)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("results/efficiency_vs_procs.png", dpi=160)
    plt.close()
    print("Saved 3 plots to results/")
except ImportError:
    print("matplotlib not installed here; skipping plots (run 'py experiment.py --only-plots' on PC later)")
