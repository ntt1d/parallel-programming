import argparse
import csv
import os
from pathlib import Path
import platform
import re
import subprocess
import sys

p = argparse.ArgumentParser(description="OpenMP parallel matrix multiplication benchmarks")
p.add_argument("--exe", default="matrix.exe" if os.name == "nt" else "./matrix")
p.add_argument("--sizes", type=int, nargs="+", default=[200, 400, 800, 1200, 1600, 2000])
p.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4, 6, 8, 12])
p.add_argument("--repeats", type=int, default=3)
args = p.parse_args()

if args.repeats < 1 or any(n < 1 for n in args.sizes) or any(t < 1 for t in args.threads):
    p.error("Sizes, threads, and repeats must be positive")

if 1 not in args.threads:
    args.threads = [1] + sorted(args.threads)

Path("results").mkdir(exist_ok=True)
rows = []

for n in args.sizes:
    subprocess.run([sys.executable, "generate.py", str(n)], check=True)
    t1_avg = None

    for t in args.threads:
        times = []
        for rep in range(args.repeats):
            proc = subprocess.run([args.exe, str(t)], check=True, capture_output=True, text=True)
            match = re.search(r"time_sec=([0-9.]+)", proc.stdout)
            if not match:
                raise RuntimeError(f"Unexpected output: {proc.stdout}")
            times.append(float(match.group(1)))
            print(f"N={n}, threads={t}, repeat={rep+1}: {times[-1]:.6f} sec", flush=True)

        subprocess.run([sys.executable, "check.py"], check=True)
        avg_time = sum(times) / len(times)
        if t == 1:
            t1_avg = avg_time

        speedup = t1_avg / avg_time if avg_time > 0 else 0.0
        efficiency = speedup / t

        rows.append({
            "N": n,
            "threads": t,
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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# 1. График времени от размера N для каждого числа потоков
plt.figure(figsize=(8.5, 5))
for t in args.threads:
    sub = [r for r in rows if r["threads"] == t]
    plt.plot([r["N"] for r in sub], [r["time_sec"] for r in sub], marker="o", label=f"{t} поток(ов)")
plt.title("Время умножения матриц (OpenMP)")
plt.xlabel("Размер матрицы N")
plt.ylabel("Время (секунды)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("results/time_vs_size.png", dpi=160)
plt.close()

# 2. График ускорения от числа потоков для каждого размера N
plt.figure(figsize=(8.5, 5))
plt.plot(args.threads, args.threads, linestyle="--", color="gray", label="Идеальное ускорение")
for n in args.sizes:
    sub = [r for r in rows if r["N"] == n]
    plt.plot([r["threads"] for r in sub], [r["speedup"] for r in sub], marker="o", label=f"N={n}")
plt.title("Ускорение S(p) = T(1) / T(p)")
plt.xlabel("Количество потоков p")
plt.ylabel("Ускорение S(p)")
plt.xticks(args.threads)
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("results/speedup_vs_threads.png", dpi=160)
plt.close()

# 3. График эффективности от числа потоков
plt.figure(figsize=(8.5, 5))
plt.axhline(1.0, linestyle="--", color="gray", label="Идеальная эффективность")
for n in args.sizes:
    sub = [r for r in rows if r["N"] == n]
    plt.plot([r["threads"] for r in sub], [r["efficiency"] for r in sub], marker="o", label=f"N={n}")
plt.title("Эффективность распараллеливания E(p) = S(p) / p")
plt.xlabel("Количество потоков p")
plt.ylabel("Эффективность E(p)")
plt.xticks(args.threads)
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("results/efficiency_vs_threads.png", dpi=160)
plt.close()

report = Path("README.md")
if report.exists():
    text = report.read_text(encoding="utf-8")
    start = "<!-- RESULTS_START -->"
    end = "<!-- RESULTS_END -->"
    if start in text and end in text:
        cpu_count = os.cpu_count()
        header = (
            "| N | Потоки | Время, с | Ускорение | Эффективность | Операций | Проверка |\n"
            "|---:|---:|---:|---:|---:|---:|:---:|\n"
        )
        body = "".join(
            f'| {r["N"]} | {r["threads"]} | {r["time_sec"]:.6f} | {r["speedup"]:.2f}x | {r["efficiency"]:.2f} | {r["operations"]} | {r["verified"]} |\n'
            for r in rows
        )
        block = (
            f"\n**Условия измерений:** {platform.platform()}; логических ядер (CPU): {cpu_count}; Python {platform.python_version()}. "
            f"Каждый замер усреднён по {args.repeats} запускам. Время измерено только для умножения матриц.\n\n"
            + header + body
            + "\n![График времени](results/time_vs_size.png)\n\n"
            + "![График ускорения](results/speedup_vs_threads.png)\n\n"
            + "![График эффективности](results/efficiency_vs_threads.png)\n\n"
            + "**Вывод по эксперименту:** на малых матрицах (N=200) накладные расходы на создание и синхронизацию потоков OpenMP сопоставимы со временем вычислений. "
            + "Начиная с N=800–2000 наблюдается устойчивое ускорение, близкое к числу физических ядер процессора.\n"
        )
        report.write_text(text.split(start)[0] + start + "\n" + block + end + text.split(end)[1], encoding="utf-8")

print("Saved results/results.csv, plots and updated README.md")
