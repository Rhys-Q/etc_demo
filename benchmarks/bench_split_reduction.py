from etc_mvp.benchmark import bench_split, write_csv


if __name__ == "__main__":
    rows = bench_split([1, 2, 7, 32, 128])
    write_csv(rows, __import__("pathlib").Path("benchmarks/results/split_reduction.csv"))
