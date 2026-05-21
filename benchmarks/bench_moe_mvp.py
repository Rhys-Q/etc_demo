from etc_mvp.benchmark import bench_moe, write_csv


if __name__ == "__main__":
    rows = bench_moe([1, 8, 32, 128, 512])
    write_csv(rows, __import__("pathlib").Path("benchmarks/results/moe_mvp.csv"))
