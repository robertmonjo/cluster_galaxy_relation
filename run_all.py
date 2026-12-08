"""Reproduce every table and figure of the paper from the data in ``data/``.

    python run_all.py                 tables and figure
    python run_all.py --tables-only   skip the figure
    python run_all.py --table 1       one table alone

Outputs go to ``tables/`` and ``figures/``. Nothing is read from outside the repository.
"""
import argparse
import time

from hyperconical import tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=int, choices=(1, 2, 3), action="append",
                        help="run only the table given; may be repeated")
    parser.add_argument("--tables-only", action="store_true", help="skip the figure")
    args = parser.parse_args()
    wanted = set(args.table or (1, 2, 3))

    if 1 in wanted:
        start = time.time()
        rows = tables.table_samples()
        print("Table 1, the samples: %d rows in %.1f s" % (len(rows), time.time() - start))

    amplitude = halo = None
    if wanted & {2, 3}:
        start = time.time()
        amplitude, halo = tables.fit_amplitude()
        print("two-halo amplitude xi_0 = %.2f, fitted once over the corpus, in %.1f s"
              % (amplitude, time.time() - start))

    if 2 in wanted:
        start = time.time()
        rows = tables.table_vicinity(amplitude)
        print("Table 2, the X-COP chain: %d rows in %.1f s" % (len(rows), time.time() - start))

    if 3 in wanted:
        start = time.time()
        rows, _ = tables.table_fits(amplitude, halo)
        print("Table 3, the corpus: %d rows in %.1f s" % (len(rows), time.time() - start))

    if not args.tables_only and wanted == {1, 2, 3}:
        from hyperconical import figures
        start = time.time()
        path = figures.overview()
        print("Figure 1: %s in %.1f s" % (path.name, time.time() - start))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
