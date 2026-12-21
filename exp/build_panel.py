"""Download chains and build the screened panel (cached outside the repository); writes the screen summary.

Run: python -m exp.build_panel [--chains GLD TLT ...]
"""

import argparse
import logging

from src import config, pipeline


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--chains", nargs="*", default=config.CHAINS)
    args = ap.parse_args()
    units, counts = pipeline.build_panel(args.chains)
    counts["pass_share"] = counts["pass"] / counts["pairs"]
    print(counts.to_string())
    print("units", len(units))
    if args.chains == config.CHAINS:
        counts.to_csv("results/screen_summary.csv", index=False)


if __name__ == "__main__":
    main()
