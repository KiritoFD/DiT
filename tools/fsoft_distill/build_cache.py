"""Build a Fhard target cache from a CSV manifest."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.fsoft_distill.hard_target import build_cache


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--image-root", default=".")
    parser.add_argument("--out", required=True)
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--max-rows", type=int, default=0)
    args = parser.parse_args()
    result = build_cache(args.csv, args.image_root, args.out, args.size, args.max_rows)
    print(json.dumps({key: value for key, value in result.items() if key != "rows"},
                     ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()

