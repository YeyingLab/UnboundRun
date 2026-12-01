"""Build Parkour clip manifests with a deterministic run-level validation split."""
import argparse
import json
from pathlib import Path

from wancond.parkour_data import DEFAULT_PARKOUR, prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=DEFAULT_PARKOUR)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--val-runs-per-scene', type=int, default=1)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--prompts', type=Path, help='Optional JSON: scene or scene/appearance -> prompt')
    args = parser.parse_args()
    print(json.dumps(prepare(args.data_root, args.out or args.data_root / 'wancond_parkour_metadata',
                             args.val_runs_per_scene, args.seed, args.prompts), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
