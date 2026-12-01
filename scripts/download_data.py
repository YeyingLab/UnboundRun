"""Download a compatible paired dataset from a caller-selected Hugging Face repository."""
import argparse
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo-id', required=True, help='Dataset repository, for example owner/dataset')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--revision', default='main', help='Pin a commit for reproducible training')
    p.add_argument('--include', action='append', help='Optional relative glob; repeat to select a subset')
    args = p.parse_args()
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id=args.repo_id, repo_type='dataset', revision=args.revision,
                      local_dir=str(args.out), allow_patterns=args.include)
    print(f'Downloaded dataset to {args.out.resolve()}')
    print('Check docs/DATA_FORMAT.md before preparing training samples.')


if __name__ == '__main__':
    main()
