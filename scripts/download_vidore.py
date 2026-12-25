"""Download the public ViDoRe BEIR collections and record dataset revisions."""

import argparse
import json
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

DATASETS = json.loads(Path(__file__).with_name("vidore.json").read_text(encoding="utf-8"))

COLLECTIONS = {
    "v1": ("vidore/vidore-benchmark-beir-672fd04012c14cc4e162f2bc", 10),
    "v2": ("vidore/vidore-benchmark-v2-67ae03e3924e85b36e7f53b0", 4),
    "v3": ("vidore/vidore-benchmark-v3-690b14a55d13035cef73e680", 8),
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmarks", nargs="+", choices=COLLECTIONS, default=list(COLLECTIONS))
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--revision", help="Override the pinned snapshot for each dataset, for example main")
    parser.add_argument("--list-only", action="store_true", help="List repositories without downloading data")
    args = parser.parse_args(argv)
    api = HfApi()
    for benchmark in args.benchmarks:
        collection, expected = COLLECTIONS[benchmark]
        repositories = DATASETS[benchmark]
        if len(repositories) != expected:
            raise RuntimeError(f"Expected {expected} tasks in the {benchmark} manifest")
        destination = args.root / "data" / f"vidore-{benchmark}"
        manifest = {"collection": collection, "datasets": []}
        for repository, revision in repositories.items():
            if args.list_only:
                print(repository)
                continue
            if args.revision:
                revision = api.dataset_info(repository, revision=args.revision).sha
            snapshot_download(
                repository,
                repo_type="dataset",
                revision=revision,
                local_dir=destination / repository.split("/")[-1],
                allow_patterns=["README.md", "corpus/*.parquet", "queries/*.parquet", "qrels/*.parquet"],
            )
            manifest["datasets"].append({"repository": repository, "revision": revision})
        if not args.list_only:
            destination.mkdir(parents=True, exist_ok=True)
            (destination / "download_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
