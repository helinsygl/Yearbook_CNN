import argparse
import os
import time
from pathlib import Path

from tqdm import tqdm


PROJECT_DIR = Path(__file__).resolve().parent
SOURCE_DIR = PROJECT_DIR / "notebook_src"
PIPELINE_FILES = [
    "01_config.py",
    "02_data.py",
    "03_metrics.py",
    "04_baseline.py",
    "05_train_utils.py",
    "06_model.py",
    "07_train.py",
    "08_standard.py",
    "09_ablation.py",
    "10_profile.py",
    "11_results.py",
]


def main():
    parser = argparse.ArgumentParser(
        description="Train and evaluate the Yearbook regression models on the local CPU."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_DIR / "faces_aligned_small_mirrored_co_aligned_cropped_cleaned",
        help="Dataset directory containing F/ and M/ (default: expected project-local dataset folder)",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=2,
        help="CPU threads for PyTorch and BLAS (default: 2)",
    )
    parser.add_argument(
        "--carbon-country",
        default=os.environ.get("YEARBOOK_COUNTRY_ISO_CODE"),
        help="Three-letter ISO country code for offline carbon estimates (for example TUR)",
    )
    args = parser.parse_args()

    data_dir = args.data_dir.expanduser().resolve()
    if not (data_dir / "F").is_dir() or not (data_dir / "M").is_dir():
        parser.error("dataset must contain F/ and M/ directories: %s" % data_dir)
    if args.threads < 1:
        parser.error("--threads must be at least 1")
    if args.carbon_country and (
        len(args.carbon_country) != 3 or not args.carbon_country.isalpha()
    ):
        parser.error("--carbon-country must be a three-letter ISO country code")

    os.environ["DATA_DIR"] = str(data_dir)
    os.environ["YEARBOOK_THREADS"] = str(args.threads)
    if args.carbon_country:
        os.environ["YEARBOOK_COUNTRY_ISO_CODE"] = args.carbon_country.upper()
    namespace = {
        "__name__": "__main__",
        "PROJECT_DIR": str(PROJECT_DIR),
        "__builtins__": __builtins__,
    }

    started = time.monotonic()
    print("Dataset:", data_dir)
    print("Device: CPU")
    print("Project output:", PROJECT_DIR / "yearbook_work")
    print("Pipeline: data, baseline, own CNN, standard models, ablation, profiling, results")

    with tqdm(
        PIPELINE_FILES,
        desc="Project",
        unit="stage",
        dynamic_ncols=True,
        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed} elapsed, {remaining} remaining]",
    ) as progress:
        for source_name in progress:
            source_path = SOURCE_DIR / source_name
            progress.set_postfix_str(source_name)
            namespace["__file__"] = str(source_path)
            source = source_path.read_text(encoding="utf-8")
            exec(compile(source, str(source_path), "exec"), namespace)

    elapsed = time.monotonic() - started
    print("Finished in %dm %ds" % (int(elapsed // 60), int(elapsed % 60)))


if __name__ == "__main__":
    main()
