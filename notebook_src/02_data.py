# Parse paths, remove mirror duplicates, select a balanced subset, split by yearbook, and cache resized images.

import os
import json
from collections import defaultdict

import numpy as np
import pandas as pd
from PIL import Image

SIG_PATH = os.path.join(CACHE_DIR, "signature.json")
SPLIT_CSV = os.path.join(CACHE_DIR, "split.csv")

def _signature():
    return {
        "seed": SEED,
        "subset": SUBSET_TARGET,
        "sizes": [IMG_SIZE, ABLATION_IMG_SIZE],
        "data_dir": DATA_DIR,
        "year_min": YEAR_MIN,
        "year_max": YEAR_MAX,
    }

def cache_is_valid():
    if FORCE_REBUILD_CACHE or not os.path.isfile(SIG_PATH) or not os.path.isfile(SPLIT_CSV):
        return False
    old = json.load(open(SIG_PATH))
    if {k: old.get(k) for k in _signature()} != _signature():
        return False
    for s in (IMG_SIZE, ABLATION_IMG_SIZE):
        if not os.path.isfile(os.path.join(CACHE_DIR, "x%d.npy" % s)):
            return False
    return True

def parse_all_paths(data_dir):
    rows = []
    for gender in ("F", "M"):
        folder = os.path.join(data_dir, gender)
        for fn in os.listdir(folder):
            if not fn.lower().endswith(".png"):
                continue
            # Exactly 5 underscore-separated fields in this release: year_state_city_school_id.
            parts = fn[:-4].split("_")
            if len(parts) != 5:
                raise ValueError("unexpected filename: " + fn)
            year = int(parts[0])
            rows.append({
                "path": os.path.join(folder, fn),
                "gender": gender,                              # folder name
                "year": year,                                  # first field
                "yearbook": "_".join(parts[:4]),               # school + year, used as the split group
                "portrait_id": parts[4],
            })
    df = pd.DataFrame(rows)
    print("parsed %d png files, years %d–%d, genders %s" % (
        len(df), df.year.min(), df.year.max(), df.gender.value_counts().to_dict()))
    print("example:", os.path.relpath(df.path.iloc[0], data_dir))
    return df

def _small_hash(path):
    # 16x16 average is only a candidate key. A match is confirmed on the full image below.
    im = Image.open(path).convert("L")
    small = np.asarray(im.resize((16, 16), Image.BILINEAR), dtype=np.uint8)
    flip = np.ascontiguousarray(np.fliplr(small))
    return small.tobytes(), flip.tobytes()

def _full_gray(path):
    arr = np.asarray(Image.open(path))
    if arr.ndim == 3:
        # Verified on this release: R=G=B, so channel 0 is the grayscale portrait.
        return arr[:, :, 0]
    return arr

def drop_mirror_duplicates(df):
    """Drop exact copies and horizontal-flip copies, keeping the lexicographically smaller path.
    The folder name contains 'mirrored' because of the alignment pipeline. We still check pixels,
    because a mirrored extra file would leak into both splits and inflate accuracy for free.
    Comparison is limited to the same gender and yearbook, which is the only place a flip-pair can live.
    """
    drop = set()
    n_exact = 0
    n_mirror = 0
    for _, grp in df.groupby(["gender", "yearbook"]):
        sigs = {}
        flips = {}
        for path in grp.path:
            s, f = _small_hash(path)
            sigs[path] = s
            flips[path] = f
        by_sig = defaultdict(list)
        for path, s in sigs.items():
            by_sig[s].append(path)
        for s, paths in by_sig.items():
            paths = sorted(paths)
            for extra in paths[1:]:
                a = _full_gray(paths[0]).astype(np.int16)
                b = _full_gray(extra).astype(np.int16)
                if a.shape == b.shape and np.mean(np.abs(a - b)) < 1.0:
                    drop.add(extra)
                    n_exact += 1
        for path in sorted(sigs):
            if path in drop:
                continue
            # A symmetric face has hash(flip)==hash(self); that is not a second file.
            if flips[path] == sigs[path]:
                continue
            for other in by_sig.get(flips[path], []):
                if other <= path or other in drop:
                    continue
                a = _full_gray(path).astype(np.int16)
                b = np.fliplr(_full_gray(other)).astype(np.int16)
                if a.shape == b.shape and np.mean(np.abs(a - b)) < 1.0:
                    drop.add(other)
                    n_mirror += 1
    kept = df[~df.path.isin(drop)].reset_index(drop=True)
    print("removed %d exact duplicates and %d mirrored duplicates; %d files left" % (n_exact, n_mirror, len(kept)))
    return kept, n_exact, n_mirror

def _sample_gender(sub, k, rng):
    # Within a bin, take as many women as men. Early bins do not have enough of both, so we
    # take what exists and fill the rest from the larger group. k is the bin quota.
    k = min(k, len(sub))
    chosen = []
    rest = []
    half = k // 2
    for gender in ("F", "M"):
        pool = sub.index[sub.gender == gender].to_numpy(copy=True)
        rng.shuffle(pool)
        take = min(len(pool), half)
        chosen.extend(pool[:take])
        rest.extend(pool[take:])
    need = k - len(chosen)
    if need > 0:
        rest = np.asarray(rest)
        rng.shuffle(rest)
        chosen.extend(rest[:need])
    return sub.loc[list(chosen)]

def balanced_subset(df, target, seed):
    """About `target` images, as equal as possible across 5-year bins.
    Equal count per single year cannot reach 8000: several years have only one portrait,
    so a per-year cap would collapse the subset. Bins that are smaller than the equal share
    (the 1905–1929 books) are taken in full; the leftover seats are spread over the other bins.
    """
    rng = np.random.default_rng(seed)
    df = df.copy()
    df["bin"] = (df.year - YEAR_MIN) // 5
    bins = sorted(df["bin"].unique())
    cap = {b: int((df["bin"] == b).sum()) for b in bins}
    quota = {b: 0 for b in bins}
    left = min(target, len(df))
    active = set(bins)
    while left > 0 and active:
        share = left // len(active)
        if share == 0:
            order = sorted(active, key=lambda b: (-(cap[b] - quota[b]), float(rng.random())))
            for b in order:
                if left == 0:
                    break
                if quota[b] < cap[b]:
                    quota[b] += 1
                    left -= 1
            break
        saturated = []
        for b in list(active):
            take = min(cap[b] - quota[b], share)
            quota[b] += take
            left -= take
            if quota[b] == cap[b]:
                saturated.append(b)
        for b in saturated:
            active.discard(b)
    parts = []
    print("subset policy: 5-year bins, water-filling to %d, gender-balanced inside each bin, seed %d" % (target, seed))
    for b in bins:
        k = quota[b]
        if k == 0:
            continue
        part = _sample_gender(df[df["bin"] == b], k, rng)
        parts.append(part)
        y0 = YEAR_MIN + 5 * b
        y1 = min(y0 + 4, YEAR_MAX)
        print("  %d–%d: take %d of %d (F=%d, M=%d)" % (
            y0, y1, len(part), cap[b], int((part.gender == "F").sum()), int((part.gender == "M").sum())))
    out = pd.concat(parts).reset_index(drop=True)
    print("subset size %d, gender %s" % (len(out), out.gender.value_counts().to_dict()))
    return out

def grouped_split(df, seed):
    """70/15/15 by image count, without cutting a yearbook across splits.
    Same yearbook means the same scanner, lighting, and print. If those photos
    appeared on both sides, the test MAE would measure memorisation of that book.
    Assignment is done inside each 5-year bin so every era is in train, val, and test.
    """
    rng = np.random.default_rng(seed)
    df = df.copy()
    df["split"] = ""
    for _, sub in df.groupby("bin"):
        sizes = sub.groupby("yearbook").size()
        items = list(sizes.items())
        rng.shuffle(items)                  # seed breaks ties
        items.sort(key=lambda kv: -kv[1])   # large books first, so they land in train rather than overflowing test
        total = int(sizes.sum())
        target = {"train": 0.70 * total, "val": 0.15 * total, "test": 0.15 * total}
        load = {"train": 0, "val": 0, "test": 0}
        assign = {}
        for gid, n in items:
            n = int(n)
            def deficit(s):
                return target[s] - load[s]
            # 15% slack: a book should not be refused by a target it misses by a few photos.
            options = [s for s in ("train", "val", "test") if load[s] + n <= target[s] * 1.15 or n > target[s]]
            if not options:
                options = ["train", "val", "test"]
            choice = max(options, key=deficit)
            assign[gid] = choice
            load[choice] += n
        df.loc[sub.index, "split"] = sub["yearbook"].map(assign).to_numpy()
    frac = df.split.value_counts(normalize=True).round(3).to_dict()
    print("split fractions:", frac)
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = set(df.loc[df.split == a, "yearbook"]) & set(df.loc[df.split == b, "yearbook"])
        if overlap:
            raise RuntimeError("yearbook leakage between %s and %s" % (a, b))
    print("yearbook overlap between splits: 0")
    print(df.groupby("split").year.mean().round(2).to_string())
    return df

def build_cache(df):
    # uint8, one channel: 4× smaller than float32, and later cells never decode these PNGs again.
    # Each file is opened once and resized to both resolutions from that array.
    n = len(df)
    arrays = {s: np.empty((n, s, s), dtype=np.uint8) for s in (IMG_SIZE, ABLATION_IMG_SIZE)}
    channel_gap = 0
    for i, path in enumerate(df.path):
        raw = np.asarray(Image.open(path))
        if raw.ndim == 3:
            channel_gap = max(channel_gap, int(np.max(np.abs(raw[:, :, 0].astype(np.int16) - raw[:, :, 1].astype(np.int16)))))
            gray = raw[:, :, 0]
        else:
            gray = raw
        im = Image.fromarray(np.ascontiguousarray(gray), mode="L")
        for s in arrays:
            # Bilinear is the cheap resampler. Bicubic would spend more CPU here for a 64px face.
            arrays[s][i] = np.asarray(im.resize((s, s), Image.BILINEAR), dtype=np.uint8)
        if (i + 1) % 1500 == 0 or i + 1 == n:
            print("cached %d / %d" % (i + 1, n))
    print("max |R-G| seen while caching:", channel_gap, "(0 means the PNG really is grayscale)")
    for s, arr in arrays.items():
        path = os.path.join(CACHE_DIR, "x%d.npy" % s)
        np.save(path, arr)
        backup_file(path)
    df.to_csv(SPLIT_CSV, index=False)
    backup_file(SPLIT_CSV)

def prepare():
    if cache_is_valid():
        meta = pd.read_csv(SPLIT_CSV)
        sig = json.load(open(SIG_PATH))
        print("reusing cache at", CACHE_DIR, "(%d rows). PNGs were not decoded again." % len(meta))
        print("previously removed exact=%d mirror=%d" % (sig["n_exact"], sig["n_mirror"]))
        return {"reused": True, "n": int(len(meta)), "n_exact": sig["n_exact"], "n_mirror": sig["n_mirror"]}
    df = parse_all_paths(DATA_DIR)
    df, n_exact, n_mirror = drop_mirror_duplicates(df)
    df = balanced_subset(df, SUBSET_TARGET, SEED)
    df = grouped_split(df, SEED)
    build_cache(df)
    sig = _signature()
    sig.update({"n_exact": n_exact, "n_mirror": n_mirror, "n": int(len(df))})
    json.dump(sig, open(SIG_PATH, "w"), indent=2)
    backup_file(SIG_PATH)
    backup_file(SPLIT_CSV)
    return {"reused": False, "n": int(len(df)), "n_exact": n_exact, "n_mirror": n_mirror}

prepare_info = run_tracked("data_prepare", prepare)
print(prepare_info)
