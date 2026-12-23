"""Check source overlap in the Simuletic retail sample with Python 3.9+."""

import csv
import random
import re
from collections import Counter
from pathlib import Path, PurePosixPath


def inspect_manifest(names):
    paths = [PurePosixPath(p) for p in names]
    frames = sorted(
        p for p in paths if p.parent.name == "images" and p.suffix.lower() == ".png"
    )
    labels = {p.stem for p in paths if p.parent.name == "labels" and p.suffix == ".txt"}
    videos = {p.stem for p in paths if p.parent.name == "videos" and p.suffix == ".mp4"}
    captions = {
        p.name[: -len("_vlm_meta.json")]
        for p in paths
        if p.parent.name == "VLM-labels" and p.name.endswith("_vlm_meta.json")
    }
    if not frames or len(frames) != len({p.stem for p in frames}):
        raise ValueError("Check that exactly one unpacked retail sample is attached.")
    if {p.stem for p in frames} != labels:
        raise ValueError(
            "Raw PNG and TXT stems differ. Inspect the release before splitting."
        )
    records = []
    for path in frames:
        match = re.fullmatch(r"((not_)?shoplifting(\d+))_f(\d+)", path.stem)
        if not match:
            raise ValueError("Unexpected filename " + path.name)
        clip, normal, pair, frame = match.groups()
        records.append(
            dict(
                image="images/" + path.name,
                label="labels/" + path.stem + ".txt",
                source=clip,
                pair=int(pair),
                frame=int(frame),
                clip_condition="normal" if normal else "concealment",
            )
        )
    clips = {r["source"] for r in records}
    if clips != videos or clips != captions:
        raise ValueError("Reconcile clip, video and caption names before use.")
    pairs = sorted({r["pair"] for r in records})
    if len(pairs) < 2 or any(
        {"shoplifting" + str(p), "not_shoplifting" + str(p)} - clips for p in pairs
    ):
        raise ValueError("Incomplete pairs. Check for a newer sample version.")
    return records, pairs


def compare_splits(rows, pairs, output):
    print(
        f"{len(rows)} raw frames | "
        f"{len(set(r['source'] for r in rows))} source clips | {len(pairs)} pairs"
    )
    print(
        "Frame counts by clip", dict(sorted(Counter(r["source"] for r in rows).items()))
    )
    shuffled = sorted(rows, key=lambda x: x["image"])
    # A deliberately weak baseline used only to illustrate leakage.
    random.Random(42).shuffle(shuffled)

    def overlap(train, test, field):
        return len({r[field] for r in train} & {r[field] for r in test})

    n = round(0.2 * len(rows))
    train, test = shuffled[n:], shuffled[:n]
    print(
        f"Random frame holdout | train {len(train)}, test {n}, "
        f"shared clips {overlap(train, test, 'source')}, "
        f"shared pairs {overlap(train, test, 'pair')}"
    )
    for p in pairs:
        train = [r for r in rows if r["pair"] != p]
        test = [r for r in rows if r["pair"] == p]
        if overlap(train, test, "source") or overlap(train, test, "pair"):
            raise AssertionError("Group leakage")
        print(
            f"Hold out pair {p} | train {len(train)}, test {len(test)}, "
            "shared clips 0, shared pairs 0"
        )
    # One row per image. Fold p tests rows with pair == p, training on the other pairs.
    with Path(output).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("Wrote", str(output))
    print("Clip labels cover whole sequences. Test separately on new stores.")


def locate(folder):
    folder = Path(folder)
    if (folder / "images").is_dir() and (folder / "videos").is_dir():
        return folder
    roots = [
        p.parent
        for p in folder.rglob("images")
        if p.is_dir() and (p.parent / "videos" / "shoplifting1.mp4").exists()
    ]
    if len(roots) != 1:
        raise ValueError("Specify the extracted CCTV_Shoplifting_Dataset directory.")
    return roots[0]


def run(folder, output="retail_pairs.csv"):
    base = locate(folder)
    names = (p.relative_to(base).as_posix() for p in base.rglob("*") if p.is_file())
    records, pairs = inspect_manifest(names)
    compare_splits(records, pairs, output)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", help="Path to the extracted sample or its parent")
    parser.add_argument(
        "--out",
        default="retail_pairs.csv",
        help="Output CSV path. A file with this name is replaced.",
    )
    opts = parser.parse_args()
    run(opts.sample, opts.out)
