#!/usr/bin/env python3
"""
Deterministic, leakage-free event-based dataset splitting for STURM-Flood (DisasterLens).

Groups all 24,277 matched Sentinel-1 and Sentinel-2 image/mask pairs strictly by
Copernicus EMS flood event ID (`ems_code`) so that:
  1. No flood event appears in more than one split (train / val / test).
  2. Corresponding satellite images and flood masks stay together, including across
     Sentinel-1 (SAR) and Sentinel-2 (Optical) sensor modalities.
  3. Split proportions closely match the target 70:15:15 ratio while remaining
     100% reproducible (SEED = 42).
  4. Water percentage statistics explicitly exclude NoData (pixel value 99).
"""

from __future__ import annotations

import argparse
import csv
import os
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

SEED = 42
TARGET_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
NODATA_VALUE = 99
WATER_CLASSES = (1, 2, 3)  # 1: flooded, 2: rivers/streams, 3: open water
FLOOD_CLASS = 1


def load_metadata(dataset_dir: Path) -> pd.DataFrame:
    """Load and unify Sentinel-1 and Sentinel-2 metadata tables."""
    records = []
    sensor_specs = [
        ("Sentinel1", "Sentinel1_metadata.csv", "S1", "Floodmaps"),
        ("Sentinel2", "Sentinel2_metadata.csv", "S2", "Floodmaps"),
    ]

    for sensor, csv_name, img_sub, mask_sub in sensor_specs:
        csv_path = dataset_dir / csv_name
        if not csv_path.exists():
            raise FileNotFoundError(f"Missing metadata file: {csv_path}")

        df = pd.read_csv(csv_path)
        for row in df.itertuples(index=False):
            tile_id = str(row.tile_id).strip()
            event_id = str(row.ems_code).strip()
            records.append(
                {
                    "image_id": f"{sensor}_{tile_id}",
                    "tile_id": tile_id,
                    "sensor": sensor,
                    "event_id": event_id,
                    "aoi_code": str(row.aoi_code).strip(),
                    "country": str(row.country).strip(),
                    "event_type": str(row.event_type).strip(),
                    "image_path": f"{sensor}/{img_sub}/{tile_id}",
                    "mask_path": f"{sensor}/{mask_sub}/{tile_id}",
                }
            )

    unified = pd.DataFrame(records)
    unified = unified.sort_values(["event_id", "sensor", "tile_id"]).reset_index(drop=True)
    return unified


def assign_events_balanced(
    df: pd.DataFrame,
    seed: int = SEED,
    targets: dict[str, float] = TARGET_RATIOS,
    local_mask_events: set[str] | None = None,
) -> dict[str, str]:
    """
    Assign each unique `event_id` to exactly one split (train / val / test).

    Uses deterministic largest-first greedy bin-packing followed by seeded local
    single-move and pairwise-swap refinement to minimize squared deviation from
    70:15:15 on both total tiles and per-sensor (S1/S2) tile ratios.
    """
    event_stats: dict[str, dict[str, int]] = {}
    for event_id, grp in df.groupby("event_id", sort=True):
        s1_cnt = int((grp["sensor"] == "Sentinel1").sum())
        s2_cnt = int((grp["sensor"] == "Sentinel2").sum())
        event_stats[event_id] = {
            "total": len(grp),
            "s1": s1_cnt,
            "s2": s2_cnt,
            "has_local": 1 if (local_mask_events and event_id in local_mask_events) else 0,
        }

    total_tiles = len(df)
    total_s1 = int((df["sensor"] == "Sentinel1").sum())
    total_s2 = int((df["sensor"] == "Sentinel2").sum())
    splits = ("train", "val", "test")

    def score(assignment: dict[str, str]) -> float:
        counts = {sp: {"total": 0, "s1": 0, "s2": 0, "local": 0} for sp in splits}
        for ev, sp in assignment.items():
            st = event_stats[ev]
            counts[sp]["total"] += st["total"]
            counts[sp]["s1"] += st["s1"]
            counts[sp]["s2"] += st["s2"]
            counts[sp]["local"] += st["has_local"]

        loss = 0.0
        for sp in splits:
            t_ratio = counts[sp]["total"] / total_tiles
            s1_ratio = counts[sp]["s1"] / total_s1
            s2_ratio = counts[sp]["s2"] / total_s2
            target = targets[sp]
            loss += 10.0 * (t_ratio - target) ** 2
            loss += 2.0 * (s1_ratio - target) ** 2
            loss += 3.0 * (s2_ratio - target) ** 2
            if local_mask_events and counts[sp]["local"] == 0:
                loss += 5.0
        return loss

    # 1. Deterministic largest-first greedy initialization
    events_sorted = sorted(
        event_stats.keys(),
        key=lambda e: (-event_stats[e]["total"], e),
    )
    assignment: dict[str, str] = {}
    running = {sp: 0 for sp in splits}
    for ev in events_sorted:
        best_sp = max(
            splits,
            key=lambda sp: (targets[sp] * total_tiles - running[sp], sp),
        )
        assignment[ev] = best_sp
        running[best_sp] += event_stats[ev]["total"]

    # 2. Seeded coordinate descent (single-event moves + pairwise swaps)
    rng = random.Random(seed)
    ev_list = sorted(event_stats.keys())
    best_loss = score(assignment)

    for _ in range(30):
        improved = False
        order = ev_list[:]
        rng.shuffle(order)

        # Try single-event reassignments
        for ev in order:
            orig = assignment[ev]
            for cand in splits:
                if cand == orig:
                    continue
                assignment[ev] = cand
                cand_loss = score(assignment)
                if cand_loss + 1e-12 < best_loss:
                    best_loss = cand_loss
                    orig = cand
                    improved = True
                else:
                    assignment[ev] = orig

        # Try pairwise swaps between different splits
        for i in range(len(order)):
            ev_a = order[i]
            for j in range(i + 1, len(order)):
                ev_b = order[j]
                if assignment[ev_a] == assignment[ev_b]:
                    continue
                assignment[ev_a], assignment[ev_b] = assignment[ev_b], assignment[ev_a]
                cand_loss = score(assignment)
                if cand_loss + 1e-12 < best_loss:
                    best_loss = cand_loss
                    improved = True
                else:
                    assignment[ev_a], assignment[ev_b] = assignment[ev_b], assignment[ev_a]

        if not improved:
            break

    return assignment


def compute_mask_water_stats(dataset_dir: Path, df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    """
    Compute per-tile and per-split water pixel percentages from all available
    local GeoTIFF flood masks, strictly excluding NoData (value 99).
    """
    split_accum = defaultdict(
        lambda: {
            "masks_evaluated": 0,
            "total_pixels": 0,
            "nodata_pixels": 0,
            "valid_pixels": 0,
            "flooded_pixels": 0,
            "water_pixels": 0,
        }
    )

    tile_stats = []
    for row in df.itertuples(index=False):
        mask_file = dataset_dir / row.mask_path
        if not mask_file.exists():
            continue

        with rasterio.open(mask_file) as src:
            mask = src.read(1)

        total_px = int(mask.size)
        nodata_px = int((mask == NODATA_VALUE).sum())
        valid_mask = mask != NODATA_VALUE
        valid_px = int(valid_mask.sum())
        flooded_px = int(((mask == FLOOD_CLASS) & valid_mask).sum())
        water_px = int((np.isin(mask, WATER_CLASSES) & valid_mask).sum())

        acc = split_accum[row.split]
        acc["masks_evaluated"] += 1
        acc["total_pixels"] += total_px
        acc["nodata_pixels"] += nodata_px
        acc["valid_pixels"] += valid_px
        acc["flooded_pixels"] += flooded_px
        acc["water_pixels"] += water_px

        tile_stats.append(
            {
                "image_id": row.image_id,
                "event_id": row.event_id,
                "sensor": row.sensor,
                "split": row.split,
                "valid_pixels": valid_px,
                "nodata_pixels": nodata_px,
                "flooded_pct": (100.0 * flooded_px / valid_px) if valid_px > 0 else 0.0,
                "water_pct": (100.0 * water_px / valid_px) if valid_px > 0 else 0.0,
            }
        )

    summary = {}
    for sp in ("train", "val", "test"):
        acc = split_accum[sp]
        vp = acc["valid_pixels"]
        tp = acc["total_pixels"]
        summary[sp] = {
            "masks_evaluated": acc["masks_evaluated"],
            "valid_pixels": vp,
            "nodata_pixels": acc["nodata_pixels"],
            "nodata_pct": (100.0 * acc["nodata_pixels"] / tp) if tp > 0 else 0.0,
            "flooded_pct": (100.0 * acc["flooded_pixels"] / vp) if vp > 0 else 0.0,
            "water_pct": (100.0 * acc["water_pixels"] / vp) if vp > 0 else 0.0,
        }

    return pd.DataFrame(tile_stats), summary


def verify_splits(df: pd.DataFrame) -> dict[str, int]:
    """Run strict anti-leakage and completeness assertions."""
    train_events = set(df.loc[df["split"] == "train", "event_id"])
    val_events = set(df.loc[df["split"] == "val", "event_id"])
    test_events = set(df.loc[df["split"] == "test", "event_id"])

    tv_overlap = train_events & val_events
    tt_overlap = train_events & test_events
    vt_overlap = val_events & test_events

    assert len(tv_overlap) == 0, f"Leakage between train and val: {tv_overlap}"
    assert len(tt_overlap) == 0, f"Leakage between train and test: {tt_overlap}"
    assert len(vt_overlap) == 0, f"Leakage between val and test: {vt_overlap}"

    # Verify cross-sensor events map to exactly one split
    splits_per_event = df.groupby("event_id")["split"].nunique()
    leaking_events = splits_per_event[splits_per_event > 1]
    assert len(leaking_events) == 0, f"Cross-sensor event leakage: {leaking_events.to_dict()}"

    # Verify no duplicate image_ids and no missing split values
    assert df["image_id"].is_unique, "Duplicate image_id found in splits.csv"
    assert df["split"].isin(["train", "val", "test"]).all(), "Invalid split label detected"

    return {
        "train_val_overlap": len(tv_overlap),
        "train_test_overlap": len(tt_overlap),
        "val_test_overlap": len(vt_overlap),
        "max_splits_per_event": int(splits_per_event.max()),
        "total_rows": len(df),
        "unique_events": int(df["event_id"].nunique()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Create event-based STURM-Flood dataset splits.")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("/Users/pravin/Desktop/opencode-26/sturm_flood_sample/Dataset"),
        help="Path to STURM-Flood Dataset directory containing metadata CSVs and GeoTIFFs.",
    )
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=Path(__file__).resolve().parent / "splits.csv",
        help="Output path for splits.csv.",
    )
    args = parser.parse_args()

    df = load_metadata(args.dataset_dir)

    # Identify which events have local GeoTIFF masks on disk so every split gets empirical water stats
    local_mask_events = {
        row.event_id
        for row in df.itertuples(index=False)
        if (args.dataset_dir / row.mask_path).exists()
    }

    assignment = assign_events_balanced(df, seed=SEED, local_mask_events=local_mask_events)
    df["split"] = df["event_id"].map(assignment)

    # Verify anti-leakage invariants
    checks = verify_splits(df)

    # Write reproducible splits.csv
    out_cols = [
        "image_id",
        "sensor",
        "event_id",
        "aoi_code",
        "country",
        "event_type",
        "image_path",
        "mask_path",
        "split",
    ]
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    df[out_cols].to_csv(args.out_csv, index=False, quoting=csv.QUOTE_MINIMAL)

    # Compute pixel-level water percentages excluding NoData (99)
    _, water_summary = compute_mask_water_stats(args.dataset_dir, df)

    total_tiles = len(df)
    print("=== EVENT-BASED DATASET SPLIT SUMMARY (STURM-FLOOD, SEED=42) ===")
    header = (
        f"{'Split':<6} | {'Events':>6} | {'Total Tiles':>11} | {'Ratio':>6} | "
        f"{'S1 Tiles':>8} | {'S2 Tiles':>8} | {'Masks':>5} | "
        f"{'Flooded %':>9} | {'Water % (1-3)':>13} | {'NoData(99) %':>12}"
    )
    print(header)
    print("-" * len(header))
    for sp in ("train", "val", "test"):
        sub = df[df["split"] == sp]
        ws = water_summary[sp]
        print(
            f"{sp:<6} | {sub['event_id'].nunique():>6d} | {len(sub):>11,d} | "
            f"{100.0 * len(sub) / total_tiles:>5.2f}% | "
            f"{int((sub['sensor'] == 'Sentinel1').sum()):>8,d} | "
            f"{int((sub['sensor'] == 'Sentinel2').sum()):>8,d} | "
            f"{ws['masks_evaluated']:>5d} | "
            f"{ws['flooded_pct']:>8.2f}% | "
            f"{ws['water_pct']:>12.2f}% | "
            f"{ws['nodata_pct']:>11.2f}%"
        )

    print("\n=== LEAKAGE & INTEGRITY VERIFICATION ===")
    print(f"train ∩ val  events : {checks['train_val_overlap']}")
    print(f"train ∩ test events : {checks['train_test_overlap']}")
    print(f"val   ∩ test events : {checks['val_test_overlap']}")
    print(f"Max splits per event: {checks['max_splits_per_event']} (cross-sensor events kept atomic)")
    print(f"Total paired rows   : {checks['total_rows']:,d} across {checks['unique_events']} unique EMS events")
    print(f"Saved splits CSV    : {args.out_csv}")
    print("STATUS: ALL 5 INTEGRITY CHECKS PASSED")


if __name__ == "__main__":
    main()
