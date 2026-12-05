"""Write the image columns of an h5 as uncompressed .npy files. DatasetLeHWAM maps them (data.path_npy).

The h5 stores the frames blosc-compressed, so each read must decompress them, which can be much slower.
This copy decompresses the frames once. The cost is disk space: N x 3 x H x W bytes per column, about 10x the h5
size for Push-T (pusht125.h5: 21.8 GB, pixels.npy: 208.9 GB).

scripts/prepare_pusht.py calls this script (step 4).
"""

import argparse
import json
import os
import shutil
import h5py
import hdf5plugin  # noqa: F401  registers the blosc filter of the h5 frames
import numpy as np

ROWS_PER_READ = 1024  # rows read from the h5 at a time


class H5Frames:
    """Shape of an h5 image column, seen as uint8 (N, 3, H, W) frames. channels_last: the h5 stores (N, H, W, 3)."""

    def __init__(self, dataset_path: str, img_column: str):
        self.img_column = img_column
        with h5py.File(dataset_path, "r") as f:
            assert f[img_column].dtype == np.uint8, f"{img_column}: expected uint8 frames, got {f[img_column].dtype}"
            n, *frame = f[img_column].shape
        self.channels_last = frame[-1] == 3
        self.shape = (n, 3, *frame[:2]) if self.channels_last else (n, *frame)


def parse_args():
    argparser = argparse.ArgumentParser()
    argparser.add_argument("--dataset_path", required=True, help="the h5 dataset to decompress")
    argparser.add_argument("--decomp_dir", required=True,
                           help="output dir. The .npy files go in <decomp_dir>/<h5 stem>/ (e.g. decomp/pusht125/)")
    argparser.add_argument("--views", default="pixels", help="comma-separated h5 image columns to decompress")
    return argparser.parse_args()


def check_disk(frames: list[H5Frames], out_dir: str) -> None:
    """Stop before writing if the copies do not fit on the disk."""
    needed = sum(int(np.prod(f.shape)) for f in frames)
    free = shutil.disk_usage(out_dir).free
    print(f"[decompress] {', '.join(f'{f.img_column} {tuple(f.shape)}' for f in frames)} -> "
          f"{needed / 1e9:.1f} GB in {out_dir} ({free / 1e9:.1f} GB free)", flush=True)
    assert needed < free, f"not enough disk: need {needed / 1e9:.1f} GB, {free / 1e9:.1f} GB free"


def decompress_column(source: h5py.Dataset, frames: H5Frames, out_path: str) -> None:
    """Write one column as a channels-first .npy. Write to a .partial file, then rename it when complete."""
    partial = out_path + ".partial"
    out = np.lib.format.open_memmap(partial, mode="w+", dtype=np.uint8, shape=tuple(frames.shape))
    for i in range(0, frames.shape[0], ROWS_PER_READ):
        rows = source[i:i + ROWS_PER_READ]
        out[i:i + len(rows)] = rows.transpose(0, 3, 1, 2) if frames.channels_last else rows
        print(f"[decompress] {frames.img_column}: {i + len(rows)}/{frames.shape[0]}", end="\r", flush=True)
    out.flush()
    del out
    os.replace(partial, out_path)
    print(f"\n[decompress] wrote {out_path}", flush=True)


def write_meta(out_dir: str, dataset_path: str, frames: list[H5Frames]) -> None:
    """Write meta.json: the source h5 and the shape of each column. Keep the columns of earlier runs."""
    meta_path = os.path.join(out_dir, "meta.json")
    meta = json.load(open(meta_path)) if os.path.isfile(meta_path) else {"views": {}}
    meta["source"] = os.path.abspath(dataset_path)
    meta["views"].update({f.img_column: list(f.shape) for f in frames})
    json.dump(meta, open(meta_path, "w"), indent=1)


def main():
    args = parse_args()

    stem = os.path.splitext(os.path.basename(args.dataset_path))[0]
    out_dir = os.path.join(args.decomp_dir, stem)
    os.makedirs(out_dir, exist_ok=True)

    frames = [H5Frames(args.dataset_path, v) for v in args.views.split(",") if v]
    # remove the .partial files of interrupted runs
    for column_frames in frames:
        partial = os.path.join(out_dir, f"{column_frames.img_column}.npy.partial")
        if os.path.isfile(partial):
            os.remove(partial)

    check_disk(frames, out_dir)
    with h5py.File(args.dataset_path, "r") as f:
        for column_frames in frames:
            decompress_column(f[column_frames.img_column], column_frames,
                              os.path.join(out_dir, f"{column_frames.img_column}.npy"))

    write_meta(out_dir, args.dataset_path, frames)
    print("[decompress] done", flush=True)


if __name__ == "__main__":
    main()
