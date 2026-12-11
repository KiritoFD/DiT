# Geometry memmap cache

`build_memmap.py` converts a CSV of image and standard-image pairs into the
Sprint 1 cache. The process first publishes `metadata.json` and a read-only
`manifest.parquet`, then writes cache rows through multiple CPU workers.
`completed_bitmap.npy` tracks both valid and rejected rows, while
`valid_bitmap.npy` contains only completed usable rows. Each configured batch
flushes raw maps and atomically replaces both bitmaps and `attrs.parquet`.
Rerunning with the identical CSV resumes unfinished row IDs; the source CSV
SHA and mmap byte lengths are checked before resuming. `status.json` reports
row counts and completion.

The cache contains two raw `int8` memmaps, `mmap_path` for
the sample geometry and `std_mmap_path` for standard geometry, each with shape
`[N, 5, 128, 128]`; one float32 `attrs.f32.npy` memmap with shape `[N, 24]`,
and a boolean `valid_bitmap.npy`.  Channels are `I, S, U_tilde, V_tilde, D`.
The quantization contract is `x = (q - zero_point) * scale`, with zero point
zero and scale `1/127` for every channel.

Rows are retained in their input order. Invalid images are represented by a
zero field and `valid_bitmap[row_id] == false`; the attrs Parquet records
their reject reason. Missing images and required columns raise immediately.
The manifest requires source provenance via `source_group` or `source` and
canonical `original_works`; it never falls back to writer identity. A stable
group-level 90/10 split is fixed in the manifest. Corner-based polarity
normalization aligns input glyphs to white background and black ink. Absolute
width/height ratios are not used to reject characters; GT/STD aspect ratios
outside a 4x relative range receive a suspicious flag only.

Example:

```powershell
python -m tools.geometry_memmap.build_memmap --csv rows.csv --root . --out assets/geometry_memmap --workers 12 --batch-size 256
python -m tools.geometry_memmap.smoke
```
