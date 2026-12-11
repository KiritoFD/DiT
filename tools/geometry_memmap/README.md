# Geometry memmap cache

`build_memmap.py` converts a CSV of image and standard-image pairs into the
Sprint 1 cache.  The cache contains two raw `int8` memmaps, `mmap_path` for
the sample geometry and `std_mmap_path` for standard geometry, each with shape
`[N, 5, 128, 128]`; one float32 `attrs.f32.npy` memmap with shape `[N, 24]`,
and a boolean `valid_bitmap.npy`.  Channels are `I, S, U_tilde, V_tilde, D`.
The quantization contract is `x = (q - zero_point) * scale`, with zero point
zero and scale `1/127` for every channel.

Rows are retained in their input order.  Invalid images are represented by a
zero field and `valid_bitmap[row_id] == false`; the Parquet manifest records
the exact reject reason.  Missing images, required columns, or standard image
paths raise immediately.  The builder never substitutes a standard glyph.

Example:

```powershell
python -m tools.geometry_memmap.build_memmap --csv rows.csv --root . --out assets/geometry_memmap
python -m tools.geometry_memmap.smoke
```
