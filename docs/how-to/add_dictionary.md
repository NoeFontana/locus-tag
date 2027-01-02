# Add a custom dictionary

Tag families are compiled into the wheel at build time—there is no runtime `register_family()` call. If you only need one of the shipped families in `locus.TagFamily`, pass it directly to `Detector`. Otherwise, add a dictionary JSON file, wire the variant into five places, and rebuild.

## 1. Pick your path

| Goal | Steps |
| :--- | :--- |
| Use a shipped family (e.g. `ArUco6x6_250`) | Pass `locus.TagFamily.*` directly. Done. |
| Add an OpenCV preset not shipped yet (e.g. `DICT_5X5_50`) | Run `extract_opencv.py`, then follow steps 2–4. |
| Add a custom code table | Author the JSON IR by hand, then follow steps 2–4. |

## 2. Create the dictionary JSON

Shipped dictionaries live in `crates/locus-core/data/dictionaries/*.json`:

```json
{
  "payload_length": 16,
  "minimum_hamming_distance": 4,
  "dictionary_size": 50,
  "canonical_sampling_points": [
    [-0.5, -0.5], [-0.1667, -0.5], [0.1667, -0.5], [0.5, -0.5],
    [-0.5, -0.1667], [-0.1667, -0.1667]
  ],
  "base_codes": ["0xAB12C0...", "0x4D8E70..."]
}
```

| Field | Meaning |
| :--- | :--- |
| `payload_length` | Number of payload bits (`16` for 4×4, `36` for 6×6, `49` for 7×7). |
| `minimum_hamming_distance` | Minimum Hamming distance between any two codes. |
| `dictionary_size` | Number of codes (`len(base_codes)`). |
| `canonical_sampling_points` | Row-major bit-cell centers in `[-1, 1]` including the 1-cell border. Length must equal `payload_length`. |
| `base_codes` | Hex bit-strings at rotation 0. `build.rs` generates the other three rotations. |

### From OpenCV

```bash
uv run examples/dictionary_generation/extract_opencv.py --dict DICT_5X5_50
```

This writes `crates/locus-core/data/dictionaries/dict_5x5_50.json`. See the script's [README](https://github.com/NoeFontana/locus-tag/blob/main/examples/dictionary_generation/README.md) for supported presets.

### By hand

Copy an existing file such as `dict_4x4_50.json` and check three details:

- **Bit order:** bit `i` corresponds to `canonical_sampling_points[i]` (row-major, left-to-right, top-to-bottom).
- **Sampling space:** coordinates span `[-1, 1]` including the border. For a `D × D` data grid, cell centers are `((x + 1.5) * 2 / (D + 2) - 1, (y + 1.5) * 2 / (D + 2) - 1)` for `x, y ∈ [0, D)`.
- **Consistency:** keep `dictionary_size == len(base_codes)` and `payload_length == len(canonical_sampling_points)`.

## 3. Register the variant

Update these five files in lockstep.

### 3.1 `crates/locus-core/build.rs`

Add `(enum_variant, json_stem, grid_dim)` to `FAMILY_MAPPING`:

```rust
const FAMILY_MAPPING: &[(&str, &str, usize)] = &[
    ("AprilTag16h5",  "dict_apriltag_16h5", 4),
    ("AprilTag36h11", "dict_apriltag_36h11", 6),
    ("ArUco4x4_50",   "dict_4x4_50",  4),
    ("ArUco4x4_100",  "dict_4x4_100", 4),
    ("ArUco6x6_250",  "dict_6x6_250", 6),
    ("ArUcoMip36h12", "dict_aruco_mip_36h12", 6),
    ("ArUco5x5_50",   "dict_5x5_50",  5),  // new
];
```

### 3.2 `crates/locus-core/src/config.rs`

Add the variant to `pub enum TagFamily` and `TagFamily::all()`:

```rust
pub enum TagFamily {
    AprilTag16h5,
    AprilTag36h11,
    ArUco4x4_50,
    ArUco4x4_100,
    ArUco6x6_250,
    ArUcoMip36h12,
    ArUco5x5_50,  // new
}
```

### 3.3 `crates/locus-core/src/dictionaries.rs`

Wire the generated static in `get_dictionary`:

```rust
pub fn get_dictionary(family: crate::config::TagFamily) -> &'static TagDictionary {
    match family {
        crate::config::TagFamily::AprilTag16h5 => &DICT_APRILTAG16H5,
        crate::config::TagFamily::AprilTag36h11 => &DICT_APRILTAG36H11,
        crate::config::TagFamily::ArUco4x4_50 => &DICT_ARUCO4X4_50,
        crate::config::TagFamily::ArUco4x4_100 => &DICT_ARUCO4X4_100,
        crate::config::TagFamily::ArUco6x6_250 => &DICT_ARUCO6X6_250,
        crate::config::TagFamily::ArUcoMip36h12 => &DICT_ARUCOMIP36H12,
        crate::config::TagFamily::ArUco5x5_50 => &DICT_ARUCO5X5_50,  // new
    }
}
```

### 3.4 `crates/locus-py/src/lib.rs`

Add the variant in three places:

1. `#[pyclass] enum TagFamily`
2. `From<TagFamily> for locus_core::TagFamily`
3. `tag_family_from_i32`

Missing any of these compiles, then panics at the FFI boundary with `Invalid TagFamily value`.

### 3.5 Regenerate `crates/locus-py/locus/locus.pyi`

Do not edit the stub by hand. Regenerate and commit it so `stub_gen --check` passes:

```bash
cargo run --bin stub_gen --no-default-features --features profiles,stub-gen
```

## 4. Rebuild and verify

```bash
uv run maturin develop --release --manifest-path crates/locus-py/Cargo.toml

uv run python -c "
import locus
det = locus.Detector(families=[locus.TagFamily.ArUco5x5_50])
print(locus.TagFamily.ArUco5x5_50, 'OK')
"
```

If `build.rs` fails with `failed to read JSON`, check that the stem in `FAMILY_MAPPING` matches the filename on disk and that the array lengths match `dictionary_size` / `payload_length`.

## 5. Custom decoding logic (`TagDecoder`)

If your family cannot be represented as a bitwise lookup table (for example, non-square grids or custom error correction), implement [`TagDecoder`](https://github.com/NoeFontana/locus-tag/blob/main/crates/locus-core/src/decoder.rs) in `locus-core` and wire it through the same five files above.
