## About

Tiny synthetic colour DICOMs (64×48, about 130 KB in all) for regression-testing dcm2niix's colour paths. Unlike most dcm_qa suites, the expected pixels are known: every case is built from one deterministic RGB pattern (`gen_rgb.py` `expected()`). `verify.py` therefore checks dcm2niix's output against the truth, not only against an earlier run.
- Red ramps with x and green with y.
- Blue is a checkerboard.
- The top rows hold red, green, blue, white and black swatches, so a channel swap or a planar mix-up is unmistakable.

| Case | Encoding | Expected |
|---|---|---|
| `rgb_interleaved`, `rgb_planar`, `rgb_implicit` | uncompressed RGB, PlanarConfiguration 0/1, explicit/implicit VR | exact |
| `ybr_full` | uncompressed YBR_FULL | within 1 (rounding) |
| `native_ybr422` | uncompressed YBR_FULL_422 (pixel pairs stored Y0 Y1 Cb Cr) | equal to pydicom's decode (within 1) |
| `ybr422_as444` | full 4:4:4 YBR labelled YBR_FULL_422, as decompressors often leave it | within 1, as `ybr_full` |
| `rgb_multiframe` | 3 frames | exact, 3 slices |
| `palette` | PALETTE COLOR, 8-bit indices | the indices: dcm2niix does not apply the palette |
| `jpeg_lossless_sv1` | DCMTK `dcmcjpeg +e1` | exact |
| `jpeg_baseline_ybr422` | DCMTK `dcmcjpeg +eb` (YBR_FULL_422) | lossy: as close to the truth as DCMTK's `dcmdjpeg` (mean error within 0.5 of it); the two decoders upsample chroma differently, so their pixels differ |
| `jpegls_lossless` | DCMTK `dcmcjpls +el` | exact |
| `rle` | DCMTK `dcmcrle` | exact |
| `ybr_rle` | DCMTK `dcmcrle` of `ybr_full` (RLE keeps YBR_FULL) | within 1, as `ybr_full` |
| `private_sq` | `jpeg_baseline_ybr422` plus pixel modules nested in private SQs: a GE ultrasound preview (6003,1010, undefined length, after an item ending in an undefined-length SQ) before the pixels, encapsulated PixelMed-style pyramid levels (7fdf,1001), and a GE movie SQ (7fe1,1001) after them | equal to `jpeg_baseline_ybr422`'s output; the nested Rows/Columns/PixelData are ignored |
| `j2k_rct`, `j2k_rgb_nomct` | OpenJPEG lossless with RCT, and without MCT (RGB) | exact |
| `j2k_ict` | OpenJPEG lossy 9/7 with ICT | equal to `opj_decompress` (within 1) |

There is no 16-bit RGB case: dcm2niix refuses one ("Unsupported DICOM bit-depth 16 with 3 samples per pixel") and exits non-zero, which would stop `batch.sh`. DICOM-WSI tile colour is tested in `wsi_frames`, and ICC profiles (`iccLut`) in `@niivue/dcm2niix`'s `npm test`: dcm2niix's NIfTI output is never colour-managed.

`In/` was written by `gen_rgb.py` (pydicom 3.0, numpy, DCMTK 3.7.0, OpenJPEG 2.5.4). UIDs are derived from the case names, so rerunning it rewrites the same files, given the same encoder versions.

## Running

Run `batch.sh` with dcm2niix built with OpenJPEG and JPEG-LS (the CMake build); plain `make` lacks OpenJPEG.
1. It converts `In/` to `Out/` and diffs against `Ref/`.
2. It then runs `verify.py`, which needs Python with nibabel and pydicom, plus `dcmdjpeg` and `opj_decompress` on the PATH.
