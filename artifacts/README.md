# Artifact status

[manifest.json](manifest.json) records the target manuscript identity and printed Table 5 reference values. The SHA-256 was computed from the supplied PDF. This is a reference manifest, not a complete checksum inventory or proof of reproduction.

The current Git tree contains older manuscript exports, archived Marrakesh summary/attack records and raw Fez/Kingston Stage 1 measurements. The six raw Marrakesh Stage 1 CSVs (120 clean observations) were recovered from the original private Drive archive, with file sizes and clean cohort counts checked before copying. Raw Stage 1 measurements for all 280 clean observations are now tracked. Frozen model checkpoints and full v46 reproduction outputs are not directly tracked. They may exist in separate archives. Locate and verify them before release; do not substitute retrained models.

Use `python scripts/reproduce.py --target artifact-check --archive-root PATH` to check the six hardware model files and 14 Stage 1 input files. See [reproducibility](../docs/REPRODUCIBILITY.md) for the larger archive requirements.

The authors' private [QTCERT_RESULTS archive](https://drive.google.com/drive/folders/16EhBlpgV6kqbMhyDbSRxtz0NYL5dmc4v) includes original checkpoint and hardware directories. Replace private Drive links with the immutable approved release archive before public release.
