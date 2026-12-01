# Source release

The source archive includes the renderer, browser demo, training and data preparation code, and a small input example. See the [README](../README.md) for weight and dataset downloads.

From the repository root, build and verify the archive.

```bash
python tools/build_release.py
shasum -a 256 -c release/SHA256SUMS
```

Use `python tools/build_release.py --manifest-only` to refresh the [file manifest](../release/file-manifest.json) and [checksums](../release/SHA256SUMS) after editing the source. The builder checks packaged files for credential patterns and private machine paths. The [validation record](../release/validation.json) lists the checks from the earlier packaging and deployment work.
