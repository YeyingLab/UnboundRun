# Publishing this source release

The source archive is a clean checkout without the research Git history. It contains no paper benchmarks, comparison/ablation runners, model weights, training caches or production secrets. Small input examples are intentionally included.

After the paper can be made public:

1. Create the intended GitHub repository and upload this directory's contents, or initialize Git here and push using your own account.
2. Make the selected model repository accessible to readers, or update `--repo-id`/documentation to your intended model host. The source's download client supports authenticated access while models remain private.
3. Add the public paper URL and author citation metadata to the README/CITATION.cff.
4. Publish the full training data separately when its chosen release is ready. Do not describe the bundled example or a compatible legacy data repository as the complete Freerun-Pairs collection.

For Git command-line upload, run in this directory:

```bash
git init
git add .
git commit -m "Initial Freerun source release"
# Add your own GitHub remote, then push the branch you selected.
```

`RELEASE_VALIDATION.json` states what was checked during packaging and which GPU/Unreal checks remain hardware-dependent. `FILE_MANIFEST.json` and `SHA256SUMS` identify the packaged files. Local outputs and model downloads remain ignored by Git.

After editing the source and updating its validation record, recreate the audited archive with `python tools/build_release.py`. The builder rejects credential patterns, private machine paths and files larger than 25 MiB, and excludes local output/model directories. Upload the extracted source contents to GitHub; keep model weights and full datasets on their separate hosts.
