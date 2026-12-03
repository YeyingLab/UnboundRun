# 3D visibility-guided memory

The training-free memory controller assembles historical raw KV entries for the streaming renderer. It uses the current engine view before generating RGB; no historical RGB matching or learned retrieval network is required.

## Processing order

1. Unproject previously committed last-frame supports using logged engine depth and cameras.
2. Project them into each of the current block's four views.
3. Test image bounds, positive depth, static categories, normal agreement and occlusion.
4. Union visibility across the four views and pool to the spatial token grid.
5. Preserve four recent latents, retrieve up to 15 older latents by visible-token share, and fill unused slots with recent unselected history.
6. Mask invisible tokens only in retrieved entries. The sink, recent/filling context and style reference remain available.
7. Use the same assembled history during both denoising passes and clean commit. Store the newly committed KV and geometry afterward.

The reference implementation retains the original thresholds: normal dot product >0.9; depth error ≤max(2 cm, 1.5% of projected depth); token coverage >25%; history relevance ≥5%. Keys are stored before RoPE and reassigned in-range temporal positions for active attention.

## Source map

- `unboundrun/geometry.py`: camera conventions and buffer validation.
- `unboundrun/memory.py`: session lifecycle, public policies and geometry handoff.
- `unboundrun/kv_cache.py`: fixed GPU KV slots with lossless CPU history paging.
- `parkour_demo/backend/visibility_memory.py`: reference geometry and retrieval.
- `fast_visibility.py`: fused visibility kernel.
- `fast_memory.py`: contiguous raw-KV bank and fused gather/store.
- `packed_memory.py`: cached historical RoPE; public runtime selects dense SDPA.
- `fast_pipeline.py`: separate DiT stream for the multi-GPU pipeline.

The browser server renders raw half-resolution geometry in an owned EGL process, carries it with the corresponding four-frame block, and sets it on the DiT worker immediately before sampling. Session cleanup detaches hooks and drops old graph pointers before another style/reference is initialized. Pipeline timing records carry a snapshot of that block's memory metrics through decoding and sending.

## Storage

The active attention context remains a sink plus at most 19 history latents. For `fast` and `cached`, `PARKOUR_MEMORY_GPU_SLOTS` reserves a fixed number of raw-KV GPU slots (default 32, minimum 20). Once full, the least recently used entry moves to CPU RAM; retrieval restores selected entries before assembling attention. All historical frame IDs, BF16 values, visibility masks and model passes are preserved. The device bank keeps the same allocation and pointers instead of doubling at 256/512 entries. CPU copies are retained when reloaded because committed KV is immutable.

A native latent contains about 0.144 GB of raw KV, so the default GPU bank reserves about 4.6 GB, in addition to weights, attention/graph buffers, geometry and VAE state. CPU archive size and visibility work still grow with session length; geometry storage also still grows on the GPU. This is not a bound on total process memory or a guarantee of arbitrary session length. CPU paging can reduce throughput when retrieval frequently misses the GPU cache. The readable `reference` policy still stores the full KV bank on the GPU.

Memory metrics include `reserved_bank_bytes` (fixed raw-KV GPU bank), `gpu_bank_latents`, `cpu_archive_latents` and `cpu_archive_bytes`. `bank_bytes` is the logical size of all committed KV, rather than current GPU use. Session cleanup releases both the device cache and the CPU archive.

Software tests cover camera projection, visibility selection, masking and session handling. Optional CUDA checks are kernel correctness tests, not paper comparison or ablation experiments.
