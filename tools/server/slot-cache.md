# Experimental inactive slot caching

These options are disabled by default. Set environment variables before starting the process. The default prompt cache and the explicit slot file API work independently of the disk tier.

## Split KV transfers

Set `GGML_META_KV_BATCH=1` to group compatible Q8_0 row ranges by device. This path requires contiguous tensors split along dimension zero, a single segment and a GPU backend with host allocation support. Each participating meta buffer lazily allocates 16 MiB of pinned staging space. Unsupported layouts use the existing transfer path.

With batching enabled, `GGML_META_KV_ASYNC=1` overlaps packing or unpacking host rows with transfers on the other half of the staging buffer for batches of at least 4 MiB. A transfer finishes before the server may reuse its slot. No worker accesses a live model or modifies KV cells.

## Cold entries on Linux

Set both `LLAMA_SLOT_CACHE_DIR` (absolute path of an existing writable directory on a filesystem supporting O_TMPFILE) and `LLAMA_SLOT_CACHE_MIB` (positive integer in MiB). Use a finite positive `--cache-ram` limit. Keep the directory on locally attached storage appropriate for sensitive conversation data. Snapshots contain unencrypted model state.

The server keeps token and adapter metadata in memory and uses the existing prefix selection policy. When a RAM entry would be evicted, a single asynchronous writer stores the target, draft and checkpoint bytes in an unnamed file. Each cold entry consumes one file descriptor. The cache keeps up to 256 files within the configured payload limit. A new snapshot larger than the RAM limit is still skipped. The limit excludes metadata, staging, the state allocator pool, one pending write, and the OS page cache.

A cache hit waits for any outstanding write of that entry and maps the file read-only. Checkpoint payloads are reconstructed in RAM. The file is released after consumption, eviction or cache destruction. There is no restart persistence. Filesystem failures can cause a cache miss. An additional eviction may wait for the preceding write, so measure latency under actual load.

Unset the variables and restart the experimental process to disable the extensions. No slot files need manual removal.
