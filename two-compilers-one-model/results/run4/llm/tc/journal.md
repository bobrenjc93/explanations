# journal: side tc, task llm
- 2026-11-29T02:07:16Z start: read RULES/TASK/README/prior; deadline 1795928782
- 2026-11-29T02:10:17Z CPU trace (work/cpu_trace.py): Dynamo captures the whole step as ONE graph, 0 graph breaks, 1 frame, 2312 calls, 396 placeholders, 9362 lines of guards. So ideas 1/2 reduce to a cheap way in (guards, CUDA graphs) and kernels.
- 2026-11-29T02:12:25Z quick: mode=reduce-overhead (CUDA graphs; cache tensors are static addresses via transformers' mark_static_address) + output cloned: 2983 tokens/s (start 510). kept -> official.
- 2026-11-29T02:18:38Z OFFICIAL 3156 tokens/s (runs 3161/3156/3149), all probes true: CUDA graphs (reduce-overhead) + cloned output. kept.
- 2026-11-29T02:18:38Z profile (work/dev_default.log, dev_ro.log): CUDA-graph step ~2.35-2.7 ms = GPU kernels 1.81 ms (mm/cuBLAS 1.11 ms: 197 calls ~4.8 us each whatever the size; cudnn SDPA 0.16; repeat_kv copies + mask 0.3; norms/rope/index_copy/silu triton 0.24) + host before launch ~0.55 ms (Dynamo guard lookup 0.36, wrappers 0.2). Without per-call sync 4400 tokens/s (GPU-bound 1.82 ms).
