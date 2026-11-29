# journal: side vm, task llm
- 02:06:53Z start. config -> vm.FAST (stock fast list); official measurement started.
- 02:10:19Z OFFICIAL 1070 tokens/s (runs 1057/1070/1079), vm.FAST as is; all probes true. kept.
- 02:11:40Z reusable/plain_lm.py: causal_lm_logits (plain forward: same submodules, no dataclasses/decorators/context managers). CPU explore with DEFAULT_PASSES: the whole step is ONE region (2760 ops, 395 consts). Trying on GPU with vm.FAST.
- 02:13:54Z quick: 3211 tokens/s, results right (plain forward + vm.FAST, one region). Official started.
