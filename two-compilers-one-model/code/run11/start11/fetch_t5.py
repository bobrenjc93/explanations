# fetch_t5.py: the public model the new task `seq2seq` reads, fetched as the tenth climb's models were
# (/home/dev/local/suite/dl/fetch.py: huggingface_hub.snapshot_download, no token), into the experiment's own
# directory /home/dev/local/hill11/dl/t5-small. WHY A FETCH: the brief names t5-small "if its tokenizer and weights
# load offline (~/.cache/huggingface/hub)", else facebook/bart-base; on 5 December that cache holds config.json and
# nothing else for BOTH (ls of the two snapshots), and no other encoder-decoder's weights are on this machine.
# Only what the task loads: the configuration, the safetensors weights (no pickle), the tokenizer's files.
import os, sys
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["HF_HOME"] = "/home/dev/local/hill11/dl/.hf_home"  # nothing is written under ~/.cache
from huggingface_hub import snapshot_download
root = "/home/dev/local/hill11/dl"
snapshot_download("google-t5/t5-small", local_dir=f"{root}/t5-small", token=False,
                  allow_patterns=["config.json", "generation_config.json", "model.safetensors", "spiece.model", "tokenizer.json", "tokenizer_config.json"])
print("DONE")
