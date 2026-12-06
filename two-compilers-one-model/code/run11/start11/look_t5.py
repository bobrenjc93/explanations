# look_t5.py: does t5-small load offline in the build's Python, and what does greedy generation give? CPU, a few sentences.
import os, sys, time
import torch
from transformers import AutoTokenizer, T5ForConditionalGeneration
P = "/home/dev/local/hill11/dl/t5-small"
tok = AutoTokenizer.from_pretrained(P)
model = T5ForConditionalGeneration.from_pretrained(P, torch_dtype=torch.float32).eval()
print(type(tok).__name__, type(model).__name__, sum(p.numel() for p in model.parameters()), model.config.decoder_start_token_id, model.config.eos_token_id, model.config.pad_token_id)
texts = ["translate English to German: The house is wonderful.", "translate English to German: The game was released in Japan in 2011 and it sold well in its first week.",
         "summarize: The Tower Building of the Little Rock Arsenal, also known as U.S. Arsenal Building, is a building located in MacArthur Park in downtown Little Rock, Arkansas. Built in 1840, it was part of Little Rock's first military installation."]
enc = tok(texts, return_tensors="pt", padding=True)
print(enc["input_ids"].shape, enc["attention_mask"].sum(-1).tolist())
with torch.no_grad():
    t0 = time.time()
    out = model.generate(**enc, max_new_tokens=48, do_sample=False, num_beams=1)
    print(out.shape, round(time.time() - t0, 2), "s")
for row in out:
    print(repr(tok.decode(row, skip_special_tokens=False))[:200])
