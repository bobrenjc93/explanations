"""The stock program of task `seq2seq`: greedy generation with early exit on an encoder-decoder model, as it is
usually written (TASK.md)."""
import torch


class Greedy:
    """Greedy(model, stop_ids, max_new_tokens, pad_id)(input_ids, attention_mask) -> (new tokens [batch,
    max_new_tokens], lengths [batch])."""

    def __init__(self, model, stop_ids, max_new_tokens, pad_id):
        self.model, self.stop_ids, self.max_new_tokens, self.pad_id = model, stop_ids, max_new_tokens, pad_id

    def __call__(self, input_ids, attention_mask):
        model, batch, device = self.model, input_ids.shape[0], input_ids.device
        tokens = torch.full((batch, self.max_new_tokens), self.pad_id, dtype=torch.long, device=device)
        lengths = torch.zeros(batch, dtype=torch.long, device=device)
        running = torch.ones(batch, dtype=torch.bool, device=device)  # the rows that have not produced a stop token
        encoded = model.get_encoder()(input_ids=input_ids, attention_mask=attention_mask)  # the encoder, once
        token = torch.full((batch, 1), model.config.decoder_start_token_id, dtype=torch.long, device=device)
        past = None
        for t in range(self.max_new_tokens):
            out = model(
                encoder_outputs=encoded,
                attention_mask=attention_mask,
                decoder_input_ids=token,
                past_key_values=past,
                use_cache=True,
            )
            past = out.past_key_values
            token = out.logits[:, -1].argmax(-1)
            token = torch.where(running, token, self.pad_id)  # a row that has ended gets the padding
            tokens[:, t] = token
            lengths += running
            running = running & ~torch.isin(token, self.stop_ids)
            if not running.any():  # every row has ended
                break
            token = token[:, None]
        return tokens, lengths
