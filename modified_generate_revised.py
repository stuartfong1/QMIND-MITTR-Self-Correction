from __future__ import annotations
import torch
from transformers import LogitsProcessorList, TemperatureLogitsWarper, TopPLogitsWarper
# Logists Processor List ==> holds multiple processors that modify the model's output scores before token selection
# TemperatureLogitsWarper ==> adjusts randomness of token selection using temperature
# TopPLogist: Implements nucleus sampling, restricting selection to the smallest set of tokens whose cumulative probability reaches top_p.

# Note that logits are raw, unnormalized scores a language model produces for every possible next token. and convert them into probabilities, to determine which token the model generates

 
@torch.no_grad()  # tells PyTorch not to computer gradients (only used for training)
def generate_with_forced_wait(
    model,
    tokenizer,
    input_ids: torch.Tensor, # contains numerical token IDs representing input text
    attention_mask: torch.Tensor | None=None,    # can be torch tensor or None     
    max_new_tokens: int = 2048,
    do_sample: bool = True, # Samples from a probability distribution of possible next tokens. whereas false (selected highest-probability token)
    temperature: float = 0.6,
    top_p: float = 0.95, #threshold for nucleus sampling.
    entropy_threshold: float = 2.0,  # equivalent to 7.4 equally likely tokens - threshold too high or low? idk 
    injected_text: str = "Wait,",
    max_injections: int | None = None, # controls max number of function can inject an integer or 
    end_of_thinking_text: str = "</think>", # text after </think> often represents the final answer in models like DeepSeek-R1
) -> tuple[torch.Tensor, int]:
    """Generate function that appends `injected_text` whenever the model starts a new paragraph.

    This mirrors the call signature of `model.generate(**model_inputs, ...)`
    so that it can be used as a drop-in replacement, e.g.
    `generate_with_forced_wait(model, tokenizer, **model_inputs, max_new_tokens=2048)`.

    Parameters
    ----------
    model : transformers.PreTrainedModel
        The causal language model (e.g. DeepSeek-R1-Distill-Llama-3-8B).
    tokenizer : transformers.PreTrainedTokenizer
        The tokenizer paired with `model`. Needed to detect "\n\n" tokens
        and to encode `injected_text`.
    input_ids : torch.LongTensor of shape (1, prompt_length)
        Tokenized prompt. Only a batch size of 1 is supported, since each
        sequence would otherwise receive injections at different positions.
    attention_mask : torch.LongTensor of shape (1, prompt_length), optional
        Attention mask for the prompt. Defaults to all ones.
    max_new_tokens : int, default=2048
        Maximum number of new tokens, counting both sampled and injected tokens.
    do_sample : bool, default=True
        If True, sample with temperature and nucleus (top-p) sampling.
        If False, use greedy decoding.
    temperature : float, default=0.6
        Softmax temperature used when `do_sample=True`.
    top_p : float, default=0.95
        Nucleus sampling threshold used when `do_sample=True`.
    injected_text : str, default="Wait,"
        Text whose tokens are appended after every "\n\n".
    max_injections : int, optional
        Maximum number of times `injected_text` is appended. If None, there
        is no limit (other than `max_new_tokens`).
    end_of_thinking_text : str, default="</think>"
        Once the model emits a token containing this text, no further
        injections are made, so that the final answer is left untouched.
        For R1-distill models "</think>" is a single added token.

    Returns
    -------
    output_ids : torch.LongTensor of shape (1, prompt_length + num_new_tokens)
        The prompt followed by all generated and injected tokens, matching
        the output format of `model.generate`.

    """
    assert input_ids.shape[0] == 1, "Only batch size 1 is supported."  # batch size: number of prompts being processed simultanously
    device = input_ids.device # identified where input tensor is stored (ie. GPU)
 
    if attention_mask is None:
        attention_mask = torch.ones_like(input_ids)

    # Tokens for the injected text. No BOS token, and no leading space, since
    # it directly follows a "\n\n" (the start of a new paragraph).
    injected_token_ids = tokenizer.encode(injected_text, add_special_tokens=False) # we only want inject tokens representing wait, no special ones
    injected_token_tensor = torch.tensor([injected_token_ids], device=device) 

    # The generation config may store a single EOS id or a list of them.
    end_of_sequence_ids = model.generation_config.eos_token_id
    if isinstance(end_of_sequence_ids, int):
        end_of_sequence_ids = [end_of_sequence_ids]
    end_of_sequence_ids = set(end_of_sequence_ids)

    # Reuse the exact same temperature / top-p logic that `model.generate` uses.
    sampling_logits_warpers = LogitsProcessorList([
        TemperatureLogitsWarper(temperature),
        TopPLogitsWarper(top_p),
    ])

    # `output_ids` accumulates the full sequence (prompt + new tokens).
    # `next_model_input_ids` holds only the tokens not yet seen by the model;
    # earlier tokens are represented by the KV cache.
    output_ids = input_ids
    next_model_input_ids = input_ids
    past_key_values = None
    num_new_tokens = 0

    # How many injections have been made so far
    num_injections = 0
    # Whether the model outputted </think> yet
    has_finished_thinking = False

    high_uncertainty = False

    while num_new_tokens < max_new_tokens:
        # Predict the next token
        model_outputs = model(
            input_ids=next_model_input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=True,
        )
        past_key_values = model_outputs.past_key_values

        # Logits for the next token come from the final position only.
        next_token_logits = model_outputs.logits[:, -1, :].float()
        next_token_probs = torch.softmax(next_token_logits, dim=-1) #converts logits into probilities (softmax) dim = -1 is the dimension to apply softmax across (-1 is the last dimension of tensor)

        entropy = -torch.sum(next_token_probs * torch.log(next_token_probs + 1e-12), dim=-1) #entropy measures uncertainty in the model's predictions. high entropy means more uncertainty, low entropy means more certainty

        # must be greater than the threshold of high uncertainty to insert wait
        if entropy.item() > entropy_threshold:
            high_uncertainty = True


        # Choose the next token, either by sampling or greedily.
        if do_sample:
            next_token_scores = sampling_logits_warpers(output_ids, next_token_logits)
            next_token_probabilities = torch.softmax(next_token_scores, dim=-1)
            next_token_id = torch.multinomial(next_token_probabilities, num_samples=1)
        else:
            next_token_id = torch.argmax(next_token_logits, dim=-1, keepdim=True)

        # Append the chosen token to the running sequence.
        output_ids = torch.cat([output_ids, next_token_id], dim=-1)
        attention_mask = torch.cat([attention_mask, torch.ones_like(next_token_id)], dim=-1)
        next_model_input_ids = next_token_id
        num_new_tokens += 1

        # Stop as soon as the model emits an end-of-sequence token.
        if next_token_id.item() in end_of_sequence_ids:
            break

        # The Llama-3 tokenizer has merged tokens such as ".\n\n" or "\n\n\n",
        # so we check whether the decoded token *ends* with "\n\n" rather than
        # comparing against a single "\n\n" token id.
        next_token_text = tokenizer.decode(next_token_id[0])

        # Stop injecting permanently once the reasoning trace has ended.
        if end_of_thinking_text in next_token_text:
            has_finished_thinking = True

        # Only inject inside the reasoning trace, and only while under the cap.
        is_under_injection_cap = max_injections is None or num_injections < max_injections
        if next_token_text.endswith("\n\n") and not has_finished_thinking and is_under_injection_cap and high_uncertainty:
            high_uncertainty = False
            # Truncate the injection if it would exceed `max_new_tokens`.
            num_tokens_remaining = max_new_tokens - num_new_tokens
            tokens_to_inject = injected_token_tensor[:, :num_tokens_remaining]

            # The injected tokens are fed to the model together with the
            # sampled token in the next forward pass (a single multi-token chunk).
            output_ids = torch.cat([output_ids, tokens_to_inject], dim=-1)
            attention_mask = torch.cat([attention_mask, torch.ones_like(tokens_to_inject)], dim=-1)
            next_model_input_ids = torch.cat([next_model_input_ids, tokens_to_inject], dim=-1)
            num_new_tokens += tokens_to_inject.shape[-1]
            num_injections += 1

    return output_ids, num_injections
