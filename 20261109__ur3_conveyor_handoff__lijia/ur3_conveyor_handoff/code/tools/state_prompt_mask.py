"""Identify the pi0.5 numeric state-token span without altering action references."""
import numpy as np


def calibrate_layout(tokenizer, prompt, state_dim=14):
    sequences = []
    # Include the negative overflow code and every possible0..255 code. A
    # tokenizer can merge leading whitespace with a minus sign, so two
    # positive-only calibration strings are insufficient.
    for value in [-2., *np.linspace(-1, 1, 257)]:
        tokens, valid = tokenizer.tokenize(prompt, np.full(state_dim, value, np.float32))
        sequences.append(tokens[valid].tolist())
    a = sequences[0]
    prefix = min(len(v) for v in sequences)
    suffix = prefix
    for b in sequences[1:]:
        p = 0
        while p < min(prefix, len(b)) and a[p] == b[p]:
            p += 1
        prefix = p
        s = 0
        while s < min(suffix, len(b)) and a[-s - 1] == b[-s - 1]:
            s += 1
        suffix = s
    if prefix == 0 or suffix == 0:
        raise ValueError('Could not identify the pi0.5 Task/State/Action delimiters')
    return dict(prompt=prompt, state_dim=state_dim, prefix_token_ids=a[:prefix],
                suffix_token_ids=a[-suffix:], prefix_length=prefix, suffix_length=suffix,
                scope='Only numeric state tokens are masked; task text, Action delimiter, actual state and action labels are preserved.')


def numeric_state_mask(tokens, valid, layout):
    tokens = np.asarray(tokens)
    valid = np.asarray(valid, bool)
    if tokens.ndim != 1 or valid.shape != tokens.shape:
        raise ValueError('Expected one tokenized observation')
    count = int(valid.sum())
    if not valid[:count].all() or valid[count:].any():
        raise ValueError('Expected a contiguous native token padding mask')
    p, s = layout['prefix_length'], layout['suffix_length']
    if count <= p + s or tokens[:p].tolist() != layout['prefix_token_ids'] or tokens[count - s:count].tolist() != layout['suffix_token_ids']:
        raise ValueError('Prompt differs from the audited pi0.5 state layout or was truncated')
    mask = np.zeros_like(valid)
    mask[p:count - s] = True
    return mask


def learned_action_change(predicted, reference, state, reference_state):
    """Separate model-output changes from the deterministic absolute-action add-back."""
    dims = np.array([0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12])
    total = np.asarray(predicted) - np.asarray(reference)
    change = total.copy()
    state_delta = np.asarray(state)[dims] - np.asarray(reference_state)[dims]
    change[..., dims] -= state_delta
    return total, change


def install_training_dropout(probability, layout):
    if not 0 <= probability <= .5:
        raise ValueError('State-token dropout must stay in the reviewed0..0.5 range')
    import jax
    import jax.numpy as jnp
    from openpi.models import model as model_module
    original = model_module.preprocess_observation
    p, s = layout['prefix_length'], layout['suffix_length']

    def preprocess(rng, observation, *, train=False, **kwargs):
        if train:
            image_rng, dropout_rng = jax.random.split(rng)
        else:
            image_rng, dropout_rng = rng, None
        result = original(image_rng, observation, train=train, **kwargs)
        if not train or probability == 0:
            return result
        valid = result.tokenized_prompt_mask
        length = valid.sum(axis=-1, keepdims=True)
        positions = jnp.arange(valid.shape[-1])
        numeric = (positions >= p) & (positions < length - s)
        drop = jax.random.bernoulli(dropout_rng, probability, valid.shape[:-1] + (1,))
        return result.replace(tokenized_prompt_mask=valid & ~(numeric & drop))

    model_module.preprocess_observation = preprocess
    return original
