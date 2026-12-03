"""Training-only state perturbations with mathematically consistent joint-delta labels."""
import numpy as np

JOINT_DIMS = (0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12)


def make_numeric_table(tokenizer, layout, max_len=200):
    words = [tokenizer._tokenizer.encode(' ' + str(code), add_bos=False) for code in range(-1, 256)]
    width = max(map(len, words))
    tokens = np.zeros((257, width), np.int32)
    valid = np.zeros_like(tokens, bool)
    for i, word in enumerate(words):
        tokens[i, :len(word)] = word
        valid[i, :len(word)] = True
    length = len(layout['prefix_token_ids']) + layout['state_dim'] * width + len(layout['suffix_token_ids'])
    if length > max_len:
        raise ValueError('Fixed token slots would exceed native token length')
    return dict(tokens=tokens, valid=valid, slot_width=width, max_len=max_len, layout=layout)


def pack_numpy(normalized_state, table):
    layout = table['layout']
    state = np.asarray(normalized_state)[..., :layout['state_dim']]
    code = np.digitize(state, np.linspace(-1, 1, 257)[:-1]) - 1
    selected = table['tokens'][code + 1]
    masks = table['valid'][code + 1]
    token = np.concatenate([layout['prefix_token_ids'], selected.reshape(-1), layout['suffix_token_ids']])
    valid = np.concatenate([np.ones(len(layout['prefix_token_ids']), bool), masks.reshape(-1), np.ones(len(layout['suffix_token_ids']), bool)])
    token = token[valid]
    return np.pad(token, (0, table['max_len'] - len(token))), np.arange(table['max_len']) < len(token)


def perturb_consistently(state, actions, delta_q, statistics):
    """Pure NumPy reference: noisy q input; unchanged absolute action targets."""
    state = np.array(state, copy=True)
    actions = np.array(actions, copy=True)
    dims = list(JOINT_DIMS)
    s, a = statistics['state'], statistics['actions']
    state[..., dims] += 2 * delta_q / (np.asarray(s['q99'])[dims] - np.asarray(s['q01'])[dims] + 1e-6)
    actions[..., dims] -= 2 * delta_q[..., None, :] / (np.asarray(a['q99'])[dims] - np.asarray(a['q01'])[dims] + 1e-6)
    return state, actions


def install(sigma_rad, probability, statistics, table):
    if not 0 < sigma_rad <= .02 or not 0 <= probability <= 1:
        raise ValueError('Feedback perturbations outside the reviewed range')
    import jax
    import jax.numpy as jnp
    from openpi.models.pi0 import Pi0
    original = Pi0.compute_loss
    dims = np.array(JOINT_DIMS)
    srange = np.asarray(statistics['state']['q99']) - np.asarray(statistics['state']['q01']) + 1e-6
    arange = np.asarray(statistics['actions']['q99']) - np.asarray(statistics['actions']['q01']) + 1e-6
    lower = np.asarray(statistics['state']['q01'])
    physical_low = np.array([-2*np.pi, -2*np.pi, -np.pi, -2*np.pi, -2*np.pi, -2*np.pi] * 2)
    physical_high = -physical_low
    layout = table['layout']
    prefix, suffix = np.array(layout['prefix_token_ids'], np.int32), np.array(layout['suffix_token_ids'], np.int32)

    def compute_loss(self, rng, observation, actions, *, train=False):
        if not train:
            return original(self, rng, observation, actions, train=False)
        loss_rng, perturb_rng, selection_rng = jax.random.split(rng, 3)
        if probability == 0:
            return original(self, loss_rng, observation, actions, train=True)
        state = observation.state
        raw = (state[..., :14] + 1) / 2 * jnp.asarray(srange) + jnp.asarray(lower)
        delta = jax.random.normal(perturb_rng, raw.shape[:-1] + (12,)) * sigma_rad
        delta = jnp.clip(delta, -3 * sigma_rad, 3 * sigma_rad)
        selected = jax.random.bernoulli(selection_rng, probability, delta.shape[:-1] + (1,))
        proposed = jnp.clip(raw[..., dims] + delta, jnp.asarray(physical_low), jnp.asarray(physical_high))
        delta = jnp.where(selected, proposed - raw[..., dims], 0.)
        noisy_state = state.at[..., dims].add(2 * delta / jnp.asarray(srange[dims]))
        corrected_actions = actions.at[..., dims].add(-2 * delta[..., None, :] / jnp.asarray(arange[dims]))
        code = jnp.digitize(noisy_state[..., :14], jnp.linspace(-1, 1, 257)[:-1]) - 1
        numeric = jnp.asarray(table['tokens'])[code + 1].reshape(state.shape[:-1] + (-1,))
        numeric_mask = jnp.asarray(table['valid'])[code + 1].reshape(state.shape[:-1] + (-1,))
        tokens = jnp.concatenate([jnp.broadcast_to(jnp.asarray(prefix), state.shape[:-1] + prefix.shape), numeric,
                                  jnp.broadcast_to(jnp.asarray(suffix), state.shape[:-1] + suffix.shape)], axis=-1)
        valid = jnp.concatenate([jnp.ones(state.shape[:-1] + prefix.shape, bool), numeric_mask,
                                 jnp.ones(state.shape[:-1] + suffix.shape, bool)], axis=-1)
        # Compact numeric slots to the exact native contiguous token layout.
        # Invalid slots contribute zero to a reserved final padding position.
        def compact(token, mask):
            index = jnp.where(mask, jnp.cumsum(mask) - 1, table['max_len'] - 1)
            packed = jnp.zeros(table['max_len'], token.dtype).at[index].add(jnp.where(mask, token, 0))
            return packed, jnp.arange(table['max_len']) < mask.sum()
        tokens, valid = jax.vmap(compact)(tokens.reshape(-1, tokens.shape[-1]), valid.reshape(-1, valid.shape[-1]))
        tokens = tokens.reshape(state.shape[:-1] + (table['max_len'],))
        valid = valid.reshape(state.shape[:-1] + (table['max_len'],))
        tokens = jnp.where(selected, tokens, observation.tokenized_prompt)
        valid = jnp.where(selected, valid, observation.tokenized_prompt_mask)
        altered = observation.replace(state=noisy_state, tokenized_prompt=tokens, tokenized_prompt_mask=valid)
        return original(self, loss_rng, altered, corrected_actions, train=True)

    Pi0.compute_loss = compute_loss
    return original
