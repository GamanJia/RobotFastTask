"""Versioned task loss for a controlled UR3 experiment; upstream files unchanged."""
import numpy as np

PROFILE = 'valid14_right_grasp_v1'


def reduction_weights():
    weights = np.zeros(32, np.float32)
    weights[:6] = 1
    weights[6] = 2
    weights[7:13] = 2
    weights[13] = 4
    return weights


def reduce_squared_error(error, right_closed, xp=np):
    dimensions = xp.asarray(reduction_weights())
    timing = xp.asarray([3.] * 5 + [1.] * 45)
    phase = xp.where(right_closed, 2., 1.)
    temporal = timing * phase
    temporal = temporal / xp.mean(temporal)
    return xp.sum(error * dimensions, axis=-1) / xp.sum(dimensions) * temporal


def install(norm_stats):
    import jax
    import jax.numpy as jnp
    from openpi.models import pi0
    from openpi.models import model as model_lib
    original = pi0.Pi0.compute_loss
    q01 = norm_stats['actions']['q01'][13]
    q99 = norm_stats['actions']['q99'][13]
    close_threshold = (.008 - q01) / (q99 - q01 + 1e-6) * 2 - 1

    def compute_loss(self, rng, observation, actions, *, train=False):
        if not train:
            # Keep the original unweighted validation loss for continuity;
            # accept models by physical action and closed-loop gates instead.
            return original(self, rng, observation, actions, train=False)
        preprocess_rng, noise_rng, time_rng = jax.random.split(rng, 3)
        observation = model_lib.preprocess_observation(preprocess_rng, observation, train=True)
        batch_shape = actions.shape[:-2]
        noise = jax.random.normal(noise_rng, actions.shape)
        time = jax.random.beta(time_rng, 1.5, 1, batch_shape) * .999 + .001
        time_expanded = time[..., None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions
        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
        suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(observation, x_t, time)
        input_mask = jnp.concatenate([prefix_mask, suffix_mask], axis=1)
        ar_mask = jnp.concatenate([prefix_ar_mask, suffix_ar_mask], axis=0)
        attention = pi0.make_attn_mask(input_mask, ar_mask)
        positions = jnp.cumsum(input_mask, axis=1) - 1
        (_, suffix_out), _ = self.PaliGemma.llm([prefix_tokens, suffix_tokens], mask=attention,
                              positions=positions, adarms_cond=[None, adarms_cond])
        velocity = self.action_out_proj(suffix_out[:, -self.action_horizon:])
        return reduce_squared_error(jnp.square(velocity - u_t), actions[..., 13] <= close_threshold, jnp)

    pi0.Pi0.compute_loss = compute_loss
    return dict(profile=PROFILE, dimension_weights=reduction_weights().tolist(),
                first5_time_weight=3, later_time_weight=1, right_closed_time_weight=2,
                right_closed_normalized_threshold=float(close_threshold),
                validation_loss='Native unweighted32-dimension flow loss; training loss is a different objective',
                acceptance='Unchanged physical-unit expert-observation and actual closed-loop quality gates')
