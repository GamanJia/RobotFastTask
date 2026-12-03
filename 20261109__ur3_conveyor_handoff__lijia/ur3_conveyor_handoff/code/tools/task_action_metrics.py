"""Deterministic, phase-focused action validation in physical robot units."""
import numpy as np


def select_phase_indices(actions, count=8):
    indices = {0, len(actions) - 1}
    for dim in (6, 13):
        closed = np.flatnonzero(actions[:, dim] <= .008)
        if len(closed):
            indices.update(max(0, min(len(actions) - 1, int(closed[0]) + offset)) for offset in (-3, 0, 6))
    for index in np.linspace(0, len(actions) - 1, count * 3).astype(int):
        if len(indices) >= count:
            break
        indices.add(int(index))
    return sorted(indices)[:count]


def physical_actions(normalized, state, statistics):
    """Undo the exact quantile normalization and masked joint deltas."""
    a = statistics['actions']
    q01, q99 = np.asarray(a.q01), np.asarray(a.q99)
    result = (np.asarray(normalized)[..., :14] + 1) / 2 * (q99 - q01 + 1e-6) + q01
    s = statistics['state']
    state = (np.asarray(state)[..., :14] + 1) / 2 * (s.q99 - s.q01 + 1e-6) + s.q01
    dims = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
    result[..., dims] += state[:, None, dims]
    return result


def action_metrics(predicted, expected):
    assert predicted.shape == expected.shape and predicted.shape[1:] == (50, 14)
    assert np.isfinite(predicted).all() and np.isfinite(expected).all()
    difference = np.abs(predicted - expected)
    result = {}
    for label, count in (('first5', 5), ('full50', 50)):
        for side, start in (('left', 0), ('right', 7)):
            result[f'{label}_{side}_joint_mae_rad'] = float(difference[:, :count, start:start + 6].mean())
            result[f'{label}_{side}_gripper_mae_mm'] = float(difference[:, :count, start + 6].mean() * 1000)
        truth, prediction = expected[:, :count, 13] <= .008, predicted[:, :count, 13] <= .008
        positives = int(truth.sum())
        proposed = int(prediction.sum())
        true_positive = int((truth & prediction).sum())
        result[f'{label}_right_close_recall'] = true_positive / max(1, positives)
        result[f'{label}_right_close_precision'] = true_positive / max(1, proposed)
        result[f'{label}_right_close_labels'] = positives
    result['gripper_out_of_range_fraction'] = float(((predicted[..., [6, 13]] < 0) |
                                                     (predicted[..., [6, 13]] > .145)).mean())
    result['score'] = (result['first5_left_joint_mae_rad'] / .1 + result['first5_right_joint_mae_rad'] / .05
                       + result['first5_left_gripper_mae_mm'] / 10 + result['first5_right_gripper_mae_mm'] / 5
                       + 1 - result['first5_right_close_recall'])
    return result


class TaskEvaluator:
    def __init__(self, model_def, parameter_sharding, data_sharding, replicated, validation_dataset,
                 validation_sources, batch_size, validation_path, norm_stats):
        import functools
        import jax
        import flax.nnx as nnx
        import pandas as pd
        import torch
        from openpi.training import data_loader
        self.statistics = norm_stats
        self.samples = []
        indices = []
        offset = 0
        for episode in validation_sources:
            index = episode['episode_index']
            frame = pd.read_parquet(validation_path / f'data/chunk-{index//1000:03d}/episode_{index:06d}.parquet')
            for local in select_phase_indices(np.stack(frame['action'])):
                indices.append(offset + local)
                self.samples.append(dict(episode=index, local_frame=local, seed=episode['seed']))
            offset += len(frame)
        self.count = len(indices)
        indices += [indices[-1]] * (-len(indices) % batch_size)
        self.loader = data_loader.DataLoaderImpl(None, data_loader.TorchDataLoader(
            torch.utils.data.Subset(validation_dataset, indices), local_batch_size=batch_size,
            sharding=data_sharding, shuffle=False, num_batches=len(indices) // batch_size, num_workers=0))

        def infer(params, observation, rng):
            model = nnx.merge(model_def, params)
            model.eval()
            return model.sample_actions(rng, observation, num_steps=10)
        self.infer = jax.jit(infer, in_shardings=(parameter_sharding, data_sharding, replicated), out_shardings=data_sharding)

    def evaluate(self, params, step, progress):
        import jax
        expected, predicted = [], []
        for index, (observation, actions) in enumerate(self.loader):
            values = np.asarray(jax.device_get(self.infer(params, observation,
                                      jax.random.fold_in(jax.random.key(20261113), index))))
            state = np.asarray(jax.device_get(observation.state))
            predicted.append(physical_actions(values, state, self.statistics))
            expected.append(physical_actions(np.asarray(jax.device_get(actions)), state, self.statistics))
            progress('task_validation', step, batches_completed=index + 1, samples_completed=min(self.count, sum(len(a) for a in predicted)))
        metrics = action_metrics(np.concatenate(predicted)[:self.count], np.concatenate(expected)[:self.count])
        return dict(step=step, **metrics, sampled_frames=self.count, validation_episodes=len({s['episode'] for s in self.samples}),
                    inference_steps=10, seed=20261113, samples=self.samples,
                    scope='Fixed expert observations, native FP32 sharded training parameters; deployment reload and closed-loop simulation are separate gates.')
