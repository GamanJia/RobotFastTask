"""Serve one explicit checkpoint and parameter precision for same-case diagnosis."""
import argparse
import json
from multiprocessing.connection import Listener
import os
from pathlib import Path
import traceback

from experiment_guard import check_experiment_access


def main():
    check_experiment_access(operation='evaluation')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment-dir', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--dtype', choices=['float32', 'bfloat16'], required=True)
    parser.add_argument('--socket', type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != os.environ['UR3_GPU2_UUID']:
        raise ValueError('Policy inference requires only physical GPU2')
    if args.socket.exists():
        raise FileExistsError(args.socket)
    from ur3_policy_reload import experiment_config, create_policy
    config, _ = experiment_config(args.experiment_dir)
    policy = create_policy(config, args.checkpoint, parameter_dtype=args.dtype)
    with Listener(str(args.socket), family='AF_UNIX', authkey=b'ur3-local-policy') as listener:
        print('POLICY_SERVER_READY', json.dumps(dict(checkpoint=str(args.checkpoint), dtype=args.dtype)), flush=True)
        while True:
            with listener.accept() as connection:
                while True:
                    try:
                        observation = connection.recv()
                    except EOFError:
                        break
                    if observation.get('stop_server', False):
                        return
                    try:
                        noise = observation.pop('_policy_noise', None)
                        connection.send({'actions': policy.infer(observation, noise=noise)['actions']})
                    except Exception:
                        connection.send({'error': traceback.format_exc()})
                        raise


if __name__ == '__main__':
    main()
