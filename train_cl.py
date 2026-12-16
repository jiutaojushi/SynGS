"""Train a single scene and save its time-step history."""

import argparse

from arguments import ModelParams, OptimizationParams, PipelineParams, build_schedule


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    scene = ModelParams(parser)
    optimization = OptimizationParams(parser)
    pipeline = PipelineParams(parser)
    parser.add_argument('--test_iterations', nargs='*', type=int, default=[])
    parser.add_argument('--save_iterations', nargs='*', type=int, default=[])
    parser.add_argument('--checkpoint_iterations', nargs='*', type=int, default=[])
    parser.add_argument('--start_checkpoint', type=str)
    parser.add_argument('--stop_at_iteration', type=int,
                        help='Checkpoint and pause after this step without shortening the training schedule')
    parser.add_argument('--time_idx', type=int, help='Expected final time index, inferred by default')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args(argv)
    dataset, opt, pipe = scene.extract(args), optimization.extract(args), pipeline.extract(args)
    try:
        schedule = build_schedule(dataset, opt)
    except (TypeError, ValueError) as exc:
        parser.error(str(exc))
    if args.time_idx is not None and args.time_idx != len(schedule):
        parser.error(f'The schedule ends at T{len(schedule)}, inconsistent with --time_idx')
    import torch
    if not torch.cuda.is_available():
        parser.error('SynGS training requires a CUDA device and a working NVIDIA driver')
    from syngs.training import Trainer
    from utils.general_utils import safe_state
    safe_state(args.quiet, seed=args.seed)
    trainer = Trainer(dataset, opt, pipe, checkpoint=args.start_checkpoint)
    trainer.run(test_iterations=args.test_iterations, save_iterations=args.save_iterations,
                checkpoint_iterations=args.checkpoint_iterations, stop_at_iteration=args.stop_at_iteration)


if __name__ == '__main__':
    main()
