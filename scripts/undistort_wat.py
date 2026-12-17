"""Undistort WAT scenes using their existing COLMAP reconstructions."""

import argparse
import os
import shlex
import shutil
import struct
import subprocess
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory


MODEL_FILES = ('cameras', 'images', 'points3D')
MODEL_LOCATIONS = ('sparse/0', 'sparse', 'colmap/sparse/0', 'colmap/sparse', 'distorted/sparse/0')
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / 'datasets' / 'WAT'


@dataclass(frozen=True)
class SceneJob:
    images: Path
    model: Path
    views: frozenset
    output: Path


def has_model(folder, extension):
    return all((folder / f'{name}.{extension}').is_file() for name in MODEL_FILES)


def registered_views(path):
    names = []
    if path.suffix == '.bin':
        with path.open('rb') as model:
            count, = struct.unpack('<Q', model.read(8))
            for _ in range(count):
                # The pose, image ID and camera ID precede each NUL-terminated name.
                model.seek(64, os.SEEK_CUR)
                name = bytearray()
                while (byte := model.read(1)) != b'\0':
                    if not byte:
                        raise ValueError(f'Truncated COLMAP image name in {path}')
                    name.extend(byte)
                names.append(name.decode('utf-8'))
                observations, = struct.unpack('<Q', model.read(8))
                model.seek(24 * observations, os.SEEK_CUR)
            if model.tell() != path.stat().st_size:
                raise ValueError(f'COLMAP image records do not match the file size: {path}')
    else:
        with path.open(encoding='utf-8') as model:
            for line in model:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                fields = line.split(maxsplit=9)
                # The second line is required and can be empty (zero observations).
                if len(fields) != 10 or not model.readline():
                    raise ValueError(f'Invalid COLMAP image record in {path}: {line}')
                names.append(fields[9])
    views = frozenset(names)
    if not views or len(views) != len(names):
        raise ValueError(f'Expected nonempty, unique registered image names in {path}')
    return views


def require_images(root, views):
    missing = sorted(name for name in views if not (root / name).is_file())
    if missing:
        raise ValueError(f'{root}: missing {len(missing)} registered image(s), including {missing[0]!r}')


def require_new_output(path):
    if path.exists() or path.is_symlink():
        raise FileExistsError(f'Output already exists: {path}; choose another --output-root or --scene-name')


def prepare_scene(scene, args):
    scene = scene.absolute()
    images = (scene / args.images).resolve()
    if not images.is_dir():
        raise FileNotFoundError(f'Missing image directory: {images}')
    candidates = (scene / args.model,) if args.model is not None else tuple(scene / p for p in MODEL_LOCATIONS)
    for model in candidates:
        extension = next((ext for ext in ('bin', 'txt') if has_model(model, ext)), None)
        if extension is not None:
            break
    else:
        raise FileNotFoundError(f'{scene}: no complete COLMAP model; pass its directory with --model')

    views = registered_views(model / f'images.{extension}')
    registered_steps = set()
    for name in views:
        relative = PurePosixPath(name)
        if (len(relative.parts) < 2 or not relative.parts[0].startswith('IMG_')
                or '..' in relative.parts or '\\' in name):
            raise ValueError(f'{model}: expected registered image names like IMG_6249/frame.png, got {name!r}')
        registered_steps.add(relative.parts[0])
    require_images(images, views)
    missing_steps = sorted(p.name for p in images.glob('IMG_*') if p.is_dir() and p.name not in registered_steps)
    if missing_steps:
        raise ValueError(f'{model}: no registered images for timestep(s): {", ".join(missing_steps)}')

    name = args.scene_name or scene.name
    if not name.endswith('_undistorted'):
        name += '_undistorted'
    output = args.output_root.resolve() / name
    require_new_output(output)
    return SceneJob(images, model.resolve(), views, output)


def command(job, output, args):
    return [args.colmap, 'image_undistorter', '--image_path', str(job.images),
            '--input_path', str(job.model), '--output_path', str(output),
            '--output_type', 'COLMAP', '--max_image_size', str(args.max_image_size)]


def undistort(job, args):
    job.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.wat-undistort-', dir=job.output.parent) as tmp:
        work = Path(tmp) / 'colmap'
        work.mkdir()
        env = dict(os.environ)
        env.setdefault('QT_QPA_PLATFORM', 'offscreen')
        subprocess.run(command(job, work, args), env=env, check=True)

        # COLMAP normally writes the sparse files directly under sparse/.
        sparse = work / 'sparse'
        model = next((p for p in (sparse / '0', sparse) if has_model(p, 'bin')), None)
        if model is None:
            raise ValueError(f'{job.output.name}: COLMAP did not produce a complete binary model')
        if registered_views(model / 'images.bin') != job.views:
            raise ValueError(f'{job.output.name}: COLMAP output changed the registered image names')
        require_images(work / 'images', job.views)

        prepared = Path(tmp) / 'prepared'
        (prepared / 'sparse').mkdir(parents=True)
        (work / 'images').rename(prepared / 'images')
        model.rename(prepared / 'sparse' / '0')
        require_new_output(job.output)
        prepared.rename(job.output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scenes', metavar='SCENE', type=Path, nargs='+', help='One or more raw WAT scene directories')
    parser.add_argument('-o', '--output-root', type=Path, default=DEFAULT_OUTPUT,
                        help='Parent of the <scene>_undistorted outputs (default: SynGS/datasets/WAT)')
    parser.add_argument('--images', type=Path, default=Path('images'),
                        help='Raw image directory, relative to each scene or absolute (default: images)')
    parser.add_argument('--model', type=Path,
                        help='Directory containing the source COLMAP model, relative to each scene or absolute')
    parser.add_argument('--scene-name', help='Override the output scene name when processing a single scene')
    parser.add_argument('--colmap', default='colmap', help='Path to the COLMAP executable (default: colmap)')
    parser.add_argument('--max-image-size', type=int, default=-1,
                        help='Maximum output width or height in pixels; -1 leaves it uncapped (default: -1)')
    parser.add_argument('--dry-run', action='store_true', help='Validate inputs and show commands without writing files')
    args = parser.parse_args(argv)
    if args.scene_name is not None and (len(args.scenes) != 1 or args.scene_name in ('', '.', '..')
                                        or '/' in args.scene_name or '\\' in args.scene_name):
        parser.error('--scene-name must be a single directory name and requires exactly one input scene')
    if args.max_image_size != -1 and args.max_image_size < 1:
        parser.error('--max-image-size must be positive or -1')
    if not args.dry_run and shutil.which(args.colmap) is None:
        parser.error(f'COLMAP executable not found: {args.colmap}; install COLMAP or pass --colmap')

    try:
        jobs = [prepare_scene(scene, args) for scene in args.scenes]
        if len({job.output for job in jobs}) != len(jobs):
            raise ValueError('Multiple input scenes would write to the same output directory')
        for job in jobs:
            if args.dry_run:
                print(shlex.join(command(job, job.output, args)))
            else:
                print(f'Undistorting {len(job.views)} registered images → {job.output}', flush=True)
                undistort(job, args)
                print(f'Ready: {job.output}', flush=True)
    except (OSError, ValueError, struct.error, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
