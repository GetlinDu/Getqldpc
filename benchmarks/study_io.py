"""File handling shared by the standalone benchmark commands."""

from pathlib import Path

from getqldpc.outputs import is_published, prepare_output


def add_paths(parser, *, reading=True):
    if reading:
        parser.add_argument("--input-dir", type=Path, help="Source archive (read only)")
    parser.add_argument("--output-dir", type=Path, help="New outputs (default: unique directory under runs/)")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing unpublished output files")


def destination(parser, args, files, *, subdir=None):
    folder = args.output_dir
    if subdir and folder is not None:
        folder /= subdir
    try:
        path = prepare_output(folder, files, overwrite=args.overwrite)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Writing to {path.resolve()}", flush=True)
    return path


def source_path(parser, args, *, subdir=None):
    """Accept the original --output-dir spelling for reading an archive."""
    path = args.input_dir or args.output_dir
    if path is None:
        parser.error("Specify the source archive with --input-dir")
    if args.input_dir and args.output_dir and args.input_dir.resolve() == args.output_dir.resolve():
        parser.error("Choose an --output-dir distinct from the read-only --input-dir")
    if subdir:
        path /= subdir
    if not (path / "report.json").is_file():
        parser.error(f"Missing {path / 'report.json'}")
    return path


def analysis_paths(parser, args, files, *, subdir=None):
    source = source_path(parser, args, subdir=subdir)
    if not args.input_dir and is_published(source):
        args.output_dir = None
    output = destination(parser, args, files, subdir=subdir)
    return source, output
