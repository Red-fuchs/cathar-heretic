"""cathar-heretic export DELTA.npz OUT [--format peft|mlx|both] [--scale S]   (or: python -m cathar_heretic export ...)"""
import sys


def run():
    if len(sys.argv) > 1 and sys.argv[1] == "export":
        from .export import main
        main(sys.argv[2:])
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    run()
