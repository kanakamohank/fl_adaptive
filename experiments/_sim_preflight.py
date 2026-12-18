#!/usr/bin/env python3
"""Can this interpreter actually run a Flower simulation?

A campaign once lost a whole night to flwr exit 701 at the first cell. 701
is generic: it fires for a missing simulation extra, for a Ray that will
not import, and for a Ray that will not start. Checking here costs two
seconds, and printing the versions means the campaign log records which
environment produced the cells even before provenance is read back.

Exit 0 if a simulation can run, 1 otherwise.
"""
import sys


def main() -> int:
    try:
        import flwr
        import ray
        import flwr.simulation  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        print("ERROR: this interpreter cannot import the Flower simulation "
              "backend.", file=sys.stderr)
        print(f"  {type(exc).__name__}: {exc}", file=sys.stderr)
        print("  Run 'bash experiments/diagnose_env.sh' for the full picture.",
              file=sys.stderr)
        print("  Nothing was run.", file=sys.stderr)
        return 1
    try:
        ray.init(ignore_reinit_error=True, include_dashboard=False,
                 num_cpus=1, logging_level="ERROR")
        ray.shutdown()
    except Exception as exc:  # noqa: BLE001
        print("ERROR: Ray imports but will not start, so every cell would "
              "die at once.", file=sys.stderr)
        print(f"  {type(exc).__name__}: {exc}", file=sys.stderr)
        print("  Run 'bash experiments/diagnose_env.sh' for the full picture.",
              file=sys.stderr)
        print("  Nothing was run.", file=sys.stderr)
        return 1
    print(f"  simulation backend OK: flwr {flwr.__version__}, "
          f"ray {ray.__version__}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
