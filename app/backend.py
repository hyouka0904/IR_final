"""Start once with python -m app.backend. Use one worker per writable gallery."""
import argparse
import os


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=7861)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--no-warmup", action="store_true")
    parser.add_argument("--check-weights", action="store_true",
                        help="test all three cached neural models offline and exit")
    args = parser.parse_args()
    if args.offline or args.check_weights:
        os.environ["HF_HUB_OFFLINE"] = "1"

    import uvicorn
    from src.config import load_config
    from src.demo import DemoState
    from src.service import create_api, token

    cfg = load_config()
    if args.check_weights:
        from src.startup import check_weights
        check_weights(cfg)
        return
    token()
    if args.no_warmup:
        cfg["demo"]["warmup"] = False
    state = DemoState.create(cfg, background=True)
    uvicorn.run(create_api(state), host="127.0.0.1", port=args.port, workers=1)


if __name__ == "__main__":
    main()
