from __future__ import annotations

import argparse
import itertools
import logging
import statistics
import time
from concurrent.futures import ThreadPoolExecutor

import httpx

from src.data.generate import generate
from src.data.prepare import clean


def main() -> None:
    logging.getLogger("httpx").setLevel(logging.WARNING)
    parser = argparse.ArgumentParser(description="Нагрузить сервис предсказаний")
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--seconds", type=float, default=60)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--drift", action="store_true")
    args = parser.parse_args()

    df = clean(generate(n=5000, seed=2024, drift=args.drift))
    records = df.drop(columns=["churn"]).to_dict("records")
    deadline = time.time() + args.seconds

    def worker(offset: int) -> list[float]:
        times = []
        rows = itertools.islice(itertools.cycle(records), offset * 1000, None)
        with httpx.Client(base_url=args.url, timeout=30) as client:
            while time.time() < deadline:
                start = time.perf_counter()
                if args.batch == 1:
                    response = client.post("/predict", json=next(rows))
                else:
                    items = list(itertools.islice(rows, args.batch))
                    response = client.post("/predict/batch", json={"items": items})
                response.raise_for_status()
                times.append((time.perf_counter() - start) * 1000)
        return times

    with ThreadPoolExecutor(args.workers) as pool:
        times = sorted(itertools.chain.from_iterable(pool.map(worker, range(args.workers))))
    p95 = times[int(len(times) * 0.95) - 1]
    print(
        f"батч {args.batch}, drift={args.drift}: запросов {len(times)}, "
        f"клиентов/с {len(times) * args.batch / args.seconds:.0f}, "
        f"медиана {statistics.median(times):.1f} мс, p95 {p95:.1f} мс"
    )


if __name__ == "__main__":
    main()
