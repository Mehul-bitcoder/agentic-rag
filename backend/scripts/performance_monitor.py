#!/usr/bin/env python3
"""Performance monitoring script for retrieval system.

Monitors query latency, cache hit rates, and other performance metrics.
"""
from __future__ import annotations

import time
import requests
import json
from typing import Dict, List, Any
from dataclasses import dataclass


@dataclass
class PerformanceMetrics:
    query: str
    latency_ms: float
    result_count: int
    cache_hit: bool
    timings: Dict[str, float]


class PerformanceMonitor:
    """Monitor retrieval system performance."""

    def __init__(self, base_url: str = "http://localhost:8000"):
        self.base_url = base_url
        self.metrics: List[PerformanceMetrics] = []

    def run_query(
        self, query: str, collection: str = "blog_chunks_v3", k: int = 10
    ) -> PerformanceMetrics:
        """Run a single query and measure performance."""
        start_time = time.perf_counter()

        try:
            response = requests.get(
                f"{self.base_url}/search",
                params={"q": query, "collection": collection, "k": k, "timings": True},
                timeout=30,
            )

            end_time = time.perf_counter()
            latency_ms = (end_time - start_time) * 1000

            if response.status_code == 200:
                results = response.json()
                timings_header = response.headers.get("X-Stage-Timings", "{}")

                try:
                    timings = json.loads(timings_header)
                except json.JSONDecodeError:
                    timings = {}

                cache_hit = timings.get("cached", False)

                metric = PerformanceMetrics(
                    query=query,
                    latency_ms=latency_ms,
                    result_count=len(results),
                    cache_hit=cache_hit,
                    timings=timings,
                )

                self.metrics.append(metric)
                return metric
            else:
                print(f"Query failed with status {response.status_code}: {query}")
                return None

        except Exception as e:
            print(f"Query error: {e}")
            return None

    def run_benchmark_queries(self) -> None:
        """Run a set of benchmark queries."""
        benchmark_queries = [
            ("kitchen design ideas", "blog_chunks_v3"),
            ("modern sofa", "products_v3"),
            ("sony headphones", "products_v3"),
            ("minimalist living room", "blog_chunks_v3"),
            ("wireless speakers under 100", "products_v3"),
            ("bathroom renovation tips", "blog_chunks_v3"),
            ("dining table for 6", "products_v3"),
            ("sustainable home design", "blog_chunks_v3"),
        ]

        print("🚀 Running benchmark queries...")

        for query, collection in benchmark_queries:
            print(f"  Query: {query}")
            metric = self.run_query(query, collection)
            if metric:
                print(
                    f"    Latency: {metric.latency_ms:.1f}ms, Results: {metric.result_count}, Cache: {metric.cache_hit}"
                )
            else:
                print(f"    ❌ Failed")

    def get_summary_stats(self) -> Dict[str, Any]:
        """Get summary statistics."""
        if not self.metrics:
            return {}

        latencies = [m.latency_ms for m in self.metrics]
        cache_hits = sum(1 for m in self.metrics if m.cache_hit)

        return {
            "total_queries": len(self.metrics),
            "avg_latency_ms": sum(latencies) / len(latencies),
            "min_latency_ms": min(latencies),
            "max_latency_ms": max(latencies),
            "cache_hit_rate": cache_hits / len(self.metrics),
            "avg_results_per_query": sum(m.result_count for m in self.metrics) / len(self.metrics),
        }

    def print_summary(self) -> None:
        """Print performance summary."""
        stats = self.get_summary_stats()

        if not stats:
            print("No metrics collected")
            return

        print("\n📊 Performance Summary:")
        print(f"  Total queries: {stats['total_queries']}")
        print(f"  Average latency: {stats['avg_latency_ms']:.1f}ms")
        print(f"  Min latency: {stats['min_latency_ms']:.1f}ms")
        print(f"  Max latency: {stats['max_latency_ms']:.1f}ms")
        print(f"  Cache hit rate: {stats['cache_hit_rate']:.1%}")
        print(f"  Avg results per query: {stats['avg_results_per_query']:.1f}")

        # Performance thresholds
        if stats["avg_latency_ms"] > 2000:
            print("  ⚠️  Average latency exceeds 2s threshold")
        else:
            print("  ✅ Average latency within 2s threshold")

        if stats["cache_hit_rate"] < 0.1:
            print("  ⚠️  Low cache hit rate")
        else:
            print("  ✅ Cache hit rate acceptable")


def main():
    """Main entry point."""
    import argparse

    parser = argparse.ArgumentParser(description="Monitor retrieval system performance")
    parser.add_argument("--url", default="http://localhost:8000", help="API base URL")
    parser.add_argument("--queries", nargs="+", help="Custom queries to test")
    parser.add_argument("--collection", default="blog_chunks_v3", help="Collection to test")

    args = parser.parse_args()

    monitor = PerformanceMonitor(args.url)

    if args.queries:
        print(f"🔍 Testing custom queries on {args.collection}...")
        for query in args.queries:
            print(f"  Query: {query}")
            metric = monitor.run_query(query, args.collection)
            if metric:
                print(f"    Latency: {metric.latency_ms:.1f}ms, Results: {metric.result_count}")
    else:
        monitor.run_benchmark_queries()

    monitor.print_summary()


if __name__ == "__main__":
    main()
