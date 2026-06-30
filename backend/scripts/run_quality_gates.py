#!/usr/bin/env python3
"""Local quality gates runner for development and testing.

Usage:
    python scripts/run_quality_gates.py [--offline] [--online] [--all]
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Add backend to path
backend_path = Path(__file__).parent.parent / "backend"
sys.path.insert(0, str(backend_path))

from tests.test_golden_comprehensive import (
    test_golden_metrics_comprehensive,
    test_orchestrate_endpoint,
    test_offline_mode_compatibility,
)


def run_offline_tests():
    """Run offline quality gates."""
    print("🔍 Running offline quality gates...")
    os.environ["LLM_OFFLINE"] = "1"

    try:
        test_offline_mode_compatibility()
        print("✅ Offline quality gates passed")
        return True
    except Exception as e:
        print(f"❌ Offline quality gates failed: {e}")
        return False


def run_online_tests():
    """Run online quality gates."""
    print("🔍 Running online quality gates...")

    # Check if OpenAI API key is available
    if not os.getenv("OPENAI_API_KEY"):
        print("⚠️  OPENAI_API_KEY not set, skipping online tests")
        return True

    try:
        test_golden_metrics_comprehensive()
        test_orchestrate_endpoint()
        print("✅ Online quality gates passed")
        return True
    except Exception as e:
        print(f"❌ Online quality gates failed: {e}")
        return False


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Run quality gates")
    parser.add_argument("--offline", action="store_true", help="Run offline tests only")
    parser.add_argument("--online", action="store_true", help="Run online tests only")
    parser.add_argument("--all", action="store_true", help="Run all tests")

    args = parser.parse_args()

    if not any([args.offline, args.online, args.all]):
        args.all = True  # Default to all tests

    success = True

    if args.offline or args.all:
        success &= run_offline_tests()

    if args.online or args.all:
        success &= run_online_tests()

    if success:
        print("\n🎉 All quality gates passed!")
        sys.exit(0)
    else:
        print("\n💥 Some quality gates failed!")
        sys.exit(1)


if __name__ == "__main__":
    main()
