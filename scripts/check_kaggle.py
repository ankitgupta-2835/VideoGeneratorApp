"""Diagnostic tool to verify Kaggle credentials and kernel status."""

from __future__ import annotations

import base64
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path


def load_env() -> dict[str, str]:
    """Parse local .env file if present."""
    env: dict[str, str] = {}
    env_path = Path(".env")
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip().strip("'\"")
    return env


def main() -> None:
    print("=" * 60)
    print(" Kaggle API & Kernel Diagnostic Tool")
    print("=" * 60)

    env = load_env()
    username = os.environ.get("KAGGLE_USERNAME") or env.get("KAGGLE_USERNAME")
    key = os.environ.get("KAGGLE_KEY") or env.get("KAGGLE_KEY")

    if not username:
        username = input("Enter your Kaggle Username: ").strip()
    if not key:
        key = input("Enter your Kaggle API Key: ").strip()

    if not username or not key:
        print("\n❌ Error: Kaggle username and key are required.")
        sys.exit(1)

    print(f"\n1. Testing authentication for user '{username}'...")
    token = base64.b64encode(f"{username}:{key}".encode()).decode()
    auth_header = {"Authorization": f"Basic {token}"}

    # Step 1: Check credentials with list kernels endpoint
    list_url = f"https://www.kaggle.com/api/v1/kernels/list?userName={username}&pageSize=5"
    req = urllib.request.Request(list_url, headers=auth_header)
    try:
        with urllib.request.urlopen(req) as resp:
            kernels = json.loads(resp.read().decode("utf-8"))
            print("   ✅ Authentication SUCCESSFUL!")
            print(f"   Found {len(kernels)} existing kernel(s) under your account.")
    except urllib.error.HTTPError as exc:
        print(f"   ❌ Authentication FAILED: HTTP {exc.code} - {exc.reason}")
        print("   Please verify your KAGGLE_USERNAME and KAGGLE_KEY in kaggle.json.")
        sys.exit(1)

    # Step 2: Check if videogen-ltx-hero exists
    slug = "videogen-ltx-hero"
    status_url = f"https://www.kaggle.com/api/v1/kernels/status/{username}/{slug}"
    print(f"\n2. Checking status of '{username}/{slug}'...")
    req = urllib.request.Request(status_url, headers=auth_header)
    try:
        with urllib.request.urlopen(req) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            print(f"   ✅ Kernel '{slug}' EXISTS!")
            print(f"   Current execution status: {data.get('status', 'unknown')}")
            if data.get("failureMessage"):
                print(f"   Last failure message: {data['failureMessage']}")
            print("\n🎉 Everything is ready! The pipeline can push and run on this kernel.")
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            print(f"   ❌ Kernel '{slug}' was NOT FOUND (HTTP 404).")
            print("\n   👉 How to fix:")
            print("   1. Open: https://www.kaggle.com/code")
            print("   2. Click '+ New Notebook'")
            print(f"   3. In top-left, rename 'Untitled Notebook' to: {slug}")
            print("   4. On the right sidebar, set Accelerator to 'GPU T4 x2' and Internet to 'On'")
            print("   5. Click 'Save Version' > 'Quick Save'")
            print("   6. Re-run this check script!")
        elif exc.code == 403:
            print(f"   ❌ Access DENIED (HTTP 403): {exc.reason}")
            print("   Ensure the notebook is created and phone verification is complete.")
        else:
            print(f"   ❌ Error: HTTP {exc.code} - {exc.reason}")


if __name__ == "__main__":
    main()
