"""Week 1: environment check. Verifies the packages needed for the first labs.

Usage:
    python labs/week1/env.py
"""
import importlib
import platform
import sys

PACKAGES = ["torch", "gymnasium", "numpy", "matplotlib", "pandas", "scipy", "openpyxl", "stable_baselines3"]


def main():
    print(f"Python {platform.python_version()} on {platform.platform()}")
    ok = True
    for name in PACKAGES:
        try:
            mod = importlib.import_module(name)
            print(f"  [ok]      {name} {getattr(mod, '__version__', '')}")
        except ImportError:
            print(f"  [MISSING] {name}")
            ok = False

    if ok:
        import gymnasium as gym
        import torch

        env = gym.make("CartPole-v1")
        obs, _ = env.reset(seed=0)
        print(f"  CartPole reset ok, obs shape {obs.shape}")
        print(f"  torch device: {'mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu'}")
    print("Environment READY" if ok else "Environment NOT ready: pip install -r requirements.txt")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
