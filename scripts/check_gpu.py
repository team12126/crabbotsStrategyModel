"""Print torch/CUDA/GPU info and fail loudly if CUDA is unusable."""
import sys

import torch


def main() -> int:
    print(f"torch {torch.__version__}")
    print(f"cuda (build) {torch.version.cuda}")
    if not torch.cuda.is_available():
        print("ERROR: CUDA is not available. Install the cu128 wheels:\n"
              "  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128",
              file=sys.stderr)
        return 1
    print(f"device {torch.cuda.get_device_name(0)} (capability {torch.cuda.get_device_capability(0)})")
    a = torch.randn(1024, 1024, device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        b = a @ a
    torch.cuda.synchronize()
    if not torch.isfinite(b).all():
        print("ERROR: GPU matmul produced non-finite values", file=sys.stderr)
        return 1
    print("gpu ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
