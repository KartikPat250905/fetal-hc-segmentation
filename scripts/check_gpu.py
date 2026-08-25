"""
Run this after installing requirements.txt to confirm TensorFlow can see
and use your GPU. See ../environment_setup.md if anything here fails.

    python scripts/check_gpu.py
"""
import sys


def main():
    print(f"Python executable: {sys.executable}")

    try:
        import tensorflow as tf
    except ImportError:
        print("FAIL: tensorflow is not installed in this environment.")
        print("      pip install -r requirements.txt")
        return

    print(f"TensorFlow version: {tf.__version__}")

    built_with_cuda = tf.test.is_built_with_cuda()
    print(f"Built with CUDA: {built_with_cuda}")
    if not built_with_cuda:
        print("FAIL: this TensorFlow build has no CUDA support at all.")
        print('      pip install "tensorflow[and-cuda]"')
        return

    gpus = tf.config.list_physical_devices("GPU")
    print(f"GPUs visible to TensorFlow: {gpus}")

    if not gpus:
        print("FAIL: TensorFlow sees no GPU.")
        print("      1. Run `nvidia-smi` in this same WSL2 terminal.")
        print("         If that fails too, the problem is the Windows")
        print("         NVIDIA driver / WSL2 passthrough, not Python.")
        print("      2. If nvidia-smi works, see the Troubleshooting")
        print("         section in environment_setup.md.")
        return

    print(f"OK: found {len(gpus)} GPU(s).")

    # Actually run something on the GPU, not just detect it
    try:
        with tf.device("/GPU:0"):
            a = tf.random.normal([2000, 2000])
            b = tf.random.normal([2000, 2000])
            c = tf.matmul(a, b)
        print(f"OK: ran a matmul on GPU:0 successfully. Result shape: {c.shape}")
        print("Your GPU is ready for training.")
    except Exception as e:
        print(f"FAIL: GPU was detected but a computation on it raised an error:\n{e}")


if __name__ == "__main__":
    main()
