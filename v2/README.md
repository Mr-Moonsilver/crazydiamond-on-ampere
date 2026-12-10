# flash-next-v2

Zero-patch vLLM plugin (`vllm.general_plugins`), CUDA green-context prefill lane, and topology profiles for **crazydiamond-on-ampere**.

See the [root README](../README.md) for benchmarks, architecture, and usage.

```bash
# Build container (compiles flash_green_ctx.so + runs offline test suite)
docker build -f docker/Dockerfile -t flash-next-v2 .

# Run offline tests
python3 -m unittest discover -s tests -v
```
