# Clean, reproducible container layered directly on pinned latest upstream vLLM.
# Zero bind-mounted vLLM files: compiles multi-arch flash_green_ctx.so and installs
# flash-next-v2 as a standard Python package + vllm.general_plugins entry point.
ARG VLLM_BASE_IMAGE=vllm/vllm-openai:nightly
FROM ${VLLM_BASE_IMAGE}

WORKDIR /opt/flash-next-v2
COPY pyproject.toml README.md ./
COPY flash_next ./flash_next
COPY profiles ./profiles
COPY tests ./tests

# Compile multi-arch green-context helper offline against CUDA headers + libcuda stub.
RUN bash flash_next/native/build_green_helper.sh /opt/flash-next-v2/flash_next/native/flash_green_ctx.so

# Install flash-next-v2 without modifying upstream vLLM's pinned dependencies.
RUN pip install --no-cache-dir --no-deps --no-build-isolation .

# Offline container verification (no GPU required during docker build).
RUN python3 -m unittest discover -s tests -v \
 && python3 -c "import flash_next.plugin, flash_next.profile, flash_next.prefill_lane.connector, flash_next.prefill_lane.worker_ext; print('FLASH_NEXT_V2_IMPORT_OK')"
