# Clean, reproducible container layered directly on pinned latest upstream vLLM.
# Zero bind-mounted vLLM files: compiles multi-arch flash_green_ctx.so and installs
# flash-next-v2 as a standard Python package + vllm.general_plugins entry point.
ARG VLLM_BASE_IMAGE=vllm/vllm-openai:nightly-c0e35334b8c4c904f45bd41eea3035a6634377d4
FROM ${VLLM_BASE_IMAGE}

WORKDIR /opt/flash-next-v2
COPY pyproject.toml README.md run.sh ./
COPY flash_next ./flash_next
COPY profiles ./profiles
COPY ops ./ops
COPY tests ./tests

# Compile multi-arch green-context helper offline against CUDA headers + libcuda stub.
RUN bash flash_next/native/build_green_helper.sh /opt/flash-next-v2/flash_next/native/flash_green_ctx.so

# Install flash-next-v2 without modifying upstream vLLM's pinned dependencies, then switch
# WORKDIR to /tmp so spawned Python processes always import dist-packages/flash_next.
RUN pip install --no-cache-dir --no-deps --no-build-isolation .

# Offline container verification (no GPU required during docker build):
# 1. Full unit + upstream AST contract suite against the container's live vLLM install.
# 2. Live plugin discovery (vllm.general_plugins) + KVConnectorFactory + MultiConnector HMA check.
WORKDIR /tmp
RUN python3 -m unittest discover -s /opt/flash-next-v2/tests -v \
 && FLASH_PP_MTP_OWN_EMBED=1 FLASH_ANTHROPIC_EMBEDS=1 python3 -c "import os, vllm, flash_next.plugin; from vllm.plugins import load_general_plugins; from vllm.config.kv_transfer import KVTransferConfig; from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory; from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import MultiConnector; load_general_plugins(); c1 = KVTransferConfig(kv_connector='PrefillLaneConnector', kv_connector_module_path='flash_next.prefill_lane.connector', kv_role='kv_both'); assert KVConnectorFactory.supports_hma_config(c1); c2 = KVTransferConfig(kv_connector='MultiConnector', kv_role='kv_both', kv_connector_extra_config={'connectors': [{'kv_connector': 'HiSparseConnector', 'kv_role': 'kv_both'}, {'kv_connector': 'PrefillLaneConnector', 'kv_connector_module_path': 'flash_next.prefill_lane.connector', 'kv_role': 'kv_both'}]}); assert MultiConnector.all_children_support_hma(c2); assert os.path.isfile('/opt/flash-next-v2/flash_next/native/flash_green_ctx.so'); print('FLASH_NEXT_V2_CONTAINER_OK', vllm.__version__)"
