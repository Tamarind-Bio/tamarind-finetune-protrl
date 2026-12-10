# ProtRL finetuning image. PUBLIC base only; every dependency and weight is fetched at build time (the runtime has no
# network) from a public URL at a pinned revision. Not built from this repo by hand: the platform builds it.
FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 DEBIAN_FRONTEND=noninteractive

# gcc and libc6-dev: trl 1.19's Triton kernel (trl/kernels/logprob_entropy.py) makes Triton compile its CUDA helper module on first use,
# which raised 'RuntimeError: Failed to find C compiler' on the first training step (staging job log). python:3.12-slim has no compiler.
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl ca-certificates gcc libc6-dev \
    && rm -rf /var/lib/apt/lists/*

# The platform runs the tool as uid 1000, which this image has no passwd entry for. torch 2.10 calls getpass.getuser() while
# importing torch._dynamo (and transformers imports that through peft), which raises KeyError: 'getpwuid(): uid not found: 1000'
# (staging job log). Name uid 1000, and set USER/LOGNAME, which getpass.getuser() reads before it asks the passwd database.
RUN useradd --uid 1000 --no-create-home --shell /usr/sbin/nologin ubuntu
ENV USER=ubuntu LOGNAME=ubuntu

# torch 2.10.0 with CUDA 12.8 wheels (the built-in image was measured on torch 2.10).
RUN pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128

# The training stack, pinned to the versions the smoke test in tests/ ran against (transformers 5.x: the built-in tool's LoRA
# notes describe fused MoE expert parameters, which exist from 5.0).
RUN pip install transformers==5.25.0 trl==1.19.0 peft==0.22.0 accelerate==1.16.0 datasets==5.2.0 pyarrow==26.0.1 pandas==3.1.2 numpy==2.5.5 scipy

# The SDK from a pinned commit of the public repo: PyPI 0.7.1 lacks tm.log_dataset and @tm.splitter.
RUN pip install https://github.com/Tamarind-Bio/tamarind-cli/archive/554fe2fa18afdbae9002a812851482837d033a8c.tar.gz

# Upstream ProtRL (MIT), used unmodified by protrl_train.py: pinned commit of AI4PDLab/ProtRL (main as of 2026-07-20).
# The built-in image's checkout revision is not recorded anywhere readable; this is the public head the audit read.
ENV PROTRL_ROOT=/opt/protrl/ProtRL
RUN mkdir -p "$PROTRL_ROOT" \
    && curl -fsSL --retry 5 https://github.com/AI4PDLab/ProtRL/archive/4f3bbdad4d81dfd8115d8e825ddb3048ec07a7ab.tar.gz \
       | tar -xz -C "$PROTRL_ROOT" --strip-components=1 \
    && test -f "$PROTRL_ROOT/src/pLM_weightedDPO.py"

# Base weights: AI4PD/ProtGPT3-112M at a pinned revision, outside /app (uploaded source replaces /app). The model card states
# no licence (see README).
ENV PROTRL_BASE_DIR=/opt/protrl/base/ProtGPT3-112M
RUN python -c "\
import hashlib, os; \
from huggingface_hub import snapshot_download; \
d = snapshot_download('AI4PD/ProtGPT3-112M', revision='49689e760955993b9e6b6ce944616084d0221e5d', local_dir=os.environ['PROTRL_BASE_DIR']); \
h = hashlib.sha256(open(d + '/model.safetensors', 'rb').read()).hexdigest(); \
assert h == '9b842055ba8a68f699396cc5883e9fcfc21db945b51462b24f76ecd5c0125640', h; \
print('ProtGPT3-112M sha256 ok')"

# Build-time gate (no GPU needed): the upstream trainers import against the pinned stack and the tokenizer loads offline.
RUN python -c "\
import sys; sys.path.insert(0, '/opt/protrl/ProtRL'); \
from src.pLM_weightedDPO import ProtRL_wDPOTrainer; from src.pLM_GRPO import ProtRL_GRPOTrainer; \
from transformers import AutoTokenizer; \
t = AutoTokenizer.from_pretrained('/opt/protrl/base/ProtGPT3-112M', add_bos_token=True); \
assert t.encode('1') == [1, 4], t.encode('1'); \
print('protrl image gate OK')"

# Nothing is fetched from the Hub at run time.
# transformers 5.25 requires the `kernels` package and, when from_pretrained is not told otherwise, kernelizes the model with Hub kernels
# (kernels-community/rotary for this model). Offline that raises ValueError 'Version 2 of kernels-community/rotary is not available in
# the local cache' on a GPU (staging job log); the CPU smoke never reached it. USE_HUB_KERNELS=NO keeps the stock PyTorch layers.
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO

WORKDIR /app
COPY . /app
