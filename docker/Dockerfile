# KenLM toolchain (lmplz, build_binary, query) + Python bindings for scoring.
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake git ca-certificates \
        libboost-program-options-dev libboost-system-dev libboost-thread-dev libboost-test-dev \
        zlib1g-dev libbz2-dev liblzma-dev \
    && rm -rf /var/lib/apt/lists/*

# Build KenLM binaries
RUN git clone --depth 1 https://github.com/kpu/kenlm.git /opt/kenlm \
    && cmake -S /opt/kenlm -B /opt/kenlm/build -DCMAKE_BUILD_TYPE=Release \
    && cmake --build /opt/kenlm/build -j"$(nproc)" --target lmplz build_binary query \
    && cp /opt/kenlm/build/bin/lmplz /opt/kenlm/build/bin/build_binary /opt/kenlm/build/bin/query /usr/local/bin/ \
    && pip install --no-cache-dir /opt/kenlm \
    && rm -rf /opt/kenlm/build

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

WORKDIR /work
