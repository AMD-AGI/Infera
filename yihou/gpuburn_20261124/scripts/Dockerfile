FROM python:3.12-slim
ARG IDX=https://download.pytorch.org/whl/rocm7.14
RUN pip install --no-cache-dir --no-deps "torch==2.14.1+rocm7.14" --index-url $IDX \
 && pip install --no-cache-dir --index-url $IDX --extra-index-url https://pypi.org/simple \
      "rocm[libraries,device-gfx942,device-gfx950]==7.14.*" typing-extensions filelock sympy networkx jinja2 fsspec
RUN apt-get update && apt-get install -y --no-install-recommends libatomic1 libnuma1 libelf1 libdrm2 \
 && rm -rf /var/lib/apt/lists/*
COPY gpuburn.py /gpuburn.py
ENTRYPOINT ["python3", "/gpuburn.py"]
