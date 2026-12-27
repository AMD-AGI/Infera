# infera-vllm-dsv41:054985cc1e03-dsv41f-8a13616-mc4540 = the 8a13616 engine image + Mooncake v0.3.14 rebuilt with
# Mooncake#4540 (MC_RDMA_WRITE_PREFER_DEST_NIC) and #4541 (MC_IB_TIMEOUT). vLLM, aiter, MoRI, infera, the router and the
# GEM allocator are untouched: only mooncake/engine.so is replaced (pip build kept as engine.so.pypi-0.3.14).
# Built by scripts/build_image_8a13616_mc.sh; the context is this directory (Dockerfile, build_mooncake_v0314.sh, patches/).
ARG BASE_IMAGE=infera-vllm-dsv41:054985cc1e03-dsv41f-8a13616
FROM ${BASE_IMAGE}
ARG BASE_IMAGE
ARG MC_REF=v0.3.14
ARG MC_SHA=e1ea5d31bb5e46ff2df9f90e7c2fbaf52fcdee8c
ARG MC_GPU_ARCH=gfx950
COPY patches/ /tmp/mc-patches/
COPY build_mooncake_v0314.sh /tmp/build_mooncake_v0314.sh
RUN MC_REF="${MC_REF}" MC_SHA="${MC_SHA}" MC_GPU_ARCH="${MC_GPU_ARCH}" PATCH_DIR=/tmp/mc-patches \
        bash /tmp/build_mooncake_v0314.sh \
    && printf 'mooncake %s (%s) + Mooncake#4540 MC_RDMA_WRITE_PREFER_DEST_NIC + #4541 MC_IB_TIMEOUT (engine.so rebuilt, gfx950)\n' \
        "${MC_REF}" "${MC_SHA}" >> /opt/infera/BUILD_INFO \
    && rm -rf /tmp/mc-patches /tmp/build_mooncake_v0314.sh
LABEL org.opencontainers.image.base.name="${BASE_IMAGE}" infera.mooncake="${MC_REF}+4540+4541"
