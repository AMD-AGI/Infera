
def stage1_tag():
    from .kernels.mixed_moe_gemm_2stage import compile_tag
    return compile_tag()
def gemm2_tag():
    from .kernels.mxfp4_gemm2 import TAG
    return TAG
