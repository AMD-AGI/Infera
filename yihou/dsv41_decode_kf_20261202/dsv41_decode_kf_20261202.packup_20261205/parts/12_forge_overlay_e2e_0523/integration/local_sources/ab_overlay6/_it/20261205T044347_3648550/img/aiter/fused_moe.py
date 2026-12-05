def _guard(func):
    def wrapper_custom(*a, **k):
        return func(*a, **k)
    return wrapper_custom

SIDE = 'image'
def fused_moe_(*a, **k):
    return 'image_body'
fused_moe_ = _guard(fused_moe_)
def fused_moe(*a, **k):
    return 'image_fused_moe'
