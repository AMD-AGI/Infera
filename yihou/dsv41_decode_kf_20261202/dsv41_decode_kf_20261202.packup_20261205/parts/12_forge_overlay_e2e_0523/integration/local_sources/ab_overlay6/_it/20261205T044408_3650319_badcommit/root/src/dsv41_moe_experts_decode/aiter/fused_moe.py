def _guard(func):
    def wrapper_custom(*a, **k):
        return func(*a, **k)
    return wrapper_custom

SIDE = 'checkout'
def fused_moe_(*a, **k):
    return 'checkout_body'
fused_moe_ = _guard(fused_moe_)
def fused_moe(*a, **k):
    return 'checkout_fused_moe'
