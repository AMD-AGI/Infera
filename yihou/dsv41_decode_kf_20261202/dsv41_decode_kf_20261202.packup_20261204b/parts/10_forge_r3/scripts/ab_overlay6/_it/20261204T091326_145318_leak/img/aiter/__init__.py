import enum
class ActivationType(enum.Enum):
    Silu = 0
class QuantType(enum.Enum):
    per_1x32 = 0
class dtypes:
    fp4x2 = "fp4x2"
    fp8 = "fp8"
def topk_gating(*a, **k):
    return "image_topk"
IMAGE_AITER = True
