
import enum
class ActivationType(enum.Enum):
    Silu = 0
    Gelu = 1
class QuantType(enum.Enum):
    No = 0
    per_1x32 = 1
from .utility import dtypes
