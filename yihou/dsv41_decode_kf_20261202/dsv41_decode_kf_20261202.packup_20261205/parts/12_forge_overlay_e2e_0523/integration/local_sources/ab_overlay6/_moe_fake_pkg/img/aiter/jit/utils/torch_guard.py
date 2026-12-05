
_REG = {}
_python_ops_real = False


def torch_compile_guard(gen_fake=None):
    def decorator(func):
        loadName = func.__name__
        python_body = True

        def wrapper_custom(*args, **kwargs):
            if python_body and _python_ops_real:
                return func(*args, **kwargs)
            return _REG[loadName](*args, **kwargs)

        if loadName not in _REG:
            _REG[loadName] = func
        return wrapper_custom
    return decorator
