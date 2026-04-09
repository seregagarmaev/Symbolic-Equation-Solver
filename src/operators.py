import torch


def identity_operator(x: torch.Tensor) -> torch.Tensor:
    return x.unsqueeze(-1)


def const_operator(x: torch.Tensor) -> torch.Tensor:
    return x.new_ones(x.shape).unsqueeze(-1)


def square_operator(x: torch.Tensor) -> torch.Tensor:
    y = x * x
    return y.unsqueeze(-1)


def exponent_operator(x: torch.Tensor) -> torch.Tensor:
    y = torch.exp(x)
    return y.unsqueeze(-1)


def tanh_operator(x: torch.Tensor) -> torch.Tensor:
    y = torch.tanh(x)
    return y.unsqueeze(-1)


def multiplication_operator(x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
    y = x1 * x2
    return y.unsqueeze(-1)


UNARY_OPERATORS = {
    "id": identity_operator,
    "const": const_operator,
    "square": square_operator,
    "exp": exponent_operator,
    "tanh": tanh_operator,
}

BINARY_OPERATORS = {
    "mul": multiplication_operator,
}

def load_operators(cfg, layer_number: int):
    unary_operators: list = []
    binary_operators: list = []

    specs = cfg.no_params_list[layer_number]

    for spec in specs:
        op_name = spec["op"]
        op_type = spec["type"]

        if op_type == "unary":
            unary_operators.append(UNARY_OPERATORS[op_name])
        elif op_type == "binary":
            binary_operators.append(BINARY_OPERATORS[op_name])
        else:
            raise ValueError(f"Unknown operator type: {op_type}")
    
    return unary_operators, binary_operators
    