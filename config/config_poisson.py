from dataclasses import dataclass

import sympy as sp


class EQLModelTrainingConfig:
    device = "cpu"

    phase1_epochs = 50000
    phase2_epochs = 200000
    phase3_epochs = 20000

    l1_reg_coeff_phase1 = 0.0
    l1_reg_coeff_phase2 = 1e-4
    l1_reg_coeff_phase3 = 0.0

    prune_every_epochs = 10000
    pruning_fraction_phase2 = 0.25
    pruning_min_active_weights = 15

    print_every = 1000

    phase3_scheduler_start_epoch = 2000




class EQLConfig:
    device = EQLModelTrainingConfig.device

    no_params_list = [
        [
            {"op": "id",     "type": "unary"},
            {"op": "id",     "type": "unary"},
            {"op": "const",  "type": "unary"},
            {"op": "const",  "type": "unary"},
            {"op": "square", "type": "unary"},
            {"op": "square", "type": "unary"},
            {"op": "exp",    "type": "unary"},
            {"op": "exp",    "type": "unary"},
            {"op": "tanh",   "type": "unary"},
            {"op": "tanh",   "type": "unary"},
            {"op": "mul",    "type": "binary"},
            {"op": "mul",    "type": "binary"},
        ],
        [
            {"op": "id",     "type": "unary"},
            {"op": "id",     "type": "unary"},
            {"op": "const",  "type": "unary"},
            {"op": "const",  "type": "unary"},
            {"op": "square", "type": "unary"},
            {"op": "square", "type": "unary"},
            {"op": "exp",    "type": "unary"},
            {"op": "exp",    "type": "unary"},
            {"op": "tanh",   "type": "unary"},
            {"op": "tanh",   "type": "unary"},
            {"op": "mul",    "type": "binary"},
            {"op": "mul",    "type": "binary"},
        ],
    ]

    n_input_variables = 2
    n_symbolic_layers = len(no_params_list)

    functions_dict = {
        "x":      sp.Symbol("x"),
        "y":      sp.Symbol("y"),
        "id":     lambda z: z,
        "const":  lambda z: sp.Integer(1),
        "square": lambda z: z**2,
        "exp":    lambda z: sp.exp(z),
        "tanh":   lambda z: sp.tanh(z),
        "mul":    lambda a, b: a * b,
    }

EQLTrainConfig = EQLModelTrainingConfig()
EQLConfig = EQLConfig()