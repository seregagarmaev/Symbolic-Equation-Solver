from src.operators import load_operators
from typing import Callable, List
import sympy as sp
import torch
import torch.nn as nn


def threshold_multiply(coef: sp.Number, val: sp.Expr, decimals: int) -> sp.Expr:
    thr = 0.5 * 10**(-decimals)
    c = sp.N(coef, 16)

    if c.is_number:
        if abs(float(c)) < thr:
            return sp.Integer(0)
        return sp.N(coef * val, decimals)
    return coef * val


class SymbolicLayer(nn.Module):
    def __init__(self, cfg, layer_number: int, n_input_variables: int) -> None:
        super().__init__()
        self.cfg = cfg
        self.layer_number = int(layer_number)
        self.n_input_variables = int(n_input_variables)

        unary_operators, binary_operators = load_operators(cfg, self.layer_number)
        self.unary_operators = unary_operators
        self.binary_operators = binary_operators

        self.n_unary_operators = len(self.unary_operators)
        self.n_binary_operators = len(self.binary_operators)
        self.n_operators = self.n_unary_operators + self.n_binary_operators
        self.n_inputs = self.n_unary_operators + 2 * self.n_binary_operators

        self.weights = nn.Parameter(torch.rand(self.n_input_variables, self.n_inputs) - 0.5)
        self.mask = nn.Parameter(torch.ones_like(self.weights), requires_grad=False)

        self.function_names = [parameters["op"] for parameters in cfg.no_params_list[self.layer_number]]
        self.functions_dict = cfg.functions_dict

    def get_symbolic_output(self, symbolic_inputs: List[sp.Expr], rounding_decimals: int) -> List[sp.Expr]:
        outs: List[sp.Expr] = []
        effective_weights = self.get_effective_weights().detach()

        for op_idx in range(self.n_unary_operators):
            op_name = self.function_names[op_idx]
            mixed: sp.Expr = sp.Integer(0)

            for j in range(len(symbolic_inputs)):
                w = effective_weights[j, op_idx]
                coef = sp.Float(float(w.cpu().item()))
                mixed += threshold_multiply(coef, symbolic_inputs[j], rounding_decimals)

            op = self.functions_dict[op_name]
            outs.append(op(mixed))

        for i in range(self.n_binary_operators):
            op_name = self.function_names[self.n_unary_operators + i]
            op = self.functions_dict[op_name]

            a: sp.Expr = sp.Integer(0)
            b: sp.Expr = sp.Integer(0)

            a_col = self.n_unary_operators + 2 * i
            b_col = a_col + 1

            for j in range(len(symbolic_inputs)):
                w_a = effective_weights[j, a_col]
                w_b = effective_weights[j, b_col]

                a += threshold_multiply(sp.Float(float(w_a.cpu().item())), symbolic_inputs[j], rounding_decimals)
                b += threshold_multiply(sp.Float(float(w_b.cpu().item())), symbolic_inputs[j], rounding_decimals)

            if op_name == "div":
                outs.append(sp.Integer(0) if b == 0 else a / b)
            else:
                outs.append(op(a, b))

        return outs
    
    def get_effective_weights(self) -> torch.Tensor:
        effective_weights = self.weights * self.mask.to(self.weights.dtype)
        return effective_weights
    
    @torch.no_grad()
    def prune_weights(self, mask_to_prune: torch.Tensor) -> int:
        mask_to_prune = mask_to_prune.to(device=self.mask.device, dtype=torch.bool)

        active_mask = self.mask > 0.5 # ???
        final_mask = active_mask & mask_to_prune

        n_pruned = int(final_mask.sum().item())

        self.mask[final_mask] = 0.0
        self.weights[final_mask] = 0.0

        return n_pruned

    def lift(self, X: torch.Tensor) -> torch.Tensor:
        effective_weights = self.weights * self.mask.to(self.weights.dtype)
        return torch.matmul(X, effective_weights)
    
    def apply_operators(self, X: torch.Tensor) -> torch.Tensor:
        results: List[torch.Tensor] = []

        for i, op in enumerate(self.unary_operators):
            results.append(op(X[:, i]))
        
        for i, op in enumerate(self.binary_operators):
            start = self.n_unary_operators + 2 * i
            results.append(op(X[:, start], X[:, start + 1]))

        return torch.cat(results, dim=-1)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        lifted = self.lift(X)
        out = self.apply_operators(lifted)
        return out



class AssemblyLayer(nn.Module):
    def __init__(self, cfg, in_dim: int) -> None:
        super().__init__()
        self.cfg = cfg
        
        self.weights = nn.Parameter(torch.rand(in_dim, 1) - 0.5)
        self.mask = nn.Parameter(torch.ones_like(self.weights), requires_grad=False)
    
    def get_symbolic_output(self, symbolic_inputs: List[sp.Expr], roundind_decimals: int) -> sp.Expr:
        outs: sp.Expr = sp.Integer(0)
        effective_weights = self.get_effective_weights().detach()

        for i in range(len(symbolic_inputs)):
            w = effective_weights[i, 0]
            coef = sp.Float(float(w.cpu().item()))
            outs += threshold_multiply(coef, symbolic_inputs[i], roundind_decimals)

        return outs
    
    def get_effective_weights(self) -> torch.Tensor:
        effective_weights = self.weights * self.mask.to(self.weights.dtype)
        return effective_weights
    
    @torch.no_grad()
    def prune_weights(self, mask_to_prune: torch.Tensor) -> int:
        mask_to_prune = mask_to_prune.to(device=self.mask.device, dtype=torch.bool)

        active_mask = self.mask > 0.5 # ???
        final_mask = active_mask & mask_to_prune

        n_pruned = int(final_mask.sum().item())

        self.mask[final_mask] = 0.0
        self.weights[final_mask] = 0.0

        return n_pruned
    
    def forward(self, X: torch.Tensor) -> torch.Tensor:
        effective_weights = self.weights * self.mask.to(self.weights.dtype)
        return torch.matmul(X, effective_weights)



class EQL(nn.Module):
    def __init__(self, cfg) -> None:
        super().__init__()
        self.cfg = cfg

        layers: list[SymbolicLayer] = []
        previous_n_inputs: int | None = None

        for layer_index in range(cfg.n_symbolic_layers):
            n_inputs = int(cfg.n_input_variables) if layer_index == 0 else int(cfg.n_input_variables) + int(previous_n_inputs)
            layers.append(SymbolicLayer(cfg, layer_index, n_inputs).to(cfg.device))
            previous_n_inputs = layers[-1].n_operators

        self.symbolic_layers = nn.ModuleList(layers)
        self.assembly_layer = AssemblyLayer(cfg, int(cfg.n_input_variables) + int(self.symbolic_layers[-1].n_operators)).to(cfg.device)

    def get_symbolic_output(self, symbolic_inputs: List[sp.Expr], rounding_decimals: int) -> sp.Expr:
        sym_x0: List[sp.Expr] = symbolic_inputs
        sym_h: list[sp.Expr] = self.symbolic_layers[0].get_symbolic_output(sym_x0, rounding_decimals)

        for layer in self.symbolic_layers[1:]:
            sym_h = layer.get_symbolic_output(sym_x0 + sym_h, rounding_decimals)
        
        sym_out = self.assembly_layer.get_symbolic_output(sym_x0 + sym_h, rounding_decimals)
        
        return sym_out
    
    def get_effective_weight_list(self) -> torch.Tensor:
        weights_list: list[torch.Tensor] = []
        
        for layer in self.symbolic_layers:
            weights_list.append(layer.get_effective_weights().reshape(-1))
        
        weights_list.append(self.assembly_layer.get_effective_weights().reshape(-1))
        
        return torch.cat(weights_list, dim=0)

    @torch.no_grad()
    def count_active_weights(self) -> int:
        total = 0

        for layer in self.symbolic_layers:
            total += int((layer.mask > 0.5).sum().item())
        
        total += int((self.assembly_layer.mask > 0.5).sum().item())
        
        return total
    
    @torch.no_grad()
    def apply_pruning_masks(self, symbolic_layer_masks: list[torch.Tensor], assembly_layer_mask: torch.Tensor) -> int:
        total_pruned = 0

        for layer, mask_to_prune in zip(self.symbolic_layers, symbolic_layer_masks):
            total_pruned += layer.prune_weights(mask_to_prune)
        
        total_pruned += self.assembly_layer.prune_weights(assembly_layer_mask)

        return total_pruned
    
    # @torch.no_grad()
    def _loss_increase_if_weight_pruned(
        self,
        X: torch.Tensor,
        loss_function: Callable,
        baseline_loss: float,
        layer_type: str,
        layer_index: int,
        row: int,
        col: int,
    ) -> float:
        if layer_type == "symbolic":
            layer = self.symbolic_layers[layer_index]
            old_value = layer.mask[row, col].item()

            with torch.no_grad():
                layer.mask[row, col] = 0.0

            loss_after = loss_function(X).item()

            with torch.no_grad():
                layer.mask[row, col] = old_value

            return loss_after - baseline_loss

        if layer_type == "assembly":
            old_value = self.assembly_layer.mask[row, col].item()

            with torch.no_grad():
                self.assembly_layer.mask[row, col] = 0.0

            loss_after = loss_function(X).item()

            with torch.no_grad():
                self.assembly_layer.mask[row, col] = old_value

            return loss_after - baseline_loss

        raise ValueError(f"Unknown layer_type: {layer_type}")
    
    # @torch.no_grad()
    def prune_fraction_by_loss(
        self,
        X: torch.Tensor,
        loss_function: Callable,
        fraction: float,
    ) -> int:
        if fraction <= 0.0:
            return 0

        baseline_loss = loss_function(X).item()

        contributions: list[tuple[float, str, int, int, int]] = []

        for layer_index, layer in enumerate(self.symbolic_layers):
            active_positions = torch.nonzero(layer.mask > 0.5, as_tuple=False)

            for pos in active_positions:
                row = int(pos[0].item())
                col = int(pos[1].item())

                delta_loss = self._loss_increase_if_weight_pruned(
                    X=X,
                    loss_function=loss_function,
                    baseline_loss=baseline_loss,
                    layer_type="symbolic",
                    layer_index=layer_index,
                    row=row,
                    col=col,
                )

                contributions.append((delta_loss, "symbolic", layer_index, row, col))

        active_positions = torch.nonzero(self.assembly_layer.mask > 0.5, as_tuple=False)

        for pos in active_positions:
            row = int(pos[0].item())
            col = int(pos[1].item())

            delta_loss = self._loss_increase_if_weight_pruned(
                X=X,
                loss_function=loss_function,
                baseline_loss=baseline_loss,
                layer_type="assembly",
                layer_index=-1,
                row=row,
                col=col,
            )

            contributions.append((delta_loss, "assembly", -1, row, col))

        n_active = len(contributions)
        n_to_prune = int(fraction * n_active)

        if n_to_prune <= 0:
            return 0

        contributions.sort(key=lambda x: x[0])
        selected = contributions[:n_to_prune]

        symbolic_layer_masks = [
            torch.zeros_like(layer.mask, dtype=torch.bool)
            for layer in self.symbolic_layers
        ]
        assembly_mask = torch.zeros_like(self.assembly_layer.mask, dtype=torch.bool)

        for _, layer_type, layer_index, row, col in selected:
            if layer_type == "symbolic":
                symbolic_layer_masks[layer_index][row, col] = True
            else:
                assembly_mask[row, col] = True

        n_pruned = self.apply_pruning_masks(symbolic_layer_masks, assembly_mask)
        return n_pruned



    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x0 = x
        h = self.symbolic_layers[0](x0)

        for layer in self.symbolic_layers[1:]:
            h = layer(torch.cat([x0, h], dim=1))
        
        y = self.assembly_layer(torch.cat([x0, h], dim=1))
        
        return y