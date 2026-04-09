from __future__ import annotations

from typing import Callable, Sequence

import torch
from torch.utils.data import DataLoader


def gradient(y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return torch.autograd.grad(
        outputs=y,
        inputs=x,
        grad_outputs=torch.ones_like(y),
        create_graph=True,
        retain_graph=True,
    )[0]


def partial_derivative(y: torch.Tensor, x: torch.Tensor, input_index: int) -> torch.Tensor:
    grad_y = gradient(y, x)
    return grad_y[:, input_index : input_index + 1]


def nth_partial_derivative(
    y: torch.Tensor,
    x: torch.Tensor,
    input_index: int,
    order: int,
) -> torch.Tensor:
    out = y
    for _ in range(order):
        out = partial_derivative(out, x, input_index)
    return out


def l1_penalty(model: torch.nn.Module) -> torch.Tensor:
    return model.get_effective_weight_list().abs().sum()


def l1_penalty_models(models: Sequence[torch.nn.Module]) -> torch.Tensor:
    total = 0.0
    for model in models:
        total = total + l1_penalty(model)
    return total


def count_active_weights_models(models: Sequence[torch.nn.Module]) -> int:
    total = 0
    for model in models:
        total += model.count_active_weights()
    return total


def train_one_epoch(
    epoch: int,
    dataloader: DataLoader,
    model: torch.nn.Module,
    loss_function: Callable,
    optimizer: torch.optim.Optimizer,
    device: torch.device | str,
    cfg,
    *,
    l1_lambda: float,
) -> tuple[float, float, float]:
    model.train()
    device = torch.device(device)

    total_loss = 0.0
    total_data_loss = 0.0
    total_l1_loss = 0.0
    total_num_samples = 0

    for X, y in dataloader:
        X = X.to(device)
        y = y.to(device)

        optimizer.zero_grad()

        y_pred = model(X)
        data_loss = loss_function(y_pred, y)
        l1_loss = l1_lambda * l1_penalty(model)
        loss = data_loss + l1_loss

        loss.backward()
        optimizer.step()

        batch_size = X.shape[0]
        total_loss += loss.item() * batch_size
        total_data_loss += data_loss.item() * batch_size
        total_l1_loss += l1_loss.item() * batch_size
        total_num_samples += batch_size

    avg_total_loss = total_loss / total_num_samples
    avg_data_loss = total_data_loss / total_num_samples
    avg_l1_loss = total_l1_loss / total_num_samples

    return avg_total_loss, avg_data_loss, avg_l1_loss


def train(
    model: torch.nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_function: Callable,
    cfg,
    device: torch.device | str,
    scheduler=None,
):
    device = torch.device(device)
    model = model.to(device)

    total_losses: list[float] = []
    data_losses: list[float] = []
    l1_losses: list[float] = []

    global_epoch = 0

    phase1_epochs = int(cfg.phase1_epochs)
    phase2_epochs = int(cfg.phase2_epochs)
    phase3_epochs = int(cfg.phase3_epochs)

    phase1_l1_lambda = float(getattr(cfg, "l1_reg_coeff_phase1", 0.0))
    phase2_l1_lambda = float(getattr(cfg, "l1_reg_coeff_phase2", 0.0))
    phase3_l1_lambda = float(getattr(cfg, "l1_reg_coeff_phase3", 0.0))

    prune_every_epochs = int(getattr(cfg, "prune_every_epochs", 0))
    pruning_fraction = float(getattr(cfg, "pruning_fraction_phase2", 0.0))
    pruning_min_active_weights = int(getattr(cfg, "pruning_min_active_weights", 0))

    print_every = int(getattr(cfg, "print_every", 1))

    def _record_losses(avg_total_loss: float, avg_data_loss: float, avg_l1_loss: float) -> None:
        total_losses.append(avg_total_loss)
        data_losses.append(avg_data_loss)
        l1_losses.append(avg_l1_loss)

    def _print_status(
        phase_name: str,
        epoch_number: int,
        avg_total_loss: float,
        avg_data_loss: float,
        avg_l1_loss: float,
    ) -> None:
        if (epoch_number + 1) % print_every == 0 or epoch_number == 0:
            lr = optimizer.param_groups[0]["lr"]
            n_active = model.count_active_weights()
            print(
                f"[{phase_name} | Epoch {epoch_number + 1}] "
                f"lr={lr:.2e}, "
                f"total={avg_total_loss:.6e}, "
                f"data={avg_data_loss:.6e}, "
                f"l1={avg_l1_loss:.6e}, "
                f"active_weights={n_active}"
            )

    def _get_one_batch() -> tuple[torch.Tensor, torch.Tensor]:
        X_batch, y_batch = next(iter(dataloader))
        return X_batch.to(device), y_batch.to(device)

    for _ in range(phase1_epochs):
        avg_total_loss, avg_data_loss, avg_l1_loss = train_one_epoch(
            epoch=global_epoch,
            dataloader=dataloader,
            model=model,
            loss_function=loss_function,
            optimizer=optimizer,
            device=device,
            cfg=cfg,
            l1_lambda=phase1_l1_lambda,
        )

        if scheduler is not None:
            scheduler.step()

        _record_losses(avg_total_loss, avg_data_loss, avg_l1_loss)
        _print_status("PHASE1", global_epoch, avg_total_loss, avg_data_loss, avg_l1_loss)
        global_epoch += 1

    for phase2_epoch in range(phase2_epochs):
        avg_total_loss, avg_data_loss, avg_l1_loss = train_one_epoch(
            epoch=global_epoch,
            dataloader=dataloader,
            model=model,
            loss_function=loss_function,
            optimizer=optimizer,
            device=device,
            cfg=cfg,
            l1_lambda=phase2_l1_lambda,
        )

        if scheduler is not None:
            scheduler.step()

        _record_losses(avg_total_loss, avg_data_loss, avg_l1_loss)
        _print_status("PHASE2", global_epoch, avg_total_loss, avg_data_loss, avg_l1_loss)
        global_epoch += 1

        do_prune = (
            prune_every_epochs > 0
            and pruning_fraction > 0
            and (phase2_epoch + 1) % prune_every_epochs == 0
        )

        if do_prune:
            n_active_before = model.count_active_weights()

            if n_active_before > pruning_min_active_weights:
                X_prune, y_prune = _get_one_batch()

                max_prunable = n_active_before - pruning_min_active_weights
                requested_to_prune = int(pruning_fraction * n_active_before)
                n_to_prune = min(requested_to_prune, max_prunable)

                if n_to_prune > 0:
                    effective_fraction = n_to_prune / n_active_before

                    def pruning_loss_fn(X_input: torch.Tensor) -> torch.Tensor:
                        y_pred = model(X_input)
                        return loss_function(y_pred, y_prune)

                    n_pruned = model.prune_fraction_by_loss(
                        X=X_prune,
                        loss_function=pruning_loss_fn,
                        fraction=effective_fraction,
                    )

                    n_active_after = model.count_active_weights()

                    print(
                        f"[PRUNE | Epoch {global_epoch}] "
                        f"pruned={n_pruned}, "
                        f"active_weights={n_active_before}->{n_active_after}"
                    )

    for _ in range(phase3_epochs):
        avg_total_loss, avg_data_loss, avg_l1_loss = train_one_epoch(
            epoch=global_epoch,
            dataloader=dataloader,
            model=model,
            loss_function=loss_function,
            optimizer=optimizer,
            device=device,
            cfg=cfg,
            l1_lambda=phase3_l1_lambda,
        )

        if scheduler is not None:
            scheduler.step()

        _record_losses(avg_total_loss, avg_data_loss, avg_l1_loss)
        _print_status("PHASE3", global_epoch, avg_total_loss, avg_data_loss, avg_l1_loss)
        global_epoch += 1

    return model, (total_losses, data_losses, l1_losses)


def train_one_epoch_residual(
    epoch: int,
    models: Sequence[torch.nn.Module],
    optimizer: torch.optim.Optimizer,
    sample_inputs_fn: Callable,
    residual_loss_fn: Callable,
    device: torch.device | str,
    batch_size: int,
    *,
    l1_lambda: float,
) -> tuple[float, float, float]:
    device = torch.device(device)

    for model in models:
        model.train()

    optimizer.zero_grad()

    inputs = sample_inputs_fn(batch_size, device)
    inputs = inputs.to(device)
    inputs.requires_grad_(True)

    data_loss = residual_loss_fn(inputs, models)
    l1_loss = l1_lambda * l1_penalty_models(models)
    loss = data_loss + l1_loss

    loss.backward()
    optimizer.step()

    return loss.item(), data_loss.item(), l1_loss.item()


def train_residual(
    models: Sequence[torch.nn.Module],
    optimizer: torch.optim.Optimizer,
    sample_inputs_fn: Callable,
    residual_loss_fn: Callable,
    cfg,
    device: torch.device | str,
    batch_size: int,
    scheduler=None,
):
    device = torch.device(device)

    for model in models:
        model.to(device)

    total_losses: list[float] = []
    data_losses: list[float] = []
    l1_losses: list[float] = []

    global_epoch = 0

    phase1_epochs = int(cfg.phase1_epochs)
    phase2_epochs = int(cfg.phase2_epochs)
    phase3_epochs = int(cfg.phase3_epochs)

    phase1_l1_lambda = float(getattr(cfg, "l1_reg_coeff_phase1", 0.0))
    phase2_l1_lambda = float(getattr(cfg, "l1_reg_coeff_phase2", 0.0))
    phase3_l1_lambda = float(getattr(cfg, "l1_reg_coeff_phase3", 0.0))

    prune_every_epochs = int(getattr(cfg, "prune_every_epochs", 0))
    pruning_fraction = float(getattr(cfg, "pruning_fraction_phase2", 0.0))
    pruning_min_active_weights = int(getattr(cfg, "pruning_min_active_weights", 0))

    print_every = int(getattr(cfg, "print_every", 1))
    phase3_scheduler_start_epoch = int(getattr(cfg, "phase3_scheduler_start_epoch", 2000))

    def _record_losses(avg_total_loss: float, avg_data_loss: float, avg_l1_loss: float) -> None:
        total_losses.append(avg_total_loss)
        data_losses.append(avg_data_loss)
        l1_losses.append(avg_l1_loss)

    def _print_status(
        phase_name: str,
        epoch_number: int,
        avg_total_loss: float,
        avg_data_loss: float,
        avg_l1_loss: float,
    ) -> None:
        if (epoch_number + 1) % print_every == 0 or epoch_number == 0:
            lr = optimizer.param_groups[0]["lr"]
            n_active = count_active_weights_models(models)
            print(
                f"[{phase_name} | Epoch {epoch_number + 1}] "
                f"lr={lr:.2e}, "
                f"total={avg_total_loss:.6e}, "
                f"data={avg_data_loss:.6e}, "
                f"l1={avg_l1_loss:.6e}, "
                f"active_weights={n_active}"
            )

    def _get_one_input_batch() -> torch.Tensor:
        X_batch = sample_inputs_fn(batch_size, device)
        X_batch = X_batch.to(device)
        X_batch.requires_grad_(True)
        return X_batch

    for _ in range(phase1_epochs):
        avg_total_loss, avg_data_loss, avg_l1_loss = train_one_epoch_residual(
            epoch=global_epoch,
            models=models,
            optimizer=optimizer,
            sample_inputs_fn=sample_inputs_fn,
            residual_loss_fn=residual_loss_fn,
            device=device,
            batch_size=batch_size,
            l1_lambda=phase1_l1_lambda,
        )


        _record_losses(avg_total_loss, avg_data_loss, avg_l1_loss)
        _print_status("PHASE1", global_epoch, avg_total_loss, avg_data_loss, avg_l1_loss)
        global_epoch += 1

    for phase2_epoch in range(phase2_epochs):
        avg_total_loss, avg_data_loss, avg_l1_loss = train_one_epoch_residual(
            epoch=global_epoch,
            models=models,
            optimizer=optimizer,
            sample_inputs_fn=sample_inputs_fn,
            residual_loss_fn=residual_loss_fn,
            device=device,
            batch_size=batch_size,
            l1_lambda=phase2_l1_lambda,
        )


        _record_losses(avg_total_loss, avg_data_loss, avg_l1_loss)
        _print_status("PHASE2", global_epoch, avg_total_loss, avg_data_loss, avg_l1_loss)
        global_epoch += 1

        do_prune = (
            prune_every_epochs > 0
            and pruning_fraction > 0
            and (phase2_epoch + 1) % prune_every_epochs == 0
        )

        if do_prune:
            n_active_before = count_active_weights_models(models)

            if n_active_before > pruning_min_active_weights:
                X_prune = _get_one_input_batch()

                max_prunable = n_active_before - pruning_min_active_weights
                requested_to_prune = int(pruning_fraction * n_active_before)
                n_to_prune_total = min(requested_to_prune, max_prunable)

                if n_to_prune_total > 0:
                    for model in models:
                        n_active_model = model.count_active_weights()

                        if n_active_model == 0:
                            continue

                        n_to_prune_model = int(n_to_prune_total * n_active_model / n_active_before)

                        if n_to_prune_model <= 0:
                            continue

                        effective_fraction = n_to_prune_model / n_active_model

                        def pruning_loss_fn(X_input: torch.Tensor) -> torch.Tensor:
                            return residual_loss_fn(X_input, models)

                        model.prune_fraction_by_loss(
                            X=X_prune,
                            loss_function=pruning_loss_fn,
                            fraction=effective_fraction,
                        )

                    n_active_after = count_active_weights_models(models)

                    print(
                        f"[PRUNE | Epoch {global_epoch}] "
                        f"active_weights={n_active_before}->{n_active_after}"
                    )

    for phase3_epoch in range(phase3_epochs):
        avg_total_loss, avg_data_loss, avg_l1_loss = train_one_epoch_residual(
            epoch=global_epoch,
            models=models,
            optimizer=optimizer,
            sample_inputs_fn=sample_inputs_fn,
            residual_loss_fn=residual_loss_fn,
            device=device,
            batch_size=batch_size,
            l1_lambda=phase3_l1_lambda,
        )

        if scheduler is not None and phase3_epoch >= phase3_scheduler_start_epoch:
            scheduler.step(avg_total_loss)

        _record_losses(avg_total_loss, avg_data_loss, avg_l1_loss)
        _print_status("PHASE3", global_epoch, avg_total_loss, avg_data_loss, avg_l1_loss)
        global_epoch += 1

    return models, (total_losses, data_losses, l1_losses)