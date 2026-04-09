# Symbolic Equation Solver

This repository contains the implementation of **Symbolic Equation Solver (SES)**, a data-free symbolic regression framework for obtaining approximate symbolic solutions of equations. The method does not rely on paired input-output training data. Instead, it constructs the objective directly from the residuals of the governing equation together with initial or boundary conditions.

In SES, the unknown quantity is represented by a differentiable symbolic model based on the Equation Learner (EQL) architecture. The model is optimized on collocation points using the residual-based objective, and the resulting symbolic network is then converted into an explicit symbolic expression.

The repository contains experiments for:

- a system of linear equations
- a transcendental equation
- an ordinary differential equation
- a linear transport equation
- a Poisson equation with mixed boundary conditions
- an alternative Poisson boundary-condition setting

## Requirements

The code was executed with **Python 3.9.6**.

Project dependencies are listed in `requirements.txt`

## Running the experiments

Each experiment is provided as a separate notebook. To reproduce a result, open the corresponding notebook and run it with the matching configuration file from `config/`.