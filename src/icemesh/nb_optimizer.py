"""Optimizer and learning-rate scheduler.

`build_optimizer` creates the optimizer from `args.opt` with `args.lr` and `args.weight_decay`, and the scheduler from `args.opt_scheduler`. Only parameters with `requires_grad=True` are optimized.

| `opt_scheduler` | Behavior | Settings |
|---|---|---|
| `"none"` | constant learning rate | – |
| `"step"` | multiply by `opt_decay_rate` every `opt_decay_step` epochs | `opt_decay_step`, `opt_decay_rate` |
| `"cos"` | cosine decay to `min_lr` over `opt_restart` epochs (default: `epochs`) | `opt_restart`, `min_lr` |
| `"plateau"` | multiply by `opt_decay_rate` when the validation total loss has not improved by at least `opt_threshold` for `opt_decay_step` epochs | `opt_decay_rate`, `opt_decay_step`, `opt_threshold`, `min_lr` |

The scheduler steps once per epoch, after validation.
"""

import torch.optim as optim


def build_optimizer(args, params):
    """Construct the optimizer and the optional learning-rate scheduler.

    The options are listed in the module description. SGD uses a momentum of
    0.95.

    Args:
        args: Settings (opt, lr, weight_decay, opt_scheduler and the
            scheduler settings).
        params: Model parameters.

    Returns:
        (scheduler or None, optimizer).

    Used by: train.
    """
    trainable_params = filter(lambda parameter: parameter.requires_grad, params)
    weight_decay = args.weight_decay

    if args.opt == "adamw":
        optimizer = optim.AdamW(trainable_params, lr=args.lr, weight_decay=weight_decay)
    elif args.opt == "adam":
        optimizer = optim.Adam(trainable_params, lr=args.lr, weight_decay=weight_decay)
    elif args.opt == "radam":
        optimizer = optim.RAdam(trainable_params, lr=args.lr, weight_decay=weight_decay)
    elif args.opt == "sgd":
        optimizer = optim.SGD(
            trainable_params, lr=args.lr, momentum=0.95, weight_decay=weight_decay
        )
    elif args.opt == "rmsprop":
        optimizer = optim.RMSprop(
            trainable_params, lr=args.lr, weight_decay=weight_decay
        )
    elif args.opt == "adagrad":
        optimizer = optim.Adagrad(
            trainable_params, lr=args.lr, weight_decay=weight_decay
        )
    else:
        raise ValueError(f"Unsupported optimizer: {args.opt}")

    if args.opt_scheduler == "none":
        scheduler = None
    elif args.opt_scheduler == "step":
        scheduler = optim.lr_scheduler.StepLR(
            optimizer, step_size=args.opt_decay_step, gamma=args.opt_decay_rate
        )
    elif args.opt_scheduler == "cos":
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=getattr(args, "opt_restart", None) or args.epochs,
            eta_min=getattr(args, "min_lr", 0.0),
        )
    elif args.opt_scheduler == "plateau":
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=args.opt_decay_rate,
            patience=args.opt_decay_step,
            threshold=args.opt_threshold,
            threshold_mode="abs",
            min_lr=getattr(args, "min_lr", 0.0),
        )
    else:
        raise ValueError(f"Unsupported scheduler type: {args.opt_scheduler}")

    return scheduler, optimizer
