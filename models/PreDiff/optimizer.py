import torch


def build_optimizer(model, configs, *, with_epoch_scheduler=True):
    optimizer_name = configs.get("optimizer", "adamw").lower()
    learning_rate = configs.get("learning_rate", 1e-4)
    weight_decay = configs.get("weight_decay", 1e-5)

    params = (parameter for parameter in model.parameters() if parameter.requires_grad)
    optimizer_cls = torch.optim.Adam if optimizer_name == "adam" else torch.optim.AdamW
    optimizer = optimizer_cls(params, lr=learning_rate, weight_decay=weight_decay)

    if not with_epoch_scheduler:
        return optimizer, None
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=int(configs.get("scheduler_T_max", max(1, configs.get("epoch", 300)))),
    )
    return optimizer, scheduler
