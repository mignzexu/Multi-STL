from torch.nn import functional as F


def sequence_loss(pred, target, configs):
    """Supervise each one-step prediction, including transitions in the history."""
    channels = len(configs["in_category"])
    start, end = configs["label_idx"]
    if start != 0 or end != channels:
        layout = (configs["patch_size"] ** 2, channels)
        pred = pred.unflatten(-1, layout)[..., start:end]
        target = target.unflatten(-1, layout)[..., start:end]
    return F.mse_loss(pred, target) + F.l1_loss(pred, target)
