from torch.nn import functional as F


def sequence_loss(pred, target, configs):
    """MAU predicts channel-first images directly (patch size 1)."""
    label = slice(*configs["label_idx"])
    return F.mse_loss(pred[:, :, label], target[:, :, label])
