"""Tensor contract shared by the two independent FlowCast stages."""


def validate_data_config(configs):
    start, end = configs.label_idx
    inputs, outputs = list(configs.in_category), list(configs.out_category)
    if not 0 <= start < end <= len(inputs) or inputs[start:end] != outputs:
        raise ValueError("FlowCast requires label_idx to select out_category from in_category in order")
    if min(*configs.total_seq, configs.test_seq) < 1:
        raise ValueError("FlowCast history and forecast windows must be nonempty")


def target_fields(frames, configs):
    if frames.shape[2] == len(configs.out_category):
        return frames
    if frames.shape[2] != len(configs.in_category):
        raise ValueError("FlowCast target must have all input variables or only the configured output variables")
    start, end = configs.label_idx
    return frames[:, :, start:end]
