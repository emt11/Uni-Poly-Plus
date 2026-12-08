"""Preserve the registered PT gradient norm reduction across model devices."""
import torch


@torch.no_grad()
def clip_grad_norm(parameters):
    parameters = list(parameters)
    gradients = [parameter.grad for parameter in parameters if parameter.grad is not None]
    if len({gradient.device for gradient in gradients}) <= 1:
        return torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)

    primary = gradients[0].device
    groups = {}
    for index, gradient in enumerate(gradients):
        indices, tensors = groups.setdefault((gradient.device, gradient.dtype), ([], []))
        indices.append(index)
        tensors.append(gradient)
    norms = [None] * len(gradients)
    for indices, tensors in groups.values():
        local = torch.stack(torch._foreach_norm(tensors, 2.)).to(primary, non_blocking=True)
        for index, norm in zip(indices, local.unbind(), strict=True):
            norms[index] = norm
    # A device-grouped reduction would move the 3D norms out of their parameter order.
    total_norm = torch.linalg.vector_norm(torch.stack(norms), 2.)
    if not torch.isfinite(total_norm):
        raise FloatingPointError('nonfinite PT gradient norm')
    torch.nn.utils.clip_grads_with_norm_(parameters, 1., total_norm)
    return total_norm
