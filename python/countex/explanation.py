import torch
import torch.nn.functional as F


LR = 1e-2
PAPER_LR = 1e-10
MAX_ITERATIONS = 100
ALPHA = 0.1
BETA = 0.1


def explain(z, f_top, directions, target, lr = LR):
    """
    Optimise the concept importance scores w for one image:
        L_total = CE(f_top(z + w V), y_t) + ALPHA * (||w||_1 + ||w||_2) + BETA * MSE(z, z + w V)
    with SGD, stopping as soon as the prediction becomes the target class.

    :param z: image embedding in the CLIP latent space, shape (1, d)
    :param f_top: function mapping an embedding to logits
    :param directions: concept direction bank V_CLIP, shape (N, d)
    :param target: index of the target class y_t
    :param lr: SGD learning rate
    :return: (w, number of SGD steps taken, whether the prediction reached the target)
    """

    w = torch.zeros(len(directions), device = z.device, requires_grad = True)
    optimizer = torch.optim.SGD([w], lr = lr)
    target = torch.tensor([target], device = z.device)

    for iteration in range(MAX_ITERATIONS + 1):
        perturbed = z + w @ directions
        logits = f_top(perturbed)
        reached = logits.argmax(dim = 1).item() == target.item()
        if reached or iteration == MAX_ITERATIONS:
            break

        loss = (F.cross_entropy(logits, target) + ALPHA * (w.norm(p = 1) + w.norm(p = 2)) + BETA * F.mse_loss(perturbed, z))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    return w.detach(), iteration, reached
