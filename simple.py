import torch
import einops
import numpy as np

from typing import Callable

from utils import orthogonalize, dualize_linear

class MLP(torch.nn.Module):
    def __init__(
        self,
        d_in: int,
        d_out: int,
        d_model: int,
        n_layers: int,
        residual: int,
        bias: bool,
        nonlinearity: Callable[torch.Tensor, torch.Tensor],  # can be identity
        noise: bool,
        noise_rms_norm: float,
    ):
        super().__init__()

        self.d_in = d_in
        self.d_out = d_out
        self.d_model = d_model
        self.n_layers = n_layers
        self.residual = residual
        self.bias = bias
        self.nonlinearity = nonlinearity

        self.noise = noise
        self.noise_rms_norm = noise_rms_norm

        self.intro = torch.nn.Linear(d_in, d_model, bias=bias)
        self.linears = [
            torch.nn.Linear(d_model, d_model, bias=bias)
            for i in range(n_layers)
        ]
        self.outro = torch.nn.Linear(d_model, d_out, bias=bias)

        self.unit_rms_to_rms_norm_init()
    
    def linear_to_unit_rms_to_rms_norm(self, linear):
        linear.weight.data = dualize_linear(linear.weight.data)

    def unit_rms_to_rms_norm_init(self):
        self.linear_to_unit_rms_to_rms_norm(self.intro)
        for linear in self.linears:
            self.linear_to_unit_rms_to_rms_norm(linear)
        self.linear_to_unit_rms_to_rms_norm(self.outro)

    def generate_noise(self, x):
        """
        Given x of shape [batch, repeat, d_in], where the middle dim is a repeated dim,
        return noise of shape [layer, batch, repeat, model_dim].
        """
        batch, repeat, dim = x.shape
        noise = torch.randn(self.n_layers, batch, repeat, self.d_model).sign_()
        return noise * self.noise_rms_norm
    
    def forward(self, x):
        # generate noise in advance
        use_noise_bool = self.noise and self.training
        noise = int(use_noise_bool) * self.generate_noise(x)

        acts = torch.zeros_like(noise)
        x = self.intro(x)
        for i, linear in enumerate(self.linears):
            # The setup here is to ask, how could we update the weight matrix
            # to simulate whatever was the most helpful noise we could find?
            acts[i] = x
            x = x + noise[i]

            if self.residual:
                x = (1 - 1/self.n_layers) * x + (1/self.n_layers) * self.nonlinearity(linear(x))
            else:
                x = self.nonlinearity(linear(x))
        x = self.outro(x)

        return x, acts, noise


def create_synthetic_dataloader(d_in: int, d_out: int, n_samples: int, batch_size: int, repeat_count: int):
    dataset = SyntheticDataset(d_in, d_out, n_samples, batch_size, repeat_count)
    return torch.utils.data.DataLoader(dataset, batch_size=None, shuffle=True)

def create_synthetic_data(d_in: int, d_out: int, n_samples: int, batch_size: int, repeat_count: int):
    inputs = torch.randn(n_samples, d_in)
    outputs = torch.randn(n_samples, d_out)
    return inputs, outputs

def get_batch(inputs, targets, batch_size, repeat_count, idx):
    """Usage: batch_inputs, batch_targets, idx, shuffle = get_batch(inputs, outputs, batch_size, repeat_count, idx)"""
    num_batches_available = inputs.shape[0] // batch_size
    inputs = inputs[idx * batch_size : (idx+1) * batch_size].repeat(repeat_count, 1)
    targets = targets[idx * batch_size : (idx+1) * batch_size].repeat(repeat_count, 1)
    inputs = einops.rearrange(inputs, "(repeat_count batch) d -> batch repeat_count d", repeat_count=repeat_count)
    targets = einops.rearrange(targets, "(repeat_count batch) d -> batch repeat_count d", repeat_count=repeat_count)
    return inputs, targets, (idx + 1) % num_batches_available, (idx + 1) == num_batches_available

def get_permuted(inputs, targets):
    """Shuffle under a common permutation."""
    n_samples = inputs.shape[0]
    permutation = np.random.permutation(n_samples)
    return inputs[permutation], targets[permutation]

def least_squares(x, b, regularization_term: float):
    """Returns argmin_A || Ax - b ||_2^2 where x, b have shape [..., batch, dim]"""
    dim = x.shape[-1]
    prefactor = torch.linalg.inv(x.mT @ x + dim * regularization_term * torch.eye(dim))
    analytical_solution = prefactor @ x.mT @ b
    return analytical_solution

def loss_function(pred, targets):
    """Shape for pred and targets is [batch_size, repeat_count, d_out]"""
    return (pred - targets).square().mean(dim=-1)

def get_weight_update_from_best_noise(pred, targets, acts, noise, regularization_term=1e-6):
    """
    Shape for pred and targets is [batch_size, repeat_count, d_out]
    Shape for noise is [n_layers, batch_size, repeat_count, d_model]
    Shape for acts is [n_layers, batch_size, repeat_count, d_model]
    Select argmax noise along the repeat_count axis.
    """
    fine_grain_loss = (pred - targets).square().mean(dim=-1) # shape [batch_size, repeat_count]
    best_perturbation_idx = torch.argmin(fine_grain_loss, dim=-1) # shape [batch_size]
    
    # For each layer and batch index, select out the best perturbation index
    n_layers, batch_size, repeat_count, d_model = noise.shape
    layer_indices = torch.arange(n_layers)[:, None] # shape [n_layers, 1]
    batch_indices = torch.arange(batch_size)[None, :] # shape [1, batch_size]
    best_update_direction = noise[layer_indices, batch_indices, best_perturbation_idx, :] # shape [n_layers, batch_size, d_model]
    acts_from_best_idx = acts[layer_indices, batch_indices, best_perturbation_idx, :] # shape [n_layers, batch_size, d_model]

    # For each layer i, there's a least squares problem over the batches:
    #   argmin_{\Delta W_i} || \Delta W_i act_i - noise_i ||_2^2
    # We may or may not need to dualize, because we're already doing a duality-like operation.
    delta_W = least_squares(
        acts_from_best_idx, best_update_direction, regularization_term=regularization_term
    ) # shape [n_layers, d_model, d_model]
    return delta_W


def train(
    model,
    inputs,
    targets,
    batch_size,
    repeat_count,
    optimizer,
    steps: int,
    lr,
    regularization_term=0.001,
    dualize=False,
):
    if optimizer == "adamw":
        opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95))

    log_interval = 200
    batch_idx = 0
    losses = []
    for step in range(steps+1):
        inputs_batch, targets_batch, batch_idx, do_shuffle = get_batch(inputs, targets, batch_size, repeat_count, batch_idx)
        if do_shuffle:
            inputs, targets = get_permuted(inputs, targets)

        pred, acts, noise = model(inputs_batch)
        loss = (pred - targets_batch).square().mean()
        losses.append(loss.item())
        if optimizer == "adamw":
            model.zero_grad()
            loss.backward()
            opt.step()
        elif optimizer == "noise":
            delta_W = get_weight_update_from_best_noise(
                pred=pred,
                targets=targets_batch,
                acts=acts,
                noise=noise,
                regularization_term=regularization_term,
            )
            for i, linear in enumerate(model.linears):
                if dualize:
                    delta_W[i] = dualize_linear(delta_W[i])
                linear.weight.data.add_(delta_W[i], alpha=lr)
        else:
            raise ValueError(f"Unrecognized optimizer strategy: {optimizer}")
        
        if step % log_interval == 0:
            print(f"Step {step}, loss {np.array(losses[-log_interval:]).mean():.3f}")
    
    return losses

def set_determinism(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)


if __name__ == "__main__":
    set_determinism()

    d_in = 128
    d_out = 32
    d_model = 64
    n_layers = 2
    nonlinearity = torch.nn.functional.relu
    residual = True
    bias = False
    noise = True
    
    noise_rms_norm = 1e-1
    model = MLP(
        d_in=d_in,
        d_out=d_out,
        d_model=d_model,
        n_layers=n_layers,
        residual=residual,
        bias=bias,
        nonlinearity=nonlinearity,
        noise=noise,
        noise_rms_norm=noise_rms_norm,
    )
    print(f"Model has {sum(p.numel() for p in model.parameters())} parameters")

    n_samples = 2**10
    batch_size = 8
    repeat_count = 64  # perturbation_batch_size
    inputs, targets = create_synthetic_data(
        d_in=d_in,
        d_out=d_out,
        n_samples=n_samples,
        batch_size=batch_size,
        repeat_count=repeat_count,
    )

    lr = 1e-2
    steps = 2000
    optimizer = "noise"  # "adamw" or "noise"
    regularization_term = 1e-6
    dualize = True
    results = train(
        model=model,
        inputs=inputs,
        targets=targets,
        batch_size=batch_size,
        repeat_count=repeat_count,
        optimizer=optimizer,
        steps=steps,
        lr=lr,
        regularization_term=regularization_term,
        dualize=dualize,
    )