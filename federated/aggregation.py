"""Server updates. Keep vision division and Llama scaled addition in their original order."""

import time

import torch


def _vision_mean(updates, count, floating_state=None):
    """Keep per-client division before summing, including for the server second moment."""
    mean = {}
    for update in updates:
        for k, v in update.items():
            if floating_state is not None and not torch.is_floating_point(floating_state[k]):
                continue
            if k in mean:
                mean[k] += v / count
            else:
                mean[k] = v / count
    return mean


def _fedadam_step(model, delta, m, v, server_lr):
    """Apply the original FedAdam rule to the mean client delta on CPU."""
    beta2, tau = 0.98, 0.01
    # A tied Llama embedding and lm_head have two state_dict keys for the same parameter.
    # Compute both from the pre-update weights, then load the state once.
    param_names = {name for name, _ in model.named_parameters(remove_duplicate=False)}
    if not m:
        for k, d in delta.items():
            m[k] = d * 0.1
    else:
        for k, d in delta.items():
            m[k] = 0.9 * m[k] + 0.1 * d
    if not v:
        v = {k: (1 - beta2) * d.mul(d) for k, d in delta.items()}
    else:
        for k, d in delta.items():
            v[k] = beta2 * v[k] + (1 - beta2) * d.mul(d)

    weights = {}
    for k, weight in model.state_dict().items():
        if k in param_names:
            weights[k] = weight + server_lr * m[k] / (v[k].sqrt() + tau)
        else:
            weights[k] = weight + delta[k]
    model.load_state_dict(weights)
    return model.state_dict(), m, v


@torch.no_grad()
def aggregate_vision_fedadam(num_clients, weights, model, momen_m, momen_v, args):
    model.to("cpu")
    delta = _vision_mean(weights, num_clients * args.selection)
    return _fedadam_step(model, delta, momen_m, momen_v, args.server_lr)


@torch.no_grad()
def aggregate_vision_avg(num_clients, weights, model, args):
    model.to("cpu")
    ps_w = {k: v.cpu() for k, v in model.state_dict().items()}
    for name, delta in _vision_mean(weights, num_clients * args.selection, ps_w).items():
        ps_w[name] = ps_w[name] + delta * args.avg_lr
    model.load_state_dict(ps_w)
    return {k: v.cpu() for k, v in model.state_dict().items()}


def aggregate_vision_scaffold(num_clients, weights, model, ps_c, args):
    model.to("cpu")
    deltas, controls = zip(*weights)
    sum_c = _vision_mean(controls, num_clients * args.selection)
    if not ps_c:
        ps_c = {k: torch.zeros_like(v.cpu()) for k, v in model.named_parameters()}
        for k in controls[0]:
            ps_c[k] = sum_c[k]
    else:
        for k in controls[0]:
            ps_c[k] = ps_c[k] + sum_c[k] * args.selection
    ps_w = model.state_dict()
    for k, v in _vision_mean(deltas, num_clients * args.selection).items():
        ps_w[k] = ps_w[k] + v
    model.load_state_dict(ps_w)
    return model.state_dict(), ps_c


def aggregate_vision_adaptive(num_clients, weights, model, momen_m, args, lr):
    model.to("cpu")
    local_steps = [int(result[2]) for result in weights if len(result) == 3]
    momen_v = _vision_mean((result[1] for result in weights), num_clients * args.selection)
    ps_w = model.state_dict()
    for k, v in _vision_mean((result[0] for result in weights), num_clients * args.selection).items():
        momen_m[k] = v / lr
        ps_w[k] = ps_w[k] + v
    model.load_state_dict(ps_w)
    return model.state_dict(), momen_m, momen_v, local_steps


def round_prefix(round_idx):
    return f"[Round {round_idx:03d}]" if round_idx is not None else "[Round ---]"


def print_round_line(round_idx, label, value):
    print(f"{round_prefix(round_idx)} {label:<24}: {value}")


def print_round_time(round_idx, label, seconds):
    print_round_line(round_idx, label, f"{seconds:.4f} s")


def print_round_value(round_idx, label, value, precision=4):
    value_text = "None" if value is None else f"{float(value):.{precision}f}"
    print_round_line(round_idx, label, value_text)


def print_eval_result(round_idx, avg_nll, ppl, tokens, batches):
    print(
        f"{round_prefix(round_idx)} {'global eval':<24}: "
        f"avg_nll={avg_nll:.4f} | ppl={ppl:.4f} | tokens={tokens} | batches={batches}"
    )


def _mean_loss(results, round_idx):
    losses = [r[-1] for r in results if r[-1] is not None]
    loss = sum(losses) / len(losses) if losses else None
    print_round_value(round_idx, "mean client train loss", loss, precision=6)
    return loss


def _llama_mean(updates, reference, scale):
    mean = {k: torch.zeros_like(v) for k, v in reference.items()}
    for update in updates:
        for k, v in update.items():
            mean[k].add_(v.cpu(), alpha=scale)
    return mean


def _apply_llama_delta(model, weights, delta, start, round_idx):
    # Build the next state in the independent delta buffers. Tied weights must read the same old value.
    for name, update in delta.items():
        update.add_(weights[name])
    model.load_state_dict(delta)
    print_round_time(round_idx, "aggregation time", time.time() - start)
    return {k: v.cpu() for k, v in model.state_dict().items()}


@torch.no_grad()
def aggregate_llama_avg(num_clients, weights, model, round_idx=None, *, selection):
    start = time.time()
    loss = _mean_loss(weights, round_idx)
    state = {k: v.cpu() for k, v in model.state_dict().items()}
    delta = _llama_mean((r[0] for r in weights), state, 1.0 / (num_clients * selection))
    return _apply_llama_delta(model, state, delta, start, round_idx), loss


@torch.no_grad()
def aggregate_llama_fedadam(num_clients, results, model, momen_m, momen_v, args, round_idx=None):
    start = time.time()
    loss = _mean_loss(results, round_idx)
    state = model.to("cpu").state_dict()
    delta = _llama_mean((r[0] for r in results), state, 1.0 / (num_clients * args.selection))
    weights, momen_m, momen_v = _fedadam_step(model, delta, momen_m, momen_v, args.server_lr)
    print_round_time(round_idx, "aggregation time", time.time() - start)
    return weights, momen_m, momen_v, loss


@torch.no_grad()
def aggregate_llama_scaffold(num_clients, results, model, ps_c, round_idx=None, *, selection):
    start = time.time()
    loss = _mean_loss(results, round_idx)
    state = model.to("cpu").state_dict()
    scale = 1.0 / (num_clients * selection)
    delta = _llama_mean((r[0] for r in results), state, scale)

    if ps_c is None:
        ps_c = {}
    sum_c = {}
    for _, send_ci, _ in results:
        for k, v in send_ci.items():
            if k not in sum_c:
                sum_c[k] = torch.zeros_like(v.cpu())
            sum_c[k].add_(v.cpu(), alpha=scale)
    for k, v in sum_c.items():
        if k not in ps_c:
            ps_c[k] = torch.zeros_like(v)
        ps_c[k].add_(v, alpha=selection)

    return _apply_llama_delta(model, state, delta, start, round_idx), ps_c, loss


@torch.no_grad()
def aggregate_llama_adaptive(num_clients, results, model, momen_m, lr, round_idx=None, *, selection):
    start = time.time()
    loss = _mean_loss(results, round_idx)
    state = model.to("cpu").state_dict()
    scale = 1.0 / (num_clients * selection)
    delta = _llama_mean((r[0] for r in results), state, scale)
    averaged_v = {k: torch.zeros_like(v) for k, v in state.items()}
    for _, local_v, _, _ in results:
        if not local_v:
            continue
        for k, v in local_v.items():
            if k in averaged_v:
                averaged_v[k].add_(v.cpu(), alpha=scale)

    for k, v in delta.items():
        momen_m[k] = torch.zeros_like(v) if lr == 0 else v / lr
    weights = _apply_llama_delta(model, state, delta, start, round_idx)
    return weights, momen_m, averaged_v, [int(r[2]) for r in results], loss
