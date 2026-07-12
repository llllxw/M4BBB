import torch


def _normalize_diagnostics(diagnostics):
    if diagnostics is None:
        return None
    normalized = {}
    for name, value in diagnostics.items():
        if value is None:
            continue
        tensor = value.detach().cpu()
        if tensor.dim() == 2 and tensor.size(-1) == 1:
            tensor = tensor.view(-1)
        normalized[name] = tensor
    return normalized


def training_classing(model, data_loader, optimizer, criterion, device, scheduler=None, grad_clip_norm=None, ema=None):
    model.train()
    total_loss = []
    for _, data in enumerate(data_loader):
        data = data.to(device)
        y = data.y.view(-1, 1).to(device)  # (b, 1)
        optimizer.zero_grad()
        output, _ = model(data)
        loss = criterion(output, y)
        total_loss.append(loss.item())
        loss.backward()
        if grad_clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        if ema is not None:
            ema.update(model)
    return sum(total_loss) / len(total_loss)

def evaluate_test_scores(model, data_loader, criterion, device):
    model.eval()
    total_loss = []
    total_preds = []
    total_labels = []
    
    with torch.no_grad():
        for data in data_loader:
            data = data.to(device)
            y = data.y.view(-1, 1).to(device)
            y_pred, _ = model(data)
            total_loss.append(criterion(y_pred, y).item())
            pred_scores = torch.sigmoid(y_pred).view(-1).cpu()
            targets = y.view(-1).cpu()
            total_preds.append(pred_scores)
            total_labels.append(targets)

    if not total_loss:
        raise RuntimeError("Evaluation received an empty data loader.")

    total_preds = torch.cat(total_preds, dim=0).numpy()
    total_labels = torch.cat(total_labels, dim=0).numpy()
    return sum(total_loss) / len(total_loss), total_labels.flatten(), total_preds.flatten()


def evaluate_test_scores_with_gates(model, data_loader, criterion, device):
    model.eval()
    total_loss = []
    total_preds = []
    total_labels = []
    total_gates = []
    diagnostic_mode = None

    with torch.no_grad():
        for data in data_loader:
            data = data.to(device)
            y = data.y.view(-1, 1).to(device)
            y_pred, _ = model(data)
            gate_weights = getattr(model, "last_gate_weights", None)
            fusion_diagnostics = _normalize_diagnostics(getattr(model, "last_fusion_diagnostics", None))
            if gate_weights is not None:
                if diagnostic_mode is None:
                    diagnostic_mode = "gates"
                elif diagnostic_mode != "gates":
                    raise RuntimeError("Mixed diagnostic modes encountered during evaluation.")
            elif fusion_diagnostics is not None:
                if diagnostic_mode is None:
                    diagnostic_mode = "hierarchical"
                    total_gates = {name: [] for name in fusion_diagnostics}
                elif diagnostic_mode != "hierarchical":
                    raise RuntimeError("Mixed diagnostic modes encountered during evaluation.")
            else:
                raise RuntimeError("Model did not expose fusion diagnostics. Check BrainPenetrationNet.forward().")

            total_loss.append(criterion(y_pred, y).item())
            pred_scores = torch.sigmoid(y_pred).view(-1).cpu()
            targets = y.view(-1).cpu()
            total_preds.append(pred_scores)
            total_labels.append(targets)
            if diagnostic_mode == "gates":
                total_gates.append(gate_weights.detach().cpu())
            else:
                for name, value in fusion_diagnostics.items():
                    total_gates[name].append(value)

    if not total_loss:
        raise RuntimeError("Evaluation received an empty data loader.")

    total_preds = torch.cat(total_preds, dim=0).numpy()
    total_labels = torch.cat(total_labels, dim=0).numpy()
    if diagnostic_mode == "gates":
        total_gates = torch.cat(total_gates, dim=0).numpy()
    else:
        total_gates = {
            name: torch.cat(chunks, dim=0).numpy()
            for name, chunks in total_gates.items()
        }
    return sum(total_loss) / len(total_loss), total_labels.flatten(), total_preds.flatten(), total_gates
