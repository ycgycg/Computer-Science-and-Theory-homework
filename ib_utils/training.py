import torch


def evaluate(model, test_loader, device, loss_fn, verbose=True):
    """Average loss and accuracy (%) of `model` on `test_loader`."""
    model.eval()
    test_loss = 0.0
    correct = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)[0]
            test_loss += loss_fn(output, target).item() * data.size(0)
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()

    total = len(test_loader.dataset)
    test_loss /= total
    accuracy = 100.0 * correct / total
    if verbose:
        print(
            f"\nTest set: Average loss: {test_loss:.4f}, "
            f"Accuracy: {correct}/{total} ({accuracy:.2f}%)\n"
        )
    return test_loss, accuracy
