import time
import math

import torch
import torch.nn as nn


def _run_epoch(model, loader, criterion, device, optimiser=None, clip=5.0):

    training = optimiser is not None
    model.train(training)

    total_loss, total_tokens = 0.0, 0

    with torch.set_grad_enabled(training):
        for inputs, targets, lengths in loader:
            inputs  = inputs.to(device)
            targets = targets.to(device)

            logits, _ = model(inputs)        # (B, T, V)
            B, T, V   = logits.shape

            # CrossEntropyLoss expects (N, C) and (N,) so we flatten the
            # batch and time dimensions together.
            loss = criterion(
                logits.reshape(B * T, V),
                targets.reshape(B * T)
            )

            if training:
                optimiser.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), clip)
                optimiser.step()

            # Weight this batch's loss by the number of real (non-pad) tokens
            n = sum(lengths)
            total_loss   += loss.item() * n
            total_tokens += n

    return total_loss / max(total_tokens, 1)


def train_model(model, train_loader, val_loader,
                num_epochs, lr, device, pad_idx,
                patience=15, verbose=True):
    """
    Full training loop with Adam, a learning rate scheduler, and early stopping.
    """
    # ignore_index ensures PAD positions don't contribute to the loss,
    # which would otherwise dilute the gradient from real characters.
    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)
    optimiser = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimiser, mode='min', factor=0.5, patience=5,
    )

    history    = {'train': [], 'val': []}
    best_loss  = float('inf')
    best_state = None
    no_improve = 0

    for epoch in range(1, num_epochs + 1):
        t0  = time.time()
        tr  = _run_epoch(model, train_loader, criterion, device, optimiser)
        val = _run_epoch(model, val_loader,   criterion, device)
        scheduler.step(val)

        history['train'].append(tr)
        history['val'].append(val)

        if verbose:
            # Clamp val before exp() to avoid overflow when loss is very high
            # in early epochs (e.g. epoch 1 loss ~2.7 -> perplexity ~15).
            print(f"Epoch {epoch:3d}/{num_epochs} | "
                  f"train: {tr:.4f}  val: {val:.4f}  "
                  f"ppl: {math.exp(min(val, 20)):.2f}  "
                  f"({time.time()-t0:.1f}s)")

        if val < best_loss:
            best_loss  = val
            # Clone the state dict so subsequent updates don't overwrite it.
            # A shallow reference would just track the latest weights.
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                if verbose:
                    print(f"  -> Early stop at epoch {epoch} "
                          f"(best val: {best_loss:.4f})")
                break

    # Restore the checkpoint that had the lowest validation loss
    if best_state:
        model.load_state_dict(best_state)

    return history


# ----------------------
# Evaluation metrics
# ----------------------

def novelty_rate(generated, training_set):
    """
    Fraction of generated names that do not appear in the training set.
    A model that just memorises and reproduces training names would score 0.
    A model that generalises well to new combinations should score close to 1.
    """
    train_lower = {n.lower() for n in training_set}
    novel = sum(1 for n in generated if n.lower() not in train_lower)
    return novel / max(len(generated), 1)


def diversity(generated):
    """
    Fraction of generated names that are unique.
    """
    if not generated:
        return 0.0
    return len({n.lower() for n in generated}) / len(generated)


def evaluate_model(model, vocab, training_names, device,
                   num_generate=500, temperature=0.8,
                   label='model', verbose=True):
    """
    Generate num_generate names and report novelty, diversity, and avg length.
    """
    raw   = model.generate(
        sos_idx=vocab.SOS_IDX, eos_idx=vocab.EOS_IDX,
        max_len=20, temperature=temperature,
        device=device, num_names=num_generate,
    )

    # Decode and drop any empty strings (model emitted EOS immediately)
    names = [vocab.decode(s) for s in raw]
    names = [n for n in names if n]

    nov = novelty_rate(names, training_names)
    div = diversity(names)
    avg = sum(len(n) for n in names) / max(len(names), 1)

    if verbose:
        print(f"\n{'='*50}")
        print(f"  Model        : {label}")
        print(f"  Generated    : {num_generate}  (kept {len(names)} non-empty)")
        print(f"  Novelty Rate : {nov:.4f}  ({nov*100:.1f}% new names)")
        print(f"  Diversity    : {div:.4f}  ({div*100:.1f}% unique)")
        print(f"  Avg length   : {avg:.2f} chars")
        print(f"\n  Sample names:")
        for n in names[:20]:
            print(f"    • {n.capitalize()}")
        print(f"{'='*50}\n")

    return {'label': label, 'novelty': nov,
            'diversity': div, 'avg_len': avg, 'names': names}
