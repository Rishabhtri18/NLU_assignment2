import random
import torch

from dataset import load_names, CharVocab, make_loader
from models  import VanillaRNN, BidirectionalLSTM, AttentionRNN
from train   import train_model, evaluate_model

# Fixed seeds so results are reproducible across runs on the same machine.
# Note: exact reproducibility also requires deterministic CUDA ops if using GPU.
random.seed(42)
torch.manual_seed(42)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# All tuneable settings in one place — easier to run experiments by
# changing values here rather than hunting through the code.
HP = {
    'names_file'  : 'TrainingNames.txt',
    'val_split'   : 0.10,          # 10% held out for validation
    'batch_size'  : 32,
    'embed_dim'   : 64,            # character embedding size
    'hidden_size' : 256,           # RNN/LSTM hidden units
    'attn_dim'    : 128,           # attention alignment layer size
    'num_epochs'  : 80,            # upper bound; early stopping usually kicks in first
    'lr'          : 0.001,
    'patience'    : 15,            # early stopping patience (epochs)
    'num_generate': 500,           # names to generate per model for evaluation
    'temperature' : 0.8,           # sampling temperature at generation time
}


def model_summary(model, name):
    """Print a compact summary — enough for the report's hyperparameter table."""
    print(f"\n{'─'*52}")
    print(f"  Model      : {name}")
    print(f"  Parameters : {model.count_parameters():,}")
    print(f"  Hidden     : {model.hidden_size}   Layers: {model.num_layers}")
    print(f"{'─'*52}")


def main():
    # data preparation
    print(f"\n[1] Loading '{HP['names_file']}' ...")
    all_names = load_names(HP['names_file'])
    print(f"    Loaded {len(all_names)} names")

    # Vocabulary is built from all names (train + val) so the character set
    # is complete. The val names are never used for gradient updates.
    vocab = CharVocab(all_names)
    print(f"\n[2] {vocab}")

    # Shuffle before splitting so val set isn't biased toward names that
    # happen to appear at the end of the file (e.g., all female names).
    random.shuffle(all_names)
    n_val       = max(1, int(len(all_names) * HP['val_split']))
    val_names   = all_names[:n_val]
    train_names = all_names[n_val:]
    print(f"\n[3] Train/Val split: {len(train_names)} / {len(val_names)}")

    train_loader = make_loader(train_names, vocab, HP['batch_size'], shuffle=True)
    val_loader   = make_loader(val_names,   vocab, HP['batch_size'], shuffle=False)

    # model instantiation
    # Each model gets the same embed_dim and hidden_size so parameter counts
    # are comparable and differences in metrics reflect architecture, not capacity.

    rnn_model = VanillaRNN(
        vocab.vocab_size, HP['embed_dim'], HP['hidden_size'],
        num_layers=2, dropout=0.3,
    ).to(DEVICE)

    # num_layers is fixed at 1 inside BidirectionalLSTM — the kwarg is accepted
    # for consistency but has no effect. See the class docstring for the reason.
    blstm_model = BidirectionalLSTM(
        vocab.vocab_size, HP['embed_dim'], HP['hidden_size'],
        num_layers=1, dropout=0.4,
    ).to(DEVICE)

    attn_model = AttentionRNN(
        vocab.vocab_size, HP['embed_dim'], HP['hidden_size'],
        attn_dim=HP['attn_dim'], dropout=0.3,
    ).to(DEVICE)

    print("\n[4] Model summaries:")
    model_summary(rnn_model,   "Vanilla RNN")
    model_summary(blstm_model, "Bidirectional LSTM")
    model_summary(attn_model,  "Attention RNN")

    # training 
    def run_training(model, label):
        """Small wrapper to avoid repeating the same train_model call three times."""
        print(f"\n{'='*52}\n  TRAINING: {label}\n{'='*52}")
        return train_model(
            model, train_loader, val_loader,
            num_epochs=HP['num_epochs'],
            lr=HP['lr'],
            device=DEVICE,
            pad_idx=vocab.PAD_IDX,
            patience=HP['patience'],
            verbose=True,
        )

    run_training(rnn_model, "Vanilla RNN")
    torch.save(rnn_model.state_dict(), 'vanilla_rnn.pt')
    print("  Saved -> vanilla_rnn.pt")

    run_training(blstm_model, "Bidirectional LSTM")
    # Must call this after training and before generate() — copies the
    # forward-direction weights from blstm into gen_lstm.
    blstm_model.prepare_for_generation()
    torch.save(blstm_model.state_dict(), 'blstm.pt')
    print("  Saved -> blstm.pt")

    run_training(attn_model, "Attention RNN")
    torch.save(attn_model.state_dict(), 'attention_rnn.pt')
    print("  Saved -> attention_rnn.pt")

    # evaluation
    results = {}
    for model, label, key in [
        (rnn_model,   'VanillaRNN',   'rnn'),
        (blstm_model, 'BLSTM',        'blstm'),
        (attn_model,  'AttentionRNN', 'attn'),
    ]:
        results[key] = evaluate_model(
            model, vocab, all_names, DEVICE,
            num_generate=HP['num_generate'],
            temperature=HP['temperature'],
            label=label, verbose=True,
        )

    # comparison table
    print("\n" + "="*58)
    print("  COMPARISON TABLE")
    print("="*58)
    print(f"  {'Model':<18} {'Novelty':>10} {'Diversity':>10} {'AvgLen':>8}")
    print("  " + "-"*54)
    for r in results.values():
        print(f"  {r['label']:<18} {r['novelty']:>9.4f}  "
              f"{r['diversity']:>9.4f}  {r['avg_len']:>7.2f}")
    print("="*58)

    # Save the generated names for qualitative inspection and the report.
    for r in results.values():
        fname = f"generated_{r['label'].lower()}.txt"
        with open(fname, 'w') as f:
            f.write('\n'.join(n.capitalize() for n in r['names']))
        print(f"  Saved -> {fname}")

    print("\nDone.")


if __name__ == '__main__':
    main()
