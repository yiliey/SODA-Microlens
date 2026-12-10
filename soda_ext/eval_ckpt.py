"""Evaluate saved checkpoints without training (project addition).

Usage (same data/model args as train.py, plus):
  python eval_ckpt.py ... --finetune_token_ckpt TOK.pth --finetune_rec_ckpt REC.pth [--constrained True] [--eval_dump_dir DIR]
Prints the original metrics and the per-group table for valid and test.
"""
from datetime import datetime
from utils import *
from trainer import Trainer
import time as _time   # after the star import: utils exports a function named time

if __name__ == "__main__":
    args, config = parse_args()
    args.now = 'eval_' + datetime.now().strftime('%Y-%m-%d_%H:%M:%S')
    set_seed(config['seed'])
    trainer = Trainer(args, config)
    trainer.token_model, trainer.rec_model = get_ckpt(trainer.token_model, trainer.rec_model,
                                                      args.finetune_token_ckpt, args.finetune_rec_ckpt, args)
    trainer.generate_code()
    print(f"constrained={args.constrained}  unique codes in trie={trainer.trie.n_items_unique}")
    for name, dl in [('Validation', trainer.validation_dataloader), ('Test', trainer.test_dataloader)]:
        t0 = _time.time()
        rec, ndcg = trainer.evaluate(dl)
        print(f"          {name} Metrics ({_time.time() - t0:.0f}s):")
        for k in args.topk_list:
            print(f"            NDCG@{k}: {ndcg[f'NDCG@{k}']:.4f} | Recall@{k}: {rec[f'Recall@{k}']:.4f}")
