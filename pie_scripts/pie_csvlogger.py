#!/usr/bin/env python
"""Run the `pie` CLI with a local CSVLogger instead of wandb.

PIE hardcodes WandbLogger, which needs an account and network. Swapping it here rather
than editing site-packages keeps the installed env untouched. Everything downstream is
logger-agnostic: build_trainer only checks `is not None`, and the post-fit wandb.finish()
is gated on isinstance(logger, WandbLogger).
"""
import os
import sys

from lightning.pytorch.loggers import CSVLogger

import pie.train as T
from pie.cli import main


def _csv_logger(cfg, run_dir, run_id=None):
    return CSVLogger(save_dir=str(run_dir), name="", version="csv", flush_logs_every_n_steps=50)


T._make_logger = _csv_logger
# run_train calls require_env("WANDB_ENTITY","WANDB_PROJECT") before the logger is built;
# nothing reads these once _make_logger is replaced.
os.environ.setdefault("WANDB_ENTITY", "unused-csvlogger")
os.environ.setdefault("WANDB_PROJECT", "unused-csvlogger")
os.environ.setdefault("WANDB_MODE", "disabled")

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
