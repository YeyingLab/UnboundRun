"""Parkour consistency distillation with whitebox, first RGB style frame and prompt."""
from train_stage2_ref_magpie import main

if __name__ == '__main__':
    main(dataset='parkour_v3')
