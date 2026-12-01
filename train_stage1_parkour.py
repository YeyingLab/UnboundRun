"""Parkour causal teacher with the same first-frame global style conditioning."""
from train_stage0_ref_magpie import main

if __name__ == '__main__':
    main(stage=1, dataset='parkour_v3')
