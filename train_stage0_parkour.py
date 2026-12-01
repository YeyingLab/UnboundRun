"""Parkour bidirectional teacher: whitebox video + first RGB style image + prompt."""
from train_stage0_ref_magpie import main

if __name__ == '__main__':
    main(stage=0, dataset='parkour_v3')
