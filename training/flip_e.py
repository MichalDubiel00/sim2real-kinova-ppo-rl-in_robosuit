"""Train an E variant from the C checkpoint. Usage: python -m training.flip_e E0."""
import yaml

from training.flip_train import CONFIG, main


def plan():
    return yaml.safe_load((CONFIG / 'flip_e.yaml').read_text())


def precision_cost(a, cfg):
    """Terminal contact cost at physical activation, prior to reward normalisation."""
    if not cfg or not a['pressed']:
        return 0.
    if not a['fresh_latch']:
        return cfg['stale']
    if 'centre_bonus' in cfg:
        # Continuous over a 10 mm band. Even a rim press keeps its original task bonus.
        centre = max(0., min(1., .5 + (cfg['radius_mm'] - a['latch_radius_mm']) / 10.))
        return -(cfg['centre_bonus'] * centre + cfg['tip_weight'] * a['tip_pad_share'])
    return (cfg['off_tip'] * (1. - a['tip_pad_share'])
            + cfg.get('axis_90', 0.) * a['latch_axis_deg'] / 90.
            + cfg.get('centre_edge', 0.) * min(1., a['latch_radius_mm'] / 22.)**2)


if __name__ == '__main__':
    main(plan())
