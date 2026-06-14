from arcjepa.env.synthetic import SyntheticArcEnv, make_game_ids, human_baselines
from arcjepa.agents import RandomAgent, FrameChangeAgent
from arcjepa.evaluation import evaluate, generalization_gap_report


def test_evaluate_returns_rhae(tiny_cfg):
    ids = make_game_ids(["nav", "collect"], 2, 0)
    env = SyntheticArcEnv(tiny_cfg.grid, tiny_cfg.action, ids)
    hb = human_baselines(tiny_cfg.grid, tiny_cfg.action, ids, num_levels=2)
    results, report = evaluate(env, RandomAgent(tiny_cfg.action), ids, num_levels=2,
                               max_actions=30, human_baselines=hb)
    assert len(results) == len(ids) * 2
    assert "rhae_total" in report and 0.0 <= report["rhae_total"] <= 1.0
    assert "success_rate" in report


def test_generalization_gap_report(tiny_cfg):
    rep = generalization_gap_report(tiny_cfg.grid, tiny_cfg.action,
                                    FrameChangeAgent(tiny_cfg.action),
                                    n_games=2, num_levels=2, max_actions=30)
    for k in ("rhae_iid", "rhae_ood", "rhae_gap", "success_iid", "success_ood"):
        assert k in rep
    # gap is defined as iid - ood
    assert abs(rep["rhae_gap"] - (rep["rhae_iid"] - rep["rhae_ood"])) < 1e-6
