"""Suíte de testes unitários e validação operacional OrePulse Analytics."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pipeline_mining_fleet_analytics import (
    DATASET_CSV,
    MiningPlanConfig,
    answer_business_questions,
    build_mining_dataset,
    classify_availability_tier,
    classify_availability_tiers,
    classify_payload_tier,
    classify_payload_tiers,
    classify_queue_tier,
    classify_queue_tiers,
    compute_executive_kpis,
    generate_visual_reports,
    load_or_generate_dataset,
    responder_pergunta_1,
    responder_pergunta_2,
    simulate_mining_40_plan,
)


def test_config_defaults_and_immutability() -> None:
    """Garante imutabilidade e CAPEX padrão do Plano Mineração 4.0."""
    cfg = MiningPlanConfig()
    assert cfg.capex_fms_por_unidade_rs == 1_650_000.0
    assert cfg.capex_tpms_por_unidade_rs == 980_000.0
    assert cfg.capex_pistas_por_unidade_rs == 1_850_000.0
    with pytest.raises(AttributeError):
        cfg.capex_fms_por_unidade_rs = 500_000.0  # type: ignore[misc]


def test_scalar_and_vectorized_classifiers() -> None:
    """Verifica paridade total entre classificadores escalares e vetorizados."""
    dfs = [64.0, 75.0, 84.9, 85.0, 92.0]
    queues = [2.0, 3.5, 3.6, 6.0, 6.1, 10.0]
    payloads = [88.0, 92.0, 100.0, 108.0, 108.1, 115.0]

    assert [classify_availability_tier(v) for v in dfs] == list(
        classify_availability_tiers(np.array(dfs))
    )
    assert [classify_queue_tier(v) for v in queues] == list(
        classify_queue_tiers(np.array(queues))
    )
    assert [classify_payload_tier(v) for v in payloads] == list(
        classify_payload_tiers(np.array(payloads))
    )


def test_build_mining_dataset_vectorized_integrity() -> None:
    """Valida determinismo, zero nulos e consistência física UF <= DF."""
    df_a = build_mining_dataset(n_units=120, seed=42)
    df_b = build_mining_dataset(n_units=120, seed=42)

    assert df_a.shape == (120, 20)
    assert df_a.isna().sum().sum() == 0
    pd.testing.assert_frame_equal(df_a, df_b)
    assert (
        df_a["utilizacao_fisica_pct"] <= df_a["disponibilidade_fisica_pct"]
    ).all()


def test_calibrated_csv_identities_and_totals() -> None:
    """Valida identidades contábeis e totais físicos do CSV calibrado."""
    assert DATASET_CSV.exists()
    df = load_or_generate_dataset(DATASET_CSV)

    assert df.shape == (500, 20)
    assert df.isna().sum().sum() == 0
    assert int(df["equipamentos_ativos"].sum()) == 5_633
    assert round(df["movimentacao_anual_kt"].sum() / 1000.0, 1) == 1020.5

    dreno_diff = (
        df["dreno_operacional_total_anual_rs"]
        - (
            df["perda_parada_nao_programada_rs"]
            + df["custo_excesso_diesel_fila_pneus_rs"]
        )
    ).abs().max()
    assert dreno_diff == 0


def test_compute_executive_kpis_weighted_and_causal() -> None:
    """Valida KPIs ponderados por massa (kt) e efeito causal FMS + VIMS."""
    df = load_or_generate_dataset(DATASET_CSV)
    kpis = compute_executive_kpis(df)

    assert round(kpis["df_media_pct"], 1) == 78.7
    assert round(kpis["uf_media_pct"], 1) == 74.3
    assert round(kpis["fila_media_min"], 1) == 6.2
    assert round(kpis["custo_c1_medio_rs_t"], 1) == 135.8
    assert round(kpis["dreno_total_rs"] / 1e9, 2) == 3.37
    assert round(kpis["cobertura_fms_pct"], 1) == 37.6
    assert round(kpis["df_com_fms_pct"], 1) == 89.3
    assert round(kpis["df_sem_fms_pct"], 1) == 71.3
    assert round(kpis["fila_com_fms_min"], 1) == 3.1
    assert round(kpis["fila_sem_fms_min"], 1) == 8.3
    assert round(kpis["custo_c1_com_fms_rs_t"], 1) == 95.8
    assert round(kpis["custo_c1_sem_fms_rs_t"], 1) == 163.7


def test_simulate_mining_40_plan_vectorized() -> None:
    """Valida retorno financeiro, DF World-Class (>85%), C1 e payback."""
    df = load_or_generate_dataset(DATASET_CSV)
    summary, sim_df = simulate_mining_40_plan(df)

    assert int(summary["unidades_impactadas"]) == 382
    assert round(summary["economia_fms_rs"] / 1e9, 2) == 1.18
    assert round(summary["economia_tpms_rs"] / 1e6, 2) == 604.66
    assert round(summary["economia_pistas_rs"] / 1e6, 2) == 801.88
    assert round(summary["economia_total_rs"] / 1e9, 2) == 2.59
    assert round(summary["capex_total_rs"] / 1e9, 2) == 1.50
    assert round(summary["ganho_liquido_ano1_rs"] / 1e9, 2) == 1.09
    assert round(summary["payback_meses"], 1) == 7.0
    assert round(summary["roi_ano1_x"], 2) == 1.72
    assert round(summary["df_projetada_pct"], 1) == 86.5
    assert round(summary["custo_c1_projetado_rs_t"], 1) == 119.8
    assert "df_projetada_pct" in sim_df.columns
    assert "custo_c1_projetado_rs_t" in sim_df.columns


def test_question_1_fleet_drain_concentration() -> None:
    """Confirma concentração em Ultra-Class 320t e Convencionais."""
    df = load_or_generate_dataset(DATASET_CSV)
    q1 = responder_pergunta_1(df)

    assert q1.loc[0, "perfil_frota"] == (
        "Caminhões Ultra-Class 320t (Fora-de-Estrada)"
    )
    assert q1.loc[0, "dreno_mi"] == 1246.58
    assert q1.loc[0, "df_media_pct"] == 77.8
    assert q1.loc[1, "perfil_frota"] == (
        "Caminhões Pesados 190t–240t (Convencional)"
    )
    assert q1.loc[1, "dreno_mi"] == 978.94
    assert q1.loc[1, "df_media_pct"] == 72.1


def test_question_2_fms_causal_table() -> None:
    """Confirma efeito causal do FMS + VIMS em DF e fila no britador."""
    df = load_or_generate_dataset(DATASET_CSV)
    q2 = responder_pergunta_2(df)

    sem_fms = q2.loc[~q2["possui_fms_bool"]].iloc[0]
    com_fms = q2.loc[q2["possui_fms_bool"]].iloc[0]
    assert int(com_fms["unidades"]) == 188
    assert int(sem_fms["unidades"]) == 312
    assert com_fms["df_media_pct"] == 89.3
    assert sem_fms["df_media_pct"] == 71.3


def test_answer_business_questions_structure() -> None:
    """Valida retorno estruturado consolidado das 3 perguntas executivas."""
    df = build_mining_dataset(n_units=80, seed=7)
    answers = answer_business_questions(df)

    assert set(answers.keys()) == {
        "pergunta_1_perfis_frota",
        "pergunta_2_prova_causal_fms",
        "pergunta_3_plano_mineracao_40",
    }
    assert isinstance(answers["pergunta_1_perfis_frota"], pd.DataFrame)
    assert isinstance(answers["pergunta_2_prova_causal_fms"], pd.DataFrame)
    assert isinstance(answers["pergunta_3_plano_mineracao_40"], dict)


def test_generate_visual_reports_creates_artifacts(tmp_path: Path) -> None:
    """Valida exportação dos 2 gráficos PNG 300 DPI e HTML Plotly Dark."""
    df = load_or_generate_dataset(DATASET_CSV)
    chart_1, chart_2, html_path = generate_visual_reports(
        df, output_dir=tmp_path
    )

    for artifact in (chart_1, chart_2, html_path):
        assert artifact.exists()
        assert artifact.stat().st_size > 10_000
