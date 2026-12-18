"""OrePulse Analytics — Pipeline de Inteligência em Mineração & Frota Pesada.

Analisa 500 unidades operacionais de lavra e frota fora-de-estrada em 5
complexos minerários brasileiros, respondendo a 3 perguntas críticas de negócio
alinhadas às práticas do IBRAM, ANM e à Regra 10/10/20 de pneus OTR.

Stack: Python >= 3.11 | Pandas | NumPy | Seaborn (300 DPI) | Plotly (HTML)
Padrão de código: PEP 8.
"""

from __future__ import annotations

import io
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import seaborn as sns

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
elif isinstance(getattr(sys.stdout, "buffer", None), io.BufferedWriter):
    sys.stdout = io.TextIOWrapper(
        sys.stdout.buffer, encoding="utf-8", errors="replace"
    )

OUTPUT_DIR: Path = Path("relatorios_mineracao_orepulse")
DATASET_CSV: Path = Path("dataset_mineracao_frota_custo_c1.csv")
RANDOM_SEED: int = 42

DF_WORLD_CLASS_PCT: float = 85.0
DF_CRITICAL_PCT: float = 75.0
QUEUE_OPTIMAL_MIN: float = 3.5
QUEUE_BOTTLENECK_MIN: float = 6.0
PAYLOAD_MIN_PCT: float = 92.0
PAYLOAD_MAX_OTR_PCT: float = 108.0


@dataclass(frozen=True)
class MiningPlanConfig:
    """Parâmetros de CAPEX por unidade elegível para o Plano Mineração 4.0."""

    capex_fms_por_unidade_rs: float = 1_650_000.0
    capex_tpms_por_unidade_rs: float = 980_000.0
    capex_pistas_por_unidade_rs: float = 1_850_000.0


def classify_availability_tier(df_pct: float) -> str:
    """Classifica a Disponibilidade Física (DF %) conforme meta World-Class."""
    if df_pct >= DF_WORLD_CLASS_PCT:
        return "World-Class (>= 85%)"
    if df_pct >= DF_CRITICAL_PCT:
        return "Atenção (75%–85%)"
    return "Crítico (< 75%)"


def classify_availability_tiers(
    df_values: pd.Series | np.ndarray,
) -> np.ndarray:
    """Classificação vetorizada da Disponibilidade Física (DF %)."""
    vals = np.asarray(df_values, dtype=float)
    return np.select(
        [vals >= DF_WORLD_CLASS_PCT, vals >= DF_CRITICAL_PCT],
        ["World-Class (>= 85%)", "Atenção (75%–85%)"],
        default="Crítico (< 75%)",
    )


def classify_queue_tier(queue_min: float) -> str:
    """Classifica o tempo médio de fila em britadores e escavadeiras."""
    if queue_min <= QUEUE_OPTIMAL_MIN:
        return "Fluida (<= 3,5 min)"
    if queue_min <= QUEUE_BOTTLENECK_MIN:
        return "Moderada (3,5–6,0 min)"
    return "Gargalo (> 6,0 min)"


def classify_queue_tiers(queue_values: pd.Series | np.ndarray) -> np.ndarray:
    """Classificação vetorizada do tempo de fila em britadores."""
    vals = np.asarray(queue_values, dtype=float)
    return np.select(
        [vals <= QUEUE_OPTIMAL_MIN, vals <= QUEUE_BOTTLENECK_MIN],
        ["Fluida (<= 3,5 min)", "Moderada (3,5–6,0 min)"],
        default="Gargalo (> 6,0 min)",
    )


def classify_payload_tier(payload_pct: float) -> str:
    """Aplica a Regra 10/10/20 de fabricantes OTR para fator de carga."""
    if payload_pct < PAYLOAD_MIN_PCT:
        return "Subcarregado (< 92%)"
    if payload_pct <= PAYLOAD_MAX_OTR_PCT:
        return "Faixa Ideal (92%–108%)"
    return "Sobrecarga 10/10/20 (> 108%)"


def classify_payload_tiers(
    payload_values: pd.Series | np.ndarray,
) -> np.ndarray:
    """Classificação vetorizada do fator de carga (Regra 10/10/20)."""
    vals = np.asarray(payload_values, dtype=float)
    return np.select(
        [vals < PAYLOAD_MIN_PCT, vals <= PAYLOAD_MAX_OTR_PCT],
        ["Subcarregado (< 92%)", "Faixa Ideal (92%–108%)"],
        default="Sobrecarga 10/10/20 (> 108%)",
    )


def build_mining_dataset(
    n_units: int = 500,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Gera base sintética vetorizada e determinística de unidades de lavra."""
    rng = np.random.default_rng(seed)

    comp_names = np.array(
        [
            "Quadrilátero Ferrífero (MG)",
            "Corredor Bauxita & Alumínio (PA/MA)",
            "Cinturão do Cobre Salobo (PA)",
            "Complexo Níquel & Polimetálicos (GO/BA)",
            "Carajás Norte & S11D (PA)",
        ]
    )
    comp_probs = np.array([0.25, 0.20, 0.19, 0.16, 0.20])
    comp_fms = np.array([0.24, 0.22, 0.36, 0.19, 0.68])
    comp_df_d = np.array([-4.2, -3.6, -1.4, -4.8, 3.1])
    comp_fila_d = np.array([1.5, 1.2, 0.5, 1.6, -1.2])
    comp_dmt = np.array([5.4, 5.1, 6.2, 5.8, 3.9])
    comp_c1 = np.array([118.0, 114.0, 109.0, 124.0, 88.0])
    comp_preco = np.array([395.0, 365.0, 460.0, 430.0, 445.0])

    flt_names = np.array(
        [
            "Caminhões Pesados 190t–240t (Convencional)",
            "Caminhões Ultra-Class 320t (Fora-de-Estrada)",
            "Escavadeiras Hidráulicas & Shovels",
            "Perfuratrizes & Carregadeiras de Frente",
            "Frota Autônoma AHS & Despacho Elétrico",
        ]
    )
    flt_probs = np.array([0.28, 0.26, 0.18, 0.14, 0.14])
    flt_fms_d = np.array([-0.10, 0.04, 0.00, -0.06, 0.58])
    flt_df = np.array([76.2, 79.4, 78.0, 77.1, 88.6])
    flt_mov = np.array([1650.0, 2450.0, 1920.0, 1280.0, 2680.0])
    flt_equip = np.array([14.0, 12.0, 8.0, 10.0, 11.0])
    flt_pay_d = np.array([5.2, 3.4, 1.2, -2.5, -1.0])

    c_idx = rng.choice(len(comp_names), size=n_units, p=comp_probs)
    f_idx = rng.choice(len(flt_names), size=n_units, p=flt_probs)

    fms_prob = np.clip(comp_fms[c_idx] + flt_fms_d[f_idx], 0.08, 0.96)
    has_fms = (rng.random(n_units) < fms_prob).astype(int)
    fms_bool = has_fms.astype(bool)

    equip = np.maximum(
        5, np.rint(flt_equip[f_idx] * rng.uniform(0.78, 1.22, size=n_units))
    ).astype(int)
    mov_kt = np.rint(
        flt_mov[f_idx] * rng.uniform(0.76, 1.24, size=n_units)
    ).astype(int)
    dmt_km = np.round(
        np.clip(
            comp_dmt[c_idx] + rng.uniform(-1.2, 1.2, size=n_units), 2.2, 8.8
        ),
        1,
    )

    df_pct = np.round(
        np.clip(
            flt_df[f_idx]
            + comp_df_d[c_idx]
            + np.where(fms_bool, 8.8, -4.4)
            + rng.uniform(-4.2, 4.2, size=n_units),
            61.5,
            95.2,
        ),
        1,
    )
    uf_raw = np.round(
        np.clip(
            df_pct
            - 3.8
            + np.where(fms_bool, 2.4, -2.6)
            + rng.uniform(-2.1, 2.1, size=n_units),
            54.0,
            92.8,
        ),
        1,
    )
    uf_pct = np.minimum(uf_raw, df_pct)

    is_ahs = flt_names[f_idx] == "Frota Autônoma AHS & Despacho Elétrico"
    fila_min = np.round(
        np.clip(
            np.where(fms_bool, 2.8, 7.1)
            + comp_fila_d[c_idx]
            + np.where(is_ahs, -0.9, 0.3)
            + rng.uniform(-1.45, 1.45, size=n_units),
            1.4,
            12.6,
        ),
        1,
    )
    payload_pct = np.round(
        np.clip(
            100.5
            + np.where(fms_bool, 0.0, flt_pay_d[f_idx])
            + (rng.random(n_units) - 0.46) * np.where(fms_bool, 9.5, 19.5),
            84.5,
            117.8,
        ),
        1,
    )

    overload_ex = np.maximum(0.0, payload_pct - 105.0)
    queue_ex = np.maximum(0.0, fila_min - 3.5)
    diesel_l = np.round(
        np.clip(
            112.0
            + queue_ex * 9.8
            + overload_ex * 3.1
            + np.where(fms_bool, -9.5, 11.2)
            + (dmt_km - 4.5) * 2.4
            + rng.uniform(-7.0, 7.0, size=n_units),
            92.0,
            218.0,
        ),
        2,
    )
    c1_rs_t = np.round(
        np.clip(
            comp_c1[c_idx]
            + np.maximum(0.0, 88.0 - df_pct) * 1.45
            + queue_ex * 2.9
            + overload_ex * 1.5
            + np.where(fms_bool, -14.5, 9.8)
            + rng.uniform(-5.5, 5.5, size=n_units),
            68.5,
            178.0,
        ),
        1,
    )

    saleable = 0.38
    receita_rs = np.rint(mov_kt * 1000 * saleable * comp_preco[c_idx]).astype(
        int
    )
    gap_df = np.maximum(0.01, (88.5 - df_pct) / 100.0)
    margin_t = np.maximum(85.0, comp_preco[c_idx] - c1_rs_t * 1.65)
    perda_parada = np.rint(
        mov_kt * 1000 * saleable * gap_df * margin_t * 0.42
    ).astype(int)

    diesel_extra = np.maximum(0.0, diesel_l - 108.0) * mov_kt * dmt_km * 0.19
    tire_pen = np.select(
        [payload_pct > 108.0, payload_pct < 92.0],
        [
            equip * 195_000.0 * (1.0 + (payload_pct - 108.0) * 0.08),
            equip * 72_000.0,
        ],
        default=equip * 28_000.0,
    )
    custo_diesel_pneus = np.rint(diesel_extra * 6.15 + tire_pen).astype(int)
    dreno_total = perda_parada + custo_diesel_pneus
    id_unidades = np.array([f"MNA-{2001 + idx}" for idx in range(n_units)])

    return pd.DataFrame(
        {
            "id_unidade": id_unidades,
            "complexo_minerario": comp_names[c_idx],
            "perfil_frota": flt_names[f_idx],
            "equipamentos_ativos": equip,
            "movimentacao_anual_kt": mov_kt,
            "dmt_media_km": dmt_km,
            "disponibilidade_fisica_pct": df_pct,
            "utilizacao_fisica_pct": uf_pct,
            "tier_disponibilidade": classify_availability_tiers(df_pct),
            "tempo_fila_britador_min": fila_min,
            "tier_fila_ciclo": classify_queue_tiers(fila_min),
            "fator_carga_payload_pct": payload_pct,
            "tier_payload": classify_payload_tiers(payload_pct),
            "consumo_diesel_l_kt_km": diesel_l,
            "custo_caixa_c1_rs_t": c1_rs_t,
            "possui_fms_telemetria_preditiva": has_fms,
            "receita_mineral_anual_rs": receita_rs,
            "perda_parada_nao_programada_rs": perda_parada,
            "custo_excesso_diesel_fila_pneus_rs": custo_diesel_pneus,
            "dreno_operacional_total_anual_rs": dreno_total,
        }
    )


def load_or_generate_dataset(csv_path: Path = DATASET_CSV) -> pd.DataFrame:
    """Carrega o CSV calibrado sem sobrescrevê-lo ou gera base vetorizada."""
    if csv_path.exists():
        df = pd.read_csv(csv_path)
    else:
        df = build_mining_dataset()

    df["possui_fms_telemetria_preditiva"] = df[
        "possui_fms_telemetria_preditiva"
    ].astype(int)
    df["tier_disponibilidade"] = classify_availability_tiers(
        df["disponibilidade_fisica_pct"]
    )
    df["tier_fila_ciclo"] = classify_queue_tiers(df["tempo_fila_britador_min"])
    df["tier_payload"] = classify_payload_tiers(df["fator_carga_payload_pct"])
    return df


def compute_executive_kpis(df: pd.DataFrame) -> Dict[str, float]:
    """Calcula KPIs ponderados por massa movimentada (kt) e provas causais."""
    weights = df["movimentacao_anual_kt"].to_numpy(dtype=float)
    fms_mask = df["possui_fms_telemetria_preditiva"].astype(bool)
    fms_df = df.loc[fms_mask]
    man_df = df.loc[~fms_mask]

    return {
        "total_unidades": float(len(df)),
        "movimentacao_total_kt": float(weights.sum()),
        "df_media_pct": float(
            np.average(df["disponibilidade_fisica_pct"], weights=weights)
        ),
        "uf_media_pct": float(
            np.average(df["utilizacao_fisica_pct"], weights=weights)
        ),
        "fila_media_min": float(
            np.average(df["tempo_fila_britador_min"], weights=weights)
        ),
        "custo_c1_medio_rs_t": float(
            np.average(df["custo_caixa_c1_rs_t"], weights=weights)
        ),
        "dreno_total_rs": float(df["dreno_operacional_total_anual_rs"].sum()),
        "cobertura_fms_pct": float(fms_mask.mean() * 100.0),
        "df_com_fms_pct": float(
            np.average(
                fms_df["disponibilidade_fisica_pct"],
                weights=fms_df["movimentacao_anual_kt"],
            )
        ),
        "df_sem_fms_pct": float(
            np.average(
                man_df["disponibilidade_fisica_pct"],
                weights=man_df["movimentacao_anual_kt"],
            )
        ),
        "fila_com_fms_min": float(
            np.average(
                fms_df["tempo_fila_britador_min"],
                weights=fms_df["movimentacao_anual_kt"],
            )
        ),
        "fila_sem_fms_min": float(
            np.average(
                man_df["tempo_fila_britador_min"],
                weights=man_df["movimentacao_anual_kt"],
            )
        ),
        "custo_c1_com_fms_rs_t": float(
            np.average(
                fms_df["custo_caixa_c1_rs_t"],
                weights=fms_df["movimentacao_anual_kt"],
            )
        ),
        "custo_c1_sem_fms_rs_t": float(
            np.average(
                man_df["custo_caixa_c1_rs_t"],
                weights=man_df["movimentacao_anual_kt"],
            )
        ),
    }


def simulate_mining_40_plan(
    df: pd.DataFrame,
    cfg: MiningPlanConfig = MiningPlanConfig(),
) -> Tuple[Dict[str, float], pd.DataFrame]:
    """Simula de forma vetorizada o Plano Mineração 4.0 (3 alavancas)."""
    df_orig = df["disponibilidade_fisica_pct"].to_numpy(dtype=float)
    fila_orig = df["tempo_fila_britador_min"].to_numpy(dtype=float)
    c1_orig = df["custo_caixa_c1_rs_t"].to_numpy(dtype=float)
    payload = df["fator_carga_payload_pct"].to_numpy(dtype=float)
    diesel = df["consumo_diesel_l_kt_km"].to_numpy(dtype=float)
    dmt = df["dmt_media_km"].to_numpy(dtype=float)
    perda_parada = df["perda_parada_nao_programada_rs"].to_numpy(dtype=float)
    custo_dp = df["custo_excesso_diesel_fila_pneus_rs"].to_numpy(dtype=float)
    fms_bool = df["possui_fms_telemetria_preditiva"].astype(bool).to_numpy()
    weights = df["movimentacao_anual_kt"].to_numpy(dtype=float)

    df_proj = df_orig.copy()
    c1_proj = c1_orig.copy()

    # Alavanca 1: Despacho Dinâmico FMS + Telemetria Preditiva VIMS
    e1 = (~fms_bool) & ((df_proj < 83.0) | (fila_orig > 4.5))
    gain_df_1 = np.minimum(9.5, np.maximum(2.5, (88.0 - df_proj) * 0.62))
    df_proj = np.where(e1, np.minimum(92.5, df_proj + gain_df_1), df_proj)
    c1_proj = np.where(e1, np.maximum(76.0, c1_proj - 11.5), c1_proj)
    econ_fms = float(
        np.where(e1, perda_parada * 0.44 + custo_dp * 0.28, 0.0).sum()
    )

    # Alavanca 2: Controle de Payload 10/10/20 + TPMS Térmico OTR
    e2 = (payload > 105.0) | (payload < 92.0) | (diesel > 145.0)
    gain_df_2 = np.where(payload > 108.0, 2.4, 1.1)
    df_proj = np.where(e2, np.minimum(93.5, df_proj + gain_df_2), df_proj)
    c1_proj = np.where(e2, np.maximum(74.0, c1_proj - 7.8), c1_proj)
    econ_tpms = float(
        np.where(e2, custo_dp * 0.46 + perda_parada * 0.14, 0.0).sum()
    )

    # Alavanca 3: Reforma de Pistas de Rolamento + Overhaul Preventivo
    e3 = (df_orig < 78.0) | (dmt >= 5.5)
    gain_df_3 = np.minimum(6.2, np.maximum(1.8, (86.0 - df_proj) * 0.48))
    df_proj = np.where(e3, np.minimum(94.0, df_proj + gain_df_3), df_proj)
    c1_proj = np.where(e3, np.maximum(72.0, c1_proj - 6.4), c1_proj)
    econ_pistas = float(
        np.where(e3, perda_parada * 0.29 + custo_dp * 0.17, 0.0).sum()
    )

    capex_total = float(
        e1.sum() * cfg.capex_fms_por_unidade_rs
        + e2.sum() * cfg.capex_tpms_por_unidade_rs
        + e3.sum() * cfg.capex_pistas_por_unidade_rs
    )
    econ_total = econ_fms + econ_tpms + econ_pistas
    impacted = int((e1 | e2 | e3).sum())

    summary = {
        "df_projetada_pct": float(np.average(df_proj, weights=weights)),
        "custo_c1_projetado_rs_t": float(np.average(c1_proj, weights=weights)),
        "economia_fms_rs": econ_fms,
        "economia_tpms_rs": econ_tpms,
        "economia_pistas_rs": econ_pistas,
        "economia_total_rs": econ_total,
        "capex_total_rs": capex_total,
        "ganho_liquido_ano1_rs": econ_total - capex_total,
        "payback_meses": (
            (capex_total / econ_total) * 12.0 if econ_total > 0 else 0.0
        ),
        "roi_ano1_x": econ_total / capex_total if capex_total > 0 else 0.0,
        "unidades_impactadas": float(impacted),
    }

    sim_df = df.copy()
    sim_df["df_projetada_pct"] = df_proj
    sim_df["custo_c1_projetado_rs_t"] = c1_proj
    return summary, sim_df


def responder_pergunta_1(df: pd.DataFrame) -> pd.DataFrame:
    """Pergunta 1: Concentração de dreno e DF ponderada por perfil frota."""
    work = df.copy()
    work["w_df"] = (
        work["disponibilidade_fisica_pct"] * work["movimentacao_anual_kt"]
    )
    resumo = work.groupby("perfil_frota", as_index=False).agg(
        unidades=("id_unidade", "count"),
        movimentacao_kt=("movimentacao_anual_kt", "sum"),
        dreno_rs=("dreno_operacional_total_anual_rs", "sum"),
        w_df=("w_df", "sum"),
    )
    resumo["dreno_mi"] = (resumo["dreno_rs"] / 1_000_000.0).round(2)
    resumo["df_media_pct"] = (
        resumo["w_df"] / resumo["movimentacao_kt"]
    ).round(1)
    return (
        resumo[
            ["perfil_frota", "unidades", "movimentacao_kt", "df_media_pct", "dreno_mi"]
        ]
        .sort_values("dreno_mi", ascending=False)
        .reset_index(drop=True)
    )


def responder_pergunta_2(df: pd.DataFrame) -> pd.DataFrame:
    """Pergunta 2: Prova causal FMS + Telemetria Preditiva (ponderado kt)."""
    work = df.copy()
    work["possui_fms_bool"] = work["possui_fms_telemetria_preditiva"].astype(
        bool
    )
    w = work["movimentacao_anual_kt"].astype(float)
    work["w_df"] = work["disponibilidade_fisica_pct"] * w
    work["w_fila"] = work["tempo_fila_britador_min"] * w
    work["w_c1"] = work["custo_caixa_c1_rs_t"] * w
    resumo = work.groupby("possui_fms_bool", as_index=False).agg(
        unidades=("id_unidade", "count"),
        movimentacao_kt=("movimentacao_anual_kt", "sum"),
        w_df=("w_df", "sum"),
        w_fila=("w_fila", "sum"),
        w_c1=("w_c1", "sum"),
    )
    resumo["df_media_pct"] = (
        resumo["w_df"] / resumo["movimentacao_kt"]
    ).round(1)
    resumo["fila_media_min"] = (
        resumo["w_fila"] / resumo["movimentacao_kt"]
    ).round(1)
    resumo["custo_c1_medio_rs_t"] = (
        resumo["w_c1"] / resumo["movimentacao_kt"]
    ).round(1)
    return (
        resumo[
            [
                "possui_fms_bool",
                "unidades",
                "df_media_pct",
                "fila_media_min",
                "custo_c1_medio_rs_t",
            ]
        ]
        .sort_values("possui_fms_bool")
        .reset_index(drop=True)
    )


def responder_pergunta_3(
    df: pd.DataFrame,
    cfg: MiningPlanConfig = MiningPlanConfig(),
) -> Dict[str, float]:
    """Pergunta 3: ROI, payback e novo C1 do Plano Mineração 4.0."""
    summary, _ = simulate_mining_40_plan(df, cfg=cfg)
    return summary


def answer_business_questions(
    df: pd.DataFrame,
    cfg: MiningPlanConfig = MiningPlanConfig(),
) -> Dict[str, Any]:
    """Consolida as respostas analíticas para a Diretoria de Operações."""
    return {
        "pergunta_1_perfis_frota": responder_pergunta_1(df),
        "pergunta_2_prova_causal_fms": responder_pergunta_2(df),
        "pergunta_3_plano_mineracao_40": responder_pergunta_3(df, cfg=cfg),
    }


def generate_visual_reports(
    df: pd.DataFrame,
    output_dir: Path = OUTPUT_DIR,
) -> Tuple[Path, Path, Path]:
    """Exporta 2 gráficos Seaborn (300 DPI) e 1 mapa interativo Plotly HTML."""
    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    # Gráfico 1: Dreno Operacional Anual & DF Ponderada por Perfil de Frota
    fleet_agg = responder_pergunta_1(df)
    fig1, ax1 = plt.subplots(figsize=(12.0, 5.8))
    sns.barplot(
        data=fleet_agg,
        y="perfil_frota",
        x="dreno_mi",
        hue="perfil_frota",
        palette="Oranges_r",
        legend=False,
        ax=ax1,
    )
    ax1.set_xlim(0, float(fleet_agg["dreno_mi"].max()) * 1.42)
    for idx, row in fleet_agg.iterrows():
        ax1.text(
            float(row["dreno_mi"]) + 18.0,
            idx,
            f"R$ {row['dreno_mi']:.1f}M  ({row['df_media_pct']:.1f}% DF)",
            va="center",
            fontsize=9.5,
            fontweight="bold",
            color="#1e293b",
        )
    ax1.set_title(
        "OrePulse: Dreno Operacional Anual por Perfil de Frota (R$ Milhões)",
        fontsize=12.5,
        fontweight="bold",
        pad=14,
    )
    ax1.set_xlabel("Dreno Operacional Anual (R$ Milhões)", fontsize=11)
    ax1.set_ylabel("")
    fig1.tight_layout()
    chart_1 = output_dir / "01_dreno_por_perfil_frota.png"
    fig1.savefig(chart_1, dpi=300)
    plt.close(fig1)

    # Gráfico 2: Boxplots pareados — Prova Causal FMS + VIMS
    df_plot = df.copy()
    df_plot["Operação"] = np.where(
        df_plot["possui_fms_telemetria_preditiva"].astype(bool),
        "Com FMS + VIMS",
        "Despacho Fixo",
    )
    op_order = ["Despacho Fixo", "Com FMS + VIMS"]

    fig2, axes = plt.subplots(1, 2, figsize=(12.5, 5.5))
    sns.boxplot(
        data=df_plot,
        x="Operação",
        y="disponibilidade_fisica_pct",
        hue="Operação",
        order=op_order,
        hue_order=op_order,
        palette={"Com FMS + VIMS": "#10B981", "Despacho Fixo": "#EA580C"},
        legend=False,
        ax=axes[0],
    )
    axes[0].axhline(
        DF_WORLD_CLASS_PCT,
        color="#059669",
        linestyle="--",
        linewidth=1.6,
        label="Meta World-Class (85%)",
    )
    axes[0].set_title(
        "Disponibilidade Física (DF %)", fontsize=12, fontweight="bold"
    )
    axes[0].set_xlabel("")
    axes[0].set_ylabel("DF (%)")
    axes[0].legend(loc="lower right")

    sns.boxplot(
        data=df_plot,
        x="Operação",
        y="tempo_fila_britador_min",
        hue="Operação",
        order=op_order,
        hue_order=op_order,
        palette={"Com FMS + VIMS": "#10B981", "Despacho Fixo": "#DC2626"},
        legend=False,
        ax=axes[1],
    )
    axes[1].axhline(
        QUEUE_BOTTLENECK_MIN,
        color="#B91C1C",
        linestyle="--",
        linewidth=1.6,
        label="Gargalo Crítico (6,0 min)",
    )
    axes[1].set_title(
        "Tempo de Fila no Britador (min/ciclo)", fontsize=12, fontweight="bold"
    )
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Minutos / ciclo")
    axes[1].legend(loc="upper right")

    fig2.tight_layout()
    chart_2 = output_dir / "02_prova_causal_fms_df_fila.png"
    fig2.savefig(chart_2, dpi=300, bbox_inches="tight")
    plt.close(fig2)

    # Gráfico 3: Mapa interativo Plotly Dark
    fig_plotly = px.scatter(
        df_plot,
        x="tempo_fila_britador_min",
        y="disponibilidade_fisica_pct",
        size="dreno_operacional_total_anual_rs",
        color="Operação",
        hover_name="id_unidade",
        hover_data=[
            "complexo_minerario",
            "perfil_frota",
            "custo_caixa_c1_rs_t",
        ],
        color_discrete_map={
            "Com FMS + VIMS": "#10B981",
            "Despacho Fixo": "#EA580C",
        },
        title=(
            "OrePulse — Mapa Interativo: Fila no Britador × "
            "Disponibilidade Física (DF %)"
        ),
        labels={
            "tempo_fila_britador_min": "Tempo de Fila no Britador (min)",
            "disponibilidade_fisica_pct": "Disponibilidade Física (%)",
        },
        template="plotly_dark",
    )
    fig_plotly.add_hline(
        y=DF_WORLD_CLASS_PCT,
        line_dash="dash",
        line_color="#10B981",
        annotation_text="Meta World-Class: 85% DF",
    )
    fig_plotly.add_vline(
        x=QUEUE_BOTTLENECK_MIN,
        line_dash="dash",
        line_color="#F59E0B",
        annotation_text="Gargalo Fila: 6,0 min",
    )
    html_path = output_dir / "03_mapa_risco_frota_interativo.html"
    fig_plotly.write_html(str(html_path), include_plotlyjs="cdn")
    return chart_1, chart_2, html_path


def main() -> None:
    """Executa o pipeline completo e imprime o diagnóstico executivo."""
    df = load_or_generate_dataset()
    kpis = compute_executive_kpis(df)
    plan, _ = simulate_mining_40_plan(df)
    generate_visual_reports(df, OUTPUT_DIR)

    print("=" * 78)
    print("OREPULSE ANALYTICS — DIAGNÓSTICO DE FROTA PESADA & CUSTO CAIXA C1")
    print("=" * 78)
    print(
        f"Unidades: {int(kpis['total_unidades'])} | Massa: "
        f"{kpis['movimentacao_total_kt'] / 1000.0:.1f} Mt/ano | Dreno: "
        f"R$ {kpis['dreno_total_rs'] / 1e9:.2f} Bi/ano"
    )
    print(
        f"DF Média: {kpis['df_media_pct']:.1f}% -> "
        f"{plan['df_projetada_pct']:.1f}% | C1: "
        f"R$ {kpis['custo_c1_medio_rs_t']:.1f} -> "
        f"R$ {plan['custo_c1_projetado_rs_t']:.1f}/t"
    )
    print(
        f"Plano Mineração 4.0 -> Economia: "
        f"R$ {plan['economia_total_rs'] / 1e9:.2f} Bi | CAPEX: "
        f"R$ {plan['capex_total_rs'] / 1e9:.2f} Bi | Payback: "
        f"{plan['payback_meses']:.1f}m | ROI: {plan['roi_ano1_x']:.2f}x"
    )
    print(f"Artefatos visuais salvos em: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
