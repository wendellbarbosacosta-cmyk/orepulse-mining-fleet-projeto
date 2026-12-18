# ⛏️ OrePulse Analytics — Mineração, Frota Fora-de-Estrada & Custo Caixa C1

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Pandas](https://img.shields.io/badge/Pandas-Vectorized-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![NumPy](https://img.shields.io/badge/NumPy-1.26%2B-013243?style=for-the-badge&logo=numpy&logoColor=white)](https://numpy.org/)
[![Seaborn](https://img.shields.io/badge/Seaborn-300%20DPI%20Charts-4C72B0?style=for-the-badge)](https://seaborn.pydata.org/)
[![Plotly](https://img.shields.io/badge/Plotly-Interactive%20Fleet%20Map-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)](https://plotly.com/)
[![Pytest](https://img.shields.io/badge/Pytest-10%2F10%20Passed-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white)](./tests/test_mining_fleet_analytics.py)
[![CI Pipeline](https://github.com/wendellbarbosacosta-cmyk/orepulse-mining-fleet-projeto/actions/workflows/ci.yml/badge.svg)](https://github.com/wendellbarbosacosta-cmyk/orepulse-mining-fleet-projeto/actions/workflows/ci.yml)
![IBRAM ANM](https://img.shields.io/badge/IBRAM%20%7C%20ANM-Mining%20%26%20OTR-EA580C?style=for-the-badge)
![PEP 8](https://img.shields.io/badge/Code%20Style-PEP%208-10B981?style=for-the-badge)

> **Segmento de Mercado:** Mineração de Grande Porte, Gestão de Frota Pesada (Caminhões 190t–320t & Escavadeiras) e Beneficiamento Mineral  
> **Frameworks & Normas:** Benchmarks **IBRAM / ANM**, **Disponibilidade Física (DF >= 85%)**, **Custo Caixa C1 (R$/t)** e **Regra 10/10/20 de Pneus OTR**  
> **Stack Técnica:** Python 3.11+ (`Pandas`, `NumPy`, `Seaborn 300 DPI`, `Plotly HTML`, `Pytest`) · 100% Vetorizado & aderente à **PEP 8**

---

## 1. Contexto do Problema de Negócio

Em operações de lavra a céu aberto de **Minério de Ferro, Cobre, Bauxita e Níquel**, o transporte fora-de-estrada (*Load & Haul*) representa até **55% do Custo Caixa C1** de uma mina. Quando a **Disponibilidade Física (DF)** cai abaixo do patamar World-Class (`85%`), filas excedem `6 min/ciclo` nos britadores primários e caminhões operam em **Sobrecarga OTR (> 108% do payload nominal)**, a mineradora perde milhões de toneladas faturáveis enquanto queima diesel em marcha lenta e destrói pneus gigantes (`59/80R63`).

A auditoria do **OrePulse Analytics** consolidou **500 unidades operacionais de lavra e frota** (`MNA-2001` a `MNA-2500`), totalizando **5.633 equipamentos pesados ativos**, **1.020,5 milhões de toneladas/ano** movimentadas e **R$ 161,88 bilhões/ano** em receita mineral atribuída em **5 complexos minerários brasileiros**.

---

## 2. KPIs Principais Analisados (Baseline Auditado)

| Indicador Executivo (KPI) | Baseline Atual | Meta / Benchmark | Diagnóstico de Negócio |
| :--- | :---: | :---: | :--- |
| **Disponibilidade Física (DF)** | **78,7%** | `>= 85,0%` (World-Class) | **271 unidades críticas (< 75%)** travam a produção |
| **Utilização Física (UF)** | **74,3%** | `>= 82,0%` | Perda por fila em britador e troca de turno |
| **Dreno Operacional Anual** | **R$ 3,37 Bi/ano** | Minimizar | **R$ 2,68 Bi** (79,7%) paradas + **R$ 685,05M** (20,3%) diesel/pneus OTR |
| **Tempo de Fila no Britador** | **6,2 min/ciclo** | `<= 3,5 min` | **302 unidades** em gargalo severo (`> 6,0 min`) |
| **Custo Caixa C1 Médio** | **R$ 135,8 / t** | `<= R$ 95,0 / t` | Spread de **+R$ 44,4/t** frente ao benchmark Carajás |
| **Fator de Carga (Payload)** | **103,0%** | `92% – 108%` (10/10/20) | **94 unidades em Sobrecarga OTR (> 108%)** |
| **Consumo Específico Diesel** | **149,81 L/kt·km** | `<= 110 L/kt·km` | Queima excessiva em filas e rampas degradadas |
| **Cobertura FMS + VIMS** | **37,6%** | `>= 80,0%` | Apenas **188 de 500 unidades** com despacho dinâmico |

---

## 3. Storytelling Executivo — Respondendo às 3 Perguntas Críticas

### Pergunta Crítica 1: Onde está concentrado o dreno de R$ 3,37 Bi/ano?
- **Concentração por Frota:** Os **Caminhões Ultra-Class 320t** (**R$ 1,25 Bi/ano**, DF `77,8%`) e **Caminhões Pesados 190t–240t Convencionais** (**R$ 978,94M/ano**, DF `72,1%`) concentram **66,1% de todo o dreno operacional**, em forte contraste com o benchmark **Frota Autônoma AHS & Despacho Elétrico** (`91,5% DF`, apenas `R$ 160,69M`).
- **Concentração por Complexo Minerário:** **Cinturão do Cobre Salobo (PA)** (`R$ 816,06M`), **Complexo Níquel & Polimetálicos (GO/BA)** (`R$ 757,26M`, DF `74,4%`, C1 `R$ 158,7/t`) e **Quadrilátero Ferrífero (MG)** (`R$ 751,44M`, fila `7,2 min`) respondem por **69,1% das perdas**, enquanto **Carajás Norte & S11D (PA)** opera como referência nacional (`86,4% DF`, `3,4 min` de fila e C1 de `R$ 91,4/t`).

### Pergunta Crítica 2: Qual a prova causal do FMS + Telemetria Preditiva e da Regra 10/10/20?
- **Efeito FMS + Telemetria Preditiva (VIMS):** As 188 unidades com despacho dinâmico alcançam **89,3% de DF contra 71,3%** nas operações manuais (**+18,0 p.p.**), derrubam o tempo de fila de **8,3 para 3,1 min/ciclo (-5,2 min)** e cortam o Custo Caixa C1 em **-R$ 67,9/t** (`R$ 95,8/t vs R$ 163,7/t`).
- **Efeito Gargalo de Fila (> 6 min):** Unidades congestionadas consomem **180,65 L/kt·km de diesel contra 102,92 L/kt·km** em operações fluidas (**+75,5%** de desperdício energético em marcha lenta).
- **Efeito Sobrecarga OTR 10/10/20 (> 108%):** A sobrecarga eleva o custo anual de pneus gigantes e diesel em **5,3x** (**R$ 4,00M/unidade vs R$ 0,76M/unidade** dentro da faixa ideal `92%–108%`).

### Pergunta Crítica 3: Qual plano de investimentos leva a DF para >= 85% com maior retorno no Ano 1?
O **Plano Mineração 4.0 (Completo)** atua sobre **382 unidades elegíveis** com 3 frentes sinérgicas:
1. **Despacho Dinâmico FMS + Telemetria Preditiva VIMS:** recupera **R$ 1,18 Bi/ano** cortando filas e paradas não programadas.
2. **Controle de Payload 10/10/20 + Gestão Térmica de Pneus OTR (TPMS):** recupera **R$ 604,66M/ano** eliminando falhas catastróficas de pneus e desperdício de diesel.
3. **Reforma de Pistas de Rolamento + Overhaul Preventivo:** recupera **R$ 801,88M/ano** estabilizando frotas com DF `< 78%` e DMT `>= 5,5 km`.

**Resultado Consolidado Ano 1:** DF salta de **78,7% → 86,5% (+7,8 p.p., superando a meta World-Class de 85%)**, Custo C1 recua **-R$ 16,0/t** (`R$ 135,8 → R$ 119,8/t`), **+54,1 Mt/ano** de produção recuperada, **R$ 2,59 Bi/ano** de economia total sobre **R$ 1,50 Bi** de CAPEX — gerando **+R$ 1,09 Bi de ganho líquido**, **Payback de 7,0 meses** e **ROI de 1,72x** já no primeiro ano.

---

## 4. Principais Insights Visuais Gerados pelo Pipeline

### Dreno Operacional Anual & DF Ponderada por Perfil de Frota
![Dreno Operacional por Perfil de Frota](./relatorios_mineracao_orepulse/01_dreno_por_perfil_frota.png)

### Prova Causal: Despacho Dinâmico FMS + VIMS vs. DF (%) e Fila no Britador
![Prova Causal FMS DF e Fila](./relatorios_mineracao_orepulse/02_prova_causal_fms_df_fila.png)

> 📊 **Mapa Interativo de Risco da Frota:** Abra [`03_mapa_risco_frota_interativo.html`](./relatorios_mineracao_orepulse/03_mapa_risco_frota_interativo.html) no navegador para explorar o gráfico Plotly Dark (*Fila no Britador × Disponibilidade Física DF % × Dreno R$*).

1. `01_dreno_por_perfil_frota.png` *(Seaborn 300 DPI)* — Ranking executivo do dreno financeiro anual por perfil de frota (66,1% em Ultra-Class e Convencionais).
2. `02_prova_causal_fms_df_fila.png` *(Seaborn 300 DPI)* — Boxplots pareados comprovando `+18,0 p.p.` em DF e `-5,2 min` de fila com FMS + VIMS.
3. `03_mapa_risco_frota_interativo.html` *(Plotly Dark Interativo)* — Matriz `Fila no Britador × Disponibilidade Física` com bolhas proporcionais ao dreno anual.

---

## ⚙️ 5. Como Executar Localmente

```bash
# 1. Clonar o repositório dedicado
git clone https://github.com/wendellbarbosacosta-cmyk/orepulse-mining-fleet-projeto.git
cd orepulse-mining-fleet-projeto

# 2. Instalar dependências
pip install -r requirements.txt

# 3. Executar a suíte completa de testes unitários (10 testes)
pytest -v

# 4. Executar o pipeline analítico (gráficos 300 DPI + mapa interativo HTML)
python pipeline_mining_fleet_analytics.py
```

---

## 6. Próximos Passos (Fase 2 do Projeto)

1. **Manutenção Preditiva via Machine Learning (XGBoost / Survival Analysis):** prever falhas de transmissão, motor diesel e mancais de escavadeiras com 72 horas de antecedência a partir de telemetria VIMS.
2. **Otimização Linear de Despacho em Tempo Real (MILP / Reinforcement Learning):** roteirizar dinamicamente caminhões minimizando fila, desvio de teor (*blending*) e queima de diesel.
3. **Gêmeo Digital de Pistas de Rolamento com Drones LiDAR:** cruzar medições semanais de resistência ao rolamento e inclinação de rampas com alertas térmicos TKPH dos pneus OTR.
4. **Descarbonização & Eletrificação de Frota (ESG Scope 1):** quantificar a redução de CO₂e (tCO₂e/ano) e modelar a transição para caminhões *trolley-assist* e elétricos a bateria.

---

## Autor

**Wendell Barbosa Costa**  
Data Analyst  
GitHub: [@wendellbarbosacosta-cmyk](https://github.com/wendellbarbosacosta-cmyk)

---

## Auditoria e Certificação Técnica (18/12/2026)

- **Vetorização Integral (NumPy / Pandas):** Substituição completa dos loops Python em `build_mining_dataset` e `simulate_mining_40_plan` (`itertuples`) e dos `.apply(...)` por classificadores e máscaras vetorizadas (`np.select`, `np.where`, `np.clip`).
- **Consistência Física & Preservação da Base:** Carregamento seguro de `dataset_mineracao_frota_custo_c1.csv` sem sobrescrita destrutiva, proteção booleana `.astype(bool)` para `possui_fms_telemetria_preditiva` e garantia física `UF <= DF` no gerador sintético.
- **Qualidade, Visual & CI/CD:** Adição de backend headless `matplotlib.use("Agg")`, proteção UTF-8 em `stdout`, gráficos Seaborn 300 DPI com rótulos ponderados e zero sobreposição, **10 testes unitários** aprovados em **Pytest** e workflow automatizado no **GitHub Actions**.
