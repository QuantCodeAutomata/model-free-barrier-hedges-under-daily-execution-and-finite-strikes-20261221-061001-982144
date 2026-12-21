"""All experiment parameters (module-level variables; source noted per parameter)."""

# ---------------------------------------------------------------- panel / data
# Option chains analysed (underlying ETF tickers). The paper's twelve Chinese chains are not available
# through the data providers; US ETF option chains play their role (nine held-out + three inspected).
CHAINS_SEEN = ["GLD", "TLT", "EEM"]  # chains inspected before the run (paper S1.2: post hoc chains)
CHAINS_HELDOUT = ["XLF", "EFA", "SLV", "HYG", "GDX", "FXI", "XLU", "EWZ", "KRE"]  # confirmatory chains
CHAINS = CHAINS_SEEN + CHAINS_HELDOUT  # all chains
CHAIN_GROUP = {c: "ETF" for c in CHAINS}  # ETF / index grouping of the paper (Sec. 5.3); all US chains are ETF options
SAMPLE_START = "2016-01-01"  # first expiry month of the panel (paper: 2015-2026; provider history starts later)
SAMPLE_END = "2026-09-30"  # last expiry date of the panel (paper's last pricing day 2026-09-16)
PRICING_WINDOW_DAYS = 45  # calendar days before expiry in which pricing days are drawn (not specified in the paper)
STRIKE_BAND = 0.15  # relative strike band around the first-day spot fetched per chain (not specified in the paper)
TICK = 0.01  # minimum option price tick in USD (US penny-quoted options; paper Sec. 4 uses exchange ticks)
MIN_VOLUME = 10  # contracts that both legs must trade at a strike (paper Sec. 4 'Sample and screen')
MIN_STRIKES = 3  # minimum number of doubly traded strikes (paper Sec. 4)
D_MIN, D_MAX = 0.95, 1.02  # admissible range of the parity discount factor D_hat (paper Sec. 4)
RESID_TICKS = 20  # maximum parity residual in ticks (paper Sec. 4)
FWD_PAIRS = 3  # strikes nearest the touch-day close used for the synthetic forward (paper: 'admissible pair'; detail not specified)
FWD_MIN_VOLUME = 1  # minimum contracts on each leg of an admissible touch-day pair (not specified in the paper)

# ---------------------------------------------------------------- exp_1 one-touch
BARRIERS_UP = [1.01, 1.02, 1.03, 1.05, 1.08]  # upper one-touch barriers in forward units (paper Sec. 2)
BARRIERS_DOWN = [0.99, 0.98, 0.97, 0.95, 0.92]  # lower one-touch barriers (paper Sec. 2)
MEDIAN_CRITERION = 0.10  # frozen median shortfall-to-premium criterion (paper Sec. 5.1)
P90_CRITERION = 0.10  # registered p90 criterion (paper Sec. 5.1)
N_BOOT_RUN = 1000  # cluster-bootstrap replicates executed (paper: 2000, 10,000 near a boundary)
N_BOOT_PAPER = 2000  # paper's bootstrap replicates
BOOT_SEED = 20261221  # RNG seed (not specified in the paper)
CI_LEVEL = 0.90  # reported confidence level (paper Sec. 5.1: 90% CI)

# ---------------------------------------------------------------- exp_2 / exp_3 benchmark
DELTA_ES10 = 0.02  # equivalence threshold for ES10 differences (paper Sec. 5.2)
ES_LEVEL = 0.10  # ES10 tail fraction (paper Sec. 5.1)
MIN_ATM_VOLUME = 1  # minimum volume of the contracts defining ATM volatility (not specified in the paper)

# ---------------------------------------------------------------- exp_4 decomposition
TAIL_DECILE = 0.10  # tail fraction in the decomposition (paper Sec. 5.3)

# ---------------------------------------------------------------- exp_5 discretization nulls
N_REPLICATES_RUN = 100  # simulated panels executed (paper: 500)
N_REPLICATES_PAPER = 500  # paper's replicate count
MERTON_INTENSITY = 1.0  # jumps per year (paper Sec. 5.3)
MERTON_MEAN_JUMP = -0.05  # mean log-jump (paper Sec. 5.3)
MERTON_JUMP_VOL = 0.08  # jump volatility (paper Sec. 5.3)
RV_WINDOW = 60  # trading days of realized volatility before pricing day, W2 (paper Sec. 5.3)

# ---------------------------------------------------------------- exp_6 execution variants and costs
TICK_COSTS = [0.0, 0.5, 1.0, 2.0]  # symmetric per-leg tick costs h (paper Sec. 5.4)
FEE_PER_CONTRACT = 15.0  # CNY per contract in the paper; here converted to USD-equivalent ticks via FEE_TICKS
FEE_TICKS = 15.0  # fee expressed in ticks per leg (paper: CNY 15 with a CNY 1 tick on ETF options)
DELTA_TIMING = 0.05  # threshold for ES10 shift under timing variants (paper Sec. 5.4)
VENUE_QUANTILE = 0.75  # venue close-minus-settlement quantile charged per leg (paper Sec. 5.4)

# ---------------------------------------------------------------- exp_7 envelope
# no parameters beyond the barrier grid

# ---------------------------------------------------------------- exp_8..11 double barrier
LOWER_BARRIERS = [0.90, 0.92, 0.95]  # lower barriers (paper Sec. 6)
UPPER_BARRIERS = [1.05, 1.08, 1.10]  # upper barriers (paper Sec. 6)
LP_CAP = 200  # cap on contracts per leg in the capped LP (paper Sec. 2 'The linear program')
LP_EXTRA_KNOT = 1.5  # extra knot at 1.5 * K_max (paper Sec. 2)
NESTING_TOL_FACTOR = 2.0  # tolerance 2*tick*max_K 1/|K - barrier| (paper Sec. 6)
SPEARMAN_THRESHOLD = 0.3  # confirmatory threshold for the Spearman association (paper Sec. 6)
EARLIEST_CLEAN_UNITS = 120  # earliest clean units per chain in the time-bias arm (paper Sec. 7)

# ---------------------------------------------------------------- exp_12 impact
IMPACT_Y = 1.0  # peak impact coefficient Y (paper S12.1)
IMPACT_HALF_LIFE_DAYS = 1.0  # propagator half-life in days (paper S12.1)
PARTICIPATION = [0.001, 0.01]  # leg size s as share of average daily volume (paper S12.1)
OPT_HORIZON_DAYS = 5  # maximum days of the optimized schedule (paper S12.1)
OPT_PENALTY = {0.001: 1e-5, 0.01: 1e-6}  # inventory penalty A by participation (paper S12.1)
IMPACT_START = "2024-01-01"  # first touch day of the held-out impact sample (paper S12.1; held-out period)
IMPACT_END = "2026-06-30"  # last touch day (paper S12.1)

# ---------------------------------------------------------------- exp_13 uncertain volatility
UV_BARRIERS = [1.05, 1.10]  # barriers in forward units (paper S12.2)
UV_MIN_DAYS = 14  # minimum calendar days to expiry (paper S12.2)
UV_RV_WINDOW = 500  # trading days for the realized-volatility band (paper S12.2)
UV_RV_MIN_OBS = 120  # minimum observations (paper S12.2)
UV_BAND_PCT = (1, 99)  # percentiles of five-day realized volatility (paper S12.2)
UV_GRID_STEP = 0.005  # grid step in ln x (paper S12.2)
UV_LNX_MAX = 2.5  # grid half-width in ln x (paper S12.2)
UV_STEPS_PER_YEAR = [252, 2016]  # time steps h = 1/252 and 1/2016 (paper S12.2)
