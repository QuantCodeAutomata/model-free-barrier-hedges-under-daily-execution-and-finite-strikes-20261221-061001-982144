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
STRIKE_BAND = 0.40  # relative strike band around the first-day spot fetched per chain (not specified in the paper)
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
DECOMP_BOUND_TOL = 1e-9  # shortfall equals lambda*max(0,d) when they differ by at most this (payoff units; not specified in the paper)
DECOMP_MIN_TAU = 1e-9  # smallest tau_s (years) admitted in the trigger-day carry c_s = ln(F_s/S_c)/tau_s (not specified in the paper)

# ---------------------------------------------------------------- exp_5 discretization nulls
N_REPLICATES_RUN = 100  # simulated panels executed (paper: 500)
N_REPLICATES_PAPER = 500  # paper's replicate count
MERTON_INTENSITY = 1.0  # jumps per year (paper Sec. 5.3)
MERTON_MEAN_JUMP = -0.05  # mean log-jump (paper Sec. 5.3)
MERTON_JUMP_VOL = 0.08  # jump volatility (paper Sec. 5.3)
RV_WINDOW = 60  # trading days of realized volatility before pricing day, W2 (paper Sec. 5.3)
NULL_SEED = 20261222  # seed of the simulated panels (not specified in the paper)
NULL_BLOCK = 100  # replicate panels simulated per block, bounds memory (not specified in the paper)
NULL_QUANTILES = (0.025, 0.975)  # Monte Carlo range of the null used for the verdict (paper S11, E3: [2.5, 97.5]%)
RESTRICTED_MIN_CLOSES = 10  # restricted population: units with at least this many closes in the window (paper S5.17)
NULL_UNIT_STEP_RUN = 1  # take every n-th unit of a chain in the executed run (set after timing; paper: all units)
NULL_UNIT_STEP_FULL = 1  # take every n-th unit of a chain with --full (paper: all units)
NULL_REALISED_BOOT = 1000  # cluster-bootstrap replicates of the realised values (paper: 2000; executed value, see N_BOOT_RUN)

# ---------------------------------------------------------------- exp_6 execution variants and costs
TICK_COSTS = [0.0, 0.5, 1.0, 2.0]  # symmetric per-leg tick costs h (paper Sec. 5.4)
FEE_PER_CONTRACT = 15.0  # CNY per contract in the paper; here converted to USD-equivalent ticks via FEE_TICKS
FEE_TICKS = 15.0  # fee expressed in ticks per leg (paper: CNY 15 with a CNY 1 tick on ETF options)
DELTA_TIMING = 0.05  # threshold for ES10 shift under timing variants (paper Sec. 5.4)
VENUE_QUANTILE = 0.75  # venue close-minus-settlement quantile charged per leg (paper Sec. 5.4)
COST_LEGS = 2  # legs charged per hedge: lambda options at inception plus the forward leg at the touch (paper Sec. 5.4)
P90_SHIFT_TARGET = 0.02  # shift of the pooled p90 whose break-even cost h is reported (paper S5.23: 0.02)
EXEC_BOOT = 1000  # paired cluster-bootstrap replicates of the ES10 shifts (paper: 2000; executed value, see N_BOOT_RUN)
DROPPED_BOOT = 2000  # wild cluster bootstrap replicates of the dropped-touch share (paper: not specified)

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
EARLY_LAST_YEAR = 2019  # last pricing year of the early period in the period split (paper Sec. 6 uses 2015-2019; panel starts 2016)
DNT_WILD_BOOT = 2000  # wild cluster bootstrap replicates for the (A) shares (paper S8; replicate count not specified)
DNT_COINCIDE_TOL = 1e-9  # a barrier within this distance of a listed strike (forward units) counts as listed (not specified in the paper)
DNT_AGREE_TOL = 1e-6  # closed form and LP agree when they differ by at most this (forward units; paper Sec. 6 / S9.3)
DNT_DENSE_POINTS = 25  # dense-sampling points per knot interval in the LP dominance check (paper S3; count not specified)
DNT_DOMINANCE_TOL = 1e-9  # numerical slack of the LP dominance constraints and its dense check (forward units; not specified)
DNT_NEST_TOL = 1e-7  # numerical tolerance when testing closed form <= LP, i.e. the LP solver's feasibility tolerance (forward units; not specified in the paper)
DNT_COST_TICKS = 1.0  # option leg cost in ticks per contract in the cost arm (paper S5.24 / S9.2)
DNT_LP_FULL_STEP = 1  # take every n-th unit of a chain in the LP arms when --full is given (all units; paper: all units)
DNT_LP_RUN_STEP = 1  # take every n-th unit of a chain in the executed default run (set after timing; paper: all units)
DNT_LP_BOOT = 1000  # cluster bootstrap replicates for the Spearman interval (paper: 2000; executed value, see N_BOOT_RUN)

# exp_10 / exp_11
BOUND_PAIRS_DIAGONAL = [(0.90, 1.05), (0.92, 1.08), (0.95, 1.10)]  # (lower, upper) pairs of exp_10 (paper Sec. 6: three diagonal pairs)
BOUND_TOL = 1e-9  # two bounds coincide when they differ by at most this (probability units; paper Sec. 6)
EXP10_STEP_FULL = 1  # take every n-th unit of a chain, --full run (all units; paper: all units)
EXP10_STEP_RUN = 1  # take every n-th unit of a chain, executed default run (all units; fits the time budget)
EXP11_STEP_FULL = 1  # take every n-th unit of a chain in exp_11 with --full (all units x 9 barrier pairs; paper: all)
EXP11_STEP_RUN = 16  # take every n-th unit of a chain in the executed default run of exp_11 (set after timing)
DENSITY_BINS = 8  # sub-intervals per density segment when the piecewise-constant marginal enters the sharp LP (not specified in the paper)
CLEAN_TOL_TICKS = 1.0  # a unit is clean if the convexified curve moves no listed price by more than this many ticks (not specified in the paper)
TIME_BIAS_DELTA = 0.02  # equivalence margin of the time-bias difference in the case-I share (paper Sec. 7)
EXP10_WILD_BOOT = 2000  # wild cluster bootstrap replicates of the linear probability model (paper: not specified)
EXP11_BOOT = 1000  # cluster bootstrap replicates of the width-ratio median (paper: 2000; executed value, see N_BOOT_RUN)

# ---------------------------------------------------------------- exp_12 impact
IMPACT_Y = 1.0  # peak impact coefficient Y (paper S12.1)
IMPACT_HALF_LIFE_DAYS = 1.0  # propagator half-life in days (paper S12.1)
PARTICIPATION = [0.001, 0.01]  # leg size s as share of average daily volume (paper S12.1)
OPT_HORIZON_DAYS = 5  # maximum days of the optimized schedule (paper S12.1)
OPT_PENALTY = {0.001: 1e-5, 0.01: 1e-6}  # inventory penalty A by participation (paper S12.1)
IMPACT_START = "2024-01-01"  # first touch day of the held-out impact sample (paper S12.1; held-out period)
IMPACT_END = "2026-06-30"  # last touch day (paper S12.1)
IMPACT_VOL_WINDOW = 20  # trading days of the daily volatility sigma_D and of the average volume Vbar before the touch (paper S12.1)
IMPACT_MAX_DAYS = 10  # longest execution window in days after the touch (needed for TWAP with K = 10; paper S12.1 sensitivity)
TWAP_SPLITS = [2, 3, 5]  # equal-split horizons K (paper S12.1)
TWAP_SPLITS_SENS = [3, 10]  # equal-split horizons of the sensitivity block (paper S12.1)
IMPACT_Y_SENS = [0.5, 2.0]  # impact scales of the sensitivity block (paper S12.1)
IMPACT_HALF_LIFE_SENS = [0.5, 2.0]  # propagator half-lives in days of the sensitivity block (paper S12.1)
IMPACT_PENALTY_GRID = [1e-7, 1e-6, 1e-5, 1e-4]  # candidate penalties for the penalty-per-ETF sensitivity (not specified in the paper)
IMPACT_DRIFT_PAPER = 0.0022  # mean retracement by day 3 used in the OPT-S sensitivity, midpoint of 0.17-0.27% (paper S12.1)
DELTA_EXECUTION = 0.05  # threshold of the execution-variant readings reported next to delta = 0.02 (paper S12.1)

# ---------------------------------------------------------------- exp_13 uncertain volatility
UV_BARRIERS = [1.05, 1.10]  # barriers in forward units (paper S12.2)
UV_MIN_DAYS = 14  # minimum calendar days to expiry (paper S12.2)
UV_RV_WINDOW = 500  # trading days for the realized-volatility band (paper S12.2)
UV_RV_MIN_OBS = 120  # minimum observations (paper S12.2)
UV_BAND_PCT = (1, 99)  # percentiles of five-day realized volatility (paper S12.2)
UV_GRID_STEP = 0.005  # grid step in ln x (paper S12.2)
UV_LNX_MAX = 2.5  # grid half-width in ln x (paper S12.2)
UV_STEPS_PER_YEAR = [252, 2016]  # time steps h = 1/252 and 1/2016 (paper S12.2)
UV_CELLS_PAPER = 1246  # cells (weekly pricing day) of the paper's full sample (paper S12.2)
UV_CELLS_RUN = 150  # cells solved in the default run, evenly spaced over the sorted cells (not specified in the paper; runtime)
UV_SUBSAMPLE_PAPER = 135  # cells of the paper's subsample with extra step sizes and extrapolation (paper S12.2: 10%)
UV_SUBSAMPLE_RUN = 30  # cells of the executed subsample, evenly spaced among the run cells (not specified in the paper; runtime)
UV_STEPS_SUBSAMPLE = [504, 1008]  # extra steps per year of the subsample (paper S12.2)
UV_BARRIER_OFFSET = 0.0012  # distance of the absorbing grid point above ln b for the corrected grid (paper S12.2)
UV_EXTRAP_ORDERS = [0.5, 0.75, 1.0]  # assumed orders of the discretisation error in h for the extrapolation (paper S12.2)
UV_REPAIR_SLACK_TICKS = 0.25  # slack added to the static feasibility limit when the half-tick boxes cannot be met (not specified in the paper; US American-style settlement prices)
