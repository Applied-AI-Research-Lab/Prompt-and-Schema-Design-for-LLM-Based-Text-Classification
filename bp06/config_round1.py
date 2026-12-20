from .config import MULTI_QUESTION_MODELS

RUN_NAME = "round1"
DRIFT_E1 = [f"e1_{t}_{b}" for t in ("product", "issue") for b in ("b1", "b1rep", "b8")]
PERM = [f"e1_{t}_b8perm{k}" for t in ("product", "issue") for k in (1, 2)]
HOLDOUTS = {"h2": ["Mortgage"], "h3": ["Prepaid card"], "h4": ["Credit card"], "h5": ["Debt or credit management"]}
E4R = [f"e4{h}_{c}" for h in HOLDOUTS for c in ("none", "other", "noinfo")]
SWAP_PAIRS = {
    "cc_cs": ("Credit card", "Checking or savings account"),
    "dc_cr": ("Debt collection", "Credit reporting or other personal consumer reports"),
    "mo_vl": ("Mortgage", "Vehicle loan or lease"),
    "pc_mt": ("Prepaid card", "Money transfer, virtual currency, or money service"),
}
E3R = ["e3r_def"] + [f"e3r_swap_{k}" for k in SWAP_PAIRS]
E5 = ["e5_product", "e5_issue_gp", "e5_sub_gi", "e5_flat"]
CLINC = ["c2_domain", "c2_intent_gd", "c4_none", "c4_other", "c4_noinfo"]

N_E4_INTAX = 600
N_E4_OOT = 200
N_SWAP_PER_PRODUCT = 150
N_E5 = 600
E5_LEAVES = 150
N_CLINC_PER_DOMAIN = 100
N_CLINC_OOS = 500

CFPB_MULTI = DRIFT_E1 + PERM
CFPB_ALL = E4R + E3R + E5
GPU_SYSTEMS = ["clef", "pplx", "qwen_readout", "gemma_readout"]
API_SYSTEMS = ["jev", "pplx_api", "openai"]


def round1_conditions_for(task: str, model: str) -> list[str]:
    if model == "modernbert":
        return []
    if task == "clinc":
        return list(CLINC)
    if model in MULTI_QUESTION_MODELS:
        return CFPB_MULTI + CFPB_ALL
    return list(CFPB_ALL)


def expected(task: str, model: str) -> list[str]:
    return round1_conditions_for(task, model)
