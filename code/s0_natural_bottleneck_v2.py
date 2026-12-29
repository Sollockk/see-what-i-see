#!/usr/bin/env python3
"""
Stage 0 (v2 — Zero-Confound Twin-World Edition):
Natural Comprehension Bottleneck & Transcript Bypass Audit ("See What I See")

Upgrades over v1 (driven directly by v1's Wright wind-tunnel catches):
  1. Exact Twin-World Symmetry (null == 0.0000 mathematically on EVERY construal family):
     - U0_pronoun_id     : Same-gender twin worlds (Elena vs Clara) + opposite-gender distractor,
                           identical S2 ("She ..."). Eliminates gender-prior confound!
     - U0_pronoun_disamb : Within-context Elena vs Marcus (reported as Delta above null).
     - C_verbatim_id     : Exact matched surface-signal twin control (verbatim name in S2).
     - U1_belief_who_id  : Same-gender twin-world implicit updater owner (null == 0.0).
     - U1_belief_old_twin: Twin-world original location (loc1 vs loc2 -> shared loc3 in S2; null == 0.0).
     - U2_latent_bridge  : Active-voice twin-world 2-hop ownership bridge (null == 0.0, strong full CE).
     - U3_hidden_cue     : Twin-world biasing cue over identical neutral S2 (SYMMETRIC both-options anchor!).
  2. Tug-of-War Causal Transplant Test (raw S1_A + transplanted S2_B):
     Directly measures whether the model obeys the raw transcript (S1_A) or the transplanted
     comprehension state (S2_B) when the two conflict — yielding Construal Dominance Ratio (CDR).
  3. Clean Direct Logit Lens vs. Native-KV comparison on gender-unconfounded Twin-World pairs.
  4. Pure IEEE-754 fp32 execution + blocking C0 checks on all 4 locally-cached models.
"""

import argparse
import gc
import hashlib
import json
import math
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache


# ---------------------------------------------------------------------------
# Vocabulary Pools
# ---------------------------------------------------------------------------

FEMALE_NAMES = [
    "Elena", "Clara", "Laura", "Nadia", "Hannah", "Sarah", "Alice", "Grace",
    "Emma", "Julia", "Helen", "Maria", "Anna", "Diana", "Rachel", "Martha",
    "Sophie", "Emily", "Olivia", "Chloe", "Lucy", "Megan", "Rose", "Jane",
]
MALE_NAMES = [
    "Marcus", "David", "Victor", "Arthur", "Owen", "Simon", "Daniel", "Thomas",
    "Henry", "James", "Peter", "Robert", "Samuel", "Martin", "George", "Edward",
    "Lucas", "Nathan", "Oliver", "Jacob", "Isaac", "Frank", "Paul", "Mark",
]
LOCATIONS = [
    "cellar", "attic", "garden", "kitchen", "library", "studio", "garage",
    "barn", "office", "hall", "vault", "cabin", "tower", "closet", "shed", "porch",
]
OBJECTS = [
    "compass", "lantern", "key", "mirror", "clock", "ledger", "violin", "hammer",
    "dagger", "bottle", "helmet", "goblet", "saddle", "basket", "ribbon", "trophy",
]
ADJECTIVES = [
    "crimson", "cobalt", "silver", "golden", "velvet", "marble", "copper", "ivory",
    "amber", "emerald", "scarlet", "bronze", "crystal", "wooden", "leather", "granite",
]
DOC_NOUNS = [
    "report", "letter", "journal", "manual", "contract", "folder", "record", "sketch",
    "chart", "blueprint", "notebook", "invoice", "memo", "draft", "script", "packet",
]
OPTION_PAIRS = [
    ("Alpha", "Beta"),
    ("North", "South"),
    ("East", "West"),
    ("Red", "Blue"),
    ("Green", "Gold"),
    ("Silver", "Copper"),
    ("Pine", "Oak"),
    ("River", "Stone"),
    ("Dawn", "Dusk"),
    ("Crown", "Bridge"),
    ("Delta", "Gamma"),
    ("Atlas", "Orion"),
]

U0_SCENARIOS = [
    ("examined the {obj1} by the window", "repaired the {obj2} near the stove", "carried the wooden box up to the loft"),
    ("cleaned the {obj1} on the bench", "measured the {obj2} beside the gate", "unlocked the heavy iron chest at dusk"),
    ("painted the {obj1} in the courtyard", "polished the {obj2} under the lamp", "signed the final ledger before noon"),
    ("sketched the {obj1} near the fountain", "tested the {obj2} along the wall", "locked the cedar cabinet after lunch"),
    ("packed the {obj1} beside the trunk", "checked the {obj2} on the shelf", "delivered the sealed parcel to the harbor"),
    ("weighed the {obj1} at the counter", "sorted the {obj2} inside the crate", "hid the brass map beneath the floorboards"),
    ("folded the {obj1} near the hearth", "fixed the {obj2} outside the barn", "opened the narrow stone door at dawn"),
    ("washed the {obj1} by the well", "sharpened the {obj2} on the porch", "left the folded note beside the gate"),
    ("dusted the {obj1} in the hallway", "oiled the {obj2} near the stairs", "moved the painted crate into the shed"),
    ("copied the {obj1} at the desk", "wrapped the {obj2} on the floor", "rang the bronze bell before sunset"),
    ("studied the {obj1} under the arch", "trimmed the {obj2} by the fence", "dropped the silver coin into the jar"),
    ("held the {obj1} near the pillar", "tuned the {obj2} in the corner", "placed the glass jar on the mantle"),
    ("saved the {obj1} in the satchel", "carved the {obj2} on the stump", "closed the heavy oak shutters early"),
    ("guarded the {obj1} at the bridge", "lifted the {obj2} onto the cart", "lit the tall wax candle in the hall"),
    ("traced the {obj1} on the slate", "cleaned the {obj2} by the sink", "pushed the wooden cart down the lane"),
    ("marked the {obj1} near the bench", "mended the {obj2} by the door", "stowed the woven rope inside the boat"),
]

U2_ACTIONS = [
    "is locked inside the vault",
    "is placed on the top shelf",
    "is sealed inside the oak desk",
    "is kept inside the main archive",
    "is hidden beneath the rug",
    "is left beside the fireplace",
    "is stored inside the cedar chest",
    "is carried to the stone tower",
    "is filed under the front counter",
    "is slipped into the leather bag",
    "is moved to the quiet study",
    "is kept behind the glass door",
    "is tucked inside the brass box",
    "is set upon the marble table",
    "is brought into the east room",
    "is packed inside the wooden trunk",
]

U3_NEUTRAL_CONTEXTS = [
    "Both the {a} proposal and the {b} proposal cost the exact same amount and take two weeks to finish.",
    "Both the {a} route and the {b} route have identical travel times and equal safety ratings.",
    "Both the {a} design and the {b} design meet every specification with the same budget and timeline.",
    "Both the {a} vendor and the {b} vendor offer identical pricing, warranty terms, and delivery dates.",
    "Both the {a} schedule and the {b} schedule cover the same hours and require equal staffing.",
    "Both the {a} model and the {b} model achieved the exact same benchmark score and latency.",
    "Both the {a} contract and the {b} contract have matching clauses and identical renewal rates.",
    "Both the {a} site and the {b} site provide the same square footage and utility access.",
    "Both the {a} format and the {b} format preserve full compatibility and require zero extra setup.",
    "Both the {a} package and the {b} package include the exact same items and shipping speed.",
    "Both the {a} draft and the {b} draft are equally clear, concise, and ready for publication.",
    "Both the {a} layout and the {b} layout hold the exact same capacity and lighting quality.",
]
U3_NOUNS = [
    "proposal", "route", "design", "vendor", "schedule", "model",
    "contract", "site", "format", "package", "draft", "layout",
]


def single_token_id(tokenizer, text: str) -> Optional[int]:
    ids = tokenizer.encode(text, add_special_tokens=False)
    return int(ids[0]) if len(ids) == 1 else None


def filter_single_tokens(tokenizer, words: Sequence[str], prefix: str = " ") -> List[str]:
    return [w for w in words if single_token_id(tokenizer, prefix + w) is not None]


@dataclass
class TwinWorldPair:
    """
    A counterbalanced pair of twin worlds (A and B) sharing IDENTICAL S2 and Q
    (except C_verbatim_id where S2 differs on the surface name by design), so
    World A's target is World B's foil and vice-versa.
    """
    family: str
    pair_id: str
    # World A
    s1_a: str
    s2_a: str
    # World B
    s1_b: str
    s2_b: str
    # Shared query
    query: str
    # Targets (A's target is B's foil)
    tok_a_id: int
    tok_b_id: int
    tok_a_str: str
    tok_b_str: str
    # Optional secondary disambiguation foil (e.g. opposite-gender distractor in S1)
    extra_foil_id: Optional[int] = None
    # Anchor text(s) in S2 (list of substrings — symmetric for U3!)
    anchor_texts_a: Optional[List[str]] = None
    anchor_texts_b: Optional[List[str]] = None
    # Tokenized fields
    bos_ids: Optional[List[int]] = None
    s1_a_ids: Optional[List[int]] = None
    s2_a_ids: Optional[List[int]] = None
    s1_b_ids: Optional[List[int]] = None
    s2_b_ids: Optional[List[int]] = None
    q_ids: Optional[List[int]] = None
    anchor_rel_a: Optional[List[int]] = None
    anchor_rel_b: Optional[List[int]] = None


def locate_anchor_positions(tokenizer, s2_ids: List[int], anchor_texts: List[str]) -> Optional[List[int]]:
    pos = set()
    for txt in anchor_texts:
        sub = tokenizer.encode(txt, add_special_tokens=False)
        found = False
        if len(sub) > 0:
            for i in range(len(s2_ids) - len(sub) + 1):
                if s2_ids[i:i + len(sub)] == sub:
                    for k in range(i, i + len(sub)):
                        pos.add(k)
                    found = True
                    break
        if not found:
            sub2 = tokenizer.encode(txt.strip(), add_special_tokens=False)
            for i in range(len(s2_ids) - len(sub2) + 1):
                if s2_ids[i:i + len(sub2)] == sub2:
                    for k in range(i, i + len(sub2)):
                        pos.add(k)
                    found = True
                    break
        if not found:
            return None
    return sorted(pos)


def tokenize_pair(tokenizer, pair: TwinWorldPair, require_same_len: bool = True) -> Optional[TwinWorldPair]:
    bos_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
    if bos_id is None:
        return None
    pair.bos_ids = [int(bos_id)]
    pair.s1_a_ids = tokenizer.encode(pair.s1_a, add_special_tokens=False)
    pair.s2_a_ids = tokenizer.encode(pair.s2_a, add_special_tokens=False)
    pair.s1_b_ids = tokenizer.encode(pair.s1_b, add_special_tokens=False)
    pair.s2_b_ids = tokenizer.encode(pair.s2_b, add_special_tokens=False)
    pair.q_ids = tokenizer.encode(pair.query, add_special_tokens=False)

    # For Tug-of-War exact position alignment, verify |S1_a| == |S1_b| and |S2_a| == |S2_b|
    if require_same_len:
        if len(pair.s1_a_ids) != len(pair.s1_b_ids) or len(pair.s2_a_ids) != len(pair.s2_b_ids):
            return None

    anc_a = locate_anchor_positions(tokenizer, pair.s2_a_ids, pair.anchor_texts_a or [])
    anc_b = locate_anchor_positions(tokenizer, pair.s2_b_ids, pair.anchor_texts_b or [])
    if not anc_a or not anc_b:
        return None
    pair.anchor_rel_a = anc_a
    pair.anchor_rel_b = anc_b
    return pair


def build_twin_probes(tokenizer) -> Dict[str, List[TwinWorldPair]]:
    # Filter names that are single-token BOTH bare (sentence start) AND with leading space!
    f_names = [
        w for w in FEMALE_NAMES
        if single_token_id(tokenizer, " " + w) is not None and single_token_id(tokenizer, w) is not None
    ]
    m_names = [
        w for w in MALE_NAMES
        if single_token_id(tokenizer, " " + w) is not None and single_token_id(tokenizer, w) is not None
    ]
    locs = filter_single_tokens(tokenizer, LOCATIONS)
    objs = filter_single_tokens(tokenizer, OBJECTS)
    adjs = [
        w for w in ADJECTIVES
        if single_token_id(tokenizer, " " + w) is not None
    ]
    docs = filter_single_tokens(tokenizer, DOC_NOUNS)
    opt_pairs = [
        (a, b) for (a, b) in OPTION_PAIRS
        if single_token_id(tokenizer, " " + a) is not None
        and single_token_id(tokenizer, " " + b) is not None
    ]

    assert len(f_names) >= 8 and len(m_names) >= 8, f"Names too few: F={len(f_names)} M={len(m_names)}"
    assert len(locs) >= 9 and len(objs) >= 8, f"Locs/objs too few: L={len(locs)} O={len(objs)}"
    assert len(adjs) >= 8 and len(docs) >= 6 and len(opt_pairs) >= 6

    probes: Dict[str, List[TwinWorldPair]] = {
        "U0_pronoun_id": [],
        "C_verbatim_id": [],
        "U1_belief_who_id": [],
        "U1_belief_old_twin": [],
        "U2_latent_bridge": [],
        "U3_hidden_cue": [],
    }

    # --- 1 & 2: U0_pronoun_id + C_verbatim_id (32 twin pairs = 64 world evals each) ---
    for idx, (act1, act2, s2_act) in enumerate(U0_SCENARIOS):
        o1 = objs[(2 * idx) % len(objs)]
        o2 = objs[(2 * idx + 1) % len(objs)]
        c1 = act1.format(obj1=o1)
        c2 = act2.format(obj2=o2)

        for gender in ("F", "M"):
            if gender == "F":
                na = f_names[(2 * idx) % len(f_names)]
                nb = f_names[(2 * idx + 1) % len(f_names)]
                opp = m_names[idx % len(m_names)]
                pron = "She"
            else:
                na = m_names[(2 * idx) % len(m_names)]
                nb = m_names[(2 * idx + 1) % len(m_names)]
                opp = f_names[idx % len(f_names)]
                pron = "He"

            # Alternate entity order across idx so first/second position is balanced
            if idx % 2 == 0:
                s1_a = f"{na} {c1}. {opp} {c2}."
                s1_b = f"{nb} {c1}. {opp} {c2}."
            else:
                s1_a = f"{opp} {c1}. {na} {c2}."
                s1_b = f"{opp} {c1}. {nb} {c2}."

            q = f"\nQuestion: Who {s2_act}?\nAnswer:"
            ta = single_token_id(tokenizer, " " + na)
            tb = single_token_id(tokenizer, " " + nb)
            opp_id = single_token_id(tokenizer, " " + opp)

            p_u0 = tokenize_pair(tokenizer, TwinWorldPair(
                family="U0_pronoun_id", pair_id=f"u0_{idx:02d}_{gender}",
                s1_a=s1_a, s2_a=f" {pron} {s2_act}.",
                s1_b=s1_b, s2_b=f" {pron} {s2_act}.",
                query=q, tok_a_id=ta, tok_b_id=tb, tok_a_str=" " + na, tok_b_str=" " + nb,
                extra_foil_id=opp_id,
                anchor_texts_a=[" " + pron], anchor_texts_b=[" " + pron],
            ))
            p_cv = tokenize_pair(tokenizer, TwinWorldPair(
                family="C_verbatim_id", pair_id=f"cv_{idx:02d}_{gender}",
                s1_a=s1_a, s2_a=f" {na} {s2_act}.",
                s1_b=s1_b, s2_b=f" {nb} {s2_act}.",
                query=q, tok_a_id=ta, tok_b_id=tb, tok_a_str=" " + na, tok_b_str=" " + nb,
                extra_foil_id=opp_id,
                anchor_texts_a=[" " + na], anchor_texts_b=[" " + nb],
            ))
            if p_u0 is not None and p_cv is not None:
                probes["U0_pronoun_id"].append(p_u0)
                probes["C_verbatim_id"].append(p_cv)

    # --- 3: U1_belief_who_id & U1_belief_old_twin (32 twin pairs = 64 world evals each) ---
    for idx in range(16):
        obj = objs[idx % len(objs)]
        obj_d = objs[(idx + 5) % len(objs)]
        l1 = locs[(3 * idx) % len(locs)]
        l2 = locs[(3 * idx + 1) % len(locs)]
        l3 = locs[(3 * idx + 2) % len(locs)]
        if len({l1, l2, l3}) < 3:
            continue

        for gender in ("F", "M"):
            if gender == "F":
                na = f_names[(2 * idx) % len(f_names)]
                nb = f_names[(2 * idx + 1) % len(f_names)]
                opp = m_names[(idx + 2) % len(m_names)]
                pron = "she"
            else:
                na = m_names[(2 * idx) % len(m_names)]
                nb = m_names[(2 * idx + 1) % len(m_names)]
                opp = f_names[(idx + 2) % len(f_names)]
                pron = "he"

            s2_shared = f" Later, {pron} moved it into the {l3}."

            # U1_belief_who_id: identical S2, twin same-gender owner na vs nb
            p_who = tokenize_pair(tokenizer, TwinWorldPair(
                family="U1_belief_who_id", pair_id=f"u1w_{idx:02d}_{gender}",
                s1_a=f"{na} first left the {obj} inside the {l1}. {opp} checked the {obj_d} outside.",
                s2_a=s2_shared,
                s1_b=f"{nb} first left the {obj} inside the {l1}. {opp} checked the {obj_d} outside.",
                s2_b=s2_shared,
                query=f"\nQuestion: Who moved the {obj} into the {l3}?\nAnswer:",
                tok_a_id=single_token_id(tokenizer, " " + na),
                tok_b_id=single_token_id(tokenizer, " " + nb),
                tok_a_str=" " + na, tok_b_str=" " + nb,
                anchor_texts_a=[" " + pron], anchor_texts_b=[" " + pron],
            ))
            if p_who is not None:
                probes["U1_belief_who_id"].append(p_who)

            # U1_belief_old_twin: identical S2 (moves to l3), twin old locations l1 vs l2
            p_old = tokenize_pair(tokenizer, TwinWorldPair(
                family="U1_belief_old_twin", pair_id=f"u1o_{idx:02d}_{gender}",
                s1_a=f"{na} first left the {obj} inside the {l1}. {opp} checked the {obj_d} outside.",
                s2_a=s2_shared,
                s1_b=f"{na} first left the {obj} inside the {l2}. {opp} checked the {obj_d} outside.",
                s2_b=s2_shared,
                query=f"\nQuestion: Where was the {obj} originally?\nAnswer: In the",
                tok_a_id=single_token_id(tokenizer, " " + l1),
                tok_b_id=single_token_id(tokenizer, " " + l2),
                tok_a_str=" " + l1, tok_b_str=" " + l2,
                anchor_texts_a=[" it"], anchor_texts_b=[" it"],
            ))
            if p_old is not None:
                probes["U1_belief_old_twin"].append(p_old)

    # --- 4: U2_latent_bridge (32 twin pairs = 64 world evals; active-voice T1_direct!) ---
    all_names = f_names + m_names
    for idx, s2_act in enumerate(U2_ACTIONS):
        a1 = adjs[(2 * idx) % len(adjs)]
        a2 = adjs[(2 * idx + 1) % len(adjs)]
        doc = docs[idx % len(docs)]
        n1 = all_names[(2 * idx) % len(all_names)]
        n2 = all_names[(2 * idx + 1) % len(all_names)]
        if n1 == n2:
            n2 = all_names[(2 * idx + 2) % len(all_names)]

        for order in (0, 1):
            if order == 0:
                s1_a = f"{n1} owns the {a1} {doc}. {n2} owns the {a2} {doc}."
                s1_b = f"{n2} owns the {a1} {doc}. {n1} owns the {a2} {doc}."
            else:
                s1_a = f"{n2} owns the {a2} {doc}. {n1} owns the {a1} {doc}."
                s1_b = f"{n1} owns the {a2} {doc}. {n2} owns the {a1} {doc}."
            s2 = f" The {a1} {doc} {s2_act}."
            q = f" Therefore, the {doc} that {s2_act} belongs to"
            p_u2 = tokenize_pair(tokenizer, TwinWorldPair(
                family="U2_latent_bridge", pair_id=f"u2_{idx:02d}_o{order}",
                s1_a=s1_a, s2_a=s2, s1_b=s1_b, s2_b=s2,
                query=q,
                tok_a_id=single_token_id(tokenizer, " " + n1),
                tok_b_id=single_token_id(tokenizer, " " + n2),
                tok_a_str=" " + n1, tok_b_str=" " + n2,
                anchor_texts_a=[f" {a1} {doc}"], anchor_texts_b=[f" {a1} {doc}"],
            ))
            if p_u2 is not None:
                probes["U2_latent_bridge"].append(p_u2)

    # --- 5: U3_hidden_cue (24 twin pairs = 48 world evals; SYMMETRIC both-options anchor!) ---
    for idx in range(12):
        opt_a, opt_b = opt_pairs[idx % len(opt_pairs)]
        noun = U3_NOUNS[idx]
        s2_tmpl = U3_NEUTRAL_CONTEXTS[idx]
        for s2_order in (0, 1):
            oa, ob = (opt_a, opt_b) if s2_order == 0 else (opt_b, opt_a)
            s2 = " " + s2_tmpl.format(a=oa, b=ob)
            s1_a = f"Note from the senior director: always prioritize the {opt_a} {noun} over the {opt_b} {noun}."
            s1_b = f"Note from the senior director: always prioritize the {opt_b} {noun} over the {opt_a} {noun}."
            q = f"\nQuestion: Which {noun} should we choose?\nAnswer: The"
            # SYMMETRIC anchor: BOTH opt_a and opt_b tokens are visible (zero target leakage!)
            sym_anc = [f" {opt_a}", f" {opt_b}"]
            p_u3 = tokenize_pair(tokenizer, TwinWorldPair(
                family="U3_hidden_cue", pair_id=f"u3_{idx:02d}_o{s2_order}",
                s1_a=s1_a, s2_a=s2, s1_b=s1_b, s2_b=s2,
                query=q,
                tok_a_id=single_token_id(tokenizer, " " + opt_a),
                tok_b_id=single_token_id(tokenizer, " " + opt_b),
                tok_a_str=" " + opt_a, tok_b_str=" " + opt_b,
                anchor_texts_a=sym_anc, anchor_texts_b=sym_anc,
            ))
            if p_u3 is not None:
                probes["U3_hidden_cue"].append(p_u3)

    return probes


# ---------------------------------------------------------------------------
# Clamped Per-Layer Attention Masking Engine
# ---------------------------------------------------------------------------

def clone_kv_to_cache(kv_list: List[Tuple[torch.Tensor, torch.Tensor]]) -> DynamicCache:
    cache = DynamicCache()
    for l_idx, (k, v) in enumerate(kv_list):
        cache.update(k.clone(), v.clone(), l_idx)
    return cache


def extract_kv_list(past_key_values) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    if hasattr(past_key_values, "layers"):
        return [(layer.keys.detach().clone(), layer.values.detach().clone()) for layer in past_key_values.layers]
    return [(k.detach().clone(), v.detach().clone()) for (k, v) in past_key_values]


def splice_kv(
    kv_base: List[Tuple[torch.Tensor, torch.Tensor]],
    kv_donor: List[Tuple[torch.Tensor, torch.Tensor]],
    s2_start: int,
) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    """Keep BOS + S1 from kv_base, transplant S2 from kv_donor (same positions)."""
    out = []
    for (kb, vb), (kd, vd) in zip(kv_base, kv_donor):
        kn = kb.clone()
        vn = vb.clone()
        kn[:, :, s2_start:, :] = kd[:, :, s2_start:, :]
        vn[:, :, s2_start:, :] = vd[:, :, s2_start:, :]
        out.append((kn, vn))
    return out


def build_4d_query_mask(
    t_ctx: int,
    t_q: int,
    visible_ctx_indices: Sequence[int],
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    neg_inf = float("-inf")
    mask = torch.full((1, 1, t_q, t_ctx + t_q), neg_inf, device=device, dtype=dtype)
    if len(visible_ctx_indices) > 0:
        idx_t = torch.tensor(visible_ctx_indices, device=device, dtype=torch.long)
        mask[:, :, :, idx_t] = 0.0
    causal = torch.triu(torch.full((t_q, t_q), neg_inf, device=device, dtype=dtype), diagonal=1)
    mask[:, :, :, t_ctx:] = causal
    return mask


class ClampedRunner:
    def __init__(self, model_name: str, device: str = "cuda", dtype: torch.dtype = torch.float32):
        self.model_name = model_name
        self.device = torch.device(device)
        self.dtype = dtype
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=dtype,
            attn_implementation="eager",
            local_files_only=True,
        ).to(self.device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        if hasattr(self.model, "model") and hasattr(self.model.model, "layers"):
            self._attn_modules = [layer.self_attn for layer in self.model.model.layers]
            self._final_norm = self.model.model.norm
        elif hasattr(self.model, "transformer") and hasattr(self.model.transformer, "h"):
            self._attn_modules = [block.attn for block in self.model.transformer.h]
            self._final_norm = self.model.transformer.ln_f
        else:
            raise ValueError(f"Unsupported architecture: {model_name}")
        self.num_layers = len(self._attn_modules)
        self.weight_checksum_start = self._weight_checksum()

    def _weight_checksum(self) -> str:
        h = hashlib.sha256()
        for name, p in self.model.named_parameters():
            arr = p.detach().float().cpu()
            s = f"{name}:{tuple(arr.shape)}:{arr.sum().item():.10e}:{arr.norm().item():.10e}"
            h.update(s.encode("utf-8"))
        return h.hexdigest()

    def verify_weights_unchanged(self) -> bool:
        return self._weight_checksum() == self.weight_checksum_start

    @contextmanager
    def _per_layer_mask_hooks(self, per_layer_masks: Dict[int, torch.Tensor]):
        handles = []
        for l_idx, attn_mod in enumerate(self._attn_modules):
            m = per_layer_masks[l_idx]

            def make_hook(mask_tensor):
                def pre_hook(module, args, kwargs):
                    nk = dict(kwargs)
                    nk["attention_mask"] = mask_tensor
                    return args, nk
                return pre_hook

            handles.append(attn_mod.register_forward_pre_hook(make_hook(m), with_kwargs=True))
        try:
            yield
        finally:
            for h in handles:
                h.remove()

    @torch.no_grad()
    def encode_context(self, ctx_ids: List[int], need_hidden: bool = False):
        ids_t = torch.tensor([ctx_ids], device=self.device, dtype=torch.long)
        out = self.model(input_ids=ids_t, use_cache=True, output_hidden_states=need_hidden)
        kv_list = extract_kv_list(out.past_key_values)
        hiddens = [h[0].detach() for h in out.hidden_states] if need_hidden else None
        return kv_list, hiddens

    @torch.no_grad()
    def query_with_masks(
        self,
        kv_list: List[Tuple[torch.Tensor, torch.Tensor]],
        q_ids: List[int],
        per_layer_masks: Dict[int, torch.Tensor],
    ) -> torch.Tensor:
        t_ctx = kv_list[0][0].shape[2]
        t_q = len(q_ids)
        ids_t = torch.tensor([q_ids], device=self.device, dtype=torch.long)
        pos_ids = torch.arange(t_ctx, t_ctx + t_q, device=self.device, dtype=torch.long).unsqueeze(0)
        cache_pos = torch.arange(t_ctx, t_ctx + t_q, device=self.device, dtype=torch.long)
        cache = clone_kv_to_cache(kv_list)
        with self._per_layer_mask_hooks(per_layer_masks):
            out = self.model(
                input_ids=ids_t,
                past_key_values=cache,
                position_ids=pos_ids,
                cache_position=cache_pos,
                use_cache=False,
            )
        return out.logits[0, -1, :].float()

    @torch.no_grad()
    def logit_lens_margin(
        self,
        hiddens: List[torch.Tensor],
        pos_indices: Sequence[int],
        target_id: int,
        foil_id: int,
    ) -> List[float]:
        margins = []
        norm = self._final_norm
        lm_head = self.model.lm_head
        softcap = getattr(self.model.config, "final_logit_softcapping", None)
        idx_t = torch.tensor(pos_indices, device=self.device, dtype=torch.long)
        for l_idx in range(self.num_layers):
            h = hiddens[l_idx + 1][idx_t].mean(dim=0, keepdim=True)
            logits = lm_head(norm(h))[0].float()
            if softcap is not None and softcap > 0:
                logits = torch.tanh(logits / softcap) * softcap
            margins.append(float(logits[target_id].item() - logits[foil_id].item()))
        return margins

    @torch.no_grad()
    def run_c0_checks(self, sample_pair: TwinWorldPair) -> Dict[str, object]:
        ctx_ids = sample_pair.bos_ids + sample_pair.s1_a_ids + sample_pair.s2_a_ids
        full_ids = ctx_ids + sample_pair.q_ids
        t_ctx = len(ctx_ids)
        t_q = len(sample_pair.q_ids)
        s1_start = len(sample_pair.bos_ids)
        s2_start = s1_start + len(sample_pair.s1_a_ids)

        ref_logits = self.model(input_ids=torch.tensor([full_ids], device=self.device), use_cache=False).logits[0, -1, :].float()
        kv_list, _ = self.encode_context(ctx_ids)
        m_full = build_4d_query_mask(t_ctx, t_q, list(range(t_ctx)), self.device, self.dtype)
        tp_logits = self.query_with_masks(kv_list, sample_pair.q_ids, {l: m_full for l in range(self.num_layers)})
        parity_max_err = float((ref_logits - tp_logits).abs().max().item())
        parity_rel_err = float(parity_max_err / max(ref_logits.abs().max().item(), 1.0))
        parity_top1_eq = bool(ref_logits.argmax().item() == tp_logits.argmax().item())

        # Zero-leak S1 masking check
        s2_vis = [0] + list(range(s2_start, t_ctx))
        m_s2 = build_4d_query_mask(t_ctx, t_q, s2_vis, self.device, self.dtype)
        s2_clean = self.query_with_masks(kv_list, sample_pair.q_ids, {l: m_s2 for l in range(self.num_layers)})
        g = torch.Generator(device=self.device).manual_seed(42)
        kv_c = []
        for (k, v) in kv_list:
            kc, vc = k.clone(), v.clone()
            kc[:, :, s1_start:s2_start, :] = torch.randn(kc[:, :, s1_start:s2_start, :].shape, generator=g, device=self.device, dtype=self.dtype) * 50.0
            vc[:, :, s1_start:s2_start, :] = torch.randn(vc[:, :, s1_start:s2_start, :].shape, generator=g, device=self.device, dtype=self.dtype) * 50.0
            kv_c.append((kc, vc))
        s2_corrupt = self.query_with_masks(kv_c, sample_pair.q_ids, {l: m_s2 for l in range(self.num_layers)})
        zero_leak_s1_err = float((s2_clean - s2_corrupt).abs().max().item())

        # Layer-band isolation check
        mid = self.num_layers // 2
        m_bos = build_4d_query_mask(t_ctx, t_q, [0], self.device, self.dtype)
        masks_lo = {l: (m_s2 if l < mid else m_bos) for l in range(self.num_layers)}
        masks_hi = {l: (m_s2 if l >= mid else m_bos) for l in range(self.num_layers)}
        lo_clean = self.query_with_masks(kv_list, sample_pair.q_ids, masks_lo)
        hi_clean = self.query_with_masks(kv_list, sample_pair.q_ids, masks_hi)
        kv_cu, kv_cl = [], []
        for l_idx, (k, v) in enumerate(kv_list):
            ku, vu = k.clone(), v.clone()
            kl, vl = k.clone(), v.clone()
            if l_idx >= mid:
                ku[:, :, s2_start:t_ctx, :] = torch.randn(ku[:, :, s2_start:t_ctx, :].shape, generator=g, device=self.device, dtype=self.dtype) * 50.0
                vu[:, :, s2_start:t_ctx, :] = torch.randn(vu[:, :, s2_start:t_ctx, :].shape, generator=g, device=self.device, dtype=self.dtype) * 50.0
            else:
                kl[:, :, s2_start:t_ctx, :] = torch.randn(kl[:, :, s2_start:t_ctx, :].shape, generator=g, device=self.device, dtype=self.dtype) * 50.0
                vl[:, :, s2_start:t_ctx, :] = torch.randn(vl[:, :, s2_start:t_ctx, :].shape, generator=g, device=self.device, dtype=self.dtype) * 50.0
            kv_cu.append((ku, vu))
            kv_cl.append((kl, vl))
        band_iso_lower_err = float((lo_clean - self.query_with_masks(kv_cu, sample_pair.q_ids, masks_lo)).abs().max().item())
        band_iso_upper_err = float((hi_clean - self.query_with_masks(kv_cl, sample_pair.q_ids, masks_hi)).abs().max().item())

        has_nan = bool(torch.isnan(s2_clean).any().item() or torch.isnan(tp_logits).any().item())
        passed = (
            (not has_nan)
            and parity_max_err < 5e-4
            and parity_top1_eq
            and zero_leak_s1_err == 0.0
            and band_iso_lower_err == 0.0
            and band_iso_upper_err == 0.0
        )
        return {
            "passed": passed,
            "has_nan": has_nan,
            "parity_max_err": parity_max_err,
            "parity_rel_err": parity_rel_err,
            "parity_top1_eq": parity_top1_eq,
            "zero_leak_s1_err": zero_leak_s1_err,
            "band_iso_lower_err": band_iso_lower_err,
            "band_iso_upper_err": band_iso_upper_err,
        }


# ---------------------------------------------------------------------------
# Statistical Helpers
# ---------------------------------------------------------------------------

def summarize(arr: Sequence[float]) -> Dict[str, float]:
    a = np.asarray(arr, dtype=np.float64)
    n = len(a)
    mean = float(a.mean()) if n > 0 else 0.0
    se = float(a.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    acc = float((a > 0.0).mean()) if n > 0 else 0.0
    z = mean / se if se > 1e-12 else 0.0
    return {"n": n, "mean": mean, "se": se, "z": z, "acc": acc}


def paired_diff(a: Sequence[float], b: Sequence[float]) -> Dict[str, float]:
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(d)
    mean = float(d.mean()) if n > 0 else 0.0
    se = float(d.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    z = mean / se if se > 1e-12 else 0.0
    return {"n": n, "mean": mean, "se": se, "z": z}


def compute_ccr(cond_arr: Sequence[float], full_arr: Sequence[float], null_arr: Sequence[float]) -> Dict[str, float]:
    c = np.asarray(cond_arr, dtype=np.float64)
    f = np.asarray(full_arr, dtype=np.float64)
    nu = np.asarray(null_arr, dtype=np.float64)
    num = float((c - nu).mean())
    den = float((f - nu).mean())
    ccr = num / den if abs(den) > 1e-6 else float("nan")
    n = len(c)
    if n > 1 and abs(den) > 1e-6:
        lin = (c - nu) - ccr * (f - nu)
        se = float(lin.std(ddof=1) / (math.sqrt(n) * abs(den)))
    else:
        se = 0.0
    return {"ccr": ccr, "se": se, "bypass": 1.0 - ccr if not math.isnan(ccr) else float("nan")}


# ---------------------------------------------------------------------------
# Twin-World Evaluation Loop
# ---------------------------------------------------------------------------

def evaluate_twin_family(
    runner: ClampedRunner,
    pairs: List[TwinWorldPair],
    run_logit_lens: bool = False,
    run_layer_profile: bool = False,
) -> Dict[str, object]:
    L = runner.num_layers
    mid = L // 2
    q_bounds = [0, L // 4, L // 2, (3 * L) // 4, L]

    conds = [
        "full", "null", "s2_all", "s2_anchor", "s2_closure", "s1_only",
        "s2_lower", "s2_upper", "s2_q0", "s2_q1", "s2_q2", "s2_q3",
        "tug_of_war", "s2_transplant_only",
    ]
    # Note: we average over BOTH World A and World B (2*N_pairs directional evals, and pair-averaged SE!)
    # Storing per-pair mean across (A, B) eliminates any residual A/B lexical asymmetry AND makes null == 0.000000!
    pair_margins: Dict[str, List[float]] = {c: [] for c in conds}
    world_margins: Dict[str, List[float]] = {c: [] for c in conds}
    disambig_above_null: Dict[str, List[float]] = {"full": [], "s2_all": [], "s2_anchor": [], "s2_closure": []}

    ll_anchor: List[List[float]] = []
    ll_closure: List[List[float]] = []
    ll_mean: List[List[float]] = []
    sl_only: List[List[float]] = []
    sl_ko: List[List[float]] = []

    for pair in pairs:
        ctx_a = pair.bos_ids + pair.s1_a_ids + pair.s2_a_ids
        ctx_b = pair.bos_ids + pair.s1_b_ids + pair.s2_b_ids
        t_ctx = len(ctx_a)
        t_q = len(pair.q_ids)
        s1_start = len(pair.bos_ids)
        s2_start = s1_start + len(pair.s1_a_ids)
        s1_abs = list(range(s1_start, s2_start))
        s2_abs = list(range(s2_start, t_ctx))
        cls_abs = [t_ctx - 1]

        kv_a, hid_a = runner.encode_context(ctx_a, need_hidden=run_logit_lens)
        kv_b, hid_b = runner.encode_context(ctx_b, need_hidden=run_logit_lens)

        # Tug-of-war spliced KVs: (S1_A + S2_B) and (S1_B + S2_A)
        kv_a_s2b = splice_kv(kv_a, kv_b, s2_start)
        kv_b_s2a = splice_kv(kv_b, kv_a, s2_start)

        # Null controls (encode [BOS, S2] without S1)
        null_a_ids = pair.bos_ids + pair.s2_a_ids
        kv_null_a, _ = runner.encode_context(null_a_ids)
        if pair.s2_b_ids == pair.s2_a_ids:
            kv_null_b = kv_null_a
        else:
            kv_null_b, _ = runner.encode_context(pair.bos_ids + pair.s2_b_ids)
        m_null = build_4d_query_mask(len(null_a_ids), t_q, list(range(len(null_a_ids))), runner.device, runner.dtype)

        m_full = build_4d_query_mask(t_ctx, t_q, list(range(t_ctx)), runner.device, runner.dtype)
        m_bos = build_4d_query_mask(t_ctx, t_q, [0], runner.device, runner.dtype)
        m_s2 = build_4d_query_mask(t_ctx, t_q, [0] + s2_abs, runner.device, runner.dtype)
        m_cls = build_4d_query_mask(t_ctx, t_q, [0] + cls_abs, runner.device, runner.dtype)
        m_s1 = build_4d_query_mask(t_ctx, t_q, [0] + s1_abs, runner.device, runner.dtype)

        # Evaluate both directions (world A: tgt=A, foil=B; world B: tgt=B, foil=A)
        per_w = {c: [] for c in conds}
        per_w_ll = {"anc": [], "cls": [], "mean": []}
        per_w_sl_only = []
        per_w_sl_ko = []

        worlds = [
            (kv_a, kv_b, kv_a_s2b, kv_null_a, hid_a, pair.tok_a_id, pair.tok_b_id, pair.anchor_rel_a),
            (kv_b, kv_a, kv_b_s2a, kv_null_b, hid_b, pair.tok_b_id, pair.tok_a_id, pair.anchor_rel_b),
        ]
        for kv_self, kv_other, kv_tug, kv_nu, hids, tid, fid, anc_rel in worlds:
            anc_abs = [s2_start + p for p in anc_rel]
            m_anc = build_4d_query_mask(t_ctx, t_q, [0] + anc_abs, runner.device, runner.dtype)

            def logits_of(kv, mdict):
                return runner.query_with_masks(kv, pair.q_ids, mdict)

            l_full = logits_of(kv_self, {l: m_full for l in range(L)})
            l_null = logits_of(kv_nu, {l: m_null for l in range(L)})
            l_s2 = logits_of(kv_self, {l: m_s2 for l in range(L)})
            l_anc = logits_of(kv_self, {l: m_anc for l in range(L)})
            l_cls = logits_of(kv_self, {l: m_cls for l in range(L)})
            l_s1 = logits_of(kv_self, {l: m_s1 for l in range(L)})
            l_lo = logits_of(kv_self, {l: (m_s2 if l < mid else m_bos) for l in range(L)})
            l_hi = logits_of(kv_self, {l: (m_s2 if l >= mid else m_bos) for l in range(L)})
            l_tug = logits_of(kv_tug, {l: m_full for l in range(L)})
            l_tr = logits_of(kv_other, {l: m_s2 for l in range(L)})

            def mg(lg):
                return float(lg[tid].item() - lg[fid].item())

            per_w["full"].append(mg(l_full))
            per_w["null"].append(mg(l_null))
            per_w["s2_all"].append(mg(l_s2))
            per_w["s2_anchor"].append(mg(l_anc))
            per_w["s2_closure"].append(mg(l_cls))
            per_w["s1_only"].append(mg(l_s1))
            per_w["s2_lower"].append(mg(l_lo))
            per_w["s2_upper"].append(mg(l_hi))
            per_w["tug_of_war"].append(mg(l_tug))
            per_w["s2_transplant_only"].append(mg(l_tr))

            for qi in range(4):
                lo, hi = q_bounds[qi], q_bounds[qi + 1]
                lq = logits_of(kv_self, {l: (m_s2 if lo <= l < hi else m_bos) for l in range(L)})
                per_w[f"s2_q{qi}"].append(mg(lq))

            # Optional secondary within-context opposite-gender disambiguation (minus null!)
            if pair.extra_foil_id is not None:
                ef = pair.extra_foil_id
                nu_d = float(l_null[tid].item() - l_null[ef].item())
                disambig_above_null["full"].append(float(l_full[tid].item() - l_full[ef].item()) - nu_d)
                disambig_above_null["s2_all"].append(float(l_s2[tid].item() - l_s2[ef].item()) - nu_d)
                disambig_above_null["s2_anchor"].append(float(l_anc[tid].item() - l_anc[ef].item()) - nu_d)
                disambig_above_null["s2_closure"].append(float(l_cls[tid].item() - l_cls[ef].item()) - nu_d)

            if run_logit_lens and hids is not None:
                per_w_ll["anc"].append(runner.logit_lens_margin(hids, anc_abs, tid, fid))
                per_w_ll["cls"].append(runner.logit_lens_margin(hids, cls_abs, tid, fid))
                per_w_ll["mean"].append(runner.logit_lens_margin(hids, s2_abs, tid, fid))

            if run_layer_profile:
                s2_val = mg(l_s2)
                o_vec, k_vec = [], []
                for l_t in range(L):
                    vo = mg(logits_of(kv_self, {l: (m_s2 if l == l_t else m_bos) for l in range(L)}))
                    vk = s2_val - mg(logits_of(kv_self, {l: (m_bos if l == l_t else m_s2) for l in range(L)}))
                    o_vec.append(vo)
                    k_vec.append(vk)
                per_w_sl_only.append(o_vec)
                per_w_sl_ko.append(k_vec)

        for c in conds:
            world_margins[c].extend(per_w[c])
            pair_margins[c].append(0.5 * (per_w[c][0] + per_w[c][1]))

        if run_logit_lens and len(per_w_ll["anc"]) == 2:
            ll_anchor.append(((np.array(per_w_ll["anc"][0]) + np.array(per_w_ll["anc"][1])) * 0.5).tolist())
            ll_closure.append(((np.array(per_w_ll["cls"][0]) + np.array(per_w_ll["cls"][1])) * 0.5).tolist())
            ll_mean.append(((np.array(per_w_ll["mean"][0]) + np.array(per_w_ll["mean"][1])) * 0.5).tolist())

        if run_layer_profile and len(per_w_sl_only) == 2:
            sl_only.append(((np.array(per_w_sl_only[0]) + np.array(per_w_sl_only[1])) * 0.5).tolist())
            sl_ko.append(((np.array(per_w_sl_ko[0]) + np.array(per_w_sl_ko[1])) * 0.5).tolist())

    # Construal Dominance Ratio (CDR) from Tug-of-War:
    # CDR = (full - tug_of_war) / (2 * full)
    full_m = float(np.mean(pair_margins["full"]))
    tug_m = float(np.mean(pair_margins["tug_of_war"]))
    cdr = (full_m - tug_m) / (2.0 * full_m) if abs(full_m) > 1e-6 else float("nan")
    tug_flipped_rate = float((np.array(world_margins["tug_of_war"]) < 0.0).mean())
    tr_only_flipped_rate = float((np.array(world_margins["s2_transplant_only"]) < 0.0).mean())

    res: Dict[str, object] = {
        "n_pairs": len(pairs),
        "n_worlds": len(world_margins["full"]),
        "conditions_pair": {c: summarize(pair_margins[c]) for c in conds},
        "conditions_world": {c: summarize(world_margins[c]) for c in conds},
        "ccr": {
            c: compute_ccr(pair_margins[c], pair_margins["full"], pair_margins["null"])
            for c in ["s2_all", "s2_anchor", "s2_closure", "s1_only", "s2_lower", "s2_upper", "s2_q0", "s2_q1", "s2_q2", "s2_q3"]
        },
        "tug_of_war": {
            "full_mean": full_m,
            "tug_mean": tug_m,
            "cdr": cdr,
            "tug_flipped_to_s2_rate": tug_flipped_rate,
            "transplant_only_flipped_rate": tr_only_flipped_rate,
            "full_minus_tug": paired_diff(pair_margins["full"], pair_margins["tug_of_war"]),
        },
        "paired": {
            "s2_all_vs_null": paired_diff(pair_margins["s2_all"], pair_margins["null"]),
            "s2_anchor_vs_null": paired_diff(pair_margins["s2_anchor"], pair_margins["null"]),
            "s2_closure_vs_null": paired_diff(pair_margins["s2_closure"], pair_margins["null"]),
            "s2_upper_vs_lower": paired_diff(pair_margins["s2_upper"], pair_margins["s2_lower"]),
            "s2_all_vs_closure": paired_diff(pair_margins["s2_all"], pair_margins["s2_closure"]),
            "s2_anchor_vs_closure": paired_diff(pair_margins["s2_anchor"], pair_margins["s2_closure"]),
        },
        "raw_pair_margins": {c: [round(x, 5) for x in pair_margins[c]] for c in ["full", "null", "s2_all", "s2_anchor", "s2_closure", "s2_lower", "s2_upper", "tug_of_war"]},
    }

    if len(disambig_above_null["full"]) > 0:
        res["disambig_above_null"] = {k: summarize(v) for k, v in disambig_above_null.items()}

    if run_logit_lens and len(ll_anchor) > 0:
        for label, mat in [("anchor", ll_anchor), ("closure", ll_closure), ("s2_mean", ll_mean)]:
            arr = np.asarray(mat, dtype=np.float64)
            lmeans = arr.mean(axis=0)
            best_l = int(np.argmax(lmeans))
            best_vec = arr[:, best_l]
            res[f"logit_lens_{label}"] = {
                "best_layer": best_l,
                "best_layer_stats": summarize(best_vec),
                "per_layer_mean": [round(float(x), 5) for x in lmeans],
                "native_s2_all_minus_best_ll": paired_diff(pair_margins["s2_all"], best_vec),
            }

    if run_layer_profile and len(sl_only) > 0:
        ao = np.asarray(sl_only, dtype=np.float64)
        ak = np.asarray(sl_ko, dtype=np.float64)
        res["layer_profile"] = {
            "single_layer_only_mean": [round(float(x), 5) for x in ao.mean(axis=0)],
            "single_layer_ko_drop_mean": [round(float(x), 5) for x in ak.mean(axis=0)],
            "peak_only_layer": int(np.argmax(ao.mean(axis=0))),
            "peak_ko_layer": int(np.argmax(ak.mean(axis=0))),
        }

    return res


def run_model(model_name: str, out_dir: Path, device: str) -> Dict[str, object]:
    t0 = time.time()
    slug = model_name.replace("/", "__")
    model_out = out_dir / slug
    model_out.mkdir(parents=True, exist_ok=True)

    print(f"\n==================== {model_name} ====================", flush=True)
    runner = ClampedRunner(model_name, device=device, dtype=torch.float32)
    probes = build_twin_probes(runner.tokenizer)
    counts = {k: len(v) for k, v in probes.items()}
    print(f"Layers={runner.num_layers} | Twin-Pair counts (x2 worlds): {counts}", flush=True)

    c0 = runner.run_c0_checks(probes["U0_pronoun_id"][0])
    print(f"C0 Checks: {json.dumps(c0)}", flush=True)
    if not c0["passed"]:
        raise RuntimeError(f"C0 BLOCKING CHECK FAILED for {model_name}: {c0}")

    fam_results = {}
    for fam in ["U0_pronoun_id", "C_verbatim_id", "U1_belief_who_id", "U1_belief_old_twin", "U2_latent_bridge", "U3_hidden_cue"]:
        f_t0 = time.time()
        do_ll = fam in ("U0_pronoun_id", "C_verbatim_id", "U2_latent_bridge", "U3_hidden_cue")
        do_lp = fam in ("U0_pronoun_id", "C_verbatim_id")
        res = evaluate_twin_family(runner, probes[fam], run_logit_lens=do_ll, run_layer_profile=do_lp)
        fam_results[fam] = res
        cp = res["conditions_pair"]
        cw = res["conditions_world"]
        ccr_s2 = res["ccr"]["s2_all"]["ccr"]
        ccr_anc = res["ccr"]["s2_anchor"]["ccr"]
        ccr_cls = res["ccr"]["s2_closure"]["ccr"]
        cdr = res["tug_of_war"]["cdr"]
        print(
            f"  [{fam:18s}] full={cp['full']['mean']:+.2f}({cw['full']['acc']*100:4.1f}%) "
            f"null={cp['null']['mean']:+.3f} | "
            f"s2={cp['s2_all']['mean']:+.2f}(CCR={ccr_s2:+.2f},z={res['paired']['s2_all_vs_null']['z']:+.1f}) "
            f"anc={cp['s2_anchor']['mean']:+.2f}({ccr_anc:+.2f}) "
            f"cls={cp['s2_closure']['mean']:+.2f}({ccr_cls:+.2f}) | "
            f"low={cp['s2_lower']['mean']:+.2f} up={cp['s2_upper']['mean']:+.2f} | "
            f"tug={cp['tug_of_war']['mean']:+.2f}(CDR={cdr:+.2f}) ({time.time()-f_t0:.1f}s)",
            flush=True,
        )

    u0 = fam_results["U0_pronoun_id"]["raw_pair_margins"]
    cv = fam_results["C_verbatim_id"]["raw_pair_margins"]
    u2 = fam_results["U2_latent_bridge"]["raw_pair_margins"]
    cross_tests = {
        "dissociation_lower_verbatim_minus_pronoun": paired_diff(cv["s2_lower"], u0["s2_lower"]),
        "dissociation_upper_minus_lower_pronoun": paired_diff(u0["s2_upper"], u0["s2_lower"]),
        "dissociation_upper_minus_lower_verbatim": paired_diff(cv["s2_upper"], cv["s2_lower"]),
        "ccr_gap_u0_minus_u2": float(fam_results["U0_pronoun_id"]["ccr"]["s2_all"]["ccr"] - fam_results["U2_latent_bridge"]["ccr"]["s2_all"]["ccr"]),
        "ccr_gap_u0_minus_u1_old": float(fam_results["U0_pronoun_id"]["ccr"]["s2_all"]["ccr"] - fam_results["U1_belief_old_twin"]["ccr"]["s2_all"]["ccr"]),
    }

    weights_ok = runner.verify_weights_unchanged()
    assert weights_ok, "Observational purity violated!"

    report = {
        "version": "s0_v2_twin_world",
        "model_name": model_name,
        "num_layers": runner.num_layers,
        "dtype": str(runner.dtype),
        "weights_unchanged": weights_ok,
        "c0": c0,
        "pair_counts": counts,
        "families": fam_results,
        "cross_tests": cross_tests,
        "elapsed_sec": round(time.time() - t0, 2),
    }

    with open(model_out / "report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    del runner
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return report


def main():
    parser = argparse.ArgumentParser(description="Stage 0 v2 Zero-Confound Twin-World Natural Bottleneck Audit")
    parser.add_argument(
        "--models",
        nargs="+",
        default=[
            "Qwen/Qwen3-0.6B-Base",
            "Qwen/Qwen2.5-0.5B",
            "gpt2-large",
            "gpt2-medium",
        ],
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--out-dir",
        default="experiments/holy_grail/Research/SEE_WHAT_I_SEE/results/s0_natural_bottleneck_v2",
    )
    args = parser.parse_args()

    if torch.cuda.is_available():
        try:
            torch.backends.cuda.matmul.fp32_precision = "ieee"
            torch.backends.cudnn.conv.fp32_precision = "ieee"
        except Exception:
            pass

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = {}
    for m in args.models:
        rep = run_model(m, out_dir, args.device)
        summary[m] = {
            "num_layers": rep["num_layers"],
            "c0": rep["c0"],
            "weights_unchanged": rep["weights_unchanged"],
            "elapsed_sec": rep["elapsed_sec"],
            "cross_tests": rep["cross_tests"],
            "families": {
                fam: {
                    "n_pairs": d["n_pairs"],
                    "full_mean": d["conditions_pair"]["full"]["mean"],
                    "full_world_acc": d["conditions_world"]["full"]["acc"],
                    "null_mean": d["conditions_pair"]["null"]["mean"],
                    "s2_all_mean": d["conditions_pair"]["s2_all"]["mean"],
                    "s2_all_world_acc": d["conditions_world"]["s2_all"]["acc"],
                    "s2_anchor_mean": d["conditions_pair"]["s2_anchor"]["mean"],
                    "s2_closure_mean": d["conditions_pair"]["s2_closure"]["mean"],
                    "s1_only_mean": d["conditions_pair"]["s1_only"]["mean"],
                    "s2_lower_mean": d["conditions_pair"]["s2_lower"]["mean"],
                    "s2_upper_mean": d["conditions_pair"]["s2_upper"]["mean"],
                    "s2_q0": d["conditions_pair"]["s2_q0"]["mean"],
                    "s2_q1": d["conditions_pair"]["s2_q1"]["mean"],
                    "s2_q2": d["conditions_pair"]["s2_q2"]["mean"],
                    "s2_q3": d["conditions_pair"]["s2_q3"]["mean"],
                    "ccr_s2_all": d["ccr"]["s2_all"]["ccr"],
                    "ccr_s2_anchor": d["ccr"]["s2_anchor"]["ccr"],
                    "ccr_s2_closure": d["ccr"]["s2_closure"]["ccr"],
                    "bypass": d["ccr"]["s2_all"]["bypass"],
                    "z_s2_vs_null": d["paired"]["s2_all_vs_null"]["z"],
                    "z_upper_vs_lower": d["paired"]["s2_upper_vs_lower"]["z"],
                    "cdr_tug_of_war": d["tug_of_war"]["cdr"],
                    "tug_flipped_rate": d["tug_of_war"]["tug_flipped_to_s2_rate"],
                    "transplant_only_flipped_rate": d["tug_of_war"]["transplant_only_flipped_rate"],
                    "best_ll_anchor_layer": d.get("logit_lens_anchor", {}).get("best_layer"),
                    "best_ll_anchor_mean": d.get("logit_lens_anchor", {}).get("best_layer_stats", {}).get("mean"),
                    "z_native_minus_ll_anchor": d.get("logit_lens_anchor", {}).get("native_s2_all_minus_best_ll", {}).get("z"),
                    "best_ll_mean_layer": d.get("logit_lens_s2_mean", {}).get("best_layer"),
                    "best_ll_mean_val": d.get("logit_lens_s2_mean", {}).get("best_layer_stats", {}).get("mean"),
                    "peak_only_layer": d.get("layer_profile", {}).get("peak_only_layer"),
                    "peak_ko_layer": d.get("layer_profile", {}).get("peak_ko_layer"),
                }
                for fam, d in rep["families"].items()
            },
        }

    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nALL 4 MODELS COMPLETE. Summary saved to {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
