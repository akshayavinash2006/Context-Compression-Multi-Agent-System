"""Token-based communication: a compact, fixed-vocabulary code format for agent messages.

The prompt method sends memory as English lines:
    [M7 | sensor | t=3] CNC 8 spindle bearing vibration 8.6 mm/s at 20:00, above the 6 mm/s limit.
The token protocol sends the same facts as compact codes:
    [M7] S3 cnc-8 SB vibration 8.6mm/s @20:00 above 6mm/s limit
with a legend (code = meaning) for the codes that appear, so the receiving model can read it.

Design rules
- Facts are never dropped: numbers, units, machine IDs, negations and citation IDs survive.
- A code is only used if it is *shorter in tokens* than the phrase it replaces, measured with the
  shared tokenizer (`agents.token_counter`). Common words like "vibration" are already one token,
  so abbreviating them would cost tokens; the codebook filters those out automatically.
- Encoding is reversible enough for checking: `decode_line` restores the header and every coded
  phrase (dropped articles are not restored).
"""
from __future__ import annotations

import re
from pathlib import Path

import yaml

from graphmem.config import resolve_path

HEADER = re.compile(r"^\[(M\d+)( original)? \| ([^|\]]+) \| t=(\d+)\]\s*(.*)$")
CODED_HEADER = re.compile(r"^\[(M\d+)\]\s+([A-Z][A-Za-z]*?)(\d+)\s*(.*)$")
MACHINE = re.compile(r"\b(cnc|vmc|hmc|lathe|press|mill|grinder|robot|edm|prs|rob|pnt|asm|agv|qc)"
                     r"[\s\-‑]?(\d{1,4})\b(?![.:]\d)", re.I)
TIME = re.compile(r"\bat (\d{1,2}:\d{2})\b")
UNITS = [  # (pattern, compact form, decode pattern, decoded form)
    (re.compile(r"(\d) ?mm/s\b"), r"\1mm/s", None, None),
    (re.compile(r"(\d) ?°C\b"), r"\1C", re.compile(r"(\d)C\b"), r"\1 °C"),
    (re.compile(r"(\d) months?\b"), r"\1mo", re.compile(r"(\d)mo\b"), r"\1 months"),
    (re.compile(r"(\d) days?\b"), r"\1d", re.compile(r"(\d)d\b"), r"\1 days"),
    (re.compile(r"(\d) hours?\b"), r"\1h", re.compile(r"(\d)h\b"), r"\1 hours"),
    (re.compile(r"(\d) bar\b"), r"\1bar", re.compile(r"(\d)bar\b"), r"\1 bar"),
]
DROP = re.compile(r"\b(?:the|a|an|is|are|was|were|been|that|which|then|also|very)\b ?")
SPACES = re.compile(r"\s{2,}")

CORE_AGENTS = {"sensor": "S", "history": "H", "diagnosis": "D", "report": "R",
               "spc": "Q", "traceability": "T", "predictive": "P"}          # last three: car plant

# Hand-picked phrase codes; the vocabulary adds more. Each is kept only if it saves tokens.
BASE_CODES = {
    "spindle bearing": "SB", "ball screw": "BS", "coolant pump": "CP", "servo motor": "SM",
    "lubrication unit": "LU", "hydraulic pump": "HP", "vibration sensor": "VS", "drive belt": "DB",
    "service interval": "SI", "last replaced": "LR", "maintenance log": "ML", "rated flow": "RF",
    "motor current": "MC", "speed fluctuation": "SF", "temperature limit": "TL",
    "vibration limit": "VL", "calibration": "CAL", "maintenance": "MAINT", "replacement": "REPL",
    "electrode tip": "ET", "tip dressing": "TD", "weld controller": "WC", "welding gun": "WG",
    "curing oven": "CO", "oven burner": "OB", "bell atomizer": "BA", "conveyor chain": "CC",
    "battery pack": "BP", "guide tape": "GT", "laser gauge": "LG", "spray nozzle": "SN",
    "lubrication pump": "LP", "steel coil": "SC", "slide gib": "SG", "tonnage imbalance": "TI",
    "weld nugget": "WN", "position error": "PE", "cure temperature": "CT", "paint defect": "PD",
    "film build": "FB", "chain slack": "CS", "battery charge": "BC", "path deviation": "PDV",
    "reject rate": "RR", "water leak": "WL", "master-part check": "MPC", "oil level": "OL",
    "spare part": "SP", "die change": "DC", "safe stop": "SS",
}


def _auto_code(term: str) -> str:
    words = re.findall(r"[a-z]+", term.lower())
    return "".join(w[0] for w in words).upper() if len(words) > 1 else term[:4].upper()


class TokenCodec:
    """Encodes memory lines into the compact protocol and back."""

    def __init__(self, count_tokens, vocabulary_path: str | Path | None = None, zones: dict | None = None):
        self.count = count_tokens
        candidates = dict(BASE_CODES)
        try:
            vocab = yaml.safe_load(open(resolve_path(vocabulary_path or "domain/vocabulary.yaml"),
                                        encoding="utf-8"))
            for group in ("components", "symptoms", "maintenance"):
                for term in vocab.get(group, []):
                    if " " in term and term not in candidates:
                        candidates[term] = _auto_code(term)
        except OSError:
            pass
        self.codes: dict[str, str] = {}
        used: set[str] = set(CORE_AGENTS.values())
        # longest phrases first so "spindle bearing" wins over "bearing"
        for term in sorted(candidates, key=len, reverse=True):
            code = candidates[term]
            base, n = code, 2
            while code in used:
                code, n = f"{base}{n}", n + 1
            if self.count(" " + code) < self.count(" " + term):      # keep only codes that save tokens
                self.codes[term] = code
                used.add(code)
        self.decodes = {c: t for t, c in self.codes.items()}
        self._enc = [(re.compile(rf"\b{re.escape(t)}\b", re.I), c) for t, c in self.codes.items()]
        self._dec = [(re.compile(rf"\b{re.escape(c)}\b"), t)
                     for c, t in sorted(self.decodes.items(), key=lambda kv: -len(kv[0]))]
        self.agent_codes = dict(CORE_AGENTS)
        for zid in zones or {}:
            code = "Z" + re.sub(r"[^A-Za-z]", "", zid)[:2].title()
            while code in self.agent_codes.values():
                code += "x"
            self.agent_codes[zid] = code
        self.agent_names = {c: a for a, c in self.agent_codes.items()}

    # ---------- encoding ----------
    def agent_code(self, agent: str) -> str:
        if agent not in self.agent_codes:
            code = "Z" + re.sub(r"[^A-Za-z]", "", agent)[:2].title()
            while code in self.agent_names:
                code += "x"
            self.agent_codes[agent], self.agent_names[code] = code, agent
        return self.agent_codes[agent]

    def encode_text(self, text: str) -> str:
        out = MACHINE.sub(lambda m: f"{m.group(1).lower()}-{int(m.group(2))}", text)
        out = TIME.sub(r"@\1", out)
        for pat, rep, _, _ in UNITS:
            out = pat.sub(rep, out)
        for pat, code in self._enc:
            out = pat.sub(code, out)
        out = DROP.sub("", out)
        return SPACES.sub(" ", out).strip(" ,")

    def encode_line(self, line: str) -> str:
        m = HEADER.match(line.strip())
        if not m:
            return self.encode_text(line)
        mid, orig, agent, turn, body = m.groups()
        return f"[{mid}] {self.agent_code(agent.strip())}{turn}{'*' if orig else ''} {self.encode_text(body)}"

    def encode_context(self, context: str) -> str:
        return "\n".join(self.encode_line(ln) for ln in context.splitlines() if ln.strip())

    def used_codes(self, text: str) -> list[str]:
        return [c for c in self.decodes if re.search(rf"\b{re.escape(c)}\b", text)]

    def legend(self, text: str) -> str:
        """Codebook for the codes that actually appear in `text` (what the receiver needs)."""
        agents = sorted({m.group(2) for ln in text.splitlines() if (m := CODED_HEADER.match(ln.strip()))})
        parts = [f"{c}={self.agent_names.get(c, c)}" for c in agents]
        parts += [f"{c}={self.decodes[c]}" for c in self.used_codes(text)]
        return ", ".join(parts)

    # ---------- decoding ----------
    def decode_text(self, text: str) -> str:
        out = text
        for pat, term in self._dec:
            out = pat.sub(term, out)
        for _, _, pat, rep in UNITS:
            if pat is not None:
                out = pat.sub(rep, out)
        return re.sub(r"@(\d{1,2}:\d{2})", r"at \1", out)

    def decode_line(self, line: str) -> str:
        m = CODED_HEADER.match(line.strip())
        if not m:
            return self.decode_text(line)
        mid, code, turn, body = m.groups()
        orig = body.startswith("*")
        body = body.lstrip("* ")
        agent = self.agent_names.get(code, code.lower())
        return f"[{mid}{' original' if orig else ''} | {agent} | t={turn}] {self.decode_text(body)}"

    def decode_context(self, text: str) -> str:
        return "\n".join(self.decode_line(ln) for ln in text.splitlines())

    def is_coded(self, text: str) -> bool:
        return any(CODED_HEADER.match(ln.strip()) for ln in text.splitlines())
