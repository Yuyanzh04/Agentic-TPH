"""HiTPH V/J overlap reconstruction plus a legacy ANARCI audit method.

HiTPH Level-IV VDJ reconstruction uses the published split_level.ipynb V/J two-residue overlap splice; reference asset and version are recorded per result.
"""

from __future__ import annotations
from dataclasses import dataclass, field
import json
from pathlib import Path
import re

AA = frozenset("ACDEFGHIKLMNPQRSTVWY")
SPECIES = {"homo sapiens": "human", "mus musculus": "mouse", "macaca mulatta": "rhesus_macaque"}


@dataclass(frozen=True)
class ReconstructionResult:
    sequence: str | None
    reason: str
    v_gene: str = ""
    j_gene: str = ""
    species: str = ""
    reference_key: str = ""
    method: str = "IMGT104_junction_overlap"
    reference_version: str = "unspecified"


@dataclass(frozen=True)
class Reference:
    gene: str
    species: str
    region: str
    aligned: str
    partial: bool
    anchors: dict[str, int] = field(default_factory=dict)

    @property
    def sequence(self):
        return self.aligned.replace(".", "").replace("-", "")


class TcrReconstructor:
    def __init__(self, references, max_length=127, reference_version="unspecified"):
        self.references = references
        self.max_length = max_length
        self.reference_version = reference_version

    @classmethod
    def from_reference(cls, path, max_length=127):
        data = json.loads(Path(path).read_text())
        if data["schema"] != "IMGT_ANARCI_reference_v1":
            raise ValueError("Expected ANARCI-numbered IMGT reference")
        refs = {}
        reference_version = (
            str(data.get("source_fasta") or "unknown source")
            + " | "
            + str(data.get("numbering_tool") or "unknown numbering")
        )
        for raw in data["records"]:
            record = Reference(**raw)
            refs.setdefault((record.species, record.gene), []).append(record)
        return cls(refs, max_length, reference_version)

    @classmethod
    def from_imgt_fasta(cls, path, max_length=127):
        refs = {}
        header = None
        sequence = []

        def add():
            if header is None:
                return
            fields = header.rstrip("|").split("|")
            if len(fields) != 15:
                raise ValueError("Expected IMGT 15-field FASTA header: " + header)
            sp = SPECIES.get(fields[2].lower().split("_", 1)[0])
            gene = fields[1].upper()
            region = fields[4]
            if (
                not sp
                or region not in {"V-REGION", "J-REGION"}
                or not gene.startswith(("TRAV", "TRAJ", "TRBV", "TRBJ"))
            ):
                return
            record = Reference(
                gene, sp, region, "".join(sequence).upper(), "partial" in fields[13].lower()
            )
            key = (sp, gene)
            refs.setdefault(key, [])
            if record not in refs[key]:
                refs[key].append(record)

        with Path(path).open() as f:
            for line in f:
                line = line.strip()
                if line.startswith(">"):
                    add()
                    header = line[1:]
                    sequence = []
                elif line:
                    sequence.append(line)
        add()
        if not refs:
            raise ValueError("No supported TCR V/J reference records")
        return cls(refs, max_length)

    def _candidates(self, gene, sp, region):
        if not gene:
            return None, "missing_" + region.lower() + "_gene"
        # Sources sometimes append functionality notes or use *00 for an
        # unspecified allele. Preserve the source field; resolve its explicit
        # candidate set rather than selecting a default allele.
        annotation = re.sub(r"\s+\((?:F|ORF|P|SEE COMMENT)\)", "", gene)
        annotation = re.sub(r"\s+(?:F|ORF|P)$", "", annotation)
        tokens = re.split(r"[,;|]", annotation)
        families = {m.group(0) for token in tokens if (m := re.match(r"TR[AB][VJ]", token.strip()))}
        candidates = []
        for token in tokens:
            token = token.strip()
            token = re.sub(r"\s+\((?:F|ORF|P|SEE COMMENT)\)", "", token)
            token = re.sub(r"\s+(?:F|ORF|P)$", "", token)
            # Expand only an explicitly shared family within the same source
            # candidate list; a wholly missing family is not guessed.
            if token and token[0].isdigit():
                if len(families) != 1:
                    return None, "unsupported_gene_annotation"
                token = next(iter(families)) + token
            if token.endswith("*00"):
                token = token[:-3]
            token = re.sub(r"-DV(?=\d)", "/DV", token)
            if "*" in token:
                matches = self.references.get((sp, token), [])
            else:
                matches = [
                    r
                    for (s, g), records in self.references.items()
                    if s == sp and g.split("*")[0] == token
                    for r in records
                ]
            if not matches:
                return None, "unmapped_" + region.lower() + "_gene"
            candidates.extend(matches)
        if not candidates:
            return None, "unmapped_" + region.lower() + "_gene"
        return candidates, None

    def _resolve(self, gene, sp, region):
        candidates, reason = self._candidates(gene, sp, region)
        if reason:
            return None, reason
        # An allele-free gene is accepted only when the amino-acid references
        # agree, including the IMGT junction coordinates.
        signatures = {
            (r.sequence, r.partial, r.region, tuple(sorted(r.anchors.items()))) for r in candidates
        }
        if len(signatures) != 1:
            return None, "ambiguous_" + region.lower() + "_gene"
        r = candidates[0]
        if r.region != region + "-REGION":
            return None, "wrong_gene_region"
        if r.partial:
            return None, "partial_reference"
        if not r.sequence or set(r.sequence) - AA:
            return None, "nonstandard_reference_residue"
        return r, None

    def reconstruct(self, v_gene, j_gene, cdr3, species):
        """Reconstruct a variable chain with the published Hi-TPH overlap rule."""
        return self.reconstruct_detailed(v_gene, j_gene, cdr3, species).sequence

    def reconstruct_hitph_detailed(self, v_gene, j_gene, cdr3, species):
        """Apply the Hi-TPH split_level.ipynb V/CDR3/J splice to exact references.

        The published pipeline uses the exact supplied V/J gene identity, cuts
        V at the last occurrence of CDR3[:2], cuts J after the first occurrence
        of CDR3[-2:], and inserts the complete source CDR3. Reference sequences
        are species-specific; this method never chooses a different allele.
        """
        v_gene, j_gene, cdr3 = (str(x or "").strip().upper() for x in (v_gene, j_gene, cdr3))
        species_raw = str(species or "").strip().lower()
        species = SPECIES.get(species_raw, species_raw)

        def result(sequence, reason):
            return ReconstructionResult(
                sequence,
                reason,
                v_gene,
                j_gene,
                species,
                f"{species}:{v_gene}:{j_gene}",
                "HiTPH_split_level_vj_overlap",
                self.reference_version,
            )

        if species not in set(SPECIES.values()):
            return result(None, "unsupported_species")
        if not cdr3 or set(cdr3) - AA:
            return result(None, "invalid_cdr3")

        def exact_reference(gene, region):
            if not gene:
                return None, "missing_" + region.lower() + "_gene"
            records = self.references.get((species, gene), ())
            if not records:
                return None, "unmapped_" + region.lower() + "_gene"
            if any(r.gene != gene or r.region != region + "-REGION" for r in records):
                return None, "wrong_gene_region"
            sequences = {r.sequence for r in records if r.sequence and not (set(r.sequence) - AA)}
            if len(sequences) != 1 or len(sequences) != len({r.sequence for r in records}):
                return None, "ambiguous_" + region.lower() + "_gene"
            return next(iter(sequences)), None

        v_seq, reason = exact_reference(v_gene, "V")
        if reason:
            return result(None, reason)
        j_seq, reason = exact_reference(j_gene, "J")
        if reason:
            return result(None, reason)
        if not (
            (v_gene.startswith("TRAV") and j_gene.startswith("TRAJ"))
            or (v_gene.startswith("TRBV") and j_gene.startswith("TRBJ"))
        ):
            return result(None, "chain_gene_mismatch")

        v_cut = v_seq.rfind(cdr3[:2])
        j_match = j_seq.find(cdr3[-2:])
        j_cut = j_match + len(cdr3[-2:])
        # Preserve the original notebook's exact failure condition, including
        # its rejection when the J overlap cannot be found.
        if v_cut == -1 or j_cut == (-1 + len(cdr3[-2:])):
            return result(None, "hitph_vj_overlap_unresolved")
        assembled = v_seq[:v_cut] + cdr3 + j_seq[j_cut:]
        if cdr3 not in assembled:
            return result(None, "cdr3_not_preserved")
        minimum = 105 if v_gene.startswith("TRAV") else 109
        if not minimum <= len(assembled) <= 121:
            return result(None, "length_outside_hitph_reconstruction_window")
        return result(assembled, "ok")

    def reconstruct_imgt_anchored_detailed(self, v_gene, j_gene, cdr3, species):
        """Legacy ANARCI-anchor reconstruction retained for audit comparisons only."""
        v_gene, j_gene, cdr3 = (str(x or "").strip().upper() for x in (v_gene, j_gene, cdr3))
        species = str(species).strip().lower()

        def result(sequence, reason):
            return ReconstructionResult(
                sequence, reason, v_gene, j_gene, species, species + ":" + v_gene + ":" + j_gene
            )

        if species not in set(SPECIES.values()):
            return result(None, "unsupported_species")
        if not cdr3 or set(cdr3) - AA:
            return result(None, "invalid_cdr3")
        v, reason = self._resolve(v_gene, species, "V")
        if reason:
            return result(None, reason)
        j, reason = self._resolve(j_gene, species, "J")
        if reason:
            return result(None, reason)
        if not (
            (v.gene.startswith("TRAV") and j.gene.startswith("TRAJ"))
            or (v.gene.startswith("TRBV") and j.gene.startswith("TRBJ"))
        ):
            return result(None, "chain_gene_mismatch")
        # Reference-specific ANARCI coordinates account for species-specific
        # insertions/gaps in the distributed IMGT alignments.
        if not all(str(pos) in v.anchors for pos in (23, 41, 104)):
            return result(None, "v_numbering_unresolved")
        vs = v.sequence
        js = j.sequence
        boundary = v.anchors["104"]
        if any(vs[v.anchors[str(pos)]] != aa for pos, aa in ((23, "C"), (41, "W"), (104, "C"))):
            raise ValueError("Numbered reference framework anchor mismatch")
        if "118" not in j.anchors:
            return result(None, "j_numbering_unresolved")
        j_boundary = j.anchors["118"]
        v_matches = []
        for start in range(boundary, len(vs)):
            # A supplied conserved C must align to the reference C104.
            if cdr3.startswith("C") and start != boundary:
                continue
            length = 0
            while (
                start + length < len(vs)
                and length < len(cdr3)
                and vs[start + length] == cdr3[length]
            ):
                length += 1
            minimum = 1 if start == boundary and cdr3.startswith("C") else 2
            if length >= minimum:
                v_matches.append((length, vs[:start]))
        if not v_matches:
            return result(None, "v_junction_no_overlap")
        longest = max(n for n, _ in v_matches)
        prefixes = {p for n, p in v_matches if n == longest}
        if len(prefixes) != 1:
            return result(None, "ambiguous_v_junction")
        j_matches = []
        for end in range(1, j_boundary + 2):
            for length in range(1, min(end, len(cdr3)) + 1):
                if cdr3[-length:] == js[end - length : end]:
                    # A single residue is sufficient only at the annotated
                    # conserved J residue, never at an arbitrary upstream site.
                    if length == 1 and end != j_boundary + 1:
                        continue
                    j_matches.append((length, js[end:]))
        if not j_matches:
            return result(None, "j_junction_no_overlap")
        longest = max(n for n, _ in j_matches)
        suffixes = {s for n, s in j_matches if n == longest}
        if len(suffixes) != 1:
            return result(None, "ambiguous_j_junction")
        assembled = next(iter(prefixes)) + cdr3 + next(iter(suffixes))
        if cdr3 not in assembled:
            return result(None, "cdr3_not_preserved")
        if len(assembled) > self.max_length:
            return result(None, "length_cap_exceeded")
        return result(assembled, "ok")

    def reconstruct_detailed(self, v_gene, j_gene, cdr3, species):
        """Detailed default: exact-reference HiTPH V/J overlap reconstruction."""
        return self.reconstruct_hitph_detailed(v_gene, j_gene, cdr3, species)

    def reconstruct_consensus(self, v_gene, j_gene, cdr3, species):
        """Backward-compatible alias for the exact HiTPH reconstruction."""
        return self.reconstruct_detailed(v_gene, j_gene, cdr3, species)
