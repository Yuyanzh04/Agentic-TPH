"""Host record metadata shared by extraction and assembly.

Scientific payload values belong in fields and require field provenance.
These keys describe host identity, execution, or review state.
"""

import re


def semantic_description_allowed(value, role):
    """Prose methods and qualitative outcomes can be reviewed by meaning.

    Sequence, allele and quantitative fields retain literal source binding.
    Numeric characters in a method name do not make the method a reading.
    """
    return (
        isinstance(value, str)
        and bool(value.strip())
        and (role == "assay" or (role == "measurement" and not re.search(r"\d", value)))
    )


HOST_RECORD_METADATA_FIELDS = frozenset(
    {
        "analysis_code",
        "article_id",
        "assembly",
        "asset_id",
        "attempt_id",
        "attempt_number",
        "batch_id",
        "candidate_id",
        "completed",
        "consumer",
        "extraction_path",
        "field_provenance",
        "field_mapping",
        "final_successful_attempt",
        "group_id",
        "lineage",
        "mechanisms",
        "member_path",
        "model_request_id",
        "object_id",
        "observation",
        "observation_id",
        "program",
        "provenance",
        "provider",
        "provider_request_id",
        "provider_record_id",
        "record_id",
        "returncode",
        "route",
        "row_accounting",
        "run_id",
        "schema_version",
        "scope_unit_id",
        "scope_unit_ids",
        "semantic_decision",
        "semantic_evidence",
        "semantic_group_id",
        "session_id",
        "source",
        "source_column",
        "source_conflicts",
        "source_path",
        "source_record_key",
        "source_row",
        "source_unit_ids",
        "stage",
        "status",
        "table_unit_id",
        "target_unit_id",
        "target_unit_ids",
        "target_units",
        "task_id",
        "task_key",
        "timed_out",
        "tool_call_id",
        "unit_id",
        "unresolved_detail",
        "unresolved_link_count",
        "unresolved_reason",
        "unresolved_relation_status",
        "wall_seconds",
    }
)
