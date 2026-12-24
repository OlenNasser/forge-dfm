from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any, Callable, Literal, Optional

import trimesh

from backend.app.agents.fix_loop import FixLoopResult, max_fix_attempts, run_fix_loop
from backend.app.agents.llm_client import (
    generate_json,
    generate_json_with_tools,
    get_model_name,
)
from backend.app.agents.patch_runner import (
    describe_patch_ops,
    evaluate_patch,
    parse_patch_ops,
)
from backend.app.kernel.engine import analyze_trimesh, get_orientation_matrix
from backend.app.schemas import (
    AddDraftOp,
    AIReviewResponse,
    CustomOverrides,
    FixAttempt,
    GeometryReport,
    PatchOp,
    VerifiedPatch,
)

MAX_TOOL_CALLS = 2
MOLDED_PROCESS_IDS = {"injection_molding", "die_casting"}


def _collect_patch_ops(
    raw_engineer: dict[str, Any], process_id: str, report: GeometryReport
) -> list[PatchOp]:
    """Validate Agent 2's operations; draft is only allowed where it fixes a reported defect."""
    raw_ops = raw_engineer.get("patch_ops") or []
    action = raw_engineer.get("patch_action")
    if action and isinstance(raw_ops, list):
        raw_ops = [*raw_ops, action]
    ops = parse_patch_ops(raw_ops)
    needs_draft = process_id in MOLDED_PROCESS_IDS and any(
        d.defect_type == "draft_angle" for d in report.defects
    )
    return [op for op in ops if needs_draft or not isinstance(op, AddDraftOp)]


TEST_VARIANT_DECLARATION: dict[str, Any] = {
    "name": "test_design_variant",
    "description": (
        "Run the live deterministic ForgeDFM geometry kernel on the cached CAD mesh "
        "with an alternative manufacturing process, build axis orientation, flip setting, "
        "endmill diameter, or minimum draft angle to gather real before/after scores."
    ),
    "parameters": {
        "type": "OBJECT",
        "properties": {
            "process_id": {
                "type": "STRING",
                "description": "Target process_id from the available profiles list.",
            },
            "build_axis": {
                "type": "STRING",
                "description": "Build/pull/tool axis mapped to +Z: AUTO, X, Y, or Z.",
            },
            "flip_part": {
                "type": "BOOLEAN",
                "description": "Flip the part 180 degrees around X after axis alignment.",
            },
            "allow_flips": {
                "type": "BOOLEAN",
                "description": "Permit multi-setup part flips for subtractive CNC processes.",
            },
            "tool_diameter_mm": {
                "type": "NUMBER",
                "description": "Optional override for CNC endmill diameter in mm.",
            },
            "min_draft_deg": {
                "type": "NUMBER",
                "description": "Optional override for minimum formative draft angle in degrees.",
            },
        },
        "required": ["process_id"],
    },
}


def _compact_report(report: GeometryReport) -> dict[str, Any]:
    """Serialize a GeometryReport without raw face_indices arrays for lean LLM prompts."""
    compact_defects = [
        {
            "id": d.id,
            "defect_type": d.defect_type,
            "severity": d.severity,
            "summary": d.summary,
            "measured_value": d.measured_value,
            "threshold_value": d.threshold_value,
            "unit": d.unit,
            "face_count": len(d.face_indices),
            "centroid_mm": d.centroid_mm,
        }
        for d in report.defects
    ]

    payload: dict[str, Any] = {
        "filename": report.filename,
        "process_id": report.process_id,
        "bounding_box_mm": report.bounding_box_mm,
        "volume_cm3": report.volume_cm3,
        "surface_area_cm2": report.surface_area_cm2,
        "triangle_count": report.triangle_count,
        "manufacturability_score": report.manufacturability_score,
        "verdict": report.verdict,
        "selected_orientation": report.selected_orientation,
        "defects": compact_defects,
    }
    if report.cnc_assessment is not None:
        payload["cnc_assessment"] = report.cnc_assessment.model_dump()
    if report.additive_assessment is not None:
        payload["additive_assessment"] = report.additive_assessment.model_dump()
    if report.formative_assessment is not None:
        fa = report.formative_assessment
        payload["formative_assessment"] = {
            "mold_pull_axes": "±Z (2-part pull)",
            "pull_axis_visibility_pct": fa.pull_axis_visibility_pct,
            "draft_compliance_pct": fa.draft_compliance_pct,
            "undercut_area_cm2": fa.undercut_area_cm2,
            "negative_draft_area_cm2": fa.negative_draft_area_cm2,
            "internal_undercut_regions": fa.internal_undercut_regions,
            "external_undercut_regions": fa.external_undercut_regions,
        }
    if report.extrusion_assessment is not None:
        payload["extrusion_assessment"] = report.extrusion_assessment.model_dump()
    if report.cost_estimate is not None:
        payload["rough_cost_estimate_usd"] = report.cost_estimate.model_dump()
    return payload


# How Agent 2 must write automatic fixes; used for the first proposal and for retries
_PATCH_RULES = (
    '  "patch_ops": list of corner operations to apply automatically, or []. The ONLY supported '
    'entry is {"op": "fillet_internal_corners", "radius_mm": <number>}, which rounds sharp '
    'vertical internal corners. Whenever `sharp_internal_corner` is present in '
    '`BASELINE GEOMETRY REPORT` for a `.STEP` file, you MUST emit it using the minimum CNC '
    'internal corner radius from the report/profile.\n'
    '  "patch_action": {"op": "add_draft", "angle_deg": <recommended_deg>} or null. This tapers '
    'vertical planar and cylindrical walls for mold release. Whenever the process is '
    '`injection_molding` or `die_casting` and a `draft_angle` defect is present for a `.STEP` '
    'file, you MUST emit it, with angle_deg about 0.5 above that defect\'s `threshold_value` '
    '(allowed range 0.5 to 5.0). Otherwise use null.\n'
    '  For every other defect (surfacing, rib rebuilding, undercuts) use [] and null. Do NOT write '
    'code or invent other operations or fields: any unknown entry rejects the whole patch.\n'
)


@dataclass
class RedesignResult:
    feature_tree_fixes: list[Any]
    patch_summary: str
    loop: FixLoopResult


def _fixable_defects(process_id: str, report: GeometryReport) -> list[str]:
    """Defects that one of the automatic operations can address."""
    kinds = {"sharp_internal_corner"}
    if process_id in MOLDED_PROCESS_IDS:
        kinds.add("draft_angle")
    return sorted({d.defect_type for d in report.defects} & kinds)


def run_redesign_engineer(
    mesh: trimesh.Trimesh,
    filename: str,
    profile: dict[str, Any],
    overrides: Optional[CustomOverrides],
    baseline_report: GeometryReport,
    step_bytes: Optional[bytes],
    mode: str = "cloud",
    context: str = "",
    max_attempts: Optional[int] = None,
    on_attempt: Callable[[FixAttempt], None] = lambda _attempt: None,
) -> RedesignResult:
    """Agent 2: propose fixes, then apply, check and retry the ones that can be automated."""
    process_id = baseline_report.process_id
    baseline_json = json.dumps(_compact_report(baseline_report), indent=2)
    engineer_system = (
        "You are Agent 2 (CAD Redesign Engineer) on a shop-floor DFM Review Board. "
        "NEVER mention watertightness, open shells, non-manifold meshes, or 'stitch/knit solid' CAD repairs. Assume the underlying CAD solid is valid for CAM/tooling. "
        "Keep every field crisp and grounded strictly in `BASELINE GEOMETRY REPORT` — NEVER invent "
        "unmeasured wall/flange thicknesses and NEVER claim a specific planar parting Z-height "
        "(especially NEVER say 'Z = 0.0 mm'). "
        "Respond with a SINGLE strict JSON object with these exact keys:\n"
        '  "feature_tree_fixes": list of 2 to 4 objects, each with keys:\n'
        '    - "operation": short CAD tool name (e.g. "Fillet", "Draft", "Shell / Core Out", "Pass-Through Shut-Off", "Chamfer")\n'
        '    - "target_feature": concise feature/location referencing the defect region\n'
        '    - "parameters": exact value e.g. "R3.2 mm" or "+1.5 deg from flange face"\n'
        '    - "rationale": 1 crisp sentence explaining why this fixes the defect\n'
        + _PATCH_RULES
        + '  "patch_summary": short 1-line description of what the automatic patch does (or "")'
    )
    raw_engineer = generate_json(
        mode=mode,
        system_prompt=engineer_system,
        user_prompt=(
            f"BASELINE GEOMETRY REPORT:\n{baseline_json}\n\n{context}Return only the JSON object."
        ),
    )
    result = RedesignResult(
        feature_tree_fixes=raw_engineer.get("feature_tree_fixes") or [],
        patch_summary=str(raw_engineer.get("patch_summary") or "").strip(),
        loop=FixLoopResult(),
    )
    if not step_bytes:
        return result

    orient_mat = get_orientation_matrix(
        mesh=mesh,
        build_axis=(overrides.build_axis if overrides is not None else "AUTO"),
        flip_part=(overrides.flip_part if overrides is not None else False),
        profile=profile,
        overrides=overrides,
    )

    def evaluate(ops: list[PatchOp]) -> dict[str, Any]:
        return evaluate_patch(
            step_bytes=step_bytes,
            ops=ops,
            filename=filename,
            profile=profile,
            overrides=overrides,
            baseline_report=baseline_report,
            orient_mat=orient_mat,
        )

    def ask_again(attempts: list[FixAttempt]) -> list[PatchOp]:
        history = json.dumps([a.model_dump() for a in attempts], indent=2)
        raw = generate_json(
            mode=mode,
            system_prompt=(
                "You are Agent 2 (CAD Redesign Engineer). Your automatic fix was applied to the real CAD "
                "part and checked by a deterministic geometry kernel. Use its results to propose a "
                "DIFFERENT fix. Each attempt starts again from the original part, so include every "
                "operation you want. If a fix could not be built, the radius or angle is usually too "
                "large for the smallest feature: try a clearly smaller one. If it was built but a defect "
                "remains, the value is usually below the limit. A partial improvement is still useful. "
                "Respond with a SINGLE strict JSON object with these keys:\n"
                + _PATCH_RULES
                + "If nothing else is worth trying, use [] and null."
            ),
            user_prompt=(
                f"BASELINE GEOMETRY REPORT:\n{baseline_json}\n\n"
                f"ATTEMPTS SO FAR:\n{history}\n\nReturn only the JSON object."
            ),
        )
        return _collect_patch_ops(raw, process_id, baseline_report)

    result.loop = run_fix_loop(
        first_ops=_collect_patch_ops(raw_engineer, process_id, baseline_report),
        ask_again=ask_again,
        evaluate=evaluate,
        fixable=lambda report: _fixable_defects(process_id, report),
        baseline=baseline_report,
        max_attempts=max_attempts or max_fix_attempts(),
        on_attempt=on_attempt,
    )
    return result


def run_ai_review_board(
    mesh: trimesh.Trimesh,
    filename: str,
    process_id: str,
    profiles_by_id: dict[str, dict[str, Any]],
    overrides: Optional[CustomOverrides] = None,
    mode: Literal["cloud", "local"] = "cloud",
    user_notes: Optional[str] = None,
    step_bytes: Optional[bytes] = None,
    register_patched_mesh: Optional[Any] = None,
    report_progress: Callable[[dict[str, Any]], None] = lambda _event: None,
) -> AIReviewResponse:
    """Execute the 3-agent DFM Review Board (Strategist -> CAD Engineer -> Cost Critic)."""
    t_start = time.perf_counter()
    model_name = get_model_name(mode)

    base_profile = profiles_by_id.get(process_id)
    if base_profile is None:
        raise ValueError(f"Unknown process_id: '{process_id}'.")

    baseline_res = analyze_trimesh(
        mesh=mesh,
        filename=filename,
        profile=base_profile,
        overrides=overrides,
        include_mesh=False,
    )
    baseline_report = baseline_res.report
    compact_base = _compact_report(baseline_report)
    available_processes = [
        {"id": pid, "name": str(p.get("name", pid)), "category": str(p.get("category", ""))}
        for pid, p in profiles_by_id.items()
    ]

    tool_trace: list[dict[str, Any]] = []

    def test_design_variant(
        process_id: str,
        build_axis: str = "AUTO",
        flip_part: bool = False,
        allow_flips: bool = True,
        tool_diameter_mm: Optional[float] = None,
        min_draft_deg: Optional[float] = None,
    ) -> dict[str, Any]:
        if len(tool_trace) >= MAX_TOOL_CALLS:
            return {"error": f"Maximum of {MAX_TOOL_CALLS} tool calls reached."}

        target_profile = profiles_by_id.get(process_id)
        if target_profile is None:
            return {
                "error": f"Unknown process_id '{process_id}'. Valid IDs: {list(profiles_by_id.keys())}"
            }

        axis_clean = str(build_axis or "AUTO").upper()
        if axis_clean not in {"AUTO", "X", "Y", "Z"}:
            axis_clean = "AUTO"

        var_overrides = CustomOverrides(
            build_axis=axis_clean,  # type: ignore[arg-type]
            flip_part=bool(flip_part),
            allow_flips=bool(allow_flips),
            tool_diameter_mm=float(tool_diameter_mm) if tool_diameter_mm is not None else None,
            min_draft_deg=float(min_draft_deg) if min_draft_deg is not None else None,
        )
        var_res = analyze_trimesh(
            mesh=mesh,
            filename=filename,
            profile=target_profile,
            overrides=var_overrides,
            include_mesh=False,
        )
        rep = var_res.report
        critical_count = sum(1 for d in rep.defects if d.severity == "critical")
        top_defect = rep.defects[0].defect_type if rep.defects else "none"
        summary = {
            "process_id": rep.process_id,
            "process_name": str(target_profile.get("name", rep.process_id)),
            "before_score": baseline_report.manufacturability_score,
            "score": rep.manufacturability_score,
            "verdict": rep.verdict,
            "selected_orientation": rep.selected_orientation,
            "defect_count": len(rep.defects),
            "critical_count": critical_count,
            "top_defect": top_defect,
        }
        tool_trace.append(
            {
                "call_index": len(tool_trace) + 1,
                "tool": "test_design_variant",
                "args": {
                    "process_id": process_id,
                    "build_axis": axis_clean,
                    "flip_part": bool(flip_part),
                    "allow_flips": bool(allow_flips),
                    "tool_diameter_mm": tool_diameter_mm,
                    "min_draft_deg": min_draft_deg,
                },
                "before_score": baseline_report.manufacturability_score,
                "after_score": rep.manufacturability_score,
                "verdict": rep.verdict,
                "selected_orientation": rep.selected_orientation,
                "defect_count": len(rep.defects),
                "critical_count": critical_count,
                "top_defect": top_defect,
            }
        )
        return summary

    def _tool_executor(name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name != "test_design_variant":
            return {"error": f"Unknown tool '{name}'."}
        try:
            return test_design_variant(**args)
        except Exception as exc:
            return {"error": str(exc)}

    notes_text = (user_notes or "").strip() or "No extra constraints provided."

    # ------------------------------------------------------------------
    # Agent 1 — Process & Setup Strategist
    # ------------------------------------------------------------------
    strategist_system = (
        "You are Agent 1 (Process & Setup Strategist) on a shop-floor DFM Review Board. "
        "NEVER mention watertightness, open shells, non-manifold meshes, or 'stitch/knit solid' CAD repairs. Assume the underlying CAD solid is valid for CAM/tooling. "
        "Keep every field crisp and direct: 2-3 sentences max per field, zero filler intros. "
        "NEVER claim a specific planar parting Z-height (especially NEVER say 'Z = 0.0 mm'); "
        "discuss parting strategy conceptually (e.g., flange-face parting vs stepped parting line). "
        "When tools are available, run 1-2 MEANINGFUL `test_design_variant` simulations: prefer a "
        "genuinely different process (e.g., Die Casting, CNC, or 3D Print depending on batch size) "
        "OR a real constraint change (`allow_flips`, `tool_diameter_mm`, `min_draft_deg`) — skip "
        "redundant axis checks if the part is already cleanly aligned. "
        "Report tool-call score deltas strictly honestly: if a test produced the same score "
        "(e.g., 63 -> 63), explicitly state 'did not improve the score (remained 63)' and explain why "
        "(e.g., critical undercuts or negative draft still dominate). "
        "Engineering guardrail: negative draft and undercuts are resolved by part CAD redesign "
        "(re-tapering walls, pass-through shut-offs), side-action slides/collapsible cores/lifters, "
        "or a stepped parting line — NEVER suggest 'EDM detailing' or 'mold re-machining' fixes negative draft. "
        "Respond with a SINGLE strict JSON object with these exact keys:\n"
        '  "recommended_process": string,\n'
        '  "setup_plan": string,\n'
        '  "orientation_advice": string,\n'
        '  "what_if_findings": list of concise strings citing exact before->after scores and verdicts'
    )
    strategist_user = (
        f"USER CONSTRAINTS / NOTES:\n{notes_text}\n\n"
        f"AVAILABLE PROCESSES:\n{json.dumps(available_processes, indent=2)}\n\n"
        f"BASELINE GEOMETRY REPORT:\n{json.dumps(compact_base, indent=2)}\n\n"
        "Return only the JSON object."
    )
    report_progress({"stage": "strategist"})
    strategist = generate_json_with_tools(
        mode=mode,
        system_prompt=strategist_system,
        user_prompt=strategist_user,
        function_declarations=[TEST_VARIANT_DECLARATION],
        tool_executor=_tool_executor,
        max_tool_calls=MAX_TOOL_CALLS,
    )

    # ------------------------------------------------------------------
    # Agent 2 — CAD Redesign Engineer (feature-tree fixes + automatic fixes checked by the kernel)
    # ------------------------------------------------------------------
    report_progress({"stage": "engineer"})
    redesign = run_redesign_engineer(
        mesh=mesh,
        filename=filename,
        profile=base_profile,
        overrides=overrides,
        baseline_report=baseline_report,
        step_bytes=step_bytes,
        mode=mode,
        context=(
            f"AGENT 1 (PROCESS STRATEGIST) OUTPUT:\n{json.dumps(strategist, indent=2)}\n\n"
            f"LIVE TOOL TRACE:\n{json.dumps(tool_trace, indent=2)}\n\n"
        ),
        on_attempt=lambda a: report_progress({"stage": "attempt", "attempt": a.model_dump()}),
    )
    feature_tree_fixes = redesign.feature_tree_fixes
    patch_ops, patch_res = redesign.loop.best_ops, redesign.loop.best

    verified_patch: Optional[VerifiedPatch] = None
    if patch_res is not None and register_patched_mesh is not None:
        patched_report = patch_res["patched_report"]
        patched_mesh_id = register_patched_mesh(
            patch_res["patched_mesh"],
            patch_res["patched_step_bytes"],
            filename,
        )
        default_summary = (
            f"Auto-patched geometry (Score {baseline_report.manufacturability_score} "
            f"-> {patched_report.manufacturability_score})"
        )
        verified_patch = VerifiedPatch(
            patched_mesh_id=patched_mesh_id,
            baseline_score=baseline_report.manufacturability_score,
            patched_score=patched_report.manufacturability_score,
            baseline_defects=len(baseline_report.defects),
            patched_defects=len(patched_report.defects),
            baseline_cost=baseline_report.cost_estimate,
            patched_cost=patched_report.cost_estimate,
            patch_ops=patch_ops,
            cadquery_code=describe_patch_ops(patch_ops),
            summary=(
                redesign.patch_summary if len(redesign.loop.attempts) == 1 else ""
            )
            or default_summary,
        )

    # Never leak unverified patch operations in the API response or into Agent 3
    redesign_engineer = {
        "feature_tree_fixes": feature_tree_fixes,
        "verified_patch_applied": verified_patch is not None,
    }

    # ------------------------------------------------------------------
    # Agent 3 — Cost & Manufacturability Critic
    # ------------------------------------------------------------------
    critic_system = (
        "You are Agent 3 (Cost & Manufacturability Critic) on a shop-floor DFM Review Board. "
        "NEVER mention watertightness, open shells, non-manifold meshes, or 'stitch/knit solid' CAD repairs. Assume the underlying CAD solid is valid for CAM/tooling. "
        "Keep every field crisp and direct: 2-3 sentences max per field, zero filler intros. "
        "Treat the deterministic `BASELINE GEOMETRY REPORT` as the SOLE source of physical truth. "
        "Only flag sink marks or thick walls if a `thick_wall` defect actually exists in "
        "`BASELINE GEOMETRY REPORT`. NEVER claim a specific planar parting Z-height (especially "
        "NEVER say 'Z = 0.0 mm'). Challenge optimistic assumptions on tooling/slide cost, cycle time, "
        "secondary ops, and batch-size economics. "
        "`rough_cost_estimate_usd` holds the only dollar figures you may cite, always as rough estimates. "
        "Respond with a SINGLE strict JSON object with these exact keys:\n"
        '  "executive_verdict": concise 2-sentence engineering takeaway string,\n'
        '  "cost_driver_warning": single biggest hidden shop-floor cost risk string,\n'
        '  "tradeoff_comparison": 1-line comparison between keeping current process + fixes vs Agent 1\'s alternative,\n'
        '  "priority_checklist": ordered list of the top 3 actions before releasing drawings to manufacturing'
    )
    critic_engineer_ctx = {
        "feature_tree_fixes": feature_tree_fixes,
        "verified_auto_patch_succeeded": verified_patch is not None,
        "verified_patch_summary": verified_patch.summary if verified_patch is not None else None,
    }
    critic_user = (
        f"USER CONSTRAINTS / NOTES:\n{notes_text}\n\n"
        f"BASELINE GEOMETRY REPORT:\n{json.dumps(compact_base, indent=2)}\n\n"
        f"AGENT 1 (PROCESS STRATEGIST):\n{json.dumps(strategist, indent=2)}\n\n"
        f"AGENT 2 (CAD FEATURE-TREE FIXES):\n{json.dumps(critic_engineer_ctx, indent=2)}\n\n"
        f"LIVE TOOL TRACE:\n{json.dumps(tool_trace, indent=2)}\n\n"
        "Return only the JSON object."
    )
    report_progress({"stage": "critic"})
    cost_critic = generate_json(
        mode=mode,
        system_prompt=critic_system,
        user_prompt=critic_user,
    )

    elapsed_ms = int(round((time.perf_counter() - t_start) * 1000.0))
    return AIReviewResponse(
        mode_used=mode,
        model_name=model_name,
        elapsed_ms=elapsed_ms,
        tool_trace=tool_trace,
        strategist=strategist,
        redesign_engineer=redesign_engineer,
        cost_critic=cost_critic,
        fix_attempts=redesign.loop.attempts,
        verified_patch=verified_patch,
    )
