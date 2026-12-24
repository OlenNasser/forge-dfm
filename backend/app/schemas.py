from __future__ import annotations

from typing import Annotated, Literal, Optional, Union

from pydantic import AfterValidator, BaseModel, ConfigDict, Field


class CustomOverrides(BaseModel):
    """User-configurable overrides for DFM thresholds and setup assumptions."""

    model_config = ConfigDict(extra="ignore")

    min_wall_mm: Optional[float] = Field(default=None, gt=0)
    max_wall_mm: Optional[float] = Field(default=None, gt=0)
    max_overhang_deg: Optional[float] = Field(default=None, ge=0, le=90)
    min_draft_deg: Optional[float] = Field(default=None, ge=0, le=45)
    tool_diameter_mm: Optional[float] = Field(default=None, gt=0)
    max_cut_depth_mm: Optional[float] = Field(default=None, gt=0)
    allow_flips: Optional[bool] = None
    allowed_slides: Optional[int] = Field(default=None, ge=0)
    max_ccd_mm: Optional[float] = Field(default=None, gt=0)
    max_wall_ratio: Optional[float] = Field(default=None, gt=0)
    max_tongue_ratio: Optional[float] = Field(default=None, gt=0)
    max_tool_reach_ratio: Optional[float] = Field(default=None, gt=0)
    max_setups: Optional[int] = Field(default=None, ge=1, le=6)
    max_tilt_angle_deg: Optional[float] = Field(default=None, ge=0, le=180)
    nozzle_diameter_mm: Optional[float] = Field(default=None, gt=0)
    layer_height_mm: Optional[float] = Field(default=None, gt=0)
    build_plate_xy_mm: Optional[float] = Field(default=None, gt=0)
    shore_hardness_a: Optional[float] = Field(default=None, gt=0, lt=100)
    min_escape_hole_mm: Optional[float] = Field(default=None, gt=0)
    min_internal_corner_radius_mm: Optional[float] = Field(default=None, gt=0)
    flip_part: bool = False
    build_axis: Literal["AUTO", "X", "Y", "Z"] = "AUTO"


class DefectRegion(BaseModel):
    """A localized manufacturability issue mapped back to mesh face indices."""

    id: str
    defect_type: Literal[
        "overhang",
        "undercut",
        "thin_wall",
        "thick_wall",
        "draft_angle",
        "negative_draft",
        "sharp_internal_corner",
        "non_extrudable",
        "deep_channel",
        "tool_reach",
        "trapped_powder",
        "envelope_exceeded",
    ]
    severity: Literal["critical", "warning", "info"]
    summary: str
    measured_value: float
    threshold_value: float
    unit: str
    face_indices: list[int] = Field(default_factory=list)
    centroid_mm: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])


class CNCAxisAssessment(BaseModel):
    """Accessibility summary across standard CNC tool-axis configurations."""

    min_axes_required: Literal[
        "3-axis (1 setup)",
        "3-axis (1 flip)",
        "3-axis (multi-setup / 3+2)",
        "5-axis",
        "Not CNC machinable",
    ]
    accessible_face_pct: dict[str, float] = Field(
        description="Percentage of surface area reachable for keys: z_plus, z_both, cardinal_6, hemisphere"
    )
    flips_required: int = Field(ge=0)


class AdditiveAssessment(BaseModel):
    """Printability and support metrics for additive manufacturing processes."""

    bed_contact_area_cm2: float = Field(ge=0)
    overhang_area_cm2: float = Field(ge=0)
    support_risk: Literal["None", "Low", "Medium", "High"]
    build_height_mm: float = Field(ge=0)


class PullArrow(BaseModel):
    """3D pull direction arrow for mold opening, side-action slides, or internal lifters."""

    origin: list[float]
    direction: list[float]
    kind: Literal["cavity", "core", "slide", "lifter"]
    label: str


class FormativeAssessment(BaseModel):
    """Moldability and castability metrics for formative processes."""

    pull_axis_visibility_pct: float = Field(ge=0, le=100)
    draft_compliance_pct: float = Field(ge=0, le=100)
    undercut_area_cm2: float = Field(ge=0)
    negative_draft_area_cm2: float = Field(default=0.0, ge=0)
    requires_side_actions: bool
    parting_z_mm: float = 0.0
    parting_line_segments: list[float] = Field(default_factory=list)
    pull_arrows: list[PullArrow] = Field(default_factory=list)
    internal_undercut_regions: int = 0
    external_undercut_regions: int = 0


class ExtrusionAssessment(BaseModel):
    """Cross-section consistency, CCD, and profile classification for extrusions."""

    is_constant_cross_section: bool
    profile_consistency_pct: float = Field(ge=0, le=100)
    machined_away_pct: float = Field(ge=0, le=100)
    profile_type: Literal["Solid", "Semi-Hollow", "Hollow"]
    closed_chambers: int = Field(default=0, ge=0, description="Voids fully enclosed by the profile")
    circumscribing_circle_mm: float = Field(ge=0)
    max_ccd_mm: float = Field(gt=0)
    wall_thickness_ratio: float = Field(ge=1.0)
    tongue_ratio: float = Field(ge=0)
    max_tongue_ratio: float = Field(gt=0)
    secondary_ops_needed: bool


class CostLine(BaseModel):
    """One part of a cost estimate, in US dollars."""

    label: str
    per_part: float = 0.0
    one_off: float = Field(default=0.0, description="Paid once and shared across the batch")
    avoidable: bool = Field(default=False, description="Caused by a defect, so a redesign removes it")


class CostEstimate(BaseModel):
    """Rough cost for comparing options; not a quote."""

    available: bool
    reason: str = ""
    lines: list[CostLine] = Field(default_factory=list)


class GeometryReport(BaseModel):
    """Full DFM inspection report for a single CAD part and process."""

    filename: str
    process_id: str
    bounding_box_mm: list[float]
    volume_cm3: float
    surface_area_cm2: float
    is_watertight: bool
    triangle_count: int
    manufacturability_score: int = Field(ge=0, le=100)
    verdict: Literal["PASS", "PASS_WITH_CHANGES", "FAIL"]
    selected_orientation: str = "+Z -> +Z"
    elapsed_ms: Optional[float] = None
    cnc_assessment: Optional[CNCAxisAssessment] = None
    additive_assessment: Optional[AdditiveAssessment] = None
    formative_assessment: Optional[FormativeAssessment] = None
    extrusion_assessment: Optional[ExtrusionAssessment] = None
    cost_estimate: Optional[CostEstimate] = None
    defects: list[DefectRegion] = Field(default_factory=list)


class MeshPayload(BaseModel):
    """Compact base64-encoded binary mesh buffers for direct Three.js TypedArray loading."""

    vertices_b64: str
    faces_b64: str
    vertex_count: int
    face_count: int


class UploadResponse(BaseModel):
    """Immediate geometry response returned by POST /api/upload without running DFM."""

    mesh_id: str
    filename: str
    bounding_box_mm: list[float]
    volume_cm3: float
    surface_area_cm2: float
    triangle_count: int
    mesh: MeshPayload


class AnalyzeByIdRequest(BaseModel):
    """JSON request payload for POST /api/analyze targeting a cached mesh_id."""

    mesh_id: str
    process_id: str
    overrides: Optional[CustomOverrides] = None


class AnalyzeResponse(BaseModel):
    """Top-level response payload returned by POST /api/analyze."""

    report: GeometryReport
    mesh: MeshPayload


class ShootoutItem(BaseModel):
    """Compact ranked summary for a single manufacturing process in a shootout."""

    process_id: str
    process_name: str
    category: str
    score: int = Field(ge=0, le=100)
    verdict: Literal["PASS", "PASS_WITH_CHANGES", "FAIL"]
    selected_orientation: str
    defect_count: int = Field(ge=0)
    critical_count: int = Field(ge=0)
    key_finding: str
    cost_estimate: Optional[CostEstimate] = None


class ShootoutRequest(BaseModel):
    """JSON request payload for POST /api/shootout targeting a cached mesh_id."""

    mesh_id: str


class ShootoutResponse(BaseModel):
    """Ranked multi-process comparison response returned by POST /api/shootout."""

    filename: str
    elapsed_ms: int = Field(ge=0)
    results: list[ShootoutItem] = Field(default_factory=list)


class AIReviewRequest(BaseModel):
    """JSON request payload for POST /api/ai-review running the 3-agent DFM Review Board."""

    mesh_id: str
    process_id: str
    overrides: Optional[CustomOverrides] = None
    mode: Literal["cloud", "local"] = "cloud"
    user_notes: Optional[str] = Field(default=None, max_length=500)


class CADFeatureStep(BaseModel):
    """Structured CAD feature-tree modification instruction for real CAD tools."""

    operation: str
    target_feature: str
    parameters: str
    rationale: str


class FilletInternalCornersOp(BaseModel):
    """Round sharp vertical internal corners so an endmill can reach them."""

    model_config = ConfigDict(extra="forbid", strict=True)

    op: Literal["fillet_internal_corners"]
    radius_mm: float = Field(gt=0, le=50, allow_inf_nan=False)


MIN_DRAFT_ANGLE_DEG = 0.5
MAX_DRAFT_ANGLE_DEG = 5.0


class AddDraftOp(BaseModel):
    """Taper vertical mold walls so the part releases; the angle is clamped to a safe range."""

    model_config = ConfigDict(extra="forbid", strict=True)

    op: Literal["add_draft"]
    angle_deg: Annotated[
        float,
        Field(allow_inf_nan=False),
        AfterValidator(lambda v: min(MAX_DRAFT_ANGLE_DEG, max(MIN_DRAFT_ANGLE_DEG, v))),
    ]


# Each operation needs a matching handler in patch_worker.OPS (add_draft is registered by patch_runner)
PatchOp = Annotated[Union[FilletInternalCornersOp, AddDraftOp], Field(discriminator="op")]


class VerifiedPatch(BaseModel):
    """Declarative CAD patch that applied cleanly and improved DFM verification."""

    patched_mesh_id: str
    baseline_score: int
    patched_score: int
    baseline_defects: int
    patched_defects: int
    baseline_cost: Optional[CostEstimate] = None
    patched_cost: Optional[CostEstimate] = None
    patch_ops: list[PatchOp]
    cadquery_code: str = Field(description="Display-only summary of patch_ops; never executed")
    summary: str


class FixAttempt(BaseModel):
    """One automatic fix the AI proposed and what the geometry kernel said about it."""

    number: int
    fix: str
    status: Literal["verified", "rejected", "failed"]
    reason: str = ""
    score: Optional[int] = None
    defects: Optional[int] = None
    remaining: list[str] = Field(default_factory=list, description="Fixable defects still present")


class AIReviewResponse(BaseModel):
    """Structured multi-agent engineering review response returned by POST /api/ai-review."""

    mode_used: str
    model_name: str
    elapsed_ms: int = Field(ge=0)
    tool_trace: list[dict] = Field(default_factory=list)
    strategist: dict = Field(default_factory=dict)
    redesign_engineer: dict = Field(default_factory=dict)
    cost_critic: dict = Field(default_factory=dict)
    fix_attempts: list[FixAttempt] = Field(default_factory=list)
    verified_patch: Optional[VerifiedPatch] = None
