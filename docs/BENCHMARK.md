# How often do the AI's automatic fixes work?

Run on 2026-12-23 with `gemini-helium`, up to 3 tries per part. The run cost about CA$0.77.

| Result | First try | With retries |
| --- | --- | --- |
| Verified improvement | 22 of 24 (92%) | 22 of 24 (92%) |
| Target issue completely gone | 19 of 24 (79%) | 19 of 24 (79%) |

The AI retried 5 parts. It turned 0 failures into improvements and cleared the issue on 0 more. The website therefore makes a single try by default.

A fix only counts when the geometry kernel rebuilt the part, checked it again and scored it better. The model's own opinion is never used.

These are small generated parts, made for this test, with sharp pocket corners, walls without draft, or both. This is one run and the model varies between runs, so read the percentages as rough. They say nothing about issues the automatic fixer does not handle.

| Part | Process | Stricter setting | Issue | Score | Tries |
| --- | --- | --- | --- | --- | --- |
| wide pocket | cnc_metal_3axis |  | sharp_internal_corner | 91 to 100 | 1. Round sharp corners to R1.5 mm: verified. Score 91 to 100, issues 1 to 0. |
| square pocket | cnc_metal_3axis | 8 mm endmill | sharp_internal_corner | 92 to 100 | 1. Round sharp corners to R4 mm: verified. Score 92 to 100, issues 1 to 0. |
| through window | cnc_metal_3axis |  | sharp_internal_corner | 89 to 100 | 1. Round sharp corners to R1.5 mm: verified. Score 89 to 100, issues 1 to 0. |
| two equal pockets | cnc_metal_3axis |  | sharp_internal_corner | 90 to 100 | 1. Round sharp corners to R1.5 mm: verified. Score 90 to 100, issues 1 to 0. |
| wide and narrow pocket | cnc_metal_3axis | 8 mm endmill | sharp_internal_corner | 85 to 89 | 1. Round sharp corners to R4 mm: verified. Score 85 to 89, issues 2 to 2.<br>2. Round sharp corners to R3 mm: verified. Score 85 to 88, issues 2 to 2.<br>3. Round sharp corners to R4.5 mm: verified. Score 85 to 89, issues 2 to 2. |
| stepped pocket | cnc_metal_3axis | 10 mm endmill | sharp_internal_corner | 91 to 100 | 1. Round sharp corners to R5 mm: verified. Score 91 to 100, issues 1 to 0. |
| L-shaped pocket | cnc_metal_3axis |  | sharp_internal_corner | 92 to 100 | 1. Round sharp corners to R1.5 mm: verified. Score 92 to 100, issues 1 to 0. |
| cross pocket | cnc_metal_3axis | 10 mm endmill | sharp_internal_corner | 93 to 100 | 1. Round sharp corners to R5 mm: verified. Score 93 to 100, issues 1 to 0. |
| 8 mm slot | cnc_metal_3axis | 6 mm endmill | sharp_internal_corner | 93 to 100 | 1. Round sharp corners to R3 mm: verified. Score 93 to 100, issues 1 to 0. |
| 6 mm slot | cnc_metal_3axis |  | sharp_internal_corner | 93 to 100 | 1. Round sharp corners to R1.5 mm: verified. Score 93 to 100, issues 1 to 0. |
| pocket with island | cnc_metal_3axis | 8 mm endmill | sharp_internal_corner | 91 to 100 | 1. Round sharp corners to R4 mm: verified. Score 91 to 100, issues 1 to 0. |
| triangular pocket | cnc_metal_3axis |  | sharp_internal_corner | 92 to 100 | 1. Round sharp corners to R1.5 mm: verified. Score 92 to 100, issues 1 to 0. |
| solid box | injection_molding |  | draft_angle | 88 to 100 | 1. Add 1.5° draft: verified. Score 88 to 100, issues 1 to 0. |
| open tray | injection_molding | 3° draft | draft_angle | 88 to 100 | 1. Add 3.5° draft: verified. Score 88 to 100, issues 1 to 0. |
| deep tray | injection_molding | 2° draft | draft_angle | 88 to 100 | 1. Add 2.5° draft: verified. Score 88 to 100, issues 1 to 0. |
| round cup | injection_molding |  | draft_angle | 88 to 100 | 1. Add 1.5° draft: verified. Score 88 to 100, issues 1 to 0. |
| tray with boss | injection_molding | 3° draft | draft_angle | 82 to 94 | 1. Add 3.5° draft: verified. Score 82 to 94, issues 2 to 1. |
| tray with ribs | injection_molding |  | draft_angle | 88, not improved | 1. Add 1.5° draft: rejected. No improvement: score 88 to 88, issues 1 to 1.<br>2. Add 2.5° draft: rejected. No improvement: score 88 to 88, issues 1 to 1.<br>3. Add 1.1° draft: rejected. No improvement: score 88 to 88, issues 1 to 1. |
| plate with holes | injection_molding |  | draft_angle | 76 to 88 | 1. Add 1.5° draft: verified. Score 76 to 88, issues 2 to 1. |
| L bracket | injection_molding | 3° draft | draft_angle | 88, not improved | 1. Add 3.5° draft: failed. Bounding-box Y mismatch: 30.00 -> 34.28 mm (tol 2.00 mm).<br>2. Add 1.5° draft: rejected. No improvement: score 88 to 88, issues 1 to 1.<br>3. No fix: failed. The model did not propose a usable fix. |
| hexagonal cap | injection_molding |  | draft_angle | 88 to 100 | 1. Add 1.5° draft: verified. Score 88 to 100, issues 1 to 0. |
| rounded tray | injection_molding | 2° draft | draft_angle | 88 to 100 | 1. Add 2.5° draft: verified. Score 88 to 100, issues 1 to 0. |
| cast housing | die_casting |  | draft_angle, sharp_internal_corner | 76 to 88 | 1. Round sharp corners to R1.5 mm and Add 2.5° draft: verified. Score 76 to 88, issues 2 to 1.<br>2. Round sharp corners to R2 mm and Add 2.5° draft: verified. Score 76 to 88, issues 2 to 1.<br>3. Round sharp corners to R3 mm and Add 2.5° draft: verified. Score 76 to 88, issues 2 to 1. |
| cast stepped hub | die_casting | 3° draft | draft_angle, sharp_internal_corner | 77 to 91 | 1. Round sharp corners to R1.5 mm and Add 3.5° draft: verified. Score 77 to 91, issues 2 to 1.<br>2. Round sharp corners to R2 mm and Add 3.5° draft: verified. Score 77 to 91, issues 2 to 1. |

Repeat it with `scripts/benchmark_ai_fixes.py`.
