# Known Issues and Limitations - PyCCM

**Last Updated:** December 6, 2026

This document tracks known limitations and issues in the PyCCM library that users should be aware of.

---

## 🟡 Medium Priority Issues

### Issue #2. Generic fallback for missing under-five mortality data

When the inputs lack sufficient matching mortality data and the caller supplies
no life table, `unabridge_df` uses the illustrative survivorship schedule. This
assumes 4% mortality from birth to age one. To use a local estimate, pass the
grouped deaths with the population or provide a life table for that series.
[Under-five population example](../modules/abridger/DEMOGRAPHIC_IMPROVEMENTS_QUICKSTART.md)

---

### Issue #3: Silent Fallback to Geometric Weights in Tail Harmonization

**Module:** `src/abridger.py`  
**Function:** `_weights_from_pop_or_geometric()`  
**Severity:** Low-Medium  
**Status:** Open

#### Description
When population data is missing or invalid for tail age groups (70+, 80+), function silently falls back to geometric weights (r=0.60) without warning user.

#### Impact
- User might expect population-weighted split but get geometric pattern instead
- No indication when/why fallback occurred

#### Proposed Solution
Add logging or return status indicator when fallback is triggered.

---

## 🟢 Low Priority / Enhancement Requests

### Variable-Specific Smoothness Parameters

**Module:** `src/abridger.py`  
**Current:** Fixed `ridge=1e-6` for all variables  
**Request:** Different smoothness penalties based on demographic process type
- Mortality: Very smooth (physiological) → lower ridge
- Migration: Can be rough (behavioral) → higher ridge
- Fertility: Moderately smooth → medium ridge

---

## Resolved Issues

### Population estimates at ages 0–4

Earlier versions split every population total for ages 0–4 using the same
illustrative survival schedule. The unabridged projection pipeline now estimates
person-years lived at each age using census deaths and population from the
same series. The split preserves the reported population total.
[GitHub issue #23](https://github.com/crahal/PyCCM/issues/23)

---

## Contributing

If you discover a new issue or limitation:
1. Check this document to see if it's already known
2. Test with minimal reproducible example
3. Document the issue with evidence (code, output, expected behavior)
4. Open a GitHub issue or submit PR with fix

---

## Version History

- **v0.1.0** (October 2025): Initial known issues documentation
  - Added Issue #1: Uniform Age 0-4 distribution
  - Added Issue #2: Hardcoded life tables
  - Added Issue #3: Silent geometric fallback
