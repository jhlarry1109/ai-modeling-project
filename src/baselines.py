"""자동 학사경고 후 남은 학생에게 적용하는 사람 규칙이다."""

from preprocessing import GRADE, add_first_semester_features


def rank_human_rule(features):
    """입력의 기존 행 인덱스를 보존한 채 상담 우선순위로 정렬한다."""
    features = add_first_semester_features(features)
    approved_ratio = features["approved_ratio_1st"]
    unapproved_units = features["unapproved_units_1st"]
    has_enrollment = features["no_enrollment_1st"].eq(0)
    rule_match = has_enrollment & (approved_ratio.lt(0.70) | unapproved_units.ge(2))
    ranked = features[["approved_ratio_1st", GRADE]].assign(
        rule_match=rule_match.fillna(False),
        input_order=range(len(features)),
    )
    return ranked.sort_values(
        ["rule_match", "approved_ratio_1st", GRADE, "input_order"],
        ascending=[False, True, True, True],
    ).drop(columns="input_order")
