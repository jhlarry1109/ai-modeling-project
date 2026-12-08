"""한글을 표시할 수 있는 폰트를 먼저 찾는다."""

from matplotlib import font_manager, rcParams


def use_korean_font():
    installed = {font.name for font in font_manager.fontManager.ttflist}
    for family in ("Apple SD Gothic Neo", "NanumBarunGothic", "Noto Sans CJK KR", "NanumGothic", "Malgun Gothic"):
        if family in installed:
            rcParams["font.family"] = family
            return True
    # 한글 글꼴이 없는 환경에서도 문자 깨짐 없이 그림을 만들 수 있게 한다.
    return False
