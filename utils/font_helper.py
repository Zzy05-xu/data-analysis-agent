# -*- coding: utf-8 -*-
import matplotlib.pyplot as plt
from matplotlib import font_manager
_CN_CANDIDATES = ["Microsoft YaHei","SimHei","Noto Sans CJK SC","WenQuanYi Micro Hei","PingFang SC","Heiti SC","STHeiti","Source Han Sans SC"]
_cn_font = None
def _detect():
    global _cn_font
    if _cn_font is not None:
        return _cn_font
    avail = {f.name for f in font_manager.fontManager.ttflist}
    for name in _CN_CANDIDATES:
        if name in avail:
            _cn_font = name
            return name
    _cn_font = False
    return None
def setup_chinese():
    font = _detect()
    if font:
        plt.rcParams["font.sans-serif"] = [font, "DejaVu Sans"]
    else:
        plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
def get_cn_font():
    return _detect()
_ = setup_chinese()
