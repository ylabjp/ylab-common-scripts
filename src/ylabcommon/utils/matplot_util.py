from typing import Any
import matplotlib
import matplotlib.pyplot as plt
import colorsys
import re
import matplotlib.colors as mcolors
from matplotlib.markers import MarkerStyle
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.axes import Axes
import seaborn as sns
from scipy.stats import mannwhitneyu, kruskal
import pandas as pd
import numpy as np
import datetime
from ylabcommon.utils.mpl_style import apply_house_style

# 設定の実体は mpl_style へ移した(reporting からも同じものを使うため)。
# import しただけで適用される従来の挙動はそのまま。
apply_house_style()


class STANDARD_FIGURE_SIZE:
    LINE_WIDTH = 0.75
    LINE_WIDTH_THIN = 0.5
    FONT_SIZE_L = 7   # タイトル / 目盛ラベル / 凡例
    FONT_SIZE_M = 6
    FONT_SIZE_S = 5   # pval など、他より一段小さく出したい文字
    BAR_WIDTH = 0.5
    # 図全体で統一する単一値(散らばった独自指定をやめ、統一感を出すため)。
    MARKER_SIZE = 3   # dot / scatter / plot marker のサイズ(swarm の size= 含む)
    ALPHA = 0.3       # 半透明の共通値(SEM 帯・淡色線・グリッド等すべて)


marker_type_group = [
    MarkerStyle('o'),    # circle
    MarkerStyle('^'),    # triangle_up
    MarkerStyle('X'),    # x (filled)
    MarkerStyle('s'),    # square
    MarkerStyle('P'),    # plus (filled)
    MarkerStyle('D'),    # diamond
    MarkerStyle('*'),    # star
    MarkerStyle('v'),    # triangle_down
    MarkerStyle('8'),    # octagon
    MarkerStyle('H'),    # hexagon2
    MarkerStyle('.'),    # point
    MarkerStyle(','),    # pixel
    MarkerStyle('<'),    # triangle_left
    MarkerStyle('>'),    # triangle_right
    MarkerStyle('1'),    # tri_down
    MarkerStyle('2'),    # tri_up
    MarkerStyle('3'),    # tri_left
    MarkerStyle('4'),    # tri_right
    MarkerStyle('p'),    # pentagon
    MarkerStyle('h'),    # hexagon1
    MarkerStyle('+'),    # plus
    MarkerStyle('x'),    # x
    MarkerStyle('d'),    # thin_diamond
    MarkerStyle('|'),    # vline
    MarkerStyle('_'),    # hline
]


def create_pdf_pages(fig_name_base: str) -> PdfPages:
    """
    Creates a PdfPages object for saving figures. Tries to create a PdfPages object 
    with a specific filename. If it fails, creates a PdfPages object with a filename 
    that includes the current datetime.

    Parameters:
        fig_name_base (str): The base name for the figure files. without suffix

    Returns:
        PdfPages: The created PdfPages object.
    """
    # Check if file is writable
    try:
        # Try to open the file in append mode to check write permission
        fname = f"{fig_name_base}.pdf"
        with open(fname, 'a'):
            pass
        pp = PdfPages(fname)
    except (IOError, PermissionError):
        # If file is not writable, use alternative filename with timestamp
        current_datetime = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        fname = f"{fig_name_base}_{current_datetime}.pdf"
        pp = PdfPages(fname)

    return pp


def close_fig(pp: Any, wspace: float = 0.5, hspace: float = 1.5, bottom: float = 0.15, top: float = 0.85, left: float = 0.07, right: float = 0.93) -> None:

    plt.subplots_adjust(
        wspace=wspace,
        hspace=hspace,
        bottom=bottom,
        top=top,
        left=left,
        right=right
    )
    try:
        plt.savefig(pp, format="pdf")
    except PermissionError as e:
        print("Error saving figure to PDF:", e)
    plt.close()


def standard_bar(ax: Axes, cond_label: Any, color: Any, y_data: pd.DataFrame,
                 edgecolor: Any = None) -> None:
    """条件 1 つの棒 (平均 ± SEM) と、1 単位ずつの点を描く。

    ``edgecolor`` を渡すと、``color`` は棒の塗りだけに使い、棒の縁と誤差棒を ``edgecolor`` にする。
    点は白で塗って縁を ``edgecolor`` にする。塗りが黒でも白でも点が見えるようにするため
    (条件を黒 → 灰 → 白の段階で見せる図。slice-analysis の ``analysis_info[].cond[].edgecolor``)。
    渡さなければこれまでと同じ (縁も誤差棒も ``color``、点は ``color`` を暗くした色)。
    """
    # 縁と誤差棒の色。edgecolor が無ければ塗りと同じ (従来)
    line = color if edgecolor is None else edgecolor
    if y_data is None:
        ax.bar(
            cond_label,
            0,
            yerr=[[0], [0]],
            width=0.5,
            color=color,
            edgecolor=line,
            ecolor=line,
            align="center",
            alpha=1,
            zorder=-1,
            capsize=2.5,
            linewidth=STANDARD_FIGURE_SIZE.LINE_WIDTH,
            error_kw={
                "elinewidth": STANDARD_FIGURE_SIZE.LINE_WIDTH,
                "capthick": STANDARD_FIGURE_SIZE.LINE_WIDTH
            }
        )
        return
    mean = y_data.mean()
    y_err = [[0], [0]]
    if mean > 0:
        y_err[1][0] = y_data.sem()
    else:
        y_err[0][0] = y_data.sem()
    ax.bar(
        cond_label,
        mean,
        yerr=y_err,
        width=0.5,
        color=color,
        edgecolor=line,
        ecolor=line,
        align="center",
        alpha=1,
        zorder=-1,
        capsize=2.5,
        linewidth=STANDARD_FIGURE_SIZE.LINE_WIDTH,
        error_kw={
            "elinewidth": STANDARD_FIGURE_SIZE.LINE_WIDTH,
            "capthick": STANDARD_FIGURE_SIZE.LINE_WIDTH
        }
    )
    if edgecolor is None:
        dots: dict[str, Any] = {"marker": ".", "facecolor": darken_color(color, amount=0.4), "size": 3.0}
    else:
        # 黒い棒の上でも見えるように白で塗り、縁を付ける
        dots = {"marker": "o", "facecolor": "white", "edgecolor": edgecolor,
                "linewidth": STANDARD_FIGURE_SIZE.LINE_WIDTH_THIN, "size": 2.5}
    sns.stripplot(
        x=[cond_label] * len(y_data),
        y=y_data.values,
        ax=ax,
        # order=xlabel_list,
        jitter=0.2,  # 横幅を指定できる
        **dots,
    )

def standard_bar_for_agg_data(ax: Axes, cond_label: Any, color:list[str], agg_data: pd.DataFrame) -> None:
    '''
    Behaviorで実装した集計系に対応している
    agg_data: mean, sem, vectorを含むDataFrameで、indexは条件の名前
    
    pd.NAが含まれていたら描画をスキップする

    '''
    if agg_data is None:
        ax.bar(
            cond_label,
            0,
            yerr=[[0], [0]],
            width=0.5,
            color=color,
            edgecolor=color,
            ecolor=color,
            align="center",
            alpha=1,
            zorder=-1,
            capsize=2.5,
            linewidth=STANDARD_FIGURE_SIZE.LINE_WIDTH,
            error_kw={
                "elinewidth": STANDARD_FIGURE_SIZE.LINE_WIDTH,
                "capthick": STANDARD_FIGURE_SIZE.LINE_WIDTH
            }
        )
        return

    for i, c in enumerate(agg_data.index):  # agg_dataはmultiindexなので、最初のレベルのユニークな値を取得する

        row = agg_data.loc[c]  # list形式なので変換する
        sns.swarmplot(
            x=[i]*len(row["vector"]),
            y=row["vector"],
            ax=ax,
            # order=xlabel_list,
            # native_scale=Falseだと、seabornが呼び出しごとに出現したユニーク値を
            # 0,1,2...と振り直すため、データのないcondで欠番が出るとbarの位置とずれる
            native_scale=True,
            marker=".",
            facecolor=darken_color(color[i], amount=0.4),
            size=3.0,
            zorder=10
        )

        # サイズが３のときにerror barの色指定でエラーを起こすため、分離して記述する必要がある。
        if not pd.isna(row["mean"]):
            ax.bar(
                i,
                row["mean"],
                yerr=row["sem"],
                width=0.5,
                color=color[i],
                edgecolor=color[i],
                ecolor=color[i],
                align="center",
                alpha=1,
                zorder=0,
                capsize=2.5,
                linewidth=STANDARD_FIGURE_SIZE.LINE_WIDTH,
                error_kw={
                    "elinewidth": STANDARD_FIGURE_SIZE.LINE_WIDTH,
                    "capthick": STANDARD_FIGURE_SIZE.LINE_WIDTH
                }
            )
        ax.set_xticklabels(cond_label)


def generate_stat_text(data_for_stat: Any) -> tuple[str, str]:
    """使わない。群間比較の規則は ``ylabcommon.stat.group_comparison`` にある。

    呼び出しは無いが、slice-analysis が import しているので、その import が消えるまで残す。
    """
    out = ""
    p_str = ""
    if len(data_for_stat) == 2:
        stat, p = mannwhitneyu(*data_for_stat)
        out = "MW test, U = %d" % stat
        p_str = "P = %.3f" % p
    elif len(data_for_stat) > 2:
        stat, p = kruskal(*data_for_stat)
        # 以前ここは書式指定の無い "KW test, H = " % stat で、H も P も落ちていた
        # (3 群以上のとき統計量が図に出ない)。2 群側と同じ形にそろえる。
        out = "KW test, H = %.3f" % stat
        p_str = "P = %.3f" % p
    else:
        out = ""
    return out, p_str


def darken_color(color: str, amount: float = 0.25) -> str:
    """
    Darkens the given color by a specified amount.

    Parameters:
        color (str): The color to darken. Can be a HEX code (e.g., '#RRGGBB' or '#RGB') 
                     or a named color recognized by matplotlib (e.g., 'red', 'blue').
        amount (float, optional): The amount to darken the color. Must be between 0 and 1.
                                  Default is 0.25.

    Returns:
        str: The darkened color as a HEX code.
    """
    # Check if the input color is a HEX code using a regular expression
    if re.match(r'^#(?:[0-9a-fA-F]{3}){1,2}$', color):
        # If it is a HEX code, remove the '#' character
        hex_color = color.lstrip('#')
    else:
        # If it is a named color, convert it to HEX using matplotlib
        hex_color = mcolors.to_hex(color).lstrip('#')

    # Convert the HEX color to RGB (values between 0 and 1)
    r, g, b = [int(hex_color[i:i+2], 16) / 255.0 for i in (0, 2, 4)]

    # Convert the RGB color to HLS (Hue, Lightness, Saturation)
    h, l, s = colorsys.rgb_to_hls(r, g, b)

    # Decrease the lightness to darken the color
    l = max(0, l - amount)

    # Convert the HLS color back to RGB
    new_r, new_g, new_b = colorsys.hls_to_rgb(h, l, s)

    # Convert the new RGB color back to HEX and return it
    return "#{:02x}{:02x}{:02x}".format(int(new_r * 255), int(new_g * 255), int(new_b * 255))


def set_axis_properties(ax: plt.Axes) -> None:
    """
    Sets various properties for the given axis, accommodating both line and bar plots.
    """
    # Hide specified spines
    for position in ["right", "top"]:
        ax.spines[position].set_color("none")

    # Set the line width for all spines
    for spine in ax.spines.values():
        spine.set_linewidth(STANDARD_FIGURE_SIZE.LINE_WIDTH)

    # Customize tick parameters
    # Adjust padding between ticks and axis
    ax.tick_params(axis='both', which='major', pad=1)
    # Shorten the tick length
    ax.tick_params(axis='both', which='both', length=2)
    ax.tick_params(axis='y', labelsize=STANDARD_FIGURE_SIZE.FONT_SIZE_L)
    ax.tick_params(axis='x', labelsize=STANDARD_FIGURE_SIZE.FONT_SIZE_L)
    # Ensure that all plot elements are not clipped
    for artist in ax.get_children():
        artist.set_clip_on(False)


def convert_pg2mpl(x0: Any, y0: Any, width: Any, height: Any, angle_deg: Any) -> np.ndarray:
    # Converte pg ROI parameters to matplotlib ellipse parameters
    # x0, y0: center position
    # width, height: axes lengths
    # angle_deg: rotation angle in degrees
    # Returns: (xy, width, height, angle) for matplotlib Ellipse
    # Reference:
    # pyqtgraph
    # pos	(length-2 sequence) The position of the ROI’s origin.
    # size	(length-2 sequence) The size of the ROI’s bounding rectangle
    # angle	(float) The rotation of the ROI in degrees. Default is 0.
    # matplotlib
    # xy : (float, float) xy coordinates of ellipse centre.
    # width : float Total length (diameter) of horizontal axis.
    # height : float  Total length (diameter) of vertical axis.
    # angle : scalar, optional Rotation in degrees anti-clockwise.

    local_center = np.array([width / 2.0, height / 2.0])

    angle = np.deg2rad(angle_deg)
    R = np.array([
        [np.cos(angle), -np.sin(angle)],
        [np.sin(angle),  np.cos(angle)]
    ])
    rotated_center = R @ local_center
    return rotated_center+np.array([x0, y0])
