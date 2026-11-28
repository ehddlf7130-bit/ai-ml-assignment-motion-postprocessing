# 과제 2 보고서(PPT)를 만든다: 수업 템플릿의 안내 문구를 지우고 내용, 그림, 표를 채운다.
# 사용법 (final_project 폴더에서):
#   python report/build_report.py <템플릿.pptx> <그림 폴더> <저장할 .pptx> ["표지 문구"]
#   예) python report/build_report.py Assignment_3D_motiondata.pptx data/figures/7mlc_shoot_0151_0155 report.pptx "이름 / 학번 : 홍길동 2020000000"
# 본문의 수치와 문장은 compare_summary.txt 결과를 보고 직접 적은 것이다. 결과가 바뀌면 함께 고칠 것.
import os
import sys
import tempfile

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

TEMPLATE, FIG, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
COVER = sys.argv[4] if len(sys.argv) > 4 else "이름 / 학번 :"
IMG = tempfile.mkdtemp(prefix="report_img_")   # 잘라 낸 그림은 임시 폴더에 둔다
REPO = "https://github.com/ehddlf7130-bit/ai-ml-assignment02-motion-postprocessing"
VIDEO_URL = "https://youtu.be/KMr2jpxmH2s?t=111"
VIDEOS = REPO + "#비교-영상"   # README의 "비교 영상" 표 (영상 4개 링크)   # 사용한 구간(1:51)부터 재생

BLUE = RGBColor(0x00, 0x6C, 0xB8)
DARK = RGBColor(0x26, 0x32, 0x3F)
GRAY = RGBColor(0x5F, 0x6B, 0x76)
TEAL = RGBColor(0x2E, 0x9E, 0x94)
LIGHT = RGBColor(0xEE, 0xF5, 0xFB)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)


def crop(name, top, bottom, out):
    im = Image.open(os.path.join(FIG, name))
    path = os.path.join(IMG, out)
    im.crop((0, top, im.width, bottom)).save(path)
    return path


def unity_rows(rows, out):
    """unity_compare_stills.png 에서 고른 줄(한 줄 = 한 프레임, 416px)만 이어 붙인다."""
    im = Image.open(os.path.join(FIG, "unity_compare_stills.png"))
    parts = [im.crop((0, r * 416, im.width, (r + 1) * 416)) for r in rows]
    canvas = Image.new("RGB", (im.width, 416 * len(parts)))
    for i, p in enumerate(parts):
        canvas.paste(p, (0, i * 416))
    path = os.path.join(IMG, out)
    canvas.save(path)
    return path


def fig(name):
    return os.path.join(FIG, name)


def text(slide, x, y, w, h, paras, size=12, color=DARK, anchor=MSO_ANCHOR.TOP, align=PP_ALIGN.LEFT):
    """paras: 문자열 또는 [(글자, {bold, color, size})...] 의 목록. 한 항목이 한 문단."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(4)
        runs = [(para, {})] if isinstance(para, str) else para
        for s, opt in runs:
            r = p.add_run()
            r.text = s
            r.font.size = Pt(opt.get("size", size))
            r.font.bold = opt.get("bold", False)
            r.font.color.rgb = opt.get("color", color)
    return tb


def bullets(slide, x, y, w, h, items, size=12):
    from pptx.oxml.ns import qn
    from lxml import etree
    tb = text(slide, x, y, w, h, items, size=size)
    for p in tb.text_frame.paragraphs:
        pPr = p._p.get_or_add_pPr()
        pPr.set("marL", str(Inches(0.17))); pPr.set("indent", str(-Inches(0.17)))
        etree.SubElement(pPr, qn("a:buChar")).set("char", "•")
    return tb


def heading(slide, x, y, w, s):
    return text(slide, x, y, w, 0.3, [[(s, {"bold": True, "color": BLUE, "size": 15})]])


def picture(slide, path, x, y, w=None, h=None):
    return slide.shapes.add_picture(path, Inches(x), Inches(y),
                                    Inches(w) if w else None, Inches(h) if h else None)


def box(slide, x, y, w, h, fill, line=None):
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.adjustments[0] = 0.12
    shp.fill.solid(); shp.fill.fore_color.rgb = fill
    if line:
        shp.line.color.rgb = line; shp.line.width = Pt(1)
    else:
        shp.line.fill.background()
    shp.shadow.inherit = False
    return shp


def table(slide, x, y, w, rows, col_w, size=11, row_h=0.3):
    t = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(row_h * len(rows))).table
    for c, cw in enumerate(col_w):
        t.columns[c].width = Inches(cw)
    for r, row in enumerate(rows):
        t.rows[r].height = Inches(row_h)
        for c, val in enumerate(row):
            cell = t.cell(r, c)
            cell.margin_left = cell.margin_right = Inches(0.06)
            cell.margin_top = cell.margin_bottom = Inches(0.02)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            bold = val.startswith("**")
            val = val.strip("*")
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if c == 0 else PP_ALIGN.CENTER
            run = p.add_run(); run.text = val
            run.font.size = Pt(size); run.font.bold = bold or r == 0
            run.font.color.rgb = WHITE if r == 0 else DARK
            cell.fill.solid()
            cell.fill.fore_color.rgb = BLUE if r == 0 else (LIGHT if r % 2 == 0 else WHITE)
    return t


prs = Presentation(TEMPLATE)
s1, s2, s3, s4, s5, s6 = prs.slides

# 템플릿 안내 문구 (본문 텍스트 상자) 삭제. 머리글, 제목, 쪽 번호는 그대로 둔다
for s in (s2, s3, s4, s5):
    for shp in list(s.shapes):
        if shp.has_text_frame and shp.top > Emu(1400000) and not shp.is_placeholder:
            shp._element.getparent().remove(shp._element)

# ---------- 1. 표지: 이름, 학번 칸 ----------
text(s1, 0.8, 4.6, 6, 0.4, [[(COVER, {"size": 16, "color": WHITE})]])
# 템플릿 표지는 "Assignment 02"지만 공지는 Assignment 3이라 번호만 바꾼다 (글꼴, 색은 템플릿 그대로)
title = [r for sh in s1.shapes if sh.has_text_frame for p_ in sh.text_frame.paragraphs for r in p_.runs if "Assignment" in r.text]
assert len(title) == 1, title
title[0].text = title[0].text.replace("02", "03")

# ---------- 2. Data Acquisition & Problem Identification ----------
L, LW = 0.48, 5.7
heading(s2, L, 1.55, LW, "데이터 추출")
text(s2, L, 1.92, LW, 1.5, [
    [("영상  ", {"bold": True}), ("YouTube 축구 슈팅 강좌의 1:51.0–1:55.1 (4.1초, 123프레임, 30fps). 옆에서 고정 카메라로 찍은 강한 슛 한 번: 도움닫기 → 차기 → 후속 동작 → 착지", {})],
    [("추출  ", {"bold": True}), ("p1_create_raw_keypoints.py (MediaPipe BlazePose). 관절 33개의 3D 좌표(m), 엉덩이가 원점", {})],
    [("구간 선택  ", {"bold": True}), ("1:51.0 전에는 몸이 화면 밖에 걸쳐 있고 1:55.2에서 장면이 바뀌어, 그 사이만 잘랐다", {})],
    [("영상 링크  ", {"bold": True}), (VIDEO_URL, {"color": BLUE})],
], size=11.5)
s2.shapes[-1].text_frame.paragraphs[-1].runs[1].hyperlink.address = VIDEO_URL
heading(s2, L, 3.6, LW, "찾은 문제")
text(s2, L, 3.97, LW, 3.2, [
    [("① 좌우 뒤바뀜  ", {"bold": True, "color": BLUE}),
     ("옆에서 찍어 팔다리가 겹친다. 20프레임에서 왼다리와 오른다리가, 12·14·17프레임에서 양팔이 뒤바뀐다 (오른쪽 그림)", {})],
    [("② 튀는 값  ", {"bold": True, "color": BLUE}),
     ("49개 프레임에서 관절이 한 프레임에 100mm 넘게 움직였다. 영상과 대조하니 오류(가려진 왼팔 6–17, 흐려진 차는 발 21–28)와 진짜 빠른 동작(달리기, 차기, 후속 동작)이 섞여 있었다", {})],
    [("③ 뼈 길이 변화  ", {"bold": True, "color": BLUE}), ("오른쪽 정강이가 17.6–51.7cm 사이를 오간다", {})],
    [("④ 떨림  ", {"bold": True, "color": BLUE}), ("차고 난 뒤 자세를 유지하는 동안에도 관절이 프레임마다 평균 17.7mm 움직인다", {})],
], size=11.5)
text(s2, 6.55, 1.5, 6.3, 0.3, [[("실제 영상과 Unity 화면 대조 (보정 전 데이터)", {"bold": True, "color": BLUE})]], size=11.5)
picture(s2, fig("unity_problem.png"), 6.55, 1.85, w=4.3)
text(s2, 11.05, 2.0, 1.85, 3.2, [
    [("위", {"bold": True}), (" 실제 영상", {})],
    [("아래", {"bold": True}), (" Unity 캐릭터 (보정 전 데이터)", {})],
    [("영상에서는 세 프레임 모두 오른다리가 뒤에 있다. 데이터는 20프레임에서만 다리 좌우가 뒤바뀌어, 캐릭터가 무릎을 꿇은 듯 무너진다", {})],
], size=10.5)
s2.shapes[-1].text_frame.paragraphs[0].add_line_break()   # 사용자가 PPT에서 넣은 줄바꿈 (위/아래 설명 사이 간격)
picture(s2, fig("fig2_step_distance.png"), 6.55, 5.3, w=6.3)

# ---------- 3. Post-Processing ----------
steps = [("원본 좌표", "", None),
         ("⓪ 좌우 되돌리기", "보너스", BLUE),
         ("① 튄 값 제거", "보너스", BLUE),
         ("② 스무딩", "보너스", BLUE),
         ("③ 뼈 길이 고정", "보너스", BLUE),
         ("④ 높이 보정", "제공된 방법", TEAL),
         ("Unity CSV", "", None)]
bw, gap, y0 = 1.45, 0.37, 1.55
for i, (title, tag, col) in enumerate(steps):
    x = 0.48 + i * (bw + gap)
    shp = box(s3, x, y0, bw, 0.78, col or LIGHT, None if col else BLUE)
    tf = shp.text_frame; tf.margin_left = tf.margin_right = Inches(0.04)
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = title
    r.font.size = Pt(12); r.font.bold = True; r.font.color.rgb = WHITE if col else BLUE
    if tag:
        p2 = tf.add_paragraph(); p2.alignment = PP_ALIGN.CENTER
        r2 = p2.add_run(); r2.text = tag; r2.font.size = Pt(10); r2.font.color.rgb = WHITE
    if i < len(steps) - 1:
        a = s3.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + bw + 0.06), Inches(y0 + 0.27), Inches(gap - 0.12), Inches(0.24))
        a.fill.solid(); a.fill.fore_color.rgb = GRAY; a.line.fill.background(); a.shadow.inherit = False

def code(slide, x, y, w, lines):
    """실제 코드를 줄인 핵심 줄을 회색 상자에 고정폭 글꼴로 넣는다. 상자 아래 y 를 돌려준다."""
    h = 0.2 * len(lines) + 0.1
    shp = box(slide, x, y, w, h, RGBColor(0xF2, 0xF4, 0xF7))
    tf = shp.text_frame; tf.word_wrap = True; tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = Inches(0.1); tf.margin_top = tf.margin_bottom = Inches(0.03)
    for i, s in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.LEFT   # 도형 글상자는 기본이 가운데 정렬
        r = p.add_run(); r.text = s
        r.font.size = Pt(10); r.font.name = "Consolas"; r.font.color.rgb = DARK
    return y + h


def step(slide, x, y, w, name, color, principle, lines):
    """단계 이름 + 동작 원리 한 줄 + 핵심 코드. 다음 단계가 시작할 y 를 돌려준다."""
    text(slide, x, y, w, 0.45, [[(name + "  ", {"bold": True, "color": color}), (principle, {})]], size=11)
    return code(slide, x, y + 0.47, w, lines) + 0.12


heading(s3, 0.48, 2.6, 6.2, "추가 보정의 동작 원리 (p1_4_extra_post_processing.py)")
y = 2.98
y = step(s3, 0.48, y, 6.1, "⓪ 좌우 되돌리기", BLUE,
         "좌우를 바꿨을 때 직전 프레임과 훨씬 가까우면 좌우가 뒤바뀐 것으로 보고 바꿔 놓는다 (팔·다리 따로)",
         ["keep = |L - 직전L| + |R - 직전R|,  swap = |R - 직전L| + |L - 직전R|",
          "if swap < 0.6 * keep:  L, R = R, L        # 팔 3, 다리 1프레임"])
y = step(s3, 0.48, y, 6.1, "① 튄 값 바꾸기", BLUE,
         "앞뒤 7프레임 중앙값에서 크게 벗어난 값만 골라 앞뒤 5프레임 중앙값으로 바꾼다. 직선 보간과 달리 백스윙 같은 동작의 높이가 남는다",
         ["bad = |seq - median_filter(seq, 7프레임)| > 150mm",
          "seq[bad] = median_filter(seq, 5프레임)[bad]   # 지그재그의 가운데"])
y = step(s3, 0.48, y, 6.1, "② 스무딩", BLUE,
         "7프레임(0.23초) 창마다 2차 곡선을 맞춰 떨림만 줄인다. 이동평균보다 동작의 꼭짓점이 덜 깎인다",
         ["seq = savgol_filter(seq, window=7, order=2, axis=0)"])
y = step(s3, 0.48, y, 6.1, "③ 뼈 길이 고정", BLUE,
         "팔다리 뼈 18개를 부모 관절부터 차례로, 방향은 두고 길이만 전체 프레임의 중앙값으로 맞춘다",
         ["L = median(|자식 - 부모|)          # 뼈마다 한 번",
          "자식 = 부모 + (자식 - 부모) / |자식 - 부모| × L"])

heading(s3, 6.85, 2.6, 6.0, "제공된 보정의 동작 원리 (p1_2_post_processing.py)")
y = step(s3, 6.85, 2.98, 6.0, "④ 높이 보정", TEAL,
         "매 프레임 낮은 쪽 발끝이 높이 0(바닥)이 되도록 몸 전체를 위아래로 옮기고, 0 아래는 0으로 자른다",
         ["ground = min(y[왼발끝 31], y[오른발끝 32])   # 프레임마다",
          "y = y - ground;   y = max(y, 0)"])
picture(s3, crop("cmp1_provided_ground.png", 20, 720, "s3_ground.png"), 6.85, y, w=5.1)   # 높이 약 2.5인치
text(s3, 6.85, y + 2.55, 6.0, 0.73, [
    [("읽는 법  ", {"bold": True, "color": TEAL}), ("점선 = 원본을 몸 전체째 한 번만 바닥에 맞춘 것", {})],
    [("부작용  ", {"bold": True, "color": TEAL}),
     ("공을 차기 직전 0.2초 동안 엉덩이가 38cm 내려간다 (20프레임 한 번에 23cm). 원본이 디딤발을 높게 잡았는데 그 발을 바닥에 붙이며 몸 전체를 끌어내렸다", {})],
], size=10)
# 사용자가 PPT에서 넣은 줄바꿈: 주황 설명을 다음 줄 점선 설명 아래에 맞춘다
p0 = s3.shapes[-1].text_frame.paragraphs[0]
p0.add_line_break()
r = p0.add_run()
r.text = "            주황 = 매 프레임 따로 맞춘 것. 두 선의 차이가 제공된 보정이 새로 만든 움직임이다"
r.font.size, r.font.bold, r.font.color.rgb = Pt(10), False, DARK

# ---------- 4. Results & Evaluation: 그래프 ----------
# 왼쪽: 그래프 2개 (각 그래프 아래에 선 설명이 들어 있다)
text(s4, 0.48, 1.55, 6.0, 0.3, [[("오류 제거: 몸에 가려진 왼팔의 지그재그가 사라졌다 (왼손목)", {"bold": True, "color": BLUE})]], size=12)
picture(s4, fig("cmp2_zoom_2.png"), 0.48, 1.9, w=6.0)
text(s4, 0.48, 4.35, 6.0, 0.3, [[("진짜 동작 보존: 차기 직전 백스윙 높이는 남기고 지그재그만 없앴다 (오른발끝)", {"bold": True, "color": BLUE})]], size=12)
picture(s4, fig("cmp2_zoom_4.png"), 0.48, 4.7, w=6.0)

# 오른쪽: Unity 화면, 같은 프레임의 보정 전/후
text(s4, 6.75, 1.55, 6.1, 0.3, [[("실제 영상과 Unity 대조: 보정 전 vs 추가 보정 후", {"bold": True, "color": BLUE})]], size=12)
picture(s4, fig("unity_pairs.png"), 6.75, 1.95, w=4.4)
text(s4, 11.3, 2.15, 1.6, 1.9, [
    [("20프레임", {"bold": True})],
    [("영상은 오른다리를 뒤로 든 백스윙. 보정 전은 다리가 뒤바뀌어 무너지고, 추가 보정 후는 영상과 같은 자세", {})],
], size=10.5)
text(s4, 11.3, 3.95, 1.6, 1.9, [
    [("21프레임", {"bold": True})],
    [("보정 전은 몸이 낮게 주저앉고, 추가 보정 후는 디딤발로 서서 백스윙을 이어 간다", {})],
], size=10.5)
text(s4, 6.75, 5.6, 6.1, 0.4, [[("Unity 코드의 이동평균은 끄고 캡처 (한 프레임 오류가 흐려지지 않게)", {"color": GRAY})]], size=9.5)
box(s4, 6.75, 6.05, 6.1, 0.95, LIGHT)
text(s4, 6.95, 6.12, 5.8, 0.85, [
    [("▶ 전체 동작 영상은 GitHub에 올려 두었습니다", {"bold": True, "color": BLUE})],
    [("Unity·Viser로 보정 전 / 기존 보정 후 / 추가 보정 후를 나란히 재생 (실제 속도, 1/3 속도)", {})],
    [("GitHub 저장소 README의 '비교 영상' 표에서 바로 재생 (클릭)", {"color": BLUE})],
], size=10.5)
s4.shapes[-1].text_frame.paragraphs[2].runs[0].hyperlink.address = VIDEOS

# ---------- 5. Results & Evaluation: 수치, 분석, 한계 ----------
stats = [("4 프레임", "좌우 뒤바뀜을 되돌림", "팔 12·14·17, 다리 20"),
         ("3.38 → 0 cm", "오른쪽 허벅지 길이 표준편차", "팔다리 뼈 6개 중 5개가 0"),
         ("17.7 → 14.7 mm", "자세 유지 중 떨림 (프레임당 이동)", "약 17% 감소")]
for i, (big, label, sub) in enumerate(stats):
    x = 0.48 + i * 4.18
    b = box(s5, x, 1.52, 4.0, 1.12, LIGHT)
    text(s5, x + 0.2, 1.58, 3.6, 0.55, [[(big, {"bold": True, "color": BLUE, "size": 24})]])
    text(s5, x + 0.2, 2.13, 3.6, 0.5, [[(label, {"bold": True, "size": 11})], [(sub, {"color": GRAY, "size": 10})]])

heading(s5, 0.48, 2.85, 6.8, "수치 비교 (p1_5_compare.py)")
table(s5, 0.48, 3.23, 6.95, [
    ["지표", "원본", "제공", "제공+추가"],
    ["100mm 넘게 튄 프레임 수", "49", "47", "**34"],
    ["자세 유지 중 떨림 (mm/프레임)", "17.73", "18.69", "**14.73"],
    ["자세 유지 중 엉덩이 위아래 흔들림 (mm)", "0.03", "5.12", "3.22"],
    ["오른쪽 허벅지 길이 표준편차 (cm)", "3.38", "3.38", "**0.00"],
    ["후속 동작 오른발 최고 속도 유지", "100%", "100%", "89%"],
    ["차고 난 뒤 팔 내리는 속도 유지", "100%", "100%", "83%"],
    ["오류 아닌 프레임에서 원본과 차이 (mm)", "0", "0.1", "29"],
], col_w=[3.55, 1.0, 1.0, 1.4], size=10.5, row_h=0.31)
text(s5, 0.48, 5.83, 6.95, 1.0, [
    [("분석  ", {"bold": True, "color": BLUE}),
     ("제공된 보정은 발을 바닥에 맞출 뿐 좌우 뒤바뀜·튀는 값·뼈 길이는 그대로 두고, 차기 직전 몸을 38cm 끌어내린다. 추가 보정은 좌우 뒤바뀜과 지그재그를 고쳤고, 백스윙 높이와 진짜 빠른 동작(속도 83–89%)은 남겼다", {})],
], size=11)

heading(s5, 7.75, 2.85, 5.1, "스무딩 강도에 따른 맞바꿈")
table(s5, 7.75, 3.23, 5.1, [
    ["창 크기", "떨림 (mm)", "팔 속도 유지", "후속 동작 속도 유지"],
    ["5", "16.16", "86%", "102%"],
    ["**7 (사용)", "**14.73", "**83%", "**89%"],
    ["11", "13.14", "82%", "61%"],
    ["21", "11.09", "73%", "50%"],
], col_w=[1.05, 1.15, 1.35, 1.55], size=10.5, row_h=0.29)
heading(s5, 7.75, 4.85, 5.1, "남은 한계")
bullets(s5, 7.75, 5.2, 5.1, 1.0, [
    "영상처럼 다리를 쭉 펴서 차올리는 후속 동작은 원본 데이터부터 약하다 (무릎이 굽고 발이 엉덩이보다 30–50cm 아래)",
    "떨림을 더 줄이면 후속 동작이 둔해진다 (위 표)",
    "뼈 길이를 맞추면서 관절 위치가 평균 29mm 바뀌었다. 좌우 위팔 길이 차이(22cm, 31cm)는 남아 있다",
], size=10.5)
text(s5, 0.48, 6.9, 12.4, 0.3, [[("GitHub  ", {"bold": True, "color": BLUE}), (REPO, {"color": BLUE}),
                                  ("   (코드, 그래프, Unity·Viser 비교 영상)", {"color": GRAY})]], size=11)
s5.shapes[-1].text_frame.paragraphs[0].runs[1].hyperlink.address = REPO

prs.save(OUT)
print("saved", OUT)
