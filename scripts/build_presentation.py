"""Build an editable Korean 16:9 presentation and matching narration frames from experiment files."""
import argparse
import csv
import hashlib
import io
import json
import math
import os
import tempfile
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
REPO = "https://github.com/DoMaBaem/Mini-Motif-VL"
PLAN = "https://docs.google.com/document/d/1Pz29BPBFuvi40DFzrqL5UWG7N59czNQ2zUftlitu32E/edit"
W, H, SCALE = 1280, 720, 1.5
PAPER, WHITE, INK, MUTED = "F8F7F2", "FFFFFF", "142F37", "465E63"
TEAL, PALE, GOLD, RULE = "087567", "D9EEE7", "9C4B17", "C9D6D2"
FONT = "Noto Sans CJK KR"
FONT_DIR = Path("/usr/share/fonts/opentype/noto")
VISION = RESULTS / "vision-full-20261128"
NAMES = {"gstar":"G*", "deit-s16":"DeiT-S/16", "joint":"CP-3", "sft":"CP-4",
         "extra_sft":"CP-5 Full SFT", "lora":"CP-5 LoRA SFT", "smol":"SmolVLM-256M"}


def name(value):
    return NAMES.get(value, value.upper())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def relative(path):
    return os.path.relpath(path, ROOT)


class Evidence:
    def __init__(self):
        self.paths = {}

    def read(self, path):
        self.paths[relative(path)] = sha(path)
        if path.suffix == ".json":
            return json.loads(path.read_text(encoding="utf8"))
        if path.suffix == ".csv":
            with path.open(encoding="utf8", newline="") as f:
                return list(csv.DictReader(f))
        return path


@lru_cache(maxsize=120)
def font(size, bold):
    path = FONT_DIR / ("NotoSansCJK-Bold.ttc" if bold else "NotoSansCJK-Regular.ttc")
    return ImageFont.truetype(str(path), round(size * SCALE), index=1)


def layout(text, width, size, bold):
    face = font(size,bold)
    result = []
    for paragraph in str(text).split("\n"):
        line = ""
        for word in paragraph.split():
            joined = (line+" "+word).strip()
            if line and face.getlength(joined) > width*SCALE:
                result.append(line)
                line = ""
            if face.getlength(word) > width*SCALE:
                for char in word:
                    if line and face.getlength(line+char) > width*SCALE:
                        result.append(line)
                        line = ""
                    line += char
            else:
                line = (line+" "+word).strip()
        result.append(line)
    return result


class Page:
    def __init__(self, deck, title, section, notes, sources):
        self.title, self.notes, self.sources = title, notes, sources
        self.slide = deck.ppt.slides.add_slide(deck.ppt.slide_layouts[6])
        self.slide.background.fill.solid()
        self.slide.background.fill.fore_color.rgb = RGBColor.from_string(PAPER)
        self.image = Image.new("RGB", (1920,1080), "#"+PAPER)
        self.draw = ImageDraw.Draw(self.image)
        self.text(62,26,1040,29,section,17,bold=True,color=TEAL)
        self.text(62,76,1165,76,title,40,bold=True)
        self.line(62,650,1218,650,RULE,1)
        self.text(62,665,1065,26,deck.label+"   ·   Mini-Motif-VL",15,color=MUTED)
        self.text(1145,663,72,28,str(len(deck.pages)+1),16,color=MUTED,align="right")
        self.slide.notes_slide.notes_text_frame.text = notes+"\n\n근거\n"+"\n".join(sources)
        deck.pages.append(self)

    def text(self,x,y,w,h,text,size=22,bold=False,color=INK,align="left",min_size=None):
        floor = min_size or size
        while True:
            lines = layout(text,w,size,bold)
            leading = round(size*1.36)
            if len(lines)*leading <= h+1:
                break
            if size <= floor:
                raise ValueError(f"text overflows on {self.title}: {text}")
            size -= 1
        for i,line in enumerate(lines):
            if not line:
                continue
            top = y+i*leading
            box = self.slide.shapes.add_textbox(Inches(x/96), Inches(top/96), Inches(w/96), Inches(leading/96))
            tf=box.text_frame
            tf.margin_left=tf.margin_right=tf.margin_top=tf.margin_bottom=0
            tf.word_wrap=False
            tf.vertical_anchor=MSO_ANCHOR.MIDDLE
            p=tf.paragraphs[0]
            p.alignment={"left":PP_ALIGN.LEFT,"right":PP_ALIGN.RIGHT,"center":PP_ALIGN.CENTER}[align]
            run=p.add_run()
            run.text=line
            run.font.name=FONT
            run.font.size=Pt(size*.75)
            run.font.bold=bold
            run.font.color.rgb=RGBColor.from_string(color)
            ea=OxmlElement("a:ea")
            ea.set("typeface",FONT)
            run._r.get_or_add_rPr().append(ea)
            face=font(size,bold)
            offset={"left":0,"right":w,"center":w/2}[align]
            anchor={"left":"lm","right":"rm","center":"mm"}[align]
            self.draw.text(((x+offset)*SCALE,(top+leading*.50)*SCALE),line,fill="#"+color,font=face,anchor=anchor)

    def rect(self,x,y,w,h,color):
        shape=self.slide.shapes.add_shape(MSO_SHAPE.RECTANGLE,Inches(x/96),Inches(y/96),Inches(w/96),Inches(h/96))
        shape.fill.solid()
        shape.fill.fore_color.rgb=RGBColor.from_string(color)
        shape.line.fill.background()
        self.draw.rectangle(tuple(round(v*SCALE) for v in (x,y,x+w,y+h)),fill="#"+color)

    def line(self,x1,y1,x2,y2,color,width=2):
        shape=self.slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT,Inches(x1/96),Inches(y1/96),Inches(x2/96),Inches(y2/96))
        shape.line.color.rgb=RGBColor.from_string(color)
        shape.line.width=Pt(width*.75)
        self.draw.line(tuple(round(v*SCALE) for v in (x1,y1,x2,y2)),fill="#"+color,width=max(1,round(width*SCALE)))

    def picture(self,path,x,y,w,h):
        with Image.open(path) as im:
            rgb=im.convert("RGB")
        ratio=min(w/rgb.width,h/rgb.height)
        dw,dh=rgb.width*ratio,rgb.height*ratio
        xx,yy=x+(w-dw)/2,y+(h-dh)/2
        content=io.BytesIO()
        rgb.save(content,format="PNG")
        content.seek(0)
        self.slide.shapes.add_picture(content,Inches(xx/96), Inches(yy/96), Inches(dw/96), Inches(dh/96))
        thumb=rgb.resize((max(1,round(dw*SCALE)),max(1,round(dh*SCALE))),Image.Resampling.LANCZOS)
        self.image.paste(thumb,(round(xx*SCALE),round(yy*SCALE)))

    def table(self,x,y,width,headers,rows,fractions,row_height=43,highlight=(),size=20):
        widths=[width*f for f in fractions]
        for i,row in enumerate([headers,*rows]):
            yy=y+i*row_height
            if i==0 or i-1 in highlight:
                self.rect(x,yy,width,row_height,INK if i==0 else PALE)
            else:
                self.line(x,yy+row_height,x+width,yy+row_height,RULE,1)
            xx=x
            for j,(cell,ww) in enumerate(zip(row,widths,strict=True)):
                self.text(xx+8,yy+(row_height-round(size*1.36))/2,ww-16,row_height-2,cell,size,
                          bold=i==0 or i-1 in highlight,color=WHITE if i==0 else INK,
                          align="left" if j==0 else "right",min_size=max(12,size-4))
                xx+=ww


class Deck:
    def __init__(self,mode,evidence):
        self.mode=mode
        self.label="진행 보고" if mode=="progress" else "최종 실험 보고"
        self.ev=evidence
        self.ppt=Presentation()
        self.ppt.slide_width=Inches(W/96)
        self.ppt.slide_height=Inches(H/96)
        self.ppt.core_properties.title="Mini-Motif-VL · "+self.label
        self.ppt.core_properties.subject="Vision 구조 비교, 공통 언어 모델 사전학습 및 VLM Full·LoRA SFT"
        self.pages=[]

    def page(self,title,section,notes,*sources):
        return Page(self,title,section,notes,[relative(p) if isinstance(p,Path) else p for p in sources])

    def save(self,directory):
        directory.mkdir(parents=True,exist_ok=True)
        frames=directory/(self.mode+"-slides")
        frames.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=directory) as work:
            tmp=Path(work)
            records=[]
            for i,page in enumerate(self.pages,1):
                filename=f"slide-{i:02}.png"
                page.image.save(tmp/filename,optimize=True)
                records.append(dict(number=i,title=page.title,notes=page.notes,png=filename,sources=page.sources,
                                    sha256=sha(tmp/filename)))
            filename=f"Mini-Motif-VL-{self.mode}.pptx"
            self.ppt.save(tmp/filename)
            manifest=dict(mode=self.mode,deck=filename,pptx_sha256=sha(tmp/filename),size=[1920,1080],
                          slides=records,inputs=self.ev.paths)
            (tmp/"slides.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n")
            for row in records:
                (tmp/row["png"]).replace(frames/row["png"])
            (tmp/filename).replace(directory/filename)
            (tmp/"slides.json").replace(frames/"slides.json")
            return directory/filename


def metric(page,x,y,w,value,label,detail):
    page.rect(x,y,w,181,PALE)
    page.text(x+20,y+17,w-40,33,label,20,bold=True,color=TEAL)
    page.text(x+20,y+61,w-40,76,value,48,bold=True,min_size=32)
    page.text(x+20,y+136,w-40,33,detail,18,color=MUTED,min_size=15)


def curve_dir(mode):
    if mode=="final":
        return RESULTS/"language-loss-200m"
    candidates=[p for p in RESULTS.glob("language-loss-through-*m") if (p/"interval-ce.csv").is_file()]
    if (RESULTS/"language-loss-200m/interval-ce.csv").is_file():
        candidates.append(RESULTS/"language-loss-200m")
    return max(candidates,key=lambda p:int(p.name.rsplit("-",1)[1].removesuffix("m")))


def line_chart(page,rows,total):
    x,y,w,h=110,225,732,304
    max_y=math.ceil(max(float(r[k]) for r in rows for k in ("token_weighted_train_ce","raw_validation_ce")))
    min_y=math.floor(min(float(r[k]) for r in rows for k in ("token_weighted_train_ce","raw_validation_ce")))
    to_y=lambda ce:y+h-(ce-min_y)*h/(max_y-min_y)
    for tick in range(min_y,max_y+1):
        yy=to_y(tick)
        page.line(x,yy,x+w,yy,RULE,1)
        page.text(x-45,yy-14,33,28,str(tick),15,color=MUTED,align="right")
    for tick in range(0,total+1,50):
        xx=x+w*tick/total
        page.text(xx-22,y+h+12,44,25,str(tick),15,color=MUTED,align="center")
    for key,color in (("token_weighted_train_ce",GOLD),("raw_validation_ce",TEAL)):
        points=[(x+w*int(r["end_targets"])/1e6/total,to_y(float(r[key]))) for r in rows]
        for a,b in zip(points,points[1:]):
            page.line(*a,*b,color,3)
    page.text(x,y+h+48,w,31,"누적 학습 target tokens (M)",18,align="center",color=MUTED)


def base_pages(deck):
    ev=deck.ev
    selection_path=VISION/"selection-finalists.json"
    selection=ev.read(selection_path)
    variants=["b0","a1","f1","f2","r1","r2","deit-s16","c1","c2","c3","c4","g0","gstar"]
    vis={v:ev.read(VISION/(v+".json"))["final_validation"] for v in variants}
    if not all(v["epoch"]==10 and v["images"]==5000 for v in vis.values()):
        raise ValueError("expected all 13 completed 10-epoch Vision runs")
    finalists=selection["alignment_candidates"]
    curve=curve_dir(deck.mode)
    intervals=ev.read(curve/"interval-ce.csv")
    budget_path=RESULTS/"language-budget-200m.json"
    budget=ev.read(budget_path)
    targets=int(intervals[-1]["end_targets"])
    goal=budget["train_target_tokens"]
    if deck.mode=="final" and targets!=goal:
        raise ValueError("the final deck requires the complete 200M curve")
    text="이 연구는 한 대의 노트북 GPU에서 시각 인코더의 구조와 언어 모델의 학습량을 통제하고, 같은 학생 모델에서 전체 파라미터 추가 학습과 LoRA 어댑터 학습의 성능 및 자원 사용량을 측정합니다."
    pg=deck.page("Mini-Motif-VL", "단일 GPU VLM 연구   /   "+deck.label,text,selection_path,curve/"interval-ce.csv",budget_path)
    pg.text(62,170,1135,112,"Vision 구조 비교부터\nFull·LoRA 미세조정까지",39,bold=True)
    progress=deck.mode=="progress"
    pg.text(65,300,1100,56,"RTX 5070 Laptop GPU   ·   Ubuntu 26.04.1   ·   Seed 42",24,color=MUTED)
    metric(pg,62,408,363,"13개","Vision 비교","내부 후보 12개와 DeiT 대조군")
    metric(pg,457,408,363,f"{targets//10**6}M / {goal//10**6}M","공통 Decoder","검증 결과에 포함된 누적 학습량")
    metric(pg,852,408,363,str(len(finalists))+"개","Alignment 후보","동일 캡션 20K로 비교")

    pilot_path=RESULTS/"vision-pilot-20261128/b0.json"
    pilot=ev.read(pilot_path)
    pg=deck.page("Vision과 Language를 따로 학습한 뒤 연결한다","실험 설계",
                 "시각 인코더는 ImageNet-100 분류로, 언어 디코더는 한국어와 영어 텍스트로 각각 학습합니다. 같은 디코더와 캡션을 사용해 세 시각 후보를 평가한 뒤, 선택한 한 구조만 Joint와 Instruction SFT로 진행합니다.",pilot_path,selection_path,budget_path)
    for yy,k,title,detail in [(173,"Vision","13개 모델 · ImageNet-100","각 10 epochs, 30,000장 Train / 5,000장 VAL"),
                              (297,"Language","공통 Decoder · 200M 목표","자체 SuperBPE 32K, 한국어 140M / 영어 60M target tokens"),
                              (421,"Multimodal","Alignment → Joint → SFT → CP-5","최종 CP-4에서 동일 유효 응답 토큰 예산으로 두 분기 비교")]:
        pg.rect(62,yy,173,91,PALE)
        pg.text(74,yy+24,150,42,k,24,bold=True,color=TEAL,align="center",min_size=19)
        pg.text(265,yy+4,925,44,title,28,bold=True)
        pg.text(265,yy+50,925,38,detail,22,color=MUTED)
    pg.text(65,570,1152,46,f"B0 환경 점검  ·  {pilot['summary']['step']} updates  ·  초기 10-step 제외 {pilot['summary']['training_images_per_second_excluding_first_10_steps_of_session']:.1f}장/s",22,color=TEAL)

    pg=deck.page("Vision 13개 모델의 10-epoch 검증 결과","ImageNet-100   /   고정 VAL 5,000장",
                 "같은 예산에서 C4의 검증 손실은 가장 낮았고 정확도는 가장 높았습니다. 사전 고정한 손실 후보군과 목표 손실 도달 토큰 수 등의 규칙을 적용해 C4와 전역 어텐션 G스타를 선택했고, 기준 모델 B0도 정렬 비교에 포함했습니다.",selection_path, VISION/"deit-s16.json")
    a,f,r=(name(selection[k]) for k in ("attention","ffn","residual"))
    variants_label={"b0":"B0 · 기준","a1":"A1 · Diff. V2","f1":"F1 · GELU","f2":"F2 · Gated PolyNorm",
                    "r1":"R1 · mHC","r2":"R2 · 변형 mHC","deit-s16":"DeiT-S/16 · 대조",
                    "c1":f"C1 · {a}+{f}","c2":f"C2 · {a}+{r}","c3":f"C3 · {f}+{r}",
                    "c4":f"C4 · {a}+{f}+{r}","g0":"G0 · B0 Global","gstar":"G* · "+name(selection["global_source"])+" Global"}
    for xx,subset in ((62,variants[:7]),(662,variants[7:])):
        data=[[variants_label[v],f"{vis[v]['ce']:.4f}",f"{vis[v]['top1']*100:.2f}%"] for v in subset]
        pg.table(xx,172,554,["모델","VAL CE ↓","Top-1 ↑"],data,[.48,.28,.24],43,[i for i,v in enumerate(subset) if v in finalists])
    pg.text(65,556,1150,55,"Alignment 후보    "+"   ·   ".join(name(v) for v in finalists),27,bold=True,color=TEAL)
    pg.text(65,602,1150,33,"연녹색은 캡션 정렬 후보를 표시한다. DeiT-S/16은 외부 구조 대조군이다.",18,color=MUTED)

    token_path=RESULTS/"tokenizer-comparison-200m.json"
    recipe_path=RESULTS/"superbpe32-200m.json"
    token=ev.read(token_path)
    recipe=ev.read(recipe_path)
    base=token["super32"]["languages"]
    pg=deck.page("SuperBPE 32K는 같은 원문을 더 적은 토큰으로 표현했다","Tokenizer   /   언어별 고정 1,000문서",
                 f"동일한 한국어·영어 문서에서 일반 BPE 32K와 비교했습니다. 채택한 SuperBPE 32K는 한국어 토큰 수를 {base['ko']['saving']*100:.1f}퍼센트, 영어를 {base['en']['saving']*100:.1f}퍼센트 줄였습니다. 64K와 원본 Motif 토크나이저는 참고 비교군입니다.",token_path,recipe_path)
    rows=[]
    for k,label in (("bpe32","BPE 32K"),("super32","SuperBPE 32K"),("super64","SuperBPE 64K"),("motif","Motif 원본")):
        lang=token[k]["languages"]
        rows.append([label,f"{token[k]['actual_vocab']:,}",f"{lang['ko']['tokens']:,}",f"{lang['en']['tokens']:,}"])
    pg.table(62,179,1155,["Tokenizer","실제 vocab","한국어 토큰 수","영어 토큰 수"],rows,[.32,.19,.245,.245],58,[1],24)
    pg.text(65,512,1150,71,f"학습 원문 {(recipe['bytes_ko']+recipe['bytes_en'])//2**20} MiB   ·   한국어/영어 70:30 (UTF-8 바이트)   ·   전환점 {recipe['transition']:,}",22,bold=True,color=TEAL)
    pg.text(65,583,1150,45,"Motif 원본은 학습 말뭉치가 다른 공개 참조 모델이다.",18,color=MUTED)

    last_ce=float(intervals[-1]["raw_validation_ce"])
    first_ce=float(intervals[0]["raw_validation_ce"])
    pg=deck.page(f"공통 Decoder의 검증 CE는 {first_ce:.3f}에서 {last_ce:.3f}로 감소했다","CP-1 Language   /   누적 target-token 기준",
                 f"그래프의 가로축은 실제 학습한 정답 토큰 수입니다. 주황색은 구간별 학습 손실, 초록색은 고정 검증 데이터의 손실입니다. {targets//10**6}M에서 검증 손실은 {last_ce:.3f}이며, 체크포인트 저장과 검증 측정은 각각 정해진 간격에 수행합니다.",curve/"interval-ce.csv",budget_path)
    pg.text(85,165,560,34,"Task CE ↓",21,bold=True)
    pg.text(328,165,270,34,"━ Train 구간 평균",19,color=GOLD)
    pg.text(584,165,230,34,"━ 고정 VAL",19,color=TEAL)
    line_chart(pg,intervals,goal//10**6)
    pg.rect(899,195,317,341,PALE)
    pg.text(921,217,272,37,"최근 기록된 VAL",22,bold=True,color=TEAL)
    pg.text(919,271,282,79,f"{last_ce:.4f}",51,bold=True)
    pg.text(922,378,266,108,f"{targets//10**6}M target tokens\n{int(intervals[-1]['end_step']):,} updates\n고정 검증 500K targets",21)
    pg.text(65,605,1147,33,"Train은 유효 target 가중평균, VAL은 원시 측정값이다. 최종 CP-1은 200M으로 고정했다.",18,color=MUTED)

    mm_path=RESULTS/"multimodal-manifests.json"
    source_path=RESULTS/"cp5-source.json"
    mm=ev.read(mm_path)
    source=ev.read(source_path)
    pg=deck.page("후속 비교는 같은 데이터와 학습량을 사용한다","멀티모달 입력   /   고정 manifest",
                 "정렬 후보마다 같은 2만 장을 같은 순서로 한 번씩 학습합니다. 공통 CP-4에서 출발해 같은 질문, 이미지, 원천 정답을 같은 순서로 학습합니다. Full 분기는 학생 전체를, LoRA 분기는 저랭크 어댑터를 최적화합니다.",mm_path,source_path)
    inputs=mm["training_inputs"]
    rows=[[label,f"{inputs[k]['samples']:,}",f"{inputs[k]['updates']:,}",f"{inputs[k]['val_samples']:,}"]
          for k,label in (("alignment","Alignment · 후보별"),("joint","Joint"),("sft","Instruction SFT"))]
    pg.table(62,174,1154,["단계","Train 표본","1 epoch updates","VAL 표본"],rows,[.34,.20,.25,.21],53,(),23)
    pg.text(64,430,1150,43,"CP-5  ·  같은 CP-4, 같은 입력 순서, 같은 유효 응답 토큰 수",26,bold=True,color=TEAL)
    pg.text(64,494,1150,84,f"원천 정답 {source['exposures']:,}건  ·  {source['target_tokens']:,} target tokens  ·  분기별 {source['steps']:,} updates\n비교 항목은 내부 손실, 외부 VQA 점수, 학습 파라미터 수, GPU 시간 및 최대 메모리다.",21)
    return targets,finalists


def final_pages(deck, report_dir, data_dir):
    ev=deck.ev
    provenance=ev.read(report_dir/"provenance.json")
    needed=("vision-test.csv","language-benchmarks.csv","visual-benchmarks.csv","post-training.csv",
            "alignment.csv","cp5-comparison.csv","internal-test.csv",
            "inference-costs.csv","demo.json")
    records={}
    for filename in needed:
        path=report_dir/filename
        if provenance["outputs"].get(filename)!=sha(path):
            raise ValueError(f"final-report checksum mismatch: {filename}")
        records[filename]=ev.read(path)
    # The deck uses editable numerical tables from the report that produced its published figures.
    align=records["alignment.csv"]
    winners=[r for r in align if r["selected"].lower()=="true"]
    if len(winners)!=1:
        raise ValueError("one VAL-selected architecture is required")
    winner=winners[0]
    vision=records["vision-test.csv"]
    pg=deck.page(f"Caption VAL에서 {name(winner['variant'])}가 선택됐다","구조 확정   /   내부 Test",
                 f"동일한 캡션 500장의 검증 손실이 가장 낮은 {name(winner['variant'])}를 최종 시각 구조로 고정했습니다. 왼쪽 표는 정렬 학습 후 손실이며, 오른쪽 표는 독립 ImageNet-100 테스트의 분류 성능입니다. 테스트 결과는 구조 선택에 사용하지 않았습니다.",
                 report_dir/"alignment.csv",report_dir/"vision-test.csv")
    pg.text(62,173,535,43,"정렬 후 캡션 VAL",24,bold=True,color=TEAL)
    pg.table(62,237,500,["Vision 후보","Caption CE ↓"],[[name(r["variant"]),f"{float(r['val_ce']):.4f}"] for r in align],
             [.50,.50],55,[align.index(winner)],22)
    pg.text(604,173,620,43,"구조 고정 후 ImageNet-100 Test",24,bold=True,color=TEAL)
    pg.table(604,237,613,["모델","Top-1 ↑","CE ↓","GFLOPs"],[[name(r["variant"]),f"{float(r['test_top1_pct']):.2f}%",
        f"{float(r['test_ce']):.3f}",f"{float(r['gflops']):.2f}"] for r in vision],[.36,.23,.21,.20],55,(),20)
    pg.text(65,518,1150,83,"같은 데이터 순서·업데이트 수·학습률 스케줄에서 Connector만 학습했다.\n선정 모델과 대조군의 파라미터 수, 학습시간, VRAM은 vision-test.csv에 기록했다.",21,color=MUTED)

    lang=[r for r in records["language-benchmarks.csv"] if r["task"].startswith("KoBEST/") or r["task"]=="KMMLU"]
    if len(lang)!=6:
        raise ValueError("expected five KoBEST tasks and the KMMLU aggregate")
    pg=deck.page("200M 공통 Decoder의 한국어 0-shot 평가","언어 벤치마크   /   CP-1",
                 "언어 평가는 공통 디코더 한 번에 대해 수행했습니다. KoBEST는 다섯 과제를 분리해 보고하고, KMMLU는 45분야에서 분야별 정확도의 평균을 구했습니다. 문맥 한도와 고정 부분집합을 적용했으므로 공개 전체 벤치마크와 비교할 때는 조건을 확인해야 합니다.",
                 report_dir/"language-benchmarks.csv")
    lines=[]
    for r in lang:
        lines.append([r["task"],f"{int(r['n']):,}",f"{float(r['accuracy_pct'] or r['macro_accuracy_pct']):.2f}%",
                      f"{float(r['macro_f1']):.3f}" if r["macro_f1"] else "해당 없음",r["context_overflow"]])
    pg.table(62,165,1155,["과제","문항","정확도 ↑","Macro-F1 ↑","문맥 초과"],lines,[.31,.15,.19,.18,.17],49,(),22)
    norm=next(r for r in lang if r["task"]=="KoBEST/hellaswag")
    pg.text(65,553,1148,73,f"HellaSwag 길이 보정 정확도 {float(norm['acc_norm_pct']):.2f}%. KMMLU는 분야별 정확도 macro 평균이다.",20,color=MUTED)

    post=records["post-training.csv"]
    compare=next(r for r in records["cp5-comparison.csv"] if r["from_stage"]=="extra_sft" and r["to_stage"]=="lora")
    by_stage={r["stage"]:r for r in post}
    full,adapter=by_stage["extra_sft"],by_stage["lora"]
    if any(full[k]!=adapter[k] for k in ("target_tokens","question_exposures","steps")):
        raise ValueError("CP-5 branches have unequal training exposures")
    pg=deck.page("같은 CP-4에서 Full SFT와 LoRA SFT를 비교했다","후속 학습   /   내부 1,000표본",
                 f"두 분기는 같은 질문과 원천 정답을 같은 순서로 학습했습니다. Full SFT는 학생 전체 파라미터를, LoRA SFT는 저랭크 어댑터를 학습했습니다. 내부 테스트 손실에서 LoRA와 Full의 차이는 {float(compare['test_ce_delta']):+.3f}입니다.",
                 report_dir/"post-training.csv",report_dir/"cp5-comparison.csv")
    rows=[[name(r["stage"]),f"{float(r['val_ce']):.4f}",f"{float(r['test_ce']):.4f}",f"{int(r['target_tokens']):,}",f"{int(r['question_exposures']):,}"] for r in post]
    pg.table(62,165,1155,["체크포인트","VAL CE ↓","Test CE ↓","학습 target tokens","질문 노출"],rows,
             [.24,.17,.17,.24,.18],55,[i for i,r in enumerate(post) if r["stage"]=="lora"],22)
    pg.text(65,492,1130,52,f"공통 예산    {int(full['target_tokens']):,} target tokens    ·    {int(full['steps']):,} updates",24,bold=True,color=TEAL)
    pg.text(65,566,1130,56,"CP-5 LoRA는 학습된 어댑터를 병합한 Student 가중치로 평가했다.",19,color=MUTED)
    pg=deck.page("학습 방식별 파라미터와 GPU 비용","CP-5   /   단일 GPU 실측",
                 "두 분기의 학습 가능한 파라미터 수와 GPU 메모리, 학습시간 및 처리량을 같은 기준으로 측정했습니다. 시간은 중간 검증과 저장을 포함하며, 처리량은 최적화 업데이트 시간당 유효 정답 토큰으로 계산했습니다.",
                 report_dir/"post-training.csv")
    rows=[[name(r["stage"]),f"{int(r['trainable_parameters']):,}",f"{float(r['peak_allocated_gib']):.3f}",
           f"{float(r['training_wall_hours']):.3f}",f"{float(r['targets_per_update_second']):,.1f}"] for r in (full,adapter)]
    pg.table(62,180,1155,["CP-5 분기","학습 파라미터","Peak VRAM (GiB)","학습시간 (h)","target tokens/s"],rows,[.21,.23,.20,.17,.19],65,[1],21)
    pg.text(65,436,1128,88,f"학습 가능한 비율    Full {float(full['trainable_pct']):.2f}%   ·   LoRA {float(adapter['trainable_pct']):.2f}%\nPeak VRAM은 학습 중 기록한 최대 allocated 메모리다.",21,color=TEAL)

    visual=records["visual-benchmarks.csv"]
    tasks=("TextVQA","DocVQA","K-MMBench")
    scores={(r["stage"],r["task"]):r for r in visual}
    stages=("joint","sft","extra_sft","lora","smol")
    rows=[[name(k),*[f"{float(scores[k,t]['score_pct']):.2f}" for t in tasks]] for k in stages]
    rows.append(["LoRA − Full",*[f"{float(compare[t+'_delta_pp']):+.2f} %p" for t in tasks]])
    pg=deck.page("동일한 외부 이미지·질문으로 네 학생과 대조군을 평가했다","VLM 외부 평가   /   공식 split의 고정 입력",
                 "텍스트 VQA는 다중 정답 일치 점수, DocVQA는 문자열 유사도인 ANLS, K-MMBench는 회전된 선택지를 함께 평가하는 CircularEval을 사용합니다. 표는 각 지표를 백분율로 표시합니다. "
                 f"Full SFT를 기준으로 LoRA SFT의 차이는 텍스트 VQA에서 {float(compare['TextVQA_delta_pp']):+.2f}, "
                 f"문서 VQA에서 {float(compare['DocVQA_delta_pp']):+.2f}, 한국어 엠엠벤치에서 {float(compare['K-MMBench_delta_pp']):+.2f} 퍼센트포인트입니다. "
                 "공개 참조 모델인 스몰브이엘엠은 사전학습 데이터와 전처리가 달라, 학생 간의 통제 비교와 구분해 보시면 됩니다.",
                 report_dir/"visual-benchmarks.csv",report_dir/"inference-costs.csv")
    pg.table(62,169,1155,["모델","TextVQA ↑","DocVQA ↑","K-MMBench ↑"],rows,[.34,.22,.22,.22],46,[len(rows)-1],21)
    coverage=[f"{t} {int(scores['lora',t]['row_count']):,}행" for t in tasks]
    coverage[-1]+=f" / {int(scores['lora','K-MMBench']['scoring_denominator']):,}그룹"
    pg.text(65,528,1140,65,"  ·  ".join(coverage),21,bold=True,color=TEAL)
    pg.text(65,588,1140,43,"언어·시각 평가 실패 수, 문맥 초과, 추론 비용과 지표별 실제 분모는 결과 CSV에 함께 보존했다.",18,color=MUTED)

    demo=records["demo.json"]
    case=demo["examples"]["ko_vqa"]
    if (demo.get("selection") != provenance["selection"]["demo"]
            or demo["selection"]["sha256"] != provenance["selection"]["vlm"][demo["selection"]["stage"]]):
        raise ValueError("presentation and final report require the same selected checkpoint")
    if demo.get("rule")!="first manifest row per VAL task":
        raise ValueError("unexpected demo selection")
    val_path=data_dir/"val.jsonl"
    ev.read(val_path)
    with val_path.open(encoding="utf8") as f:
        original_case=next(r for r in map(json.loads,f) if r["task"]=="ko_vqa")
    if (any(case[k]!=original_case[k] for k in ("id","image","image_sha256","prompt"))
            or case["reference"]!=original_case["answer"] or not isinstance(case["answer"],str)):
        raise ValueError("demonstration differs from the first fixed Korean VQA validation row")
    image_path=data_dir/case["image"]
    with Image.open(image_path) as original:
        rgb=original.convert("RGB")
    expected=hashlib.sha256(f"RGB:{rgb.width}:{rgb.height}:".encode()+rgb.tobytes()).hexdigest()
    if expected!=case["image_sha256"]:
        raise ValueError("demo image differs from the frozen VAL source")
    ev.read(image_path)
    pg=deck.page("고정 VAL 이미지에 대한 실제 생성 응답","최종 VLM 데모   /   한국어 VQA",
                 f"공통 검증 손실로 선택한 {name(demo['selection']['stage'])} 체크포인트의 실제 응답입니다. 한국어 VQA 검증 목록의 첫 문항을 그대로 사용했습니다. 사진과 질문을 함께 보면서 응답에 언급된 인물, 물체, 행동이 실제로 보이는지 확인해 보세요. "
                 "예시 하나에서 관찰한 특성이 다른 문항에도 나타나는지는 앞의 고정 평가셋 점수와 실패 기록을 함께 봐야 합니다.",
                 report_dir/"demo.json",image_path)
    pg.rect(62,166,510,443,PALE)
    pg.picture(image_path,72,176,490,423)
    pg.text(607,170,585,30,"원문 질문",18,bold=True,color=TEAL)
    pg.text(607,211,587,142,case["prompt"],25,min_size=14)
    pg.text(607,371,585,30,"모델 원문 응답",18,bold=True,color=TEAL)
    pg.text(607,410,587,209,case["answer"] or "〈빈 응답〉",24,bold=True,min_size=12)
    frame=pg.slide.notes_slide.notes_text_frame
    frame.text+="\n\nVAL ID  "+case["id"]+"\n원문 질문\n"+case["prompt"]+"\n생성 원문\n"+case["answer"]


def closing(deck,report_dir,targets,finalists):
    progress=deck.mode=="progress"
    if progress:
        notes=f"이 진행본에는 {targets//10**6}M까지 확인한 공통 디코더의 검증 결과를 담았습니다. 세 후보의 캡션 검증으로 선택한 시각 인코더를 Joint와 Instruction SFT에 사용하고 두 CP-5 분기를 같은 조건에서 비교합니다."
        pg=deck.page("공통 모델에서 최종 비교까지","실험 순서와 재현 경로",notes,RESULTS/"language-validation-200m.csv","scripts/run_vlm_series.py","scripts/run_final_evaluation.py",REPO)
        items=[("01","정렬 구조 선정","공통 200M CP-1과 "+" · ".join(name(v) for v in finalists)+"를 조합해 캡션 VAL 비교"),
               ("02","학생 후속 학습","선정 모델의 Joint → Instruction SFT → CP-5 Full / LoRA SFT"),
               ("03","최종 평가와 데모","내부 Test와 외부 벤치마크, 학습 비용 및 사전 고정 VAL 예시의 실제 응답")]
    else:
        pg=deck.page("재현 자료와 결과 해석 범위","코드 · 데이터 · 한계",
                     "모든 수치는 단일 GPU와 단일 시드에서 측정했습니다. 후보 선정은 내부 검증으로 끝냈고 테스트와 외부 점수는 구조 변경에 사용하지 않았습니다. 재현할 때는 저장소의 실행 명령, 고정 데이터 목록, 체크포인트 해시와 최종 결과의 출처 파일을 함께 확인하면 됩니다.",
                     report_dir/"provenance.json","EXPERIMENT_STATUS.md","scripts/run_final_evaluation.py",REPO,PLAN)
        items=[("01","학습 및 평가 코드","GitHub main과 EXPERIMENT_STATUS.md의 단계별 실행 커밋·명령·로그"),
               ("02","원본 결과와 선정 기록","results/final-report/provenance.json과 원시 benchmark·VAL·Test 수치"),
               ("03","해석 범위","Seed 42 한 번의 실험, 고정 평가 부분집합과 한 가지 LoRA 설정")]
    for index,(marker,head,body) in enumerate(items):
        yy=168+index*110
        pg.text(64,yy+2,70,50,marker,27,bold=True,color=TEAL)
        pg.text(146,yy,1070,45,head,26,bold=True)
        pg.text(147,yy+48,1065,42,body,20,color=MUTED,min_size=18)
        pg.line(65,yy+99,1216,yy+99,RULE,1)
    pg.text(65,531,1145,43,"github.com/DoMaBaem/Mini-Motif-VL",25,bold=True,color=TEAL)
    pg.text(65,582,1145,39,"데이터 목록  data-cache/multimodal/dataset.json     ·     실행 기록  EXPERIMENT_STATUS.md",18,color=MUTED)


def build(args):
    ev=Evidence()
    deck=Deck(args.mode,ev)
    if args.mode=="final" and not (args.report_dir/"provenance.json").is_file():
        raise FileNotFoundError("final mode requires a complete results/final-report/provenance.json")
    targets,finalists=base_pages(deck)
    if args.mode=="final":
        final_pages(deck,args.report_dir,args.data)
    closing(deck,args.report_dir,targets,finalists)
    return deck.save(args.output_dir)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",required=True,choices=("progress","final"))
    p.add_argument("--output-dir",type=Path,default=ROOT/"runs/submission")
    p.add_argument("--report-dir",type=Path,default=RESULTS/"final-report")
    p.add_argument("--data",type=Path,default=ROOT/"data-cache/multimodal")
    args=p.parse_args()
    print(build(args))
