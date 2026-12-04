#!/usr/bin/env python3
# ⚠️ 已被 c/sanguo_corpus.c 取代（2026 起 sanguo 程序自己建语料，不需要 Python）。
#    保留作对照，但两者的 qa.bin **不等价**：C 版把每条问答铺满 32 token 的训练窗
#    （位置编码不摊薄，微调才背得住），Python 版是按换行拼成连续流。
"""prepare_sanguo.py - 三国演义字符级语料 + 问答对预处理

① 定位
   把《三国演义》全文与一份三国问答对，压成 C 侧能直接吃的 uint8 id 流：
   data/sanguo/{train.bin,val.bin,qa.bin,meta.bin,meta.txt,qa.txt}

② 锚点
   c/dataloader.c:dataloader_init —— 只认 uint8 id 流（vocab <= 256）
   c/sanguo.c:vocab_load        —— 读 meta.bin 的二进制词表

③ 动机
   ★ 词表必须 <= 256：数据是 uint8，一个字节一个 id，这是最小改动能跑通的上限。
     全文 4742 个不同字，取高频 255 个，覆盖绝大多数正文；生僻字统一 <unk>。
   ★ 问答对的字要**加权**进词表统计：只按正文频率取前 255，会把「瑜」「懿」这类
     人名用字挤掉，模型就永远答不出「周瑜」。这里把问答语料重复计入统计。
   ★ 词表写成二进制（长度前缀 + UTF-8 字节），C 侧不用解析 JSON/CSV；
     meta.txt 只是给人看的同一份内容。

④ demo
   python3 python/prepare_sanguo.py
   → 正文 unk 率约 2%，问答语料 unk 率 0%，train.bin 约 540KB
"""

import os
import struct
import sys
from array import array

RAW = os.path.join(os.path.dirname(__file__), "..", "data", "sanguo", "raw.txt")
# 原文来源（公版）：https://raw.githubusercontent.com/tennessine/corpus/master/三国演义.txt
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "sanguo")

# ── 三国问答对（问, 答）。答案尽量短：小模型只会「背」，短答案才能答稳 ──
QA_PAIRS = [
    ("关羽的义兄是谁", "刘备"),
    ("刘备的义弟是谁", "关羽张飞"),
    ("谁三顾茅庐请诸葛亮", "刘备"),
    ("诸葛亮字什么", "孔明"),
    ("关羽字什么", "云长"),
    ("张飞字什么", "翼德"),
    ("曹操字什么", "孟德"),
    ("刘备字什么", "玄德"),
    ("赵云字什么", "子龙"),
    ("孙权字什么", "仲谋"),
    ("谁挟天子以令诸侯", "曹操"),
    ("谁在赤壁之战中大败", "曹操"),
    ("赤壁之战东吴的主帅是谁", "周瑜"),
    ("谁草船借箭", "诸葛亮"),
    ("谁借东风", "诸葛亮"),
    ("谁单刀赴会", "关羽"),
    ("谁过五关斩六将", "关羽"),
    ("谁温酒斩华雄", "关羽"),
    ("谁三英战吕布", "刘备关羽张飞"),
    ("吕布的义父是谁", "董卓"),
    ("谁刺杀董卓", "曹操"),
    ("谁使用方天画戟", "吕布"),
    ("谁使用青龙偃月刀", "关羽"),
    ("谁使用丈八蛇矛", "张飞"),
    ("谁在长坂坡七进七出", "赵云"),
    ("谁大闹长坂桥", "张飞"),
    ("谁在长坂坡救阿斗", "赵云"),
    ("谁白帝城托孤", "刘备"),
    ("谁六出祁山", "诸葛亮"),
    ("谁七擒孟获", "诸葛亮"),
    ("谁病死五丈原", "诸葛亮"),
    ("谁挥泪斩马谡", "诸葛亮"),
    ("谁失街亭", "马谡"),
    ("谁空城计退司马懿", "诸葛亮"),
    ("谁割发代首", "曹操"),
    ("谁望梅止渴", "曹操"),
    ("谁煮酒论英雄", "曹操刘备"),
    ("谁火烧连营", "陆逊"),
    ("谁在夷陵大败刘备", "陆逊"),
    ("谁在定军山斩夏侯渊", "黄忠"),
    ("谁水淹七军", "关羽"),
    ("谁败走麦城", "关羽"),
    ("谁刮骨疗毒", "关羽"),
    ("谁大意失荆州", "关羽"),
    ("谁裸衣斗马超", "许褚"),
    ("谁割须弃袍", "曹操"),
    ("谁在潼关追杀曹操", "马超"),
    ("谁献连环计", "庞统"),
    ("谁在落凤坡中箭身亡", "庞统"),
    ("卧龙是谁", "诸葛亮"),
    ("凤雏是谁", "庞统"),
    ("谁火烧博望坡", "诸葛亮"),
    ("谁被诸葛亮气死", "周瑜"),
    ("周瑜临死前说了什么", "既生瑜何生亮"),
    ("谁在甘露寺招亲", "刘备"),
    ("谁赔了夫人又折兵", "周瑜"),
    ("谁在逍遥津大败孙权", "张辽"),
    ("谁建立蜀汉", "刘备"),
    ("谁建立魏国", "曹丕"),
    ("谁建立东吴", "孙权"),
    ("三国最后谁统一天下", "司马炎"),
    ("谁偷渡阴平灭蜀", "邓艾"),
    ("谁乐不思蜀", "刘禅"),
    ("谁在五丈原与诸葛亮对峙", "司马懿"),
    ("司马昭之心下一句是什么", "路人皆知"),
    ("谁杀吕伯奢一家", "曹操"),
    ("谁在白门楼被缢死", "吕布"),
    ("谁劝曹操杀吕布", "刘备"),
    ("谁在官渡以少胜多", "曹操"),
    ("谁火烧乌巢", "曹操"),
    ("谁在官渡战败", "袁绍"),
    ("谁在宛城为保护曹操战死", "典韦"),
    ("谁的绰号是虎痴", "许褚"),
    ("谁被称为古之恶来", "典韦"),
    ("谁被称为常胜将军", "赵云"),
    ("出师表是谁写的", "诸葛亮"),
    ("谁斩魏延", "马岱"),
    ("谁被称为锦马超", "马超"),
    ("谁被称为小霸王", "孙策"),
    ("谁统一江东", "孙策"),
    ("谁盗书中计", "蒋干"),
    ("谁在华容道放走曹操", "关羽"),
    ("谁土山约三事", "关羽"),
    ("谁千里走单骑", "关羽"),
    ("谁斩颜良诛文丑", "关羽"),
    ("谁被封为汉寿亭侯", "关羽"),
    ("谁为关羽报仇伐吴", "刘备"),
    ("谁在白帝城托孤给诸葛亮", "刘备"),
    ("谁辅佐刘禅", "诸葛亮"),
    ("谁发明木牛流马", "诸葛亮"),
    ("谁平定南蛮", "诸葛亮"),
    ("谁死后用木像退司马懿", "诸葛亮"),
    ("谁老当益壮", "黄忠"),
    ("谁和关羽大战长沙", "黄忠"),
    ("谁辅佐刘备取西川", "法正"),
    ("谁献西川地图", "张松"),
    ("谁在隆中对策", "诸葛亮"),
    ("谁向曹操献诈降书", "黄盖"),
    ("谁用苦肉计", "黄盖"),
    ("谁在赤壁之战中放火", "黄盖"),
    ("谁横槊赋诗", "曹操"),
    ("谁建铜雀台", "曹操"),
    ("谁劝曹操用铁索连船", "庞统"),
    ("谁三让徐州", "刘备"),
    ("谁在徐州收留刘备", "陶谦"),
    ("谁三气周瑜", "诸葛亮"),
    ("谁在麦城被擒", "关羽"),
    ("谁杀关羽", "孙权"),
    ("谁在夷陵被陆逊火烧连营", "刘备"),
    ("谁在博望坡大败夏侯惇", "诸葛亮"),
    ("谁在长坂坡单骑救主", "赵云"),
    ("谁在汉水偃旗息鼓", "赵云"),
    ("谁在定军山一战成名", "黄忠"),
    ("谁在祁山与诸葛亮斗智", "司马懿"),
    ("谁坚守不出耗死诸葛亮", "司马懿"),
    ("谁的儿子建立晋朝", "司马昭"),
    ("谁在白马坡斩颜良", "关羽"),
    ("谁在延津诛文丑", "关羽"),
    ("谁在古城与张飞相会", "关羽"),
    ("谁在葭萌关大战马超", "张飞"),
    ("谁在葭萌关归顺刘备", "马超"),
    ("谁在濮阳救曹操", "典韦"),
    ("谁在渭水救曹操", "许褚"),
    ("谁连环计锁战船", "庞统"),
    ("谁在铜雀台锁二乔", "曹操"),
    ("谁在赤壁战前横槊赋诗", "曹操"),
    ("谁短歌行", "曹操"),
    ("谁观沧海", "曹操"),
    ("谁评价卧龙凤雏得一可安天下", "司马徽"),
    ("谁在五丈原禳星", "诸葛亮"),
    ("谁死后魏延造反", "魏延"),
    ("谁的锦囊妙计斩魏延", "诸葛亮"),
    ("谁在凤鸣山病逝", "赵云"),
    ("谁在街亭战败", "马谡"),
    ("谁上表出师北伐", "诸葛亮"),
    # ── 近义问法：同一事实多给几种说法，模型才不会把「草船借箭」串到「中箭身亡」上 ──
    ("谁借箭", "诸葛亮"),
    ("草船借箭的人是谁", "诸葛亮"),
    ("谁用草船借箭", "诸葛亮"),
    ("谁请诸葛亮出山", "刘备"),
    ("谁三顾茅庐", "刘备"),
    ("谁借东风", "诸葛亮"),
    ("谁献连环计给曹操", "庞统"),
    ("谁在落凤坡死", "庞统"),
    ("谁大意失荆州", "关羽"),
    ("谁败走麦城", "关羽"),
    ("谁过五关斩六将", "关羽"),
    ("谁温酒斩华雄", "关羽"),
]


def normalize(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # 去掉行内空白（古文排版里的全角/半角空格、制表符）
    lines = []
    for line in text.split("\n"):
        line = line.replace("　", "").replace("\t", "").strip()
        lines.append(line)
    return "\n".join(lines)


def main():
    if not os.path.exists(RAW):
        sys.exit(f"缺少原文 {RAW}；先 curl 下载三国演义全文")

    raw = normalize(open(RAW, encoding="utf-8", errors="ignore").read())
    qa_text = "\n".join(f"问：{q}答：{a}。" for q, a in QA_PAIRS)

    # ── 词表：正文 + 问答对（问答重复计入，保证人名用字不被挤掉）──
    counts = {}
    for ch in raw:
        counts[ch] = counts.get(ch, 0) + 1
    for ch in qa_text:
        counts[ch] = counts.get(ch, 0) + 20

    # 词表 1024：前 1023 个真实字符 + <unk>。数据流是 uint16，上限远大于 256。
    # ★ 问答对用字**强制入表**：只按正文频次取，会把「乔」「偃」这类只在问答里
    #   出现的字挤掉，模型就永远答不出正确答案（unk 出现在答案里 = 必然答错）。
    VOCAB = 1024
    qa_chars = [ch for ch in dict.fromkeys(qa_text) if ch != "\n"]
    qa_set = set(qa_chars)
    rest = [ch for ch, _ in sorted(counts.items(), key=lambda kv: -kv[1])
            if ch not in qa_set]
    itos = (qa_chars + rest)[:VOCAB - 1] + ["<unk>"]
    unk_id = VOCAB - 1
    stoi = {ch: i for i, ch in enumerate(itos) if i < unk_id}

    def encode(text):
        ids = []
        unk = 0
        for ch in text:
            if ch in stoi:
                ids.append(stoi[ch])
            else:
                ids.append(unk_id)
                unk += 1
        return array("H", ids).tobytes(), unk

    body_ids, body_unk = encode(raw)
    qa_ids, qa_unk = encode(qa_text)

    # QA 重复 30 遍：微调时让模型把问答对当语料反复见，才能背住
    used_chars = sorted(set(qa_text))
    missing = [c for c in used_chars if c not in stoi]
    if missing:
        sys.exit(f"问答对里有 {len(missing)} 个字不在词表：{''.join(missing[:20])}")

    os.makedirs(OUT_DIR, exist_ok=True)
    split = int(len(body_ids) * 0.9)
    open(os.path.join(OUT_DIR, "train.bin"), "wb").write(body_ids[:split])
    open(os.path.join(OUT_DIR, "val.bin"), "wb").write(body_ids[split:])
    open(os.path.join(OUT_DIR, "qa.bin"), "wb").write(qa_ids * 30)

    # meta.bin：int32 词表大小 + 每个 token（uint8 字节长度 + UTF-8 字节）
    with open(os.path.join(OUT_DIR, "meta.bin"), "wb") as f:
        f.write(struct.pack("<i", len(itos)))
        for tok in itos:
            b = tok.encode("utf-8")
            f.write(struct.pack("<B", len(b)) + b)

    with open(os.path.join(OUT_DIR, "meta.txt"), "w", encoding="utf-8") as f:
        f.write("".join(itos))
    with open(os.path.join(OUT_DIR, "qa.txt"), "w", encoding="utf-8") as f:
        f.write(qa_text + "\n")

    print(f"正文 {len(raw)} 字，不同字 {len(counts)}")
    print(f"词表 {len(itos)} 个（含 <unk>），正文 unk {body_unk} ({100*body_unk/max(len(raw),1):.2f}%)")
    print(f"问答对 {len(QA_PAIRS)} 条，unk {qa_unk}")
    print(f"train.bin {split} 字节 / val.bin {len(body_ids)-split} 字节 / qa.bin {len(qa_ids)*30} 字节")
    print("词表前 40 字：" + "".join(itos[:40]))


if __name__ == "__main__":
    main()
