import argparse
import csv
import json
import os
import math
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from typing import List, Optional, Tuple, Dict

VERTICALS = ['Goods', 'Transport', 'Realty', 'Services']

import joblib
import numpy as np
from scipy.sparse import hstack, csr_matrix
from catboost import CatBoostClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(it, **kw):
        return it

NUM_RE = re.compile(
    r'(?<!\d)(?<!\d[.,])'
    r'('
    r'\d+(?:[ \u00a0]\d{3})+(?:[.,]\d{1,2})?'
    r'|'
    r'\d+(?:\.\s*\d{3})+(?:[.,]\d{1,2})?'
    r'|'
    r'\d+(?:,\d{3})+(?:\.\d{1,2})?'
    r"|"
    r"\d+(?:['’]\d+)+"
    r'|'
    r'\d+(?:[.,]\d{1,2})?'
    r')'
    r'(?!\d)'
)

SUFFIX_PATTERNS: List[Tuple[re.Pattern, int, str]] = [

    (re.compile(r'[\s]*миллиард[а-я]*(?:\s*руб[а-я]*)?', re.I), 1_000_000_000, 'mlrd'),
    (re.compile(r'[\s]*млрд\.?\s*руб[а-я]*\.?', re.I), 1_000_000_000, 'mlrd'),
    (re.compile(r'[\s]*млрд\.?\s*р\.?(?![\wа-яё])', re.I), 1_000_000_000, 'mlrd'),
    (re.compile(r'[\s]*млрд\.?(?![\wа-яё])', re.I), 1_000_000_000, 'mlrd'),

    (re.compile(r'[\s]*миллион[а-я]*(?:\s*руб[а-я]*)?', re.I), 1_000_000, 'mln'),
    (re.compile(r'[\s]*милион[а-я]*(?:\s*руб[а-я]*)?', re.I), 1_000_000, 'mln'),
    (re.compile(r'[\s]*мильон[а-я]*(?:\s*руб[а-я]*)?', re.I), 1_000_000, 'mln'),
    (re.compile(r'[\s]*лимон[а-я]*(?:\s*руб[а-я]*)?', re.I), 1_000_000, 'mln'),
    (re.compile(r'[\s]*лям[а-я]*(?:\s*руб[а-я]*)?', re.I), 1_000_000, 'mln'),
    (re.compile(r'[\s]*млн\.?\s*руб[а-я]*\.?', re.I), 1_000_000, 'mln'),
    (re.compile(r'[\s]*млн\.?\s*р\.?(?![\wа-яё])', re.I), 1_000_000, 'mln'),
    (re.compile(r'[\s]*млн\.?(?![\wа-яё])', re.I), 1_000_000, 'mln'),
    (re.compile(r'[\s]*мл\.?\s*руб[а-я]*\.?', re.I), 1_000_000, 'mln'),
    (re.compile(r'[\s]*мл\.?(?![\wа-яё])', re.I), 1_000_000, 'mln'),
    (re.compile(r'[\s]*мил\.?\s*руб[а-я]*\.?', re.I), 1_000_000, 'mln'),
    (re.compile(r'[\s]*мил\.?(?![\wа-яё])', re.I), 1_000_000, 'mln'),
    (re.compile(r'[\s]*мр\.?(?![\wа-яё])', re.I), 1_000_000, 'mln'),

    (re.compile(r'[\s]*тысяч[а-я]*(?:\s*руб[а-я]*)?', re.I), 1_000, 'tys'),
    (re.compile(r'[\s]*тыщ[а-я]*(?:\s*руб[а-я]*)?', re.I), 1_000, 'tys'),
    (re.compile(r'[\s]*тысч[а-я]*(?:\s*руб[а-я]*)?', re.I), 1_000, 'tys'),
    (re.compile(r'[\s]*тис[а-я]*(?:\s*руб[а-я]*)?', re.I), 1_000, 'tys'),
    (re.compile(r'[\s]*тиш[а-я]*(?:\s*руб[а-я]*)?', re.I), 1_000, 'tys'),
    (re.compile(r'[\s]*тыш[а-я]*(?:\s*руб[а-я]*)?', re.I), 1_000, 'tys'),
    (re.compile(r'[\s]*тыр\.?\s*руб[а-я]*\.?', re.I), 1_000, 'tys'),
    (re.compile(r'[\s]*тыр\.?(?![\wа-яё])', re.I), 1_000, 'tys'),
    (re.compile(r'[\s]*тыс\.?\s*руб[а-я]*\.?', re.I), 1_000, 'tys'),
    (re.compile(r'[\s]*тыс\.?\s*р\.?(?![\wа-яё])', re.I), 1_000, 'tys'),
    (re.compile(r'[\s]*тыс\.?(?![\wа-яё])', re.I), 1_000, 'tys'),
    (re.compile(r'[\s]*т\s+руб[а-я]*\.?', re.I), 1_000, 'tys'),
    (re.compile(r'[\s]*т\.\s*руб[а-я]*\.?', re.I), 1_000, 'tys'),
    (re.compile(r'[\s]*т\.?\s*р\.?(?![\wа-яё])', re.I), 1_000, 'tys'),
    (re.compile(r'[\s]*тр\.?(?![\wа-яё])', re.I), 1_000, 'tys'),
    (re.compile(r'[\s]*т(?![а-яё\w])', re.I), 1_000, 'tys'),
    (re.compile(r'[\s]*ть(?![\wа-яё])', re.I), 1_000, 'tys'),

    (re.compile(r'[\s]*кк(?![\wа-яё])', re.I), 1_000_000, 'kk'),
    (re.compile(r'[\s]*к(?![а-яё\w])', re.I), 1_000, 'k'),

    (re.compile(r'[\s]*руб\.', re.I), 1, 'rub'),
    (re.compile(r'[\s]*руб[а-я]*', re.I), 1, 'rub'),
    (re.compile(r'[\s]*рэ\b', re.I), 1, 'rub'),
    (re.compile(r'[\s]*р\.?(?![а-яё\w])', re.I), 1, 'rub'),
    (re.compile(r'[\s]*₽', re.I), 1, 'rub_sym'),
    (re.compile(r'[\s]*\$', re.I), 1, 'rub_sym'),
    (re.compile(r'[\s]*€', re.I), 1, 'rub_sym'),
    (re.compile(r'[\s]*дирхам[а-я]*', re.I), 1, 'rub'),
    (re.compile(r'[\s]*доллар[а-я]*', re.I), 1, 'rub'),
    (re.compile(r'[\s]*лур', re.I), 1, 'rub'),
    (re.compile(r'[\s]*нал\b', re.I), 1, 'nal'),
    (re.compile(r'[\s]*м(?=[\s\.\$]|$)', re.I), 1_000_000, 'm'),
]
RANGE_RE = re.compile(
    r'(?<![\d.,])'
    r'(\d+(?:[.,]\d+)?)\s*[-–—]\s*(\d+(?:[.,]\d+)?)'
    r'(?!\d)'
)

MESSY_NUM_RE = re.compile(
    r'(?<!\d)\d+(?:[ \t\u00a0.,:;\'’]+\d+){0,4}(?!\d)'
)
SUM_RE = re.compile(
    r'(?<!\d)(\d+(?:[ \t\u00a0.,:;\'’]+\d+){0,4})\s*\+\s*'
    r'(\d+(?:[ \t\u00a0.,:;\'’]+\d+){0,4})(?!\d)'
)
SLASH_RE = re.compile(r'(?<!\d)\d+(?:[.,]\d+)?\s*/\s*\d+(?:[.,]\d+)?(?!\d)')
PREFIX_CURRENCY_RE = re.compile(
    r'(?<![\w])руб(?:ль|ля|лей)?\s+(\d+(?:[.,]\d+)?)(?!\d)', re.I)

EXTRA_SUFFIX_PATTERNS: List[Tuple[re.Pattern, int, str]] = [

    (re.compile(r'[\s]*м\.?\s*л\.?\s*н\.?\s*р\.?(?![\wа-яё])', re.I), 1_000_000, 'mln'),
    (re.compile(r'[\s]*м\.?\s*л\.?\s*н\.?\s*руб[а-я]*\.?', re.I), 1_000_000, 'mln'),
    (re.compile(r'[\s]*м\.?\s*л\.?\s*н\.?(?![\wа-яё])', re.I), 1_000_000, 'mln'),
    (re.compile(r'[\s]*млн\.?\s*р\.?(?![\wа-яё])', re.I), 1_000_000, 'mln'),
    (re.compile(r'[\s]*м\.?\s*тр\.?(?![\wа-яё])', re.I), 1_000_000, 'mln'),
    (re.compile(r'[\s]*мл\.?\s*р\.?(?![\wа-яё])', re.I), 1_000_000, 'mln'),
    (re.compile(r'[\s]*м\.?\s*л\.?(?![\wа-яё])', re.I), 1_000_000, 'mln'),
    (re.compile(r'[\s]*м\.?\s*р\.?(?![\wа-яё])', re.I), 1_000_000, 'mln'),
    (re.compile(r'[\s]*миль(?![\wа-яё])', re.I), 1_000_000, 'mln'),
    (re.compile(r'[\s]*миль[а-я]*(?:руб[а-я]*)?', re.I), 1_000_000, 'mln'),

    (re.compile(r'[\s]*тыч[а-я]*(?:руб[а-я]*)?', re.I), 1_000, 'tys'),
    (re.compile(r'[\s]*тым[а-я]*(?:руб[а-я]*)?', re.I), 1_000, 'tys'),
    (re.compile(r'[\s]*тсч[а-я]*(?:руб[а-я]*)?', re.I), 1_000, 'tys'),
    (re.compile(r'[\s]*тч[а-я]*(?:руб[а-я]*)?', re.I), 1_000, 'tys'),
    (re.compile(r'[\s]*тш[а-я]*(?:руб[а-я]*)?', re.I), 1_000, 'tys'),
    (re.compile(r'[\s]*ты(?![а-яё\w])', re.I), 1_000, 'tys'),
    (re.compile(r'[\s]*ҳазор[а-я]*', re.I), 1_000, 'tys'),
    (re.compile(r'[\s]*рт\.?(?![\wа-яё])', re.I), 1_000, 'tys'),
    (re.compile(r'[\s]*ток(?![\wа-яё])', re.I), 1_000, 'tys'),
    (re.compile(r'[\s]*т\.?\s*₽', re.I), 1_000, 'tys'),
    (re.compile(r'[\s]*т\.?\s*руб[а-я]*', re.I), 1_000, 'tys'),
    (re.compile(r'[\s]*т\.?\s*р\.?\s*руб[а-я]*', re.I), 1_000, 'tys'),

    (re.compile(r'[\s]*[kK]\.?\s*₽', re.I), 1_000, 'k'),
    (re.compile(r'[\s]*[kK](?![a-zA-Zа-яё\w])', re.I), 1_000, 'k'),

    (re.compile(r'[\s]*[ОоOo]{2,3}(?:\s*руб[а-я]*)?', re.I), 1_000, 'tys'),
    (re.compile(r'[\s]*[ОоOo](?![\wа-яё])', re.I), 1, 'word'),
    (re.compile(r'[\s]*@', re.I), 1, 'word'),
    (re.compile(r'[\s]*сот[а-я]*', re.I), 100, 'word'),
    (re.compile(r'[\s]*л(?![\wа-яё])', re.I), 1_000_000, 'mln'),
    (re.compile(r'[\s]*креди[а-я]*', re.I), 1, 'word'),
]

POSTFIX_RE = re.compile(
    r'(?:[\s.,:;\-]*'
    r'(?:'
    r'в\s+месяц|в\s+сутки|в\s+год|'
    r'/\s*(?:месяц|мес\.?|час[а-я]*|сутки|кв\.?\s*м\.?|кв\.?\s*метр[а-я]*|м2|куб[а-я]*\.?|м\.?\s*п\.?|кг|штук[а-я]*|шт\.?(?![а-яё]))|'
    r'за\s+(?:\d+\s*)?(?:квадрат[а-я]*(?:\s*метр[а-я]*)?|кв\.?\s*м\.?|человек[а-я]*|куб[а-я]*|метр[а-я]*|штук[а-я]*|шт\.?(?![а-яё])|месяц|камень|камн[а-я]*)|'
    r'с\s+НДС|без\s+НДС|'
    r'ежемесячный|помесячно|'
    r'(?:[+с]\s*)?(?:ку|к\.?у\.?|коммуналк[а-я]*|сч[её]тчик[а-я]*)|'
    r'\+-?|'
    r'₽|\$|€|'
    r'штук[а-я]*|шт\.?(?![а-яё])|десятк[а-я]*|камень|камн[а-я]*|'
    r'максимум|минимум|потолок|'
    r'рубль\s+в\s+рубль|в\s+рубль|'
    r'\.?\s*руб[а-я]*|'
    r'кг'
    r')'
    r')',
    re.I
)

PREFIX_UNIT_RE = re.compile(
    r'\b('
    r'миллион[а-я]*|милион[а-я]*|мильон[а-я]*|лимон[а-я]*|лям[а-я]*|мил|млн|мл|мр|'
    r'миллиард[а-я]*|млрд|'
    r'тысяч[а-я]*|тыщ[а-я]*|тыс|тиш|тыш|тыр|тр|кк'
    r')\b(?:\s+(?:за|от|по|и))?\s+'
    r'(\d+(?:[.,]\d+)?)',
    re.I
)

WORD_NUM_UNITS = {
    'ноль': 0, 'один': 1, 'одна': 1, 'одно': 1, 'два': 2, 'две': 2,
    'три': 3, 'четыре': 4, 'пять': 5, 'шесть': 6, 'семь': 7, 'восемь': 8,
    'девять': 9, 'десять': 10, 'одиннадцать': 11, 'двенадцать': 12,
    'тринадцать': 13, 'четырнадцать': 14, 'пятнадцать': 15,
    'шестнадцать': 16, 'семнадцать': 17, 'восемнадцать': 18,
    'девятнадцать': 19, 'двадцать': 20, 'тридцать': 30, 'сорок': 40,
    'пятьдесят': 50, 'шестьдесят': 60, 'семьдесят': 70, 'восемьдесят': 80,
    'девяносто': 90, 'сто': 100, 'двести': 200, 'триста': 300,
    'четыреста': 400, 'пятьсот': 500, 'шестьсот': 600, 'семьсот': 700,
    'восемьсот': 800, 'девятьсот': 900,
    'полтора': 1.5, 'полторы': 1.5,
    'сотку': 100, 'сотка': 100, 'соток': 100,
    'полтинник': 50, 'полтос': 50,
    'единичку': 1, 'двойку': 2, 'трешку': 3, 'трёшку': 3, 'четверку': 4,
    'пятерку': 5, 'пятёрку': 5, 'десятку': 10, 'двадцатку': 20, 'тридцатку': 30,
    'одну': 1, 'пару': 2, 'парочку': 2, 'двестиписят': 250, 'пятьсят': 50,
    'ста': 100, 'двухсот': 200, 'трехсот': 300, 'трёхсот': 300,
    'четырехсот': 400, 'четырёхсот': 400, 'пятисот': 500, 'шестисот': 600,
    'семисот': 700, 'восьмисот': 800, 'девятисот': 900,
    'одного': 1, 'одной': 1, 'двух': 2, 'трех': 3, 'трёх': 3,
    'четырех': 4, 'четырёх': 4, 'пяти': 5, 'шести': 6, 'семи': 7,
    'восьми': 8, 'девяти': 9, 'десяти': 10, 'двадцати': 20,
    'тридцати': 30, 'сорока': 40, 'пятидесяти': 50, 'шестидесяти': 60,
    'семидесяти': 70, 'восьмидесяти': 80, 'девяноста': 90,
}
WORD_NUM_MULT = {
    'тысяча': 1000, 'тысячу': 1000, 'тысячи': 1000, 'тысяч': 1000,
    'тыщ': 1000, 'тысч': 1000, 'тыщу': 1000, 'тыс': 1000, 'ты': 1000,
    'лямон': 1_000_000, 'лямона': 1_000_000, 'лямонов': 1_000_000,
    'миллион': 1_000_000, 'миллиона': 1_000_000, 'миллионов': 1_000_000,
    'милион': 1_000_000, 'милионов': 1_000_000, 'мильон': 1_000_000,
    'миллиард': 1_000_000_000, 'миллиарда': 1_000_000_000, 'миллиардов': 1_000_000_000,
    'лимон': 1_000_000, 'лимонов': 1_000_000, 'лимона': 1_000_000,
    'лям': 1_000_000, 'ляма': 1_000_000,
    'полмиллиона': 500_000, 'полмиллион': 500_000,
    'млн': 1_000_000, 'млрд': 1_000_000_000,
    'тр': 1000, 'тыр': 1000,
}
WORD_NUM_TOKEN_RE = re.compile(
    r'\b(миллиард[а-я]*|миллион[а-я]*|милион[а-я]*|мильон[а-я]*|'
    r'лимон[а-я]*|лям[а-я]*|полмиллиона|полмиллион|'
    r'тысяч[а-я]*|тыщ[а-я]*|тысч[а-я]*|тыс\b|ты\b|'
    r'ноль|один|одна|одно|два|две|три|четыре|пять|шесть|семь|восемь|девять|'
    r'десять|одиннадцать|двенадцать|тринадцать|четырнадцать|пятнадцать|'
    r'шестнадцать|семнадцать|восемнадцать|девятнадцать|двадцать|тридцать|'
    r'сорок|пятьдесят|шестьдесят|семьдесят|восемьдесят|девяносто|'
    r'сто|двести|триста|четыреста|пятьсот|шестьсот|семьсот|восемьсот|девятьсот|'
    r'полтора|полторы|сотку|сотка|соток|полтинник|полтос|одну|пару|парочку|двестиписят|пятьсят|лямон[а-я]*|'
    r'единичку|двойку|трешку|трёшку|четверку|пятерку|пятёрку|'
    r'десятку|двадцатку|тридцатку|'
    r'ста|двухсот|трехсот|трёхсот|четырехсот|четырёхсот|пятисот|'
    r'шестисот|семисот|восьмисот|девятисот|одного|одной|двух|трех|трёх|'
    r'четырех|четырёх|пяти|шести|семи|восьми|девяти|десяти|двадцати|'
    r'тридцати|сорока|пятидесяти|шестидесяти|семидесяти|восьмидесяти|девяноста)\b',
    re.I
)

PLACEHOLDER_RE = re.compile(r'<[A-Z_]+(?:[-#]\d+)?>')
NON_PRICE_UNITS = re.compile(
    r'\s*(?:год[а-я]*|лет|месяц[а-я]*|дн[а-я]+|день|сут[а-я]*|час[а-я]*|минут[а-я]*|'
    r'кг|грамм[а-я]*|см|мм|метр[а-я]*|сотк[а-я]*|соток|человек[а-я]*|чел(?![а-яё])|'
    r'шт(?![а-яё])|штук[а-я]*|палет[а-я]*|квадрат[а-я]*|процент[а-я]*|%|литр[а-я]*)(?![а-яё])',
    re.I
)
NON_PRICE_BEFORE = re.compile(
    r'(?:квадрат[а-я]*|площадь|метр[а-я]*|сот[а-я]*|кг|грамм[а-я]*|см|мм|'
    r'литр[а-я]*|человек[а-я]*|шт|штук[а-я]*|тел\.?|телефон|№|дом|кв\.?|'
    r'подъезд|этаж)\s*$', re.I
)
TIME_RE = re.compile(r'\d{1,2}:\d{2}')
DATE_RE = re.compile(r'\d{1,2}[./]\d{1,2}[./]\d{2,4}')
DIM_RE = re.compile(r'[*xхXХ]\s*\d')

def parse_number(s: str) -> float:
    raw = s.replace('\u00a0', ' ').replace('\u202f', ' ').strip().strip(' .,:;')
    if not raw:
        return 0.0

    raw = raw.replace('’', "'")
    groups = re.split(r'[ \t.,:;\'’]+', raw)
    groups = [g for g in groups if g.isdigit()]
    if not groups:
        return 0.0
    if len(groups) == 1:
        return float(groups[0])
    m_last = re.search(r'([ \t.,:;\'’]+)(\d+)$', raw)
    sep = m_last.group(1) if m_last else ''
    lastg = m_last.group(2) if m_last else ''
    is_decimal_sep = ('.' in sep or ',' in sep or "'" in sep)

    if is_decimal_sep and (' ' not in sep and '\t' not in sep) and len(lastg) <= 2 and ':' not in sep:
        pre = ''.join(groups[:-1])
        try:
            return float(pre + '.' + lastg)
        except ValueError:
            return 0.0
    joined = ''.join(groups)
    try:
        return float(joined)
    except ValueError:
        return 0.0

def parse_word_number(tokens: List[str]) -> Optional[float]:
    total, current = 0.0, 0.0
    after_mult: Optional[int] = None
    for tok in tokens:
        t = tok.lower().strip('.,')
        if t in WORD_NUM_UNITS:
            current += WORD_NUM_UNITS[t]
        elif t in WORD_NUM_MULT:
            mult = WORD_NUM_MULT[t]
            if current == 0:
                current = 1
            total += current * mult
            current = 0
            after_mult = 1000 if mult >= 1_000_000 else 1
        else:
            return None
    if current > 0:
        total += current * (after_mult if after_mult is not None else 1)
    return total if total > 0 else None

def find_suffix(text: str, pos: int):

    for patterns in (EXTRA_SUFFIX_PATTERNS, SUFFIX_PATTERNS):
        for pat, mult, kind in patterns:
            m = pat.match(text, pos)
            if m:
                return m.group(0), mult, m.end(), kind

    j = pos
    while j < len(text) and text[j] in ' \t\u00a0.,:;/-':
        j += 1
    if j > pos and j < len(text) and text[j].isalpha():
        for patterns in (EXTRA_SUFFIX_PATTERNS, SUFFIX_PATTERNS):
            for pat, mult, kind in patterns:
                m = pat.match(text, j)
                if m:
                    return text[pos:m.end()], mult, m.end(), kind
    return None

def mask_placeholders(text: str) -> str:

    text = re.sub(r'\\u[0-9a-fA-F]{4}', lambda m: ' ' * len(m.group(0)), text)
    return PLACEHOLDER_RE.sub(lambda m: ' ' * len(m.group(0)), text)

def is_non_price_context(text: str, start: int, end: int, value: float) -> bool:
    before = text[max(0, start - 40):start]
    after = text[end:end + 40]
    if NON_PRICE_UNITS.match(after):
        return True
    if NON_PRICE_BEFORE.search(before):
        return True
    if TIME_RE.search(text[max(0, start - 4):end + 4]):
        return True
    if DATE_RE.search(text[max(0, start - 4):end + 4]):
        return True
    if DIM_RE.match(after) or DIM_RE.search(text[max(0, start - 3):start + 1]):
        return True
    if 1900 <= value <= 2030:
        if re.match(r'^\s*(?:год[а-я]*|г\.|г\b)', after, re.I):
            return True
        if re.search(r'(?:в|с|по)\s*$', before, re.I):
            return True
    return False

@dataclass
class Candidate:
    chat_id: str
    vertical: str
    text: str
    value: float
    msg_idx: int
    start: int
    end: int
    full_msg: str
    context_before: str
    context_after: str
    suffix_kind: str
    has_suffix: bool
    source: str
    is_valid_heuristic: bool
    prev_text: str = ''
    next_text: str = ''
    prev_is_seller: int = 0
    next_is_seller: int = 0
    channel: str = 'canonical'

def _emit(out: List[Candidate], seen: set, raw: str, text: str, chat_id: str,
          vertical: str, i: int, start: int, end: int, value: float,
          suffix_kind: str, has_suffix: bool, source: str,
          is_valid_override: Optional[bool] = None):
    if value <= 0:
        return

    def add_span(s: int, e: int, sk: str, channel: str = 'canonical'):
        if e <= s:
            return
        key = (s, e)
        if key in seen:
            return
        seen.add(key)
        valid = is_valid_override if is_valid_override is not None else \
            not is_non_price_context(text, s, e, value)
        out.append(Candidate(
            chat_id=chat_id, vertical=vertical,
            text=raw[s:e], value=value,
            msg_idx=i, start=s, end=e, full_msg=raw,
            context_before=raw[max(0, s - 80):s],
            context_after=raw[e:e + 80],
            suffix_kind=sk, has_suffix=has_suffix, source=source,
            is_valid_heuristic=valid, channel=channel,
        ))

    add_span(start, end, suffix_kind, 'canonical')
    seg = raw[start:end]
    if seg.endswith('.') and len(seg) > 1:
        add_span(start, end - 1, suffix_kind + '_nodot', 'variant')
    elif end < len(raw) and raw[end] == '.':
        add_span(start, end + 1, suffix_kind + '_dot', 'variant')

def extract_candidates(chat_id: str, vertical: str, payload,
                       buyer_only: bool = True) -> List[Candidate]:
    msgs = json.loads(payload) if isinstance(payload, str) else payload
    out: List[Candidate] = []
    for i, msg in enumerate(msgs):
        if buyer_only and msg.get('side', True):
            continue
        raw = msg.get('text', '') or ''
        text = mask_placeholders(raw)
        seen: set = set()
        start_out = len(out)

        for m in NUM_RE.finditer(text):
            num_start, num_end = m.start(1), m.end(1)
            num_str = m.group(1)

            pre_start, prefix_mult = num_start, 1
            pre_ctx = text[max(0, num_start - 25):num_start]
            pm = re.search(
                r'\b(миллион[а-я]*|милион[а-я]*|мильон[а-я]*|лимон[а-я]*|лям[а-я]*|'
                r'мил|млн|мл|мр|миллиард[а-я]*|млрд|тысяч[а-я]*|тыщ[а-я]*|тыс|тиш|тыш|тыр|тр|кк)\b'
                r'(?:\s+(?:за|от|по|и))?\s*$', pre_ctx, re.I)
            if pm:
                abs_u = max(0, num_start - 25) + pm.start()
                prev_non_ws = text[:abs_u].rstrip()
                if re.search(r'\d[.,]?$', prev_non_ws):
                    pm = None
            if pm:
                u = pm.group(1).lower()
                if u.startswith(('миллион', 'милион', 'мильон', 'лимон', 'лям',
                                 'мил', 'млн', 'мл', 'мр')) or u == 'кк':
                    prefix_mult = 1_000_000
                elif u.startswith(('миллиард', 'млрд')):
                    prefix_mult = 1_000_000_000
                elif u.startswith(('тыся', 'тиш', 'тыш')) or u in ('тыщ', 'тыс', 'тыр', 'тр'):
                    prefix_mult = 1_000
                pre_start = max(0, num_start - 25) + pm.start()

            suffix = find_suffix(text, num_end)
            mult, suffix_kind, span_end = 1, '', num_end
            if suffix:
                _, mult, span_end, suffix_kind = suffix

            post = POSTFIX_RE.match(text, span_end)
            has_postfix = False
            if post:
                span_end = post.end()
                has_postfix = True

            full_value = parse_number(num_str) * mult * prefix_mult
            bare_value = parse_number(num_str)

            _emit(out, seen, raw, text, chat_id, vertical, i,
                  pre_start, span_end, full_value,
                  suffix_kind=f'pre_{suffix_kind}' if prefix_mult > 1 else suffix_kind,
                  has_suffix=bool(suffix) or prefix_mult > 1 or has_postfix,
                  source='num' if prefix_mult == 1 else 'prefix')

            if (span_end != num_end) or (prefix_mult > 1):
                _emit(out, seen, raw, text, chat_id, vertical, i,
                      num_start, num_end, bare_value,
                      suffix_kind='bare', has_suffix=False, source='num_bare')

            if has_postfix and suffix and span_end != num_end:
                suff_end = num_end
                if suffix:
                    _, _, suff_end, _ = suffix
                _emit(out, seen, raw, text, chat_id, vertical, i,
                      pre_start, suff_end, full_value,
                      suffix_kind=suffix_kind, has_suffix=True,
                      source='num_nopostfix')

        for m in MESSY_NUM_RE.finditer(text):
            ns, ne = m.start(), m.end()
            num_str = m.group(0)
            val = parse_number(num_str)
            if val <= 0:
                continue
            suf = find_suffix(text, ne)
            mult, sk, span_end = 1, '', ne
            if suf:
                _, mult, span_end, sk = suf
            post = POSTFIX_RE.match(text, span_end)
            has_post = False
            if post:
                span_end = post.end()
                has_post = True
            full_val = val * mult
            _emit(out, seen, raw, text, chat_id, vertical, i, ns, span_end, full_val,
                  suffix_kind=sk, has_suffix=bool(suf) or has_post, source='messy')
            if span_end != ne:
                _emit(out, seen, raw, text, chat_id, vertical, i, ns, ne, val,
                      suffix_kind='bare', has_suffix=False, source='messy_bare')
            if has_post and suf and span_end != ne:
                _, _, suff_end, _ = suf
                _emit(out, seen, raw, text, chat_id, vertical, i, ns, suff_end, full_val,
                      suffix_kind=sk, has_suffix=True, source='messy_nopostfix')

            if re.search(r'[.,:;]\s+|\s+[.,:;]', num_str):
                for gm in re.finditer(r'\d+(?:[.,]\d+)?', num_str):
                    if gm.group(0) == num_str:
                        continue
                    gs, ge = ns + gm.start(), ns + gm.end()
                    gv = parse_number(gm.group(0))
                    if gv <= 0:
                        continue
                    gsuf = find_suffix(text, ge)
                    gmult, gsk, gend = 1, '', ge
                    if gsuf:
                        _, gmult, gend, gsk = gsuf
                    gpost = POSTFIX_RE.match(text, gend)
                    if gpost:
                        gend = gpost.end()
                    _emit(out, seen, raw, text, chat_id, vertical, i, gs, gend, gv * gmult,
                          suffix_kind=gsk, has_suffix=bool(gsuf) or bool(gpost), source='subnum')

        for m in SUM_RE.finditer(text):
            v1 = parse_number(m.group(1)); v2 = parse_number(m.group(2))
            if v1 > 0 or v2 > 0:
                _emit(out, seen, raw, text, chat_id, vertical, i,
                      m.start(), m.end(), max(v1 + v2, v1, v2),
                      suffix_kind='sum', has_suffix=False, source='sum')

        for m in SLASH_RE.finditer(text):
            v = parse_number(re.split(r'/', m.group(0))[0])
            _emit(out, seen, raw, text, chat_id, vertical, i,
                  m.start(), m.end(), v if v > 0 else 1.0,
                  suffix_kind='slash', has_suffix=False, source='slash')

        for m in PREFIX_CURRENCY_RE.finditer(text):
            v = parse_number(m.group(1))
            _emit(out, seen, raw, text, chat_id, vertical, i,
                  m.start(), m.end(), v if v > 0 else 1.0,
                  suffix_kind='prefix_currency', has_suffix=True, source='prefix_currency')

        for pat, val in [
            (r'\bпол\s+цены\b', 1.0),
            (r'\bлям(?:он)?\s+чик\b', 1_000_000.0),
        ]:
            for m in re.finditer(pat, text, re.I):
                _emit(out, seen, raw, text, chat_id, vertical, i,
                      m.start(), m.end(), val, suffix_kind='special_word',
                      has_suffix=False, source='word')

        for m in NUM_RE.finditer(text):
            n1 = m.group(1)
            n1_end = m.end(1)
            suf1 = find_suffix(text, n1_end)
            if not suf1:
                continue
            _, mult1, end1, _ = suf1
            if mult1 < 1000:
                continue
            j = end1
            while j < len(text) and (text[j].isspace() or text[j] in '.,'):
                j += 1
            if j >= len(text):
                continue
            m2 = NUM_RE.match(text, j)
            if not m2 or m2.start() != j:
                continue
            n2 = m2.group(1)
            if len(re.sub(r'\D', '', n2)) > 7:
                continue
            n2_end = m2.end(1)
            suf2 = find_suffix(text, n2_end)
            if suf2:
                _, mult2, end2, sk2 = suf2
            else:
                mult2 = (mult1 // 1000) if mult1 >= 1_000_000 else 1
                end2 = n2_end
                sk2 = ''
            v1 = parse_number(n1) * mult1
            v2 = parse_number(n2) * mult2
            if v1 <= 0 or v2 <= 0:
                continue
            if v2 >= v1 and ('.' in n2 or ',' in n2):
                v2 = (parse_number(n2) / 1000.0) * mult2
            if v2 <= 0:
                continue

            _emit(out, seen, raw, text, chat_id, vertical, i,
                  m.start(1), end2, v1 + v2,
                  suffix_kind='compound_' + sk2, has_suffix=True, source='compound')

        for m in RANGE_RE.finditer(text):
            us, ue = m.start(2), m.end(2)
            suffix = find_suffix(text, m.end())
            mult, sk, end_ext = 1, '', ue
            if suffix:
                _, mult, end_ext, sk = suffix
            uval = parse_number(m.group(2)) * mult
            _emit(out, seen, raw, text, chat_id, vertical, i, us, end_ext, uval,
                  suffix_kind='range_' + sk, has_suffix=bool(suffix), source='range')
            lowv = parse_number(m.group(1)) * mult
            _emit(out, seen, raw, text, chat_id, vertical, i, m.start(), end_ext,
                  max(uval, lowv), suffix_kind='range_full_' + sk,
                  has_suffix=bool(suffix), source='range_full')

        toks = [(m.start(), m.end(), m.group(0))
                for m in WORD_NUM_TOKEN_RE.finditer(text)]
        groups: List[List[Tuple[int, int, str]]] = []
        for s, e, t in toks:
            if groups and groups[-1][-1][1] + 5 >= s:
                groups[-1].append((s, e, t))
            else:
                groups.append([(s, e, t)])
        for group in groups:
            for a in range(len(group)):
                for b in range(a, len(group)):
                    s2, e2 = group[a][0], group[b][1]
                    val = parse_word_number([t for _, _, t in group[a:b + 1]])
                    if not val:
                        continue
                    _emit(out, seen, raw, text, chat_id, vertical, i,
                          s2, e2, val, suffix_kind='word',
                          has_suffix=False, source='word')
                    suf = find_suffix(text, e2)
                    if suf:
                        _, m2, e2_ext, _ = suf
                        _emit(out, seen, raw, text, chat_id, vertical, i,
                              s2, e2_ext, val * m2, suffix_kind='word_suf',
                              has_suffix=True, source='word')

        for m in PREFIX_UNIT_RE.finditer(text):
            s, e = m.start(), m.end()
            prev_non_ws = text[:s].rstrip()
            if re.search(r'\d[.,]?$', prev_non_ws):
                continue
            u = m.group(1).lower()
            if u.startswith(('миллиард', 'млрд')):
                mult = 1_000_000_000
            elif u.startswith(('миллион', 'милион', 'мильон', 'лимон', 'лям',
                               'мил', 'млн', 'мл', 'мр', 'кк')):
                mult = 1_000_000
            elif u.startswith(('тыся', 'тиш', 'тыш')) or u in ('тыщ', 'тыс', 'тыр', 'тр'):
                mult = 1_000
            else:
                continue
            v = parse_number(m.group(2)) * mult
            _emit(out, seen, raw, text, chat_id, vertical, i, s, e, v,
                  suffix_kind='prefix_unit', has_suffix=True, source='prefix')

        existing_keys = {(c.start, c.end, c.text) for c in out[start_out:]}

        def add_variant(c: Candidate, new_text: str, source_suffix: str):
            if not new_text or new_text == c.text:
                return
            key = (c.start, c.end, new_text)
            if key in existing_keys:
                return
            existing_keys.add(key)
            out.append(Candidate(
                chat_id=c.chat_id, vertical=c.vertical, text=new_text,
                value=c.value, msg_idx=c.msg_idx, start=c.start, end=c.end,
                full_msg=c.full_msg, context_before=c.context_before,
                context_after=c.context_after, suffix_kind=c.suffix_kind,
                has_suffix=c.has_suffix, source=c.source + source_suffix,
                is_valid_heuristic=c.is_valid_heuristic, channel='variant',
            ))

        for c in list(out[start_out:]):
            if c.source in ('word', 'word_suf') and c.value > 0:
                v = c.value
                if abs(v - round(v)) < 1e-6 and v < 1e12:
                    add_variant(c, str(int(round(v))), '_digits')
            elif (c.value > 0 and abs(c.value - round(c.value)) < 1e-6
                  and c.value < 1e12 and len(c.text) <= 10
                  and re.search(r'[A-Za-zА-Яа-яЁё]', c.text)):
                numtxt = str(int(round(c.value)))
                if numtxt != c.text:
                    add_variant(c, numtxt, '_digits')

            m_ins = re.match(r'^(\d[\d.,:;\'’]*)([A-Za-zА-Яа-яЁё].*)$', c.text)
            if m_ins:
                add_variant(c, m_ins.group(1) + ' ' + m_ins.group(2), '_space')
            m_rem = re.match(r'^(\d[\d.,:;\'’]*)\s+([A-Za-zА-Яа-яЁё].*)$', c.text)
            if m_rem:
                add_variant(c, m_rem.group(1) + m_rem.group(2), '_nospace')
            m_rub = re.match(r'^(.*?\d.*?)\s+руб(?:ль|ля|лей|лях|лями|ли)$', c.text, re.I)
            if m_rub:
                add_variant(c, m_rub.group(1).rstrip() + ' руб', '_rubshort')

        prev_msg = msgs[i - 1] if i > 0 else {}
        next_msg = msgs[i + 1] if i + 1 < len(msgs) else {}
        prev_txt = str(prev_msg.get('text', '') or '') if prev_msg else ''
        next_txt = str(next_msg.get('text', '') or '') if next_msg else ''
        prev_seller = int(bool(prev_msg.get('side', False))) if prev_msg else 0
        next_seller = int(bool(next_msg.get('side', False))) if next_msg else 0
        for c in out[start_out:]:
            c.prev_text = prev_txt
            c.next_text = next_txt
            c.prev_is_seller = prev_seller
            c.next_is_seller = next_seller

    return out

def extract_seller_prices(payload) -> List[float]:
    msgs = json.loads(payload) if isinstance(payload, str) else payload
    prices: List[float] = []
    for msg in msgs:
        if not msg.get('side', True):
            continue
        text = mask_placeholders(msg.get('text', '') or '')
        for m in NUM_RE.finditer(text):
            s, e = m.start(1), m.end(1)
            suffix = find_suffix(text, e)
            mult = 1
            if suffix:
                _, mult, e, _ = suffix
            v = parse_number(m.group(1)) * mult
            if v > 0 and not is_non_price_context(text, s, e, v):
                prices.append(v)
    return prices

NUM_COLS = [
    'log_value', 'msg_idx', 'n_msgs', 'is_last_msg', 'msg_len',
    'msg_idx_ratio', 'prev_is_seller', 'next_is_seller',
    'has_suffix', 'is_valid_heuristic', 'n_cands_in_msg', 'n_cands_total',
    'is_word_candidate',
    'pre_za', 'pre_do', 'pre_max', 'pre_gotov', 'pre_budget',
    'pre_na_rukah', 'pre_vsego', 'pre_ne_bolshe',
    'post_otdadite', 'post_dogovor', 'post_zaberu', 'is_question', 'mentions_god',
    'seller_last_price', 'ratio_to_seller',
    'vert_Goods', 'vert_Transport', 'vert_Realty', 'vert_Services',

    'cand_len', 'cand_digits', 'cand_has_letters', 'cand_has_space',
    'cand_has_comma', 'cand_has_dot', 'cand_ends_dot',
    'cand_has_currency_sym', 'cand_has_rub_word', 'cand_has_thousand',
    'cand_has_million', 'cand_source_bare', 'cand_source_word',
    'cand_source_compound', 'cand_source_range', 'cand_source_prefix',
    'cand_suffix_rub', 'cand_suffix_scale', 'cand_suffix_bare',
    'cand_source_messy', 'cand_source_subnum', 'cand_source_sum',
    'cand_source_slash', 'cand_source_prefix_currency',
    'cand_is_space_variant', 'cand_is_digit_variant',
    'cand_is_dot_variant', 'cand_text_has_colon', 'cand_text_has_quote_apos',
    'cand_text_has_slash', 'cand_text_has_plus',
    'cand_text_in_msg', 'cand_is_variant_channel',

    'pre_offer', 'pre_priceword', 'pre_max2', 'pre_min', 'pre_neg',
    'post_offer', 'post_priceword', 'msg_priceword', 'msg_offerword',
    'msg_question_price', 'msg_neg', 'prev_seller_has_digit',
    'next_seller_has_digit',
]

SEMANTIC_COLS = [
    'sem_msg_offer', 'sem_msg_priceq', 'sem_msg_listing', 'sem_msg_third',
    'sem_msg_cmp', 'sem_ctx_offer', 'sem_ctx_priceq', 'sem_ctx_listing',
    'sem_ctx_third', 'sem_cand_unit', 'sem_msg_has_digit', 'sem_msg_num_count',
    'sem_msg_qcount', 'sem_ctx_starts_num', 'sem_msg_question',
    'sem_msg_offer_no_third', 'sem_ctx_offer_no_third',
    'sem_msg_priceq_no_offer',
]

RERANK_HAND_COLS = [k for k in NUM_COLS if k not in ('msg_idx', 'n_msgs', 'is_last_msg', 'msg_len')]

SEM_OFFER_RE = re.compile(
    r'предлаг|предлож|готов\s+заплатить|готов\s+дать|готов\s+взять|'
    r'готов\s+купить|готова|куплю|заберу|возьму|дам|заплачу|бюджет|'
    r'максим|не\s+более|не\s+больше|устроит|рассмотр|налич', re.I)
SEM_PRICEQ_RE = re.compile(
    r'сколько\s+(?:стоит|стоить|будет)|за\s+сколько|почем|'
    r'какая\s+(?:цена|стоимость)|это\s+за\s+какую|цена\s*\?|'
    r'цену\s*\?|стоимост', re.I)
SEM_LISTING_RE = re.compile(
    r'площад|комнат|сануз|м²|кв\.?\s*м|человек|девуш|гост|час|сутк|дат|'
    r'врем|мест|шт|штук|год|пробег|л\.?\s*с|телефон|адрес|размер|длина|'
    r'ширина|высота|вес|кг', re.I)
SEM_THIRD_RE = re.compile(
    r'наш[её]л|нашли|предложили|предлагают|сказали|стоит|стоят|продают|'
    r'купил|купили|брал|брали|продал|продали|отдал|отдали|заплатил|'
    r'платят|вышло|обошлось|видел|прайс|дорого|дешевле|сам\s+сниму|'
    r'на\s+авито|нашел', re.I)
SEM_CMP_RE = re.compile(r'дешевле|дороже|у\s+друг|в\s+друг|сравнива|скидк|торг', re.I)
SEM_UNIT_RE = re.compile(r'руб|₽|тыс|млн|\bтр\b|\bк\b', re.I)
def build_features(c: Candidate, n_msgs: int, all_cands: List[Candidate],
                   seller_prices: List[float]) -> Dict[str, float]:
    cb = c.context_before.lower()
    ca = c.context_after.lower()
    fm = c.full_msg.lower()
    text = c.text
    lower = text.lower()

    def rx(pattern: str, value: str) -> int:
        return int(bool(re.search(pattern, value)))

    f = {
        'log_value': math.log1p(c.value) if c.value > 0 else 0.0,
        'msg_idx': c.msg_idx,
        'n_msgs': n_msgs,
        'is_last_msg': int(c.msg_idx == n_msgs - 1),
        'msg_len': len(c.full_msg),
        'msg_idx_ratio': (c.msg_idx / max(1, n_msgs - 1)) if n_msgs > 1 else 0.0,
        'prev_is_seller': c.prev_is_seller,
        'next_is_seller': c.next_is_seller,
        'has_suffix': int(c.has_suffix),
        'is_valid_heuristic': int(c.is_valid_heuristic),
        'n_cands_in_msg': sum(1 for x in all_cands if x.msg_idx == c.msg_idx),
        'n_cands_total': len(all_cands),
        'is_word_candidate': int(c.source in ('word', 'word_suf')),
        'pre_za': int(bool(re.search(r'(?:^|\s)за\s*$', cb))),
        'pre_do': int(bool(re.search(r'(?:^|\s)до\s*$', cb))),
        'pre_max': int('максимум' in cb or 'макс' in cb),
        'pre_gotov': int('готов' in cb),
        'pre_budget': int('бюджет' in cb),
        'pre_na_rukah': int('на руках' in cb),
        'pre_vsego': int('всего' in cb),
        'pre_ne_bolshe': int(('не более' in cb) or ('не больше' in cb)),
        'post_otdadite': int(any(w in ca for w in ['отдад', 'отдаё', 'отдае'])),
        'post_dogovor': int('договор' in ca),
        'post_zaberu': int('забер' in ca),
        'is_question': int(c.full_msg.strip().endswith('?')),
        'mentions_god': int('год' in fm or 'года' in fm),
        'vert_Goods': int(c.vertical == 'Goods'),
        'vert_Transport': int(c.vertical == 'Transport'),
        'vert_Realty': int(c.vertical == 'Realty'),
        'vert_Services': int(c.vertical == 'Services'),

        'cand_len': len(text),
        'cand_digits': sum(ch.isdigit() for ch in text),
        'cand_has_letters': rx(r'[A-Za-zА-Яа-яЁё]', text),
        'cand_has_space': int(' ' in text),
        'cand_has_comma': int(',' in text),
        'cand_has_dot': int('.' in text),
        'cand_ends_dot': int(text.endswith('.')),
        'cand_has_currency_sym': int(any(x in text for x in '₽$€')),
        'cand_has_rub_word': rx(r'руб|рэ|\bр\.?(?:\s|$)', lower),
        'cand_has_thousand': rx(r'тыс|тыщ|тыр|тиш|тыш|\bтр\b|\bт\b|\bк\b|ть\b', lower),
        'cand_has_million': rx(r'млн|мил|миллион|милион|мильон|лимон|лям|мр|мл\b|млрд|миллиард', lower),
        'cand_source_bare': int('bare' in c.source),
        'cand_source_word': int(c.source in ('word', 'word_suf')),
        'cand_source_compound': int('compound' in c.source),
        'cand_source_range': int('range' in c.source),
        'cand_source_prefix': int('prefix' in c.source),
        'cand_source_messy': int('messy' in c.source),
        'cand_source_subnum': int('subnum' in c.source),
        'cand_source_sum': int(c.source == 'sum'),
        'cand_source_slash': int(c.source == 'slash'),
        'cand_source_prefix_currency': int(c.source == 'prefix_currency'),
        'cand_is_space_variant': int(('_space' in c.source) or ('_nospace' in c.source)),
        'cand_is_digit_variant': int('_digits' in c.source),
        'cand_is_dot_variant': int(('_dot' in c.suffix_kind) and ('_nodot' not in c.suffix_kind)),
        'cand_text_has_colon': int(':' in c.text),
        'cand_text_has_quote_apos': int(any(x in c.text for x in "'’")),
        'cand_text_has_slash': int('/' in c.text),
        'cand_text_has_plus': int('+' in c.text),
        'cand_text_in_msg': int(c.text in c.full_msg),
        'cand_is_variant_channel': int(getattr(c, 'channel', 'canonical') == 'variant'),
        'cand_suffix_rub': int(c.suffix_kind in ('rub', 'rub_sym', 'nal')),
        'cand_suffix_scale': int(c.suffix_kind in ('tys', 'mln', 'mlrd', 'k', 'kk', 'm')),
        'cand_suffix_bare': int(c.suffix_kind in ('', 'bare')),

        'pre_offer': rx(r'предлаг|предлож|готов|готова|куплю|заберу|возьму|дам|заплачу|рассмотр|устроит|подойдет|подойдёт|бюджет|налич|есть только', cb),
        'pre_priceword': rx(r'цена|цену|стоимост|сколько|почем|стоит', cb),
        'pre_max2': rx(r'максим|макс|край|потолок|не более|не больше', cb),
        'pre_min': rx(r'минимум|не меньше|не менее|от\s', cb),
        'pre_neg': rx(r'дорого|дешевле|не готов|не могу|не устроит|не подойдет|не подойдёт|не потяну|многовато', cb),
        'post_offer': rx(r'заберу|куплю|готов|готова|предлаг|рассмотр|отдад|договор|устроит|подойдет|подойдёт|возьму', ca),
        'post_priceword': rx(r'цена|цену|стоимост|сколько|почем|стоит', ca),
        'msg_priceword': rx(r'цена|цену|стоимост|сколько|почем|стоит', fm),
        'msg_offerword': rx(r'предлаг|предлож|готов|готова|куплю|заберу|возьму|дам|заплачу|рассмотр|устроит|подойдет|подойдёт|бюджет|максим|макс|налич', fm),
        'msg_question_price': rx(r'сколько\s+(?:стоит|будет|за)|за\s+сколько|почем|какая\s+цена|цену|цена\?|стоимость', fm),
        'msg_neg': rx(r'дорого|дешевле|не готов|не могу|не устроит|не подойдет|не подойдёт|многовато', fm),
        'prev_seller_has_digit': int(bool(re.search(r'\d', c.prev_text))),
        'next_seller_has_digit': int(bool(re.search(r'\d', c.next_text))),

        'sem_msg_offer': int(bool(SEM_OFFER_RE.search(fm))),
        'sem_msg_priceq': int(bool(SEM_PRICEQ_RE.search(fm))),
        'sem_msg_listing': int(bool(SEM_LISTING_RE.search(fm))),
        'sem_msg_third': int(bool(SEM_THIRD_RE.search(fm))),
        'sem_msg_cmp': int(bool(SEM_CMP_RE.search(fm))),
        'sem_ctx_offer': int(bool(SEM_OFFER_RE.search((c.context_before[-50:] + ' ' + c.context_after[:50])))),
        'sem_ctx_priceq': int(bool(SEM_PRICEQ_RE.search((c.context_before[-50:] + ' ' + c.context_after[:50])))),
        'sem_ctx_listing': int(bool(SEM_LISTING_RE.search((c.context_before[-50:] + ' ' + c.context_after[:50])))),
        'sem_ctx_third': int(bool(SEM_THIRD_RE.search((c.context_before[-50:] + ' ' + c.context_after[:50])))),
        'sem_cand_unit': int(bool(SEM_UNIT_RE.search(lower))),
        'sem_msg_has_digit': int(bool(re.search(r'\d', fm))),
        'sem_msg_num_count': len(re.findall(r'\d+', fm)),
        'sem_msg_qcount': c.full_msg.count('?'),
        'sem_ctx_starts_num': int(bool(re.search(r'^(?:от\s+)?\d', (c.context_before[-50:] + ' ' + c.context_after[:50]).strip()))),
        'sem_msg_question': int(c.full_msg.strip().endswith('?')),
        'sem_msg_offer_no_third': int(bool(SEM_OFFER_RE.search(fm)) and not bool(SEM_THIRD_RE.search(fm))),
        'sem_ctx_offer_no_third': int(bool(SEM_OFFER_RE.search((c.context_before[-50:] + ' ' + c.context_after[:50]))) and not bool(SEM_THIRD_RE.search((c.context_before[-50:] + ' ' + c.context_after[:50])))),
        'sem_msg_priceq_no_offer': int(bool(SEM_PRICEQ_RE.search(fm)) and not bool(SEM_OFFER_RE.search(fm))),
    }
    if seller_prices:
        last_s = seller_prices[-1]
        f['seller_last_price'] = last_s
        f['ratio_to_seller'] = c.value / last_s if last_s > 0 else 0.0
    else:
        f['seller_last_price'] = 0.0
        f['ratio_to_seller'] = 0.0
    return f

def make_text(c: Candidate) -> str:

    ctoks = ' '.join('candtok_' + w for w in re.findall(r'\w+', c.text.lower()))
    return ' '.join([
        c.text,
        '|', c.context_before[-60:],
        '|', c.context_after[:60],
        '|', c.vertical,
        '|', ctoks,
    ])

def load_csv(path: str) -> List[dict]:
    with open(path, 'r', encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))

def save_csv(rows: List[Tuple[str, str]], path: str):
    with open(path, 'w', encoding='utf-8', newline='') as f:
        w = csv.writer(f, delimiter=',', quoting=csv.QUOTE_MINIMAL)
        w.writerow(['chat_id', 'target_price'])
        for chat_id, price in rows:
            w.writerow([chat_id, price])

def _extract_all(rows: List[dict], has_target: bool, desc: str):
    texts, ys, feats, per_dialog = [], [], [], []
    covered = gold = 0
    for row in tqdm(rows, desc=desc):
        cid = row['chat_id']
        vert = row['vertical']
        payload = row['payload']
        target = str(row.get('target', '')).strip() if has_target else None
        msgs = json.loads(payload)
        cands = extract_candidates(cid, vert, payload)
        sp = extract_seller_prices(payload)
        if has_target and target and target != 'NONE':
            gold += 1
            if any(c.text == target for c in cands):
                covered += 1
        dialog_entry = []
        for c in cands:
            texts.append(make_text(c))
            if has_target:
                ys.append(1 if (target and target != 'NONE' and c.text == target) else 0)
            feats.append(build_features(c, len(msgs), cands, sp))
            dialog_entry.append((c.text, c.value, len(texts) - 1))
        per_dialog.append((cid, vert, target, dialog_entry))
    return texts, ys, feats, per_dialog, (covered, gold)

def _f1_tune(items, thr_grid):
    best_f1, best_thr, best_counts = -1.0, 0.5, (0, 0, 0)
    for thr in thr_grid:
        P = T = C = 0
        for target, scored in items:
            if not scored:
                pred = 'NONE'
            else:
                accepted = [x for x in scored if x[2] >= thr]
                if not accepted:
                    pred = 'NONE'
                else:
                    pred = max(accepted, key=lambda x: (x[1], x[2]))[0]
            if pred != 'NONE':
                P += 1
            if target != 'NONE':
                T += 1
            if pred != 'NONE' and target != 'NONE' and pred == target:
                C += 1
        f1 = 2 * C / (P + T) if (P + T) > 0 else 0.0
        if f1 > best_f1:
            best_f1, best_thr, best_counts = f1, thr, (C, P, T)
    return best_f1, best_thr, best_counts

def _select_prediction(scored, thr: float, rule: str = 'maxval') -> str:
    if not scored:
        return 'NONE'
    if rule == 'maxprob':
        best = max(scored, key=lambda x: x[2])
        return best[0] if best[2] >= thr else 'NONE'
    accepted = [x for x in scored if x[2] >= thr]
    if not accepted:
        return 'NONE'

    return max(accepted, key=lambda x: (x[1], x[2]))[0]

def _score_and_tune(per_dialog, probs, grid, title: str):
    by_vert = defaultdict(list)
    for cid, vert, target, entries in per_dialog:
        scored = [(text, val, float(probs[idx])) for text, val, idx in entries]
        by_vert[vert].append((target, scored))

    thresholds: Dict[str, float] = {}
    rules: Dict[str, str] = {}
    results: Dict[str, Tuple[float, int, int, int]] = {}
    print(f"\n{title}", file=sys.stderr)
    for vert in sorted(by_vert.keys()):
        items = by_vert[vert]
        best_f1, best_thr, best_counts = -1.0, 0.5, (0, 0, 0)
        best_rule = 'maxval'
        for rule in ('maxval', 'maxprob'):
            for thr in grid:
                P = T = C = 0
                for target, scored in items:
                    pred = _select_prediction(scored, thr, rule)
                    if pred != 'NONE':
                        P += 1
                    if target != 'NONE':
                        T += 1
                    if pred != 'NONE' and target != 'NONE' and pred == target:
                        C += 1
                f1 = 2 * C / (P + T) if (P + T) > 0 else 0.0
                if f1 > best_f1:
                    best_f1, best_thr, best_counts = f1, thr, (C, P, T)
                    best_rule = rule
        thresholds[vert] = best_thr
        rules[vert] = best_rule
        results[vert] = (best_f1, *best_counts)
        print(f"Threshold {vert}: {best_thr:.3f}, rule={best_rule}, "
              f"F1={best_f1:.5f}  C={best_counts[0]} P={best_counts[1]} "
              f"T={best_counts[2]}", file=sys.stderr)

    total_f1 = sum(v[0] for v in results.values())
    n_verts = len(results) or 1
    for vert in sorted(results):
        f1, C, P, T = results[vert]
        print(f"{vert:10s} F1={f1:.5f}  C={C} P={P} T={T}", file=sys.stderr)
    print(f"MACRO-F1 ({title}): {total_f1 / n_verts:.6f}", file=sys.stderr)
    return thresholds, rules

def _assign_group_folds(chat_ids: List[str], n_splits: int, seed: int = 42) -> List[int]:
    unique = list(dict.fromkeys(chat_ids))
    order = np.random.RandomState(seed).permutation(len(unique))
    fold_of_key = {key: int(order[i] % n_splits) for i, key in enumerate(unique)}
    return [fold_of_key[key] for key in chat_ids]

def _make_tfidf():
    return TfidfVectorizer(
        max_features=40000, ngram_range=(1, 2), min_df=2,
        sublinear_tf=True,
    )

def _make_model():
    return LogisticRegression(
        C=2.0, class_weight='balanced', max_iter=500,
        solver='liblinear', tol=1e-3, random_state=42,
    )

def _make_vertical_word_tfidf():
    return TfidfVectorizer(
        max_features=20000, ngram_range=(1, 2), min_df=2,
        sublinear_tf=True,
    )

def _make_vertical_char_tfidf():
    return TfidfVectorizer(
        analyzer='char_wb', max_features=15000, ngram_range=(2, 5),
        min_df=2, sublinear_tf=True,
    )

def _fit_vertical_model(v_texts, v_hand, v_y):
    word = _make_vertical_word_tfidf()
    Xw = word.fit_transform(v_texts)
    char = _make_vertical_char_tfidf()
    Xc = char.fit_transform(v_texts)
    scaler = StandardScaler()
    Xh = scaler.fit_transform(v_hand)
    X = hstack([Xw, Xc, csr_matrix(Xh)]).tocsr()
    clf = _make_model()
    clf.fit(X, v_y)
    return {'word': word, 'char': char, 'scaler': scaler, 'clf': clf}

def _predict_vertical_model(model, v_texts, v_hand):
    Xw = model['word'].transform(v_texts)
    Xc = model['char'].transform(v_texts)
    Xh = model['scaler'].transform(v_hand)
    X = hstack([Xw, Xc, csr_matrix(Xh)]).tocsr()
    return model['clf'].predict_proba(X)[:, 1]

def _make_meta_model():
    return CatBoostClassifier(
        iterations=300, learning_rate=0.05, depth=6, l2_leaf_reg=5,
        random_seed=42, verbose=False, thread_count=-1,
        auto_class_weights='Balanced',
    )

def _dialog_meta_features(dialogs, probs, values, n):
    feats = np.zeros((n, 17), dtype=float)
    for _, _, _, entries in dialogs:
        if not entries:
            continue
        idxs = [e[2] for e in entries]
        ps = np.array([probs[i] for i in idxs], dtype=float)
        vs = np.array([values[i] for i in idxs], dtype=float)
        order_p = np.argsort(-ps, kind='stable')
        rank_p = np.empty(len(idxs))
        rank_p[order_p] = np.arange(len(idxs))
        order_v = np.argsort(-vs, kind='stable')
        rank_v = np.empty(len(idxs))
        rank_v[order_v] = np.arange(len(idxs))
        maxp, sump, meanp, stdp, minp = ps.max(), ps.sum(), ps.mean(), ps.std(), ps.min()
        maxv = vs.max()
        top_val = values[idxs[order_p[0]]]
        maxv_prob = probs[idxs[order_v[0]]]
        secondp = np.sort(ps)[-2] if len(ps) > 1 else 0.0
        for j, i in enumerate(idxs):
            p, v = probs[i], values[i]
            p_c = min(max(p, 1e-6), 1 - 1e-6)
            lp = math.log(p_c / (1 - p_c))
            feats[i] = [
                p, lp, maxp, meanp, stdp, minp,
                rank_p[j], p / maxp if maxp > 0 else 0.0, sump,
                maxp - (secondp if p == maxp else p),
                -rank_v[j], v / maxv if maxv > 0 else 0.0,
                p / maxv_prob if maxv_prob > 0 else 0.0,
                (v - top_val) / max(1.0, top_val),
                len(idxs), sum(probs[k] for k in idxs),
                sum(values[k] for k in idxs),
            ]
    return feats

def _build_meta_features(per_dialog, g_probs, v_probs, feats, n):
    values = np.zeros(n, dtype=float)
    for _, _, _, entries in per_dialog:
        for _, val, idx in entries:
            values[idx] = val
    meta_g = _dialog_meta_features(per_dialog, g_probs, values, n)
    meta_v = _dialog_meta_features(per_dialog, v_probs, values, n)
    hand = np.array(
        [[f.get(k, 0.0) for k in RERANK_HAND_COLS] for f in feats],
        dtype=float,
    )
    sem = np.array(
        [[f.get(k, 0.0) for k in SEMANTIC_COLS] for f in feats],
        dtype=float,
    )
    vp = np.clip(np.asarray(v_probs, dtype=float), 1e-6, 1 - 1e-6)
    vp_logit = np.log(vp / (1 - vp))
    return np.hstack([
        hand, meta_g, meta_v, vp[:, None], vp_logit[:, None], sem,
    ])

def train_and_predict(args):
    artifacts_dir = getattr(args, 'artifacts_dir', 'artifacts')
    os.makedirs(artifacts_dir, exist_ok=True)
    print("Extracting train candidates...", file=sys.stderr)
    train = load_csv(args.train)
    tr_texts, tr_y, tr_feats, tr_dialogs, (tr_cov, tr_gold) = _extract_all(
        train, True, 'train')
    print(f"Train positive candidate rows: {sum(tr_y)}", file=sys.stderr)
    if tr_gold:
        print(f"Train gold price dialogs: {tr_gold}", file=sys.stderr)
        print(f"Train extraction coverage: {tr_cov}/{tr_gold} "
              f"= {tr_cov / tr_gold:.2%}", file=sys.stderr)

    print("Extracting validation candidates...", file=sys.stderr)
    val = load_csv(args.val)
    va_texts, va_y, va_feats, va_dialogs, (va_cov, va_gold) = _extract_all(
        val, True, 'validation')
    print(f"Val positive candidate rows: {sum(va_y)}", file=sys.stderr)
    if va_gold:
        print(f"Val gold price dialogs: {va_gold}", file=sys.stderr)
        print(f"Val extraction coverage: {va_cov}/{va_gold} "
              f"= {va_cov / va_gold:.2%}", file=sys.stderr)

    offset = len(tr_texts)
    texts = tr_texts + va_texts
    y = np.array(tr_y + va_y, dtype=int)
    feats = tr_feats + va_feats
    per_dialog = list(tr_dialogs)
    for cid, vert, target, entries in va_dialogs:
        per_dialog.append((cid, vert, target,
                           [(t, v, idx + offset) for t, v, idx in entries]))
    chat_ids = [str(r['chat_id']) for r in train] + [str(r['chat_id']) for r in val]

    X_hand = np.array(
        [[f.get(k, 0.0) for k in NUM_COLS] for f in feats], dtype=float)

    n_splits = max(2, min(args.folds, len(per_dialog)))
    row_folds = _assign_group_folds(chat_ids, n_splits)
    cand_folds = np.zeros(len(texts), dtype=int)
    cand_vert = np.empty(len(texts), dtype=object)
    for di, (cid, vert, target, entries) in enumerate(per_dialog):
        for _, _, idx in entries:
            cand_folds[idx] = row_folds[di]
            cand_vert[idx] = vert
    cand_vert = cand_vert.astype(str)

    print(f"\nRunning {n_splits}-fold OOF CV for base models...", file=sys.stderr)
    g_oof = np.zeros(len(texts), dtype=float)
    v_oof = np.zeros(len(texts), dtype=float)
    for fi in range(n_splits):
        trmask = cand_folds != fi
        vamask = cand_folds == fi
        if not np.any(vamask) or not np.any(trmask):
            continue
        tr_idx = np.where(trmask)[0]
        va_idx = np.where(vamask)[0]
        tfidf = _make_tfidf()
        Xtf_tr = tfidf.fit_transform([texts[i] for i in tr_idx])
        Xtf_va = tfidf.transform([texts[i] for i in va_idx])
        scaler = StandardScaler()
        Xh_tr = scaler.fit_transform(X_hand[tr_idx])
        Xh_va = scaler.transform(X_hand[va_idx])
        X_tr = hstack([Xtf_tr, csr_matrix(Xh_tr)]).tocsr()
        X_va = hstack([Xtf_va, csr_matrix(Xh_va)]).tocsr()
        clf = _make_model()
        clf.fit(X_tr, y[tr_idx])
        g_oof[va_idx] = clf.predict_proba(X_va)[:, 1]

        for vert in VERTICALS:
            v_tr_mask = trmask & (cand_vert == vert)
            v_va_mask = vamask & (cand_vert == vert)
            if not np.any(v_tr_mask) or not np.any(v_va_mask):
                continue
            v_tr_idx = np.where(v_tr_mask)[0]
            v_va_idx = np.where(v_va_mask)[0]
            v_model = _fit_vertical_model(
                [texts[i] for i in v_tr_idx],
                X_hand[v_tr_idx],
                y[v_tr_idx],
            )
            v_oof[v_va_idx] = _predict_vertical_model(
                v_model,
                [texts[i] for i in v_va_idx],
                X_hand[v_va_idx],
            )
        print(f"Fold {fi + 1}/{n_splits} done", file=sys.stderr)

    print("\nBuilding meta features and training dialog-level reranker...", file=sys.stderr)
    meta_X = _build_meta_features(per_dialog, g_oof, v_oof, feats, len(texts))
    meta_oof = np.zeros(len(texts), dtype=float)
    for fi in range(n_splits):
        trmask = cand_folds != fi
        vamask = cand_folds == fi
        if not np.any(vamask) or not np.any(trmask):
            continue
        meta_clf = _make_meta_model()
        meta_clf.fit(meta_X[trmask], y[trmask])
        meta_oof[vamask] = meta_clf.predict_proba(meta_X[vamask])[:, 1]
        print(f"Meta fold {fi + 1}/{n_splits} done", file=sys.stderr)

    thr_grid = [round(0.01 * i, 2) for i in range(5, 96)]
    thresholds, selection_rules = _score_and_tune(
        per_dialog, meta_oof, thr_grid, "OOF CV (stacking + reranker)")
    import pickle as _pk
    with open(os.path.join(artifacts_dir, 'local_v11_oof.pkl'), 'wb') as _f:
        _pk.dump({'probs': meta_oof, 'offset': offset, 'val_dialogs': va_dialogs, 'per_dialog': per_dialog}, _f)

    print("\nTraining final models on train + val...", file=sys.stderr)
    tfidf = _make_tfidf()
    Xtf_all = tfidf.fit_transform(texts)
    scaler = StandardScaler()
    Xh_all = scaler.fit_transform(X_hand)
    X_all = hstack([Xtf_all, csr_matrix(Xh_all)]).tocsr()
    clf = _make_model()
    clf.fit(X_all, y)

    vertical_models = {}
    for vert in VERTICALS:
        v_idx = np.where(cand_vert == vert)[0]
        if len(v_idx) > 0 and int(y[v_idx].sum()) > 0:
            vertical_models[vert] = _fit_vertical_model(
                [texts[i] for i in v_idx],
                X_hand[v_idx],
                y[v_idx],
            )

    meta_clf = _make_meta_model()
    meta_clf.fit(meta_X, y)

    joblib.dump({
        'tfidf': tfidf, 'scaler': scaler, 'clf': clf,
        'vertical_models': vertical_models,
        'meta_clf': meta_clf,
        'num_cols': NUM_COLS,
        'rerank_hand_cols': RERANK_HAND_COLS,
        'semantic_cols': SEMANTIC_COLS,
        'thresholds': thresholds,
        'selection_rules': selection_rules,
    }, args.model)
    print(f"Saved model to {args.model}", file=sys.stderr)

    if args.test:
        print("Extracting test candidates...", file=sys.stderr)
        test = load_csv(args.test)
        te_texts, _, te_feats, te_dialogs, _ = _extract_all(
            test, False, 'test')
        if te_texts:
            Xtf_te = tfidf.transform(te_texts)
            X_hand_te = np.array(
                [[f.get(k, 0.0) for k in NUM_COLS] for f in te_feats],
                dtype=float,
            )
            Xh_te = scaler.transform(X_hand_te)
            X_te = hstack([Xtf_te, csr_matrix(Xh_te)]).tocsr()
            g_te = clf.predict_proba(X_te)[:, 1]

            te_vert = np.empty(len(te_texts), dtype=object)
            for _, vert, _, entries in te_dialogs:
                for _, _, idx in entries:
                    te_vert[idx] = vert
            te_vert = te_vert.astype(str)
            v_te = np.zeros(len(te_texts), dtype=float)
            for vert, v_model in vertical_models.items():
                idx = np.where(te_vert == vert)[0]
                if len(idx) > 0:
                    v_te[idx] = _predict_vertical_model(
                        v_model,
                        [te_texts[i] for i in idx],
                        X_hand_te[idx],
                    )

            meta_X_te = _build_meta_features(
                te_dialogs, g_te, v_te, te_feats, len(te_texts))
            meta_te = meta_clf.predict_proba(meta_X_te)[:, 1]
            import pickle as _pk2
            with open(os.path.join(artifacts_dir, 'local_v11_test.pkl'), 'wb') as _f2:
                _pk2.dump({'probs': meta_te, 'dialogs': te_dialogs}, _f2)
        else:
            meta_te = []

        out_rows: List[Tuple[str, str]] = []
        for cid, vert, _, entries in te_dialogs:
            scored = [(text, val, float(meta_te[idx]))
                      for text, val, idx in entries]
            thr = thresholds.get(vert, 0.5)
            rule = selection_rules.get(vert, 'maxval')
            out_rows.append((cid, _select_prediction(scored, thr, rule)))

        save_csv(out_rows, args.output)
        print(f"Saved {args.output}: {len(out_rows)} rows", file=sys.stderr)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--train', required=True)
    p.add_argument('--val', required=True)
    p.add_argument('--test', default=None)
    p.add_argument('--model', default='hybrid_model.joblib')
    p.add_argument('--output', default='artifacts/hybrid_v11_answer.csv')
    p.add_argument('--folds', type=int, default=5)
    p.add_argument('--artifacts-dir', default='artifacts')
    args = p.parse_args()
    train_and_predict(args)

if __name__ == '__main__':
    main()
