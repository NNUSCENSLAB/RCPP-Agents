"""按任务冻结自然年范围，余下年份按阶段顺序分配。"""
from datetime import date


def horizon(start=None, end=None):
    start = date.today().year if start is None else int(start)
    end = start + 5 if end is None else int(end)
    if start < 1 or end > 9999 or end - start < 2:
        raise ValueError("三阶段规划至少覆盖三个自然年，请检查起止年份")
    return [start, end]


def phase_years(period=None, start=None):
    first, last = horizon(*period) if period else horizon(start)
    span, extra = divmod(last - first + 1, 3)
    return tuple(first + i * span + min(i, extra) for i in range(3))


def phase_index(year, period=None):
    return sum(year >= y for y in phase_years(period)[1:])
