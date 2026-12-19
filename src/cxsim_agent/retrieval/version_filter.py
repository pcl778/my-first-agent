"""按问题中的业务时间筛选已授权文档。"""

import re
from calendar import monthrange
from collections.abc import Sequence
from datetime import date

from ..ingest import is_effective_on
from ..schemas import DocumentMeta

BUSINESS_DATE = date(2026, 12, 18)
_DATE = re.compile(
    r"(?<!\d)(\d{4})(?:-(\d{2})-(\d{2})(?!\d)|"
    r"\s*年(?:\s*(\d{1,2})\s*月(?:\s*(\d{1,2})\s*日)?)?)"
)
_HISTORY = re.compile(
    r"旧版|历史|原标准|修订前|变更前|跨年|对照|对比|之前|新旧|(?:Rev\s*2|v1)(?!\d)",
    re.IGNORECASE,
)
_CURRENT = re.compile(r"现行|现在|当前|目前")


def select_effective_docs(
    docs: Sequence[DocumentMeta], question: str, business_date: date = BUSINESS_DATE
) -> list[DocumentMeta]:
    history = _HISTORY.search(question)
    days = set()
    periods = []
    for year, iso_month, iso_day, month, day in _DATE.findall(question):
        y = int(year)
        try:
            if iso_day or day:
                days.add(date(y, int(iso_month or month), int(iso_day or day)))
            elif month:
                m = int(month)
                periods.append((date(y, m, 1), date(y, m, monthrange(y, m)[1])))
            elif y == business_date.year and not history:
                days.add(business_date)
            else:
                periods.append((date(y, 1, 1), date(y, 12, 31)))
        except ValueError:
            continue  # 无效日期不降级为整月或全年。

    if not days and not periods and history:
        return list(docs)
    if not (days or periods) or history or _CURRENT.search(question):
        days.add(business_date)

    # 月、年用最后一个自然日表示含尾区间，文档止日仍不含。
    return [
        doc
        for doc in docs
        if any(is_effective_on(doc, d) for d in days)
        or any(
            doc.effective_date <= last
            and (doc.effective_to is None or start < doc.effective_to)
            for start, last in periods
        )
    ]
