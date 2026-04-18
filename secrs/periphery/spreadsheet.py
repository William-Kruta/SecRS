import datetime as dt
import math
from pathlib import Path
from xml.sax.saxutils import escape
from zipfile import ZIP_DEFLATED, ZipFile

import polars as pl

from ..utils.formatting import pivot_statement


def _excel_column_name(index: int) -> str:
    name = ""
    index += 1
    while index:
        index, remainder = divmod(index - 1, 26)
        name = chr(65 + remainder) + name
    return name


def _cell_ref(row: int, column: int) -> str:
    return f"{_excel_column_name(column)}{row + 1}"


def _xlsx_cell(row: int, column: int, value) -> str:
    if value is None:
        return ""

    ref = _cell_ref(row, column)
    if isinstance(value, bool):
        return f'<c r="{ref}" t="b"><v>{int(value)}</v></c>'
    if isinstance(value, int | float) and not isinstance(value, bool):
        if isinstance(value, float) and not math.isfinite(value):
            return ""
        return f'<c r="{ref}"><v>{value}</v></c>'

    text = escape(str(value))
    return f'<c r="{ref}" t="inlineStr"><is><t>{text}</t></is></c>'


def _worksheet_xml(rows: list[list]) -> str:
    sheet_rows = []
    for row_idx, row in enumerate(rows):
        cells = "".join(
            _xlsx_cell(row_idx, col_idx, value)
            for col_idx, value in enumerate(row)
            if value is not None
        )
        sheet_rows.append(f'<row r="{row_idx + 1}">{cells}</row>')

    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f'<sheetData>{"".join(sheet_rows)}</sheetData>'
        "</worksheet>"
    )


def _xml_attr(value: str) -> str:
    return escape(value, {'"': "&quot;"})


def _workbook_xml(sheet_names: list[str]) -> str:
    sheets = "".join(
        f'<sheet name="{_xml_attr(name)}" sheetId="{idx}" r:id="rId{idx}"/>'
        for idx, name in enumerate(sheet_names, start=1)
    )
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        f"<sheets>{sheets}</sheets>"
        "</workbook>"
    )


def _workbook_rels_xml(sheet_count: int) -> str:
    relationships = "".join(
        "<Relationship "
        f'Id="rId{idx}" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
        f'Target="worksheets/sheet{idx}.xml"/>'
        for idx in range(1, sheet_count + 1)
    )
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        f"{relationships}"
        "</Relationships>"
    )


def _content_types_xml(sheet_count: int) -> str:
    worksheets = "".join(
        "<Override "
        f'PartName="/xl/worksheets/sheet{idx}.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        for idx in range(1, sheet_count + 1)
    )
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/xl/workbook.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
        f"{worksheets}"
        "</Types>"
    )


def _root_rels_xml() -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
        'Target="xl/workbook.xml"/>'
        "</Relationships>"
    )


def _write_xlsx(path: str | Path, sheets: dict[str, list[list]]) -> Path:
    output_path = Path(path)
    if output_path.suffix.lower() != ".xlsx":
        output_path = output_path.with_suffix(".xlsx")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    sheet_names = list(sheets)
    with ZipFile(output_path, "w", ZIP_DEFLATED) as workbook:
        workbook.writestr("[Content_Types].xml", _content_types_xml(len(sheet_names)))
        workbook.writestr("_rels/.rels", _root_rels_xml())
        workbook.writestr("xl/workbook.xml", _workbook_xml(sheet_names))
        workbook.writestr(
            "xl/_rels/workbook.xml.rels", _workbook_rels_xml(len(sheet_names))
        )
        for idx, sheet_name in enumerate(sheet_names, start=1):
            workbook.writestr(
                f"xl/worksheets/sheet{idx}.xml", _worksheet_xml(sheets[sheet_name])
            )

    return output_path


def _dataframe_rows(df: pl.DataFrame) -> list[list]:
    if df.is_empty():
        return [["No data"]]
    return [df.columns] + [list(row) for row in df.iter_rows()]


def _add_table(rows: list[list], title: str, df: pl.DataFrame, gap: int = 2) -> None:
    rows.append([title])
    rows.extend(_dataframe_rows(df))
    rows.extend([[] for _ in range(gap)])


def _pivot_statement_data(df: pl.DataFrame) -> pl.DataFrame:
    if df.is_empty():
        return df
    return pivot_statement(df)


class SpreadSheet:
    def __init__(
        self,
        ticker: str,
        quarterly: bool,
        info: pl.DataFrame,
        income_statement: pl.DataFrame,
        balance_sheet: pl.DataFrame,
        cash_flow: pl.DataFrame,
        margins: pl.DataFrame,
        ratios: pl.DataFrame,
        leverage: pl.DataFrame,
        liquidity: pl.DataFrame,
        valuation: pl.DataFrame,
    ):
        self.ticker = ticker
        self.quarterly = quarterly
        self.info = info
        self.income_statement = income_statement
        self.balance_sheet = balance_sheet
        self.cash_flow = cash_flow
        self.margins = margins
        self.ratios = ratios
        self.leverage = leverage
        self.liquidity = liquidity
        self.valuation = valuation

    def export(self, path: str | Path) -> Path:
        sheets = {
            "Info": self._spreadsheet_info_rows(),
            "Model": self._spreadsheet_model_rows(),
            "Data": self._spreadsheet_data_rows(),
            "Notes": self._spreadsheet_notes_rows(),
        }
        return _write_xlsx(path, sheets)

    def _spreadsheet_info_rows(self) -> list[list]:
        rows = [["Field", "Value"]]
        if self.info.is_empty():
            rows.append(["ticker", self.ticker])
            return rows

        values = self.info.row(0, named=True)
        fields = [
            "ticker",
            "longName",
            "prevName",
            "nameChangeDate",
            "sector",
            "industry",
            "country",
            "website",
            "exchange",
            "fullExchangeName",
            "currency",
            "financialCurrency",
            "firstTradeDate",
            "fiscal_year_end",
            "address",
            "city",
            "state",
            "zip",
            "phone",
            "market",
            "region",
            "quoteType",
            "typeDisp",
            "longBusinessSummary",
        ]
        for field in fields:
            if field in values:
                rows.append([field, values.get(field)])
        return rows

    def _spreadsheet_model_rows(self) -> list[list]:
        rows = []
        _add_table(
            rows,
            "Income Statement",
            _pivot_statement_data(self.income_statement),
        )
        _add_table(rows, "Margins", self.margins)
        _add_table(
            rows,
            "Balance Sheet",
            _pivot_statement_data(self.balance_sheet),
        )
        _add_table(rows, "Cash Flow", _pivot_statement_data(self.cash_flow), gap=0)
        return rows

    def _spreadsheet_data_rows(self) -> list[list]:
        rows = []
        _add_table(rows, "Ratios", self.ratios)
        _add_table(rows, "Leverage", self.leverage)
        _add_table(rows, "Liquidity", self.liquidity)
        _add_table(rows, "Valuation", self.valuation, gap=0)
        return rows

    def _spreadsheet_notes_rows(self) -> list[list]:
        return [
            ["Field", "Value"],
            ["ticker", self.ticker],
            ["quarterly", self.quarterly],
            ["generated_at_utc", dt.datetime.now(dt.timezone.utc).isoformat()],
            ["source", "SecRS export_to_spreadsheet"],
        ]


__all__ = ["SpreadSheet"]
