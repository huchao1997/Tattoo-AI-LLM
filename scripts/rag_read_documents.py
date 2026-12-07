"""Lesson 30: read TXT, PDF, DOCX and XLSX into a separate RAG index."""
import json
import re
from pathlib import Path

from pypdf import PdfReader
from docx import Document
from openpyxl import load_workbook
from openpyxl.utils import get_column_letter

BASE = Path(__file__).resolve().parent.parent
CHUNK_SIZE = 300
OVERLAP = 50
SUPPORTED = {'.txt', '.pdf', '.docx', '.xlsx'}


def read_sections(path, warnings):
    """Yield (source location, text), keeping document provenance."""
    suffix = path.suffix.lower()
    if suffix == '.txt':
        for number, line in enumerate(path.read_text(encoding='utf-8-sig').splitlines(), 1):
            if line.strip() != '纹身针专业知识V2':
                yield f'第{number}行', line
    elif suffix == '.pdf':
        reader = PdfReader(path)
        if reader.is_encrypted:
            raise ValueError('加密PDF暂不支持')
        for number, page in enumerate(reader.pages, 1):
            text = page.extract_text() or ''
            if not text.strip():
                warnings.append(f'{path.name} 第{number}页未提取到文字，可能需要OCR')
            yield f'第{number}页', text
    elif suffix == '.docx':
        doc = Document(path)
        for number, p in enumerate(doc.paragraphs, 1):
            yield f'第{number}段', p.text
        for t, table in enumerate(doc.tables, 1):
            for r, row in enumerate(table.rows, 1):
                yield f'表格{t} 第{r}行', ' | '.join(cell.text for cell in row.cells)
    elif suffix == '.xlsx':
        # 教学约定：每个工作表的第一条非空行是列标题。
        book = load_workbook(path, read_only=True, data_only=True, keep_links=False)
        try:
            for sheet in book.worksheets:
                headers = None
                for row_number, row in enumerate(sheet.iter_rows(values_only=True), 1):
                    if not any(v is not None and str(v).strip() for v in row):
                        continue
                    if headers is None:
                        headers = [str(v).strip() if v is not None else '' for v in row]
                        continue
                    fields = []
                    for col, value in enumerate(row):
                        if value is None or not str(value).strip():
                            continue
                        name = headers[col] if col < len(headers) and headers[col] else f'列{get_column_letter(col + 1)}'
                        fields.append(f'{name}：{value}')
                    if fields:
                        yield f'工作表 {sheet.title} 第{row_number}行', '；'.join(fields)
        finally:
            book.close()


def split_text(text):
    # 保留数字、单位及标点，仅整理连续空白。
    text = re.sub(r'\s+', ' ', text).strip()
    if not text or not any(c.isalnum() for c in text):
        return
    for start in range(0, len(text), CHUNK_SIZE - OVERLAP):
        yield text[start:start + CHUNK_SIZE]
        if start + CHUNK_SIZE >= len(text):
            break


def build(base=BASE):
    documents = base / '09_rag' / 'documents'
    index_dir = base / '09_rag' / 'index'
    if not documents.is_dir():
        raise SystemExit(f'找不到文档目录：{documents}')
    index_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in documents.rglob('*') if p.is_file() and p.suffix.lower() in SUPPORTED and not p.name.startswith('~$'))
    if not files:
        raise SystemExit('没有支持的文档，请先添加文件')
    chunks, report = [], []
    for path in files:
        source = path.relative_to(documents).as_posix()
        warnings, local = [], []
        status = '成功'
        try:
            for location, text in read_sections(path, warnings):
                for content in split_text(text):
                    local.append({'source': source, 'location': location, 'content': content})
            if not local:
                status = '未提取到有效文字'
            elif warnings:
                status = '部分成功'
        except Exception as exc:
            warnings.append(f'{type(exc).__name__}: {exc}')
            status = '失败'
            local = []  # 不发布未完整解析的文档片段
        for item in local:
            chunks.append({'id': len(chunks) + 1, **item})
        report.append({'source': source, 'status': status, 'chunks': len(local), 'warnings': warnings})
        print(f'{source} | {status} | {len(local)} 个片段')
        for warning in warnings:
            print('  注意：', warning)
    report_path = index_dir / 'document_parse_report.json'
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    if not chunks:
        raise SystemExit('没有有效片段，保留旧索引。请查看解析报告。')
    target = index_dir / 'knowledge_index_multi.json'
    temporary = target.with_suffix('.tmp')
    temporary.write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(target)
    print('\n========== 多格式文档解析完成 ==========')
    print('发现文档：', len(files))
    print('成功或部分成功文档：', sum(r['status'] in ('成功', '部分成功') for r in report))
    print('知识片段：', len(chunks))
    print('新索引：', target)
    print('解析报告：', report_path)
    print('原有FAISS索引与模型未修改。')
    return chunks, report


if __name__ == '__main__':
    build()
