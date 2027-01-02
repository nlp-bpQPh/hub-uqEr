"""将一个项目版本导出成汇报文档。"""
import io
import re
import zipfile
from xml.sax.saxutils import escape

from multi_agent.research_workspace import BRIEF_FIELDS


def outline(report):
    yield 1, report.get("brief",{}).get("decision") or report["question"]
    if report.get("summary_pending"):
        yield 0, "当前摘要沿用上一轮，补研或核验后待更新。"
    for name,value in report.get("brief",{}).items():
        if value and name != "decision":
            yield 0, f"{BRIEF_FIELDS.get(name,name)}：{value}"
    if report.get("mode") == "direct":
        yield 2,"回答"
        yield 0,report["answer"]
        return
    view=report.get("decision_view",{})
    for heading,items in (("关键结论",report.get("summary",[])),("业务含义",view.get("implications",[])),("建议行动与条件",view.get("actions",[]))):
        if items:
            yield 2,heading
        for f in items:
            yield 0,f["text"]+"  ["+", ".join(f["source_ids"])+"]"
    if report.get("gaps") or view.get("assumptions"):
        yield 2,"待确认事项"
        for line in view.get("assumptions",[])+report.get("gaps",[]):
            yield 0,line
    for s in report.get("sections",[]):
        yield 2,s["angle"]
        for f in s["findings"]:
            yield 0,f["text"]+"  ["+", ".join(f["source_ids"])+"]"
        for ref,src in s["sources"].items():
            yield 0,f"[{ref}] {src['title']}  {src['url']}"
    if report.get("reviews"):
        yield 2,"人工核验"
        for claim,rows in report["reviews"].items():
            yield 0,claim
            for ref,row in rows.items():
                yield 0,f"[{ref}] "+ " / ".join(v for v in row.values() if v)


def render_export(report, fmt):
    rows=list(outline(report))
    if fmt=="md":
        return "\n\n".join(("#"*level+" " if level else "")+text for level,text in rows).encode("utf-8")
    def paragraph(level,text):
        size={1:38,2:28,0:22}[level]
        clean = escape(re.sub(r"[\x00-\x08\x0b-\x0c\x0e-\x1f]", "", text))
        weight="<w:b/>" if level else ""
        return f'<w:p><w:r><w:rPr>{weight}<w:sz w:val="{size}"/></w:rPr><w:t xml:space="preserve">{clean}</w:t></w:r></w:p>'
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,"w",zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml",'<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>')
        z.writestr("_rels/.rels",'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/></Relationships>')
        z.writestr("word/document.xml",'<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'+''.join(paragraph(n,t) for n,t in rows)+'<w:sectPr><w:pgSz w:w="11906" w:h="16838"/><w:pgMar w:top="1134" w:bottom="1134" w:left="1250" w:right="1250"/></w:sectPr></w:body></w:document>')
    return buf.getvalue()
