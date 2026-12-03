"""Generate a source-preserving HTML-table inspection program for the sandbox."""

import json


def html_table_inspection_code(asset_id):
    template = """from html.parser import HTMLParser
from pathlib import Path
class Tables(HTMLParser):
    def __init__(self):
        super().__init__(); self.tables=[]; self.table=None; self.row=None; self.cell=None
    def handle_starttag(self, tag, attrs):
        attrs=dict(attrs)
        if tag == 'table':
            self.table={'table_index':len(self.tables)+1, 'html_id':attrs.get('id'), 'rows':[]}
            self.tables.append(self.table)
        elif tag == 'tr' and self.table is not None:
            self.row={'row_index':len(self.table['rows'])+1,'cells':[]}
            self.table['rows'].append(self.row)
        elif tag in {'td','th'} and self.row is not None:
            self.cell={'cell_index':len(self.row['cells'])+1,'kind':tag,'rowspan':attrs.get('rowspan','1'),'colspan':attrs.get('colspan','1'),'text_parts':[]}
            self.row['cells'].append(self.cell)
    def handle_data(self, data):
        if self.cell is not None: self.cell['text_parts'].append(data)
    def handle_endtag(self, tag):
        if tag in {'td','th'} and self.cell is not None:
            self.cell['text']=''.join(self.cell.pop('text_parts')).strip(); self.cell=None
        elif tag == 'tr': self.row=None
        elif tag == 'table': self.table=None
scan=Tables()
scan.feed(Path(article_file(__ASSET__)).read_text(errors='replace'))
analysis_result={'tables':scan.tables,'source_provenance':{'sources':[{'asset_id':__ASSET__,'mode':'preview','locators':[{'kind':'html_table_structure','table_indices':[t['table_index'] for t in scan.tables]}],'complete':False}]}}
print({'table_count':len(scan.tables),'row_counts':[len(t['rows']) for t in scan.tables]})
"""
    return template.replace("__ASSET__", json.dumps(str(asset_id)))
